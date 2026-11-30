#!/usr/bin/env python3
"""Build a fast queryable index of all ExactLearner-LLM runs.

Reads structured `summary-<jobid>.json` files directly for new runs and falls
back to parsing `exactl*-<jobid>.log` for historical runs. Outputs:
  - analysis/runs.sqlite  (always; stdlib sqlite3, queryable via SQL/pandas/duckdb)
  - analysis/runs.csv     (always; easy diff/inspect)
  - analysis/runs.parquet (when pyarrow or fastparquet is installed)

Usage:
    python3 analysis/index_runs.py
    python3 analysis/index_runs.py --logs logs --out-dir analysis
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import re
import sqlite3
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LOGS = REPO_ROOT / "logs"
DEFAULT_OUT = REPO_ROOT / "analysis"
EXCLUSIONS_FILE = DEFAULT_OUT / "exclusions.yml"

SCHEMA_COLUMNS = [
    ("job_id", "TEXT"),
    ("source", "TEXT"),            # "summary" | "log"
    ("status", "TEXT"),            # done | walltime | failed | incomplete | running | excluded
    ("excluded", "INTEGER"),
    ("excluded_reason", "TEXT"),
    ("model", "TEXT"),
    ("arm", "TEXT"),
    ("config", "TEXT"),
    ("baseset", "TEXT"),
    ("prompt", "TEXT"),
    ("sampler", "TEXT"),
    ("precomp", "INTEGER"),
    ("variant", "TEXT"),
    ("budget_mode", "TEXT"),
    ("refresh", "TEXT"),
    ("max_samples", "INTEGER"),
    ("seed", "INTEGER"),
    ("epsilon", "REAL"),
    ("delta", "REAL"),
    ("code_version", "TEXT"),
    ("cache_path", "TEXT"),
    ("cache_existed", "INTEGER"),
    ("fallback_uniform_pac", "INTEGER"),
    ("counterexamples", "INTEGER"),
    ("axioms", "INTEGER"),
    ("samples_examined", "INTEGER"),
    ("sample_budget", "INTEGER"),
    ("membership_queries", "INTEGER"),
    ("equivalence_queries", "INTEGER"),
    ("total_time_ms", "REAL"),
    ("precomp_time_ms", "REAL"),
    ("precomp_eval_time_ms", "REAL"),
    ("precomp_axioms", "INTEGER"),
    ("precomp_pairs", "INTEGER"),
    ("macro_precision", "REAL"),
    ("macro_recall", "REAL"),
    ("micro_precision", "REAL"),
    ("micro_recall", "REAL"),
    ("precomp_macro_precision", "REAL"),
    ("precomp_macro_recall", "REAL"),
    ("precomp_micro_precision", "REAL"),
    ("precomp_micro_recall", "REAL"),
    ("llm_requests", "INTEGER"),
    ("llm_truncated", "INTEGER"),
    ("llm_unparsed", "INTEGER"),
    ("llm_avg_tokens", "REAL"),
    ("wall_seconds", "INTEGER"),
    ("updated_at", "TEXT"),
    ("path", "TEXT"),
]


def load_exclusions(path: Path = EXCLUSIONS_FILE) -> dict[str, str]:
    if not path.is_file():
        return {}
    out: dict[str, str] = {}
    for raw in path.read_text(errors="replace").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or ":" not in line:
            continue
        k, v = line.split(":", 1)
        out[k.strip().strip('"').strip("'")] = v.strip().strip('"').strip("'")
    return out


def split_folder_meta(folder: Path) -> tuple[str, str, str, str, bool, str, str, str]:
    model, arm, config = folder.parts[-3:]
    arm_parts = arm.split("_")
    sampler = arm_parts[0] if arm_parts else ""
    precomp = len(arm_parts) > 1 and arm_parts[1] == "precomp"
    variant = "_".join(arm_parts[2:]) if len(arm_parts) > 2 else ""
    if "-" in config:
        baseset_raw, prompt_raw = config.split("-", 1)
    else:
        baseset_raw, prompt_raw = config, ""
    baseset = baseset_raw.upper()
    prompt = re.sub(r"-eps[\d.]+(-delta[\d.]+)?$", "", prompt_raw)
    return model, arm, config, sampler, precomp, variant, baseset, prompt


def row_from_summary(summary_path: Path, exclusions: dict[str, str]) -> dict:
    data = json.loads(summary_path.read_text(errors="replace"))
    model, arm, config, sampler, precomp, variant, baseset, prompt = split_folder_meta(summary_path.parent)
    job_id = str(data.get("job_id") or summary_path.stem.removeprefix("summary-"))
    metrics = data.get("metrics") or {}
    pre_m = data.get("precomp_metrics") or {}
    llm = data.get("llm_server") or {}
    excluded_reason = exclusions.get(job_id)
    status = "excluded" if excluded_reason else str(data.get("status") or "incomplete").lower()

    return {
        "job_id": job_id,
        "source": "summary",
        "status": status,
        "excluded": 1 if excluded_reason else 0,
        "excluded_reason": excluded_reason,
        "model": data.get("model") or model,
        "arm": data.get("arm") or arm,
        "config": data.get("config") or config,
        "baseset": data.get("baseset") or baseset,
        "prompt": data.get("prompt") or prompt,
        "sampler": data.get("sampler") or sampler,
        "precomp": int(bool(data["precomp"])) if "precomp" in data else int(precomp),
        "variant": variant,
        "budget_mode": data.get("budget_mode"),
        "refresh": data.get("refresh"),
        "max_samples": data.get("max_samples"),
        "seed": data.get("seed"),
        "epsilon": data.get("epsilon"),
        "delta": data.get("delta"),
        "code_version": data.get("code_version"),
        "cache_path": data.get("cache_path"),
        "cache_existed": int(bool(data["cache_existed"])) if data.get("cache_existed") is not None else None,
        "fallback_uniform_pac": int(bool(data.get("fallback_uniform_pac", False))),
        "counterexamples": data.get("counterexamples"),
        "axioms": data.get("axioms"),
        "samples_examined": data.get("samples_examined"),
        "sample_budget": data.get("sample_budget"),
        "membership_queries": data.get("membership_queries"),
        "equivalence_queries": data.get("equivalence_queries"),
        "total_time_ms": data.get("total_time_ms"),
        "precomp_time_ms": data.get("precomp_time_ms"),
        "precomp_eval_time_ms": data.get("precomp_eval_time_ms"),
        "precomp_axioms": data.get("precomp_axioms"),
        "precomp_pairs": data.get("precomp_pairs"),
        "macro_precision": metrics.get("macro_precision"),
        "macro_recall": metrics.get("macro_recall"),
        "micro_precision": metrics.get("micro_precision"),
        "micro_recall": metrics.get("micro_recall"),
        "precomp_macro_precision": pre_m.get("macro_precision"),
        "precomp_macro_recall": pre_m.get("macro_recall"),
        "precomp_micro_precision": pre_m.get("micro_precision"),
        "precomp_micro_recall": pre_m.get("micro_recall"),
        "llm_requests": llm.get("requests"),
        "llm_truncated": llm.get("truncated"),
        "llm_unparsed": llm.get("unparsed"),
        "llm_avg_tokens": llm.get("avg_tokens"),
        "wall_seconds": data.get("wall_seconds"),
        "updated_at": data.get("updated_at")
        or dt.datetime.fromtimestamp(summary_path.stat().st_mtime, tz=dt.timezone.utc).isoformat(),
        "path": str(summary_path.relative_to(REPO_ROOT)),
    }


def _last_float(pattern: str, text: str) -> float | None:
    hits = re.findall(pattern, text, re.M)
    return float(hits[-1]) if hits else None


def row_from_log(log_path: Path, exclusions: dict[str, str]) -> dict:
    text = log_path.read_text(errors="replace")
    model, arm, config, sampler, precomp, variant, baseset, prompt = split_folder_meta(log_path.parent)
    job_id = log_path.stem.rsplit("-", 1)[-1]
    excluded_reason = exclusions.get(job_id)

    done = "Ontology learned successfully!" in text
    walltime = (
        "DUE TO TIME LIMIT" in text
        or "KILLED (walltime or scancel)" in text
        or ("Stopped at sample " in text and not done)
    )
    has_error = bool(
        re.search(
            r"ERROR:|FAILED \(exit|Exception in thread|OutOfMemoryError|SQLITE_CORRUPT|Job exited with|Exit status\s+[1-9]",
            text,
        )
    )
    if excluded_reason:
        status = "excluded"
    elif done:
        status = "done"
    elif walltime:
        status = "walltime"
    elif has_error:
        status = "failed"
    else:
        status = "incomplete"

    eps_m = re.search(r"^epsilon = ([\d.]+)", text, re.M)
    delta_m = re.search(r"^epsilon = [\d.]+, delta = ([\d.]+)|^PAC-SIZE-DEBUG:.* delta=([\d.]+)", text, re.M)
    seed_m = re.search(r"^\s*PAC seed = (\d+)|^Sampler\s*:\s*\S+,\s*seed\s+(\d+)", text, re.M)
    code_m = re.search(r"^Code version\s*:\s*(\S+)", text, re.M)
    cache_m = re.search(r"^cache = (\S+)(?: \(([^)]+)\))?", text, re.M)
    axioms_m = re.search(r"^Hypothesis TBox logical axioms: (\d+)$", text, re.M)
    budget_m = re.search(r"numberOfSamples\)? ?=? ?(\d+)", text)
    examined = re.findall(r"already entailed: \d+ of (\d+) examined", text)
    pairs_m = re.search(r"^PRECOMPUTATION.*?: (\d+) of (\d+) ordered class pairs", text, re.M)
    pre_ms = re.search(r"^Precomputation time \(ms\): (\d+)$", text, re.M)
    eval_ms = re.search(r"^Precomputation evaluation time \(ms\): (\d+)$", text, re.M)
    pre_block = re.search(r"after precomputation(.*?)=== BARIS EVALUATION", text, re.S)

    llm_m = re.search(
        r"LLM answers this job\s*:\s*(\d+)\s*\|.*?answer forced:\s*(\d+).*?stored as False:\s*(\d+)(?:.*?avg ([\d.]+) tokens/answer)?",
        text,
    )

    samples_examined = (
        int(examined[-1])
        if examined
        else (int(budget_m.group(1)) if done and budget_m and not variant else None)
    )

    return {
        "job_id": job_id,
        "source": "log",
        "status": status,
        "excluded": 1 if excluded_reason else 0,
        "excluded_reason": excluded_reason,
        "model": model,
        "arm": arm,
        "config": config,
        "baseset": baseset,
        "prompt": prompt,
        "sampler": sampler,
        "precomp": int(precomp),
        "variant": variant,
        "budget_mode": "paclo" if "paclo" in variant else ("per-round" if "perround" in variant else "global"),
        "refresh": (
            "both" if "refreshboth" in variant
            else "failed-round" if "refreshfail" in variant
            else "counterexample" if "refreshce" in variant
            else "precomp" if "refreshprecomp" in variant
            else "off"
        ),
        "max_samples": int(m.group(1)) if (m := re.search(r"cap(\d+)", variant)) else 0,
        "seed": int(seed_m.group(1) or seed_m.group(2)) if seed_m else None,
        "epsilon": float(eps_m.group(1)) if eps_m else 0.2,
        "delta": float(delta_m.group(1) or delta_m.group(2)) if delta_m else None,
        "code_version": code_m.group(1) if code_m else None,
        "cache_path": cache_m.group(1) if cache_m else None,
        "cache_existed": (1 if "existing" in (cache_m.group(2) or "") else 0) if cache_m else None,
        "fallback_uniform_pac": 1 if "falling back to uniform PAC" in text else 0,
        "counterexamples": len(re.findall(r"Counterexample \d+ at sample", text)),
        "axioms": int(axioms_m.group(1)) if axioms_m else None,
        "samples_examined": samples_examined,
        "sample_budget": int(budget_m.group(1)) if budget_m else None,
        "membership_queries": int(v) if (v := _last_float(r"^Total membership queries: ([\d.]+)$", text)) is not None else None,
        "equivalence_queries": int(v) if (v := _last_float(r"^Total equivalence queries: ([\d.]+)$", text)) is not None else None,
        "total_time_ms": _last_float(r"^Total time \(ms\): ([\d.]+)$", text),
        "precomp_time_ms": float(pre_ms.group(1)) if pre_ms else None,
        "precomp_eval_time_ms": float(eval_ms.group(1)) if eval_ms else None,
        "precomp_axioms": int(pairs_m.group(1)) if pairs_m else None,
        "precomp_pairs": int(pairs_m.group(2)) if pairs_m else None,
        "macro_precision": _last_float(r"^Macro precision: ([\d.]+)$", text),
        "macro_recall": _last_float(r"^Macro recall: ([\d.]+)$", text),
        "micro_precision": _last_float(r"^Micro precision: ([\d.]+)$", text),
        "micro_recall": _last_float(r"^Micro recall: ([\d.]+)$", text),
        "precomp_macro_precision": _last_float(r"^Macro precision: ([\d.]+)$", pre_block.group(1)) if pre_block else None,
        "precomp_macro_recall": _last_float(r"^Macro recall: ([\d.]+)$", pre_block.group(1)) if pre_block else None,
        "precomp_micro_precision": _last_float(r"^Micro precision: ([\d.]+)$", pre_block.group(1)) if pre_block else None,
        "precomp_micro_recall": _last_float(r"^Micro recall: ([\d.]+)$", pre_block.group(1)) if pre_block else None,
        "llm_requests": int(llm_m.group(1)) if llm_m else None,
        "llm_truncated": int(llm_m.group(2)) if llm_m else None,
        "llm_unparsed": int(llm_m.group(3)) if llm_m else None,
        "llm_avg_tokens": float(llm_m.group(4)) if (llm_m and llm_m.group(4)) else None,
        "wall_seconds": None,
        "updated_at": dt.datetime.fromtimestamp(log_path.stat().st_mtime, tz=dt.timezone.utc).isoformat(),
        "path": str(log_path.relative_to(REPO_ROOT)),
    }


def collect_runs(logs_dir: Path, exclusions: dict[str, str]) -> list[dict]:
    """Collect one row per (folder, job_id), preferring summary-<jobid>.json over raw logs."""
    by_key: dict[tuple[Path, str], dict] = {}
    for summary_path in sorted(logs_dir.glob("*/*/*/summary-*.json")):
        job_id = summary_path.stem.removeprefix("summary-")
        try:
            by_key[(summary_path.parent, job_id)] = row_from_summary(summary_path, exclusions)
        except Exception as exc:
            print(f"WARNING: skipping unreadable summary {summary_path}: {exc}")

    for log_path in sorted(logs_dir.glob("*/*/*/exactl*-*.log")):
        job_id = log_path.stem.rsplit("-", 1)[-1]
        key = (log_path.parent, job_id)
        if key in by_key:
            continue
        by_key[key] = row_from_log(log_path, exclusions)

    return [by_key[k] for k in sorted(by_key, key=lambda item: (str(item[0]), item[1]))]


def write_outputs(rows: list[dict], out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    cols = [name for name, _ in SCHEMA_COLUMNS]
    written: list[Path] = []

    # 1. SQLite (atomic write via temp file)
    sqlite_path = out_dir / "runs.sqlite"
    tmp_sqlite = out_dir / "runs.sqlite.tmp"
    tmp_sqlite.unlink(missing_ok=True)
    conn = sqlite3.connect(tmp_sqlite)
    try:
        col_defs = ", ".join(f"{name} {typ}" for name, typ in SCHEMA_COLUMNS)
        conn.execute(f"CREATE TABLE runs ({col_defs})")
        placeholders = ", ".join("?" for _ in cols)
        conn.executemany(
            f"INSERT INTO runs ({', '.join(cols)}) VALUES ({placeholders})",
            [[r.get(c) for c in cols] for r in rows],
        )
        conn.execute("CREATE INDEX idx_runs_arm ON runs (model, arm, config, status)")
        conn.commit()
    finally:
        conn.close()
    tmp_sqlite.replace(sqlite_path)
    written.append(sqlite_path)

    # 2. CSV
    csv_path = out_dir / "runs.csv"
    tmp_csv = out_dir / "runs.csv.tmp"
    with tmp_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        writer.writerows(rows)
    tmp_csv.replace(csv_path)
    written.append(csv_path)

    # 3. Optional Parquet (when pyarrow or fastparquet is installed)
    try:
        import pandas as pd  # type: ignore

        parquet_path = out_dir / "runs.parquet"
        pd.DataFrame(rows, columns=cols).to_parquet(parquet_path, index=False)
        written.append(parquet_path)
    except Exception:
        pass

    return written


def main() -> int:
    ap = argparse.ArgumentParser(description="Index ExactLearner-LLM runs into SQLite/CSV/(Parquet).")
    ap.add_argument("--logs", type=Path, default=DEFAULT_LOGS, help="Logs directory (default: logs/)")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT, help="Output directory (default: analysis/)")
    args = ap.parse_args()

    exclusions = load_exclusions()
    rows = collect_runs(args.logs, exclusions)
    written = write_outputs(rows, args.out_dir)

    from_summary = sum(1 for r in rows if r["source"] == "summary")
    from_log = sum(1 for r in rows if r["source"] == "log")
    print(f"Indexed {len(rows)} runs ({from_summary} from summary.json, {from_log} from logs).")
    for p in written:
        print(f"  -> {p.relative_to(REPO_ROOT) if p.is_relative_to(REPO_ROOT) else p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
