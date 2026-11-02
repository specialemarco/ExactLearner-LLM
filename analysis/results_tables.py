"""Builds the paper's LaTeX tables from the job logs; latex_table_builder.ipynb shows them.

Run logs:      logs/<model>/<sampler>_<precomp|noprecomp>/<baseset>-<prompt>/exactl*-<job>.log
Baseline logs: logs/baselines/<name>.log, from org.experiments.EvaluateEmptyTBox and
               EvaluateReasonerPrecomputation.

Entry points, in notebook order: load, read_baseline, precomputation_latex,
precomp_disagreement, precomp_comparison_latex, eps_column_latex,
model_comparison_latex, load_budget, budget_latex, load_reasoner, reasoner_oracle_latex, show.
"""

import base64, glob, re, statistics, subprocess, tempfile
from collections import defaultdict
from pathlib import Path

import pandas as pd
from IPython.display import HTML, display
from scipy.stats import sem, t


# --- Settings -------------------------------------------------------------------

LOGS = Path(__file__).resolve().parent.parent / "logs"
BASELINES = LOGS / "baselines"

MODELS = {"mistral": "Mistral-7b",
          "deepseekQwen-1.5b": "DeepSeekR1-Qwen-1.5B",
          "deepseek-r1-14b": "DeepSeekR1-Qwen-14B",
          "deepseek-r1-32b": "DeepSeekR1-Qwen-32B",
          "olmo-2-13b": "OLMo2-13B",
          "olmo3-7b-think": "OLMo3-7B-Think",
          "ministral-8b": "Ministral-8B"}
BASESETS = ["C1", "C2", "C3"]
SAMPLERS = ["weighted", "unweighted"]
# As PacloDataset.baseSetTag() names the dataset folders.
FOLDER_BASESET = {"class_names": "C1", "class_names_exists_thing": "C2",
                  "class_names_exists_partial": "C3"}

# Job id -> why its run is left out of every table. Kept here, not by deleting the
# log, which the next `scripts/sync.sh olivia pull` would bring back.
PAPER_SEEDS = range(0, 11)
# Seeds 11-13 are the budget experiment's (section 5 of the notebook).
BUDGET_SEEDS = (11, 12, 13)

EXCLUDED_JOBS = {
    "2424865": "deepseekQwen-1.5b C1 seed 0 on the warm shared cache; rerun cold as 2426157",
}

QUALITY = ["Macro precision", "Macro recall", "Micro precision", "Micro recall"]
COST = ["counterexamples", "Total membership queries", "Total time (ms)"]
# Log label -> (scale, decimals shown).
COLUMNS = {"counterexamples": (1, 1),
           "Total membership queries": (1, 0),
           "Total time (ms)": (1 / 60000, 1),
           **{label: (1, 3) for label in QUALITY}}


# --- Reading the logs ----------------------------------------------------------

PAIRS = r"^PRECOMPUTATION.*?: (\d+) of (\d+) ordered class pairs"
AXIOM = re.compile(r"^\*\*\*Subclass Axiom\*\*\*\nSubclass: (.+)\nSuperclass: (.+)$", re.M)


def figures(text):
    """Each COLUMNS figure in text, scaled; None when absent."""
    out = {}
    for label, (scale, _) in COLUMNS.items():
        # The last hit: a precomp run evaluates after precomputation and again after learning.
        hits = re.findall(rf"^{re.escape(label)}: ([\d.]+)$", text, re.M)
        out[label] = float(hits[-1]) * scale if hits else None
    return out


def subclass_pairs(text):
    return set(AXIOM.findall(text))


def parse(path):
    """One run's log as a row of figures."""
    text = open(path, errors="replace").read()
    model, arm, folder = Path(path).parent.parts[-3:]
    # A third part names a non-default budget, refresh or cap (submit.sh), e.g. paclo-refreshfail.
    sampler, precomp, *variant = arm.split("_")
    baseset, prompt = folder.split("-", 1)
    eps = re.search(r"^epsilon = ([\d.]+)", text, re.M)
    # Older logs print delta only in the PAC-SIZE-DEBUG line.
    delta = re.search(r"^epsilon = [\d.]+, delta = ([\d.]+)|^PAC-SIZE-DEBUG:.* delta=([\d.]+)", text, re.M)
    seed = re.search(r"^\s*PAC seed = (\d+)", text, re.M)
    # The last: a precomp run first logs "0 of 0" for the precomputation phase.
    examined = re.findall(r"already entailed: \d+ of (\d+) examined", text)
    budget = re.search(r"numberOfSamples\)? ?=? ?(\d+)", text)
    row = {
        "baseset": baseset.upper(),
        # A *-eps<E>[-delta<D>] folder shares its prompt with the default one.
        "prompt": re.sub(r"-eps[\d.]+(-delta[\d.]+)?$", "", prompt),
        "epsilon": float(eps[1]) if eps else 0.2,
        "delta": float(delta[1] or delta[2]) if delta else None,
        "seed": int(seed[1]) if seed else None,
        # Logged since 2026-10-05; before that a finished run spent its whole global budget.
        "samples": int(examined[-1]) if examined else int(budget[1]) if budget and not variant else None,
        "precomp": precomp == "precomp",
        "model": model,
        "sampler": sampler,
        "variant": "_".join(variant),
        "done": "Ontology learned successfully!" in text,
        **figures(text),
    }
    # Unanchored: vLLM's progress bar ends on \r, so a counterexample can share its line.
    row["counterexamples"] = len(re.findall(r"Counterexample \d+ at sample", text))
    axioms = re.search(r"^Hypothesis TBox logical axioms: (\d+)$", text, re.M)
    row["axioms"] = int(axioms[1]) if axioms else None

    # The run's totals include precomputation; subtract it so the rows show the loop alone.
    row["precomputation"] = None
    pairs = re.search(PAIRS, text, re.M)
    if pairs:
        # Logged since 2026-09-11; older runs' time cannot be split.
        pre_ms = re.search(r"^Precomputation time \(ms\): (\d+)$", text, re.M)
        eval_ms = re.search(r"^Precomputation evaluation time \(ms\): (\d+)$", text, re.M)
        scale = COLUMNS["Total time (ms)"][0]
        # "counterexamples" holds the axioms precomputation added, to share the column.
        pre = row["precomputation"] = {
            "counterexamples": int(pairs[1]),
            "Total time (ms)": int(pre_ms[1]) * scale if pre_ms else None}
        if row["Total membership queries"] is not None:
            row["Total membership queries"] -= int(pairs[2])
        if pre_ms and eval_ms and row["Total time (ms)"] is not None:
            row["Total time (ms)"] -= (int(pre_ms[1]) + int(eval_ms[1])) * scale
        evaluation = re.search(r"after precomputation(.*?)=== BARIS EVALUATION", text, re.S)
        if evaluation:
            pre.update({q: v for q, v in figures(evaluation[1]).items() if q in QUALITY})
            pre["pairs"] = subclass_pairs(evaluation[1])
    return row


_PARSED = {}


def parsed(path):
    """parse(path), reused until the log changes: load() runs once per table arm."""
    key = (path, Path(path).stat().st_mtime)
    if key not in _PARSED:
        _PARSED[key] = parse(path)
    return _PARSED[key]


def load(epsilon=0.2, variant="", seeds=None, delta=None):
    """-> {(baseset, model, sampler, precomp): [finished runs]} at this epsilon and variant.
    variant="" is the paper's arms; the probing runs' variants never mix into them.
    seeds, delta: keep only these (None: any). The budget experiment's global arm shares
    the paper's folders, so the paper's tables pass PAPER_SEEDS."""
    results = defaultdict(list)
    for path in sorted(glob.glob(f"{LOGS}/*/*/*/exactl*-*.log")):
        if Path(path).stem.rsplit("-", 1)[-1] in EXCLUDED_JOBS:
            continue
        row = parsed(path)
        if row["epsilon"] != epsilon or row["variant"] != variant:
            continue
        # A job that died before logging its seed or delta still keys its arm's dashes.
        if (seeds is not None and row["seed"] not in (*seeds, None)) or (
                delta is not None and row["delta"] not in (delta, None)):
            continue
        # Keyed even when no run finished (walltime), so the table shows dashes.
        runs = results[row["baseset"], row["model"], row["sampler"], row["precomp"]]
        if row["done"]:
            runs.append(row)
    return dict(results)


def read_baseline(name):
    """-> {baseset: figures} from logs/baselines/<name>.log; {} when absent."""
    try:
        text = open(BASELINES / f"{name}.log").read()
    except FileNotFoundError:
        return {}
    out = {}
    # A dataset's precomputation lines follow its load line, so split there.
    for folder, section in re.findall(r"^PACLO dataset \S*?owl2bench-1-el-(\S+?):(.*?)(?=^PACLO dataset|\Z)",
                                      text, re.M | re.S):
        row = figures(section)
        pairs = re.search(PAIRS, section, re.M)
        row["counterexamples"] = int(pairs[1]) if pairs else 0
        row["pairs"] = subclass_pairs(section)
        out[FOLDER_BASESET[folder]] = row
    return out


# --- Statistics ----------------------------------------------------------------

def mean_ci(values):
    """(mean, half-width of the 95% t interval), skipping None; no interval under two runs."""
    values = [v for v in values if v is not None]
    if not values:
        return None, None
    mean = statistics.mean(values)
    return mean, t.ppf(0.975, len(values) - 1) * sem(values) if len(values) > 1 else None


def f1_score(means):
    """Mean of macro and micro F1, from the mean precision and recall the table prints."""
    f1 = lambda p, r: 2 * p * r / (p + r) if p + r else 0.0
    return statistics.mean(f1(means[f"{kind} precision"], means[f"{kind} recall"])
                           for kind in ("Macro", "Micro"))


# --- Selecting runs ------------------------------------------------------------

def arm_order(arms, models=None):
    """(model, sampler) pairs sorted by models (default MODELS order), then SAMPLERS."""
    rank = lambda order, x: (order.index(x) if x in order else len(order), x)
    return sorted(arms, key=lambda ms: (rank(models or list(MODELS), ms[0]),
                                        rank(SAMPLERS, ms[1])))


def arms_in(results, precomp, models=None):
    """The (model, sampler) pairs with logs at this precomp, in arm_order()."""
    found = {(m, s) for _, m, s, p in results if p == precomp and (not models or m in models)}
    return arm_order(found, models)


def runs_per_baseset(results, model, sampler, precomp, basesets=BASESETS):
    return [results.get((baseset, model, sampler, precomp)) for baseset in basesets]


# --- Cells and captions --------------------------------------------------------

def baseset_tex(baseset):
    return rf"$C_{{{baseset[1:]}}}$"


def cell(values, digits):
    """"mean ± ci" in LaTeX; "--" when no run logged the figure."""
    mean, ci = mean_ci(values)
    if mean is None:
        return "--"
    if ci is None:
        return str(mean) if isinstance(mean, int) else f"{mean:.{digits}f}"
    return rf"{mean:.{digits}f}\,{{\scriptsize $\pm${ci:.{digits}f}}}"


def compact_cells(runs):
    """Cost cells with intervals, scores as bare means (widest_score_ci() goes in the caption)."""
    means = [mean_ci([r[q] for r in runs])[0] for q in QUALITY]
    return ([cell([r[label] for r in runs], COLUMNS[label][1]) for label in COST]
            + ["--" if m is None else f"{m:.3f}" for m in means])


def widest_score_ci(groups):
    return max((mean_ci([r[q] for r in runs])[1] or 0 for _, per_baseset in groups
                for runs in per_baseset if runs for q in QUALITY), default=0)


def n_note(groups, basesets=BASESETS):
    """"n=10 runs per row", naming any row with fewer (a dead job)."""
    counts = {(title, baseset): len(runs)
              for title, per_baseset in groups for baseset, runs in zip(basesets, per_baseset) if runs}
    if not counts:
        return ""
    common = statistics.mode(counts.values())
    odd = [f"{title} {baseset_tex(baseset)} n={n}" for (title, baseset), n in counts.items() if n != common]
    return f"n={common} runs per row" + (f" ({'; '.join(odd)})" if odd else "")


def caption_for(groups, precomp, epsilons=None, basesets=BASESETS):
    """"$\\epsilon$=0.2, precomp=False, n=10 runs per row", from the runs
    in groups [(title, [runs per base set])]. precomp=None leaves it out."""
    runs = [r for _, per_baseset in groups for rs in per_baseset for r in rs or []]
    # Passed in when an arm may have lost every run at some epsilon.
    eps = ", ".join(f"{e:g}" for e in sorted(epsilons or {r["epsilon"] for r in runs}))
    caption = rf"$\epsilon$={eps}" + ("" if precomp is None else f", precomp={precomp}")
    if n_note(groups, basesets):
        caption += f", {n_note(groups, basesets)}"
    pre = [r for r in runs if r["precomp"]]
    if pre:
        timed = all(r["precomputation"] and r["precomputation"]["Total time (ms)"] is not None
                    for r in pre)
        lead = "Q" if len(pre) == len(runs) else "With precomputation, q"
        caption += (f". {lead}ueries{' and time' if timed else ''} are the learning loop's alone;"
                    r" precomputation is in Table~\ref{table:precomputation}")
    return caption


# --- LaTeX scaffolding ---------------------------------------------------------

SHORT = {"precision": "Prec.", "recall": "Rec."}
QUALITY_COLS = [(kind, SHORT[metric]) for kind, metric in (q.split() for q in QUALITY)]


def frame(rows, columns):
    """{row label (tuple for a grouped index): [cell strings]} -> DataFrame."""
    return pd.DataFrame(rows, index=pd.MultiIndex.from_tuples(columns)).T


def styled_tabular(frame, css=None, corner=None, group_gap=None):
    """A frame of LaTeX cells as a booktabs tabular. Grouped labels become \\multirow and
    \\multicolumn; added here: bold heads, a \\cmidrule under each grouped head and
    \\addlinespace between \\multirow groups. corner: head over the last index column.
    group_gap: extra space (a TeX length) between the top-level column groups."""
    frame = frame.copy()
    frame.index.names = [None] * frame.index.nlevels
    frame.columns.names = [None] * (frame.columns.nlevels - 1) + [corner]
    styler = frame.style.map_index(lambda v: "textbf:--rwrap;" if v else "", axis="columns")
    if css is not None:
        styler = styler.apply(lambda _: css, axis=None)
    cols = "c" * (frame.index.nlevels - 1) + "l"
    tops = frame.columns.get_level_values(0) if frame.columns.nlevels > 1 else [None] * frame.columns.size
    for i, top in enumerate(tops):
        # @{} replaces both columns' \tabcolsep, so they are put back.
        if group_gap and i and top != tops[i - 1]:
            cols += rf"@{{\hspace{{\dimexpr 2\tabcolsep + {group_gap}\relax}}}}"
        cols += "r"
    tex = styler.to_latex(hrules=True, column_format=f"@{{}}{cols}@{{}}",
                          multirow_align="c", multicol_align="c")
    out, in_header, groups = [], True, 0
    for line in tex.splitlines():
        if line.startswith(r"\midrule"):
            in_header = False
        if not in_header and line.startswith(r"\multirow"):
            groups += 1
            if groups > 1:
                out.append(r"\addlinespace")
        out.append(line)
        if in_header and r"\multicolumn" in line:
            rules, col = [], 1
            for c in line.rstrip(" \\").split(" & "):
                m = re.match(r"\\multicolumn\{(\d+)\}\{\w+\}\{(.*)\}$", c)
                span = int(m[1]) if m else 1
                if span > 1 and m[2]:
                    rules.append(rf"\cmidrule(lr){{{col}-{col + span - 1}}}")
                col += span
            out.append(" ".join(rules))
    return "\n".join(out)


def float_env(tabular, caption, label, small=False, fit=False):
    """A table* around a tabular. small: \\small tabular, \\normalsize caption.
    fit: shrink the tabular to the page (adjustbox; never enlarges it)."""
    if fit:
        tabular = "\n".join([r"\begin{adjustbox}{max width=\textwidth, max totalheight=\textheight}",
                             tabular.strip(), r"\end{adjustbox}"])
    return "\n".join([r"\begin{table*}[htbp]", r"\centering", r"\setlength{\tabcolsep}{4pt}",
                      *([r"\small"] if small else []), tabular.strip(),
                      *([r"\normalsize"] if small else []),
                      rf"\caption{{{caption}}}", rf"\label{{{label}}}", r"\end{table*}"])


PREAMBLE = r"""\documentclass[border=6pt,varwidth=40cm]{standalone}
\usepackage{adjustbox,booktabs,caption,multirow,threeparttable}
\usepackage[table]{xcolor}
% standalone cannot hold a float; threeparttable sets the caption as wide as the table.
\renewenvironment{table*}[1][]{\begin{threeparttable}}{\end{threeparttable}}
\begin{document}
"""


def show(src):
    """Render a table inline as SVG; print the LaTeX if it does not compile."""
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "t.tex").write_text(PREAMBLE + src + "\n\\end{document}\n")
        ok = lambda *cmd: subprocess.run(cmd, cwd=tmp, capture_output=True).returncode == 0
        # --no-fonts: browsers do not render SVG fonts.
        if (ok("latex", "-interaction=nonstopmode", "-halt-on-error", "t.tex")
                and ok("dvisvgm", "--exact-bbox", "--bbox=4pt", "--no-fonts",
                       "--zoom=1.5", "t.dvi", "-o", "t.svg")):
            svg = base64.b64encode((Path(tmp) / "t.svg").read_bytes()).decode()
            # An <img> keeps each SVG's glyph ids apart; white keeps dark themes legible.
            display(HTML(f'<img src="data:image/svg+xml;base64,{svg}" style="background:#fff">'))
            return
    print(src)


# --- 1. Precomputation ---------------------------------------------------------

def precomp_cells(runs):
    """[axioms added, *scores] of the model's precomputation; None without one."""
    ps = [r["precomputation"] for r in runs or [] if r["precomputation"]]
    if not ps:
        return None
    # Every run replays the same precomputation: identical values count once.
    return [cell(v if len(set(v)) > 1 else v[:1], COLUMNS[label][1])
            for label in ["counterexamples", *QUALITY] for v in [[p[label] for p in ps]]]


def baseline_cells(row):
    """[axioms added, *scores] of a read_baseline() row; None without one."""
    return [cell([row[label]], COLUMNS[label][1]) for label in ["counterexamples", *QUALITY]] if row else None


def precomputation_latex(results, models=None, empty=None, reasoner=None, basesets=BASESETS):
    """Table 1: precomputation alone, between the empty T-box and the reasoner's."""
    sources = {}
    if empty:
        sources["Empty T-box"] = [baseline_cells(empty.get(b)) for b in basesets]
    arms = arms_in(results, True, models)
    for model in dict.fromkeys(m for m, _ in arms):
        # The sampler plays no part in precomputation, so pool both.
        sources[MODELS.get(model, model)] = [
            precomp_cells(sum((results.get((b, model, s, True)) or [] for m, s in arms if m == model), []))
            for b in basesets]
    if reasoner:
        sources["ELK reasoner"] = [baseline_cells(reasoner.get(b)) for b in basesets]

    rows = {(source, baseset_tex(b)): cells or ["--"] * 5
            for source, per_baseset in sources.items() for b, cells in zip(basesets, per_baseset)}
    table = frame(rows, [("", "Axioms"), *QUALITY_COLS])
    caption = ("Just precomputation, before any learning: one membership query per ordered class pair."
               " One learned hypothesis evaluated on each base set.")
    return float_env(styled_tabular(table), caption, "table:precomputation")


def precomp_disagreement(results, model, reasoner, baseset="C1"):
    """(wrong, missed): subsumptions the model added that the reasoner did not, and the
    reverse. Every base set asks the same class pairs, so one decides it."""
    llm = next(r["precomputation"]["pairs"] for (c, m, _, p), runs in results.items()
               if (c, m, p) == (baseset, model, True)
               for r in runs if r["precomputation"] and "pairs" in r["precomputation"])
    truth = reasoner[baseset]["pairs"]
    return sorted(llm - truth), sorted(truth - llm)


# --- 2. With and without precomputation ----------------------------------------

def printed_f1(runs):
    """f1_score() of the means as the table prints them, so ties stay ties."""
    return round(f1_score({q: round(mean_ci([r[q] for r in runs])[0], 3) for q in QUALITY}), 3)


def precomp_comparison_latex(results, model="mistral", sampler="unweighted", basesets=BASESETS):
    """Table 2: each base set with and without precomputation, the higher-F1 row shaded."""
    rows, shaded = {}, []
    for b in basesets:
        both = {precomp: results.get((b, model, sampler, precomp)) for precomp in (False, True)}
        for precomp, runs in both.items():
            rows[baseset_tex(b), "yes" if precomp else "no"] = compact_cells(runs) if runs else ["--"] * 7
        if all(both.values()):
            f1 = {precomp: printed_f1(runs) for precomp, runs in both.items()}
            shaded += [(baseset_tex(b), "yes" if p else "no") for p in f1 if f1[p] == max(f1.values())]
    table = frame(rows, [("Learning cost", "", h) for h in ("CEs", "Mem. queries", "Time (min)")]
                  + [("Learned quality", *c) for c in QUALITY_COLS])
    css = pd.DataFrame("", index=table.index, columns=table.columns)
    css.loc[shaded, table.columns.get_level_values(0) == "Learned quality"] = "cellcolor:{gray!15};"

    groups = [(f"{sampler.capitalize()} {'with' if precomp else 'without'} precomp.",
               runs_per_baseset(results, model, sampler, precomp, basesets)) for precomp in (False, True)]
    caption = f"{MODELS.get(model, model)}, {sampler} sampling, " + caption_for(groups, None, basesets=basesets)
    caption += (". Shaded is the setting with the higher mean of its macro and micro F1,"
                " each the harmonic mean of the precision and recall shown")
    caption += rf". Every score's 95\% t interval is within $\pm${widest_score_ci(groups):.3f}"
    return float_env(styled_tabular(table, css, corner=r"\textbf{Precomp.}"),
                     caption, "table:precomp-comparison", small=True)


# --- 3. Sampler and epsilon ----------------------------------------------------

def eps_scores(by_eps, model, samplers, basesets):
    """-> (means, cis): rows (base set, epsilon), columns (sampler, Macro/Micro, Prec./Rec.)."""
    means, cis = {}, {}
    for baseset in basesets:
        for epsilon, results in by_eps.items():
            for sampler in samplers:
                runs = results.get((baseset, model, sampler, False)) or []
                for q, col in zip(QUALITY, QUALITY_COLS):
                    key = (baseset_tex(baseset), f"{epsilon:g}", sampler.capitalize(), *col)
                    means[key], cis[key] = mean_ci([r[q] for r in runs])
    as_frame = lambda d: pd.Series(d, dtype=float).unstack([2, 3, 4], sort=False)
    return as_frame(means), as_frame(cis)


def eps_column_latex(by_eps, model="mistral", basesets=BASESETS):
    """Table 3: quality per base set and epsilon, a column group per sampler.
    by_eps: {epsilon: load(epsilon)}, rows in its order. Bold is each metric's best per
    sampler, shaded the highest f1_score(), both compared as printed so ties share it."""
    samplers = [s for s in SAMPLERS if any((b, model, s, False) in results
                                           for results in by_eps.values() for b in basesets)]
    means, cis = eps_scores(by_eps, model, samplers, basesets)
    printed = means.round(3)

    # Best per base set, sampler and metric, over every epsilon.
    best = printed.groupby(level=0).transform("max")
    f1 = pd.DataFrame({s: printed[s].apply(
        lambda row: round(f1_score(dict(zip(QUALITY, row))), 3) if row.notna().all() else None, axis=1)
        for s in printed.columns.levels[0]})
    shaded = f1.eq(f1.max(axis=1).groupby(level=0).transform("max"), axis=0)
    css = pd.DataFrame({col: shaded[col[0]].map({True: "cellcolor:{gray!15};", False: ""})
                             + printed[col].eq(best[col]).map({True: "textbf:--rwrap;", False: ""})
                        for col in printed.columns})
    table = printed.map(lambda v: "--" if pd.isna(v) else f"{v:.3f}")

    groups = [(f"{MODELS.get(model, model)}-{sampler}-eps{epsilon:.2f}",
               runs_per_baseset(results, model, sampler, False, basesets))
              for sampler in samplers for epsilon, results in by_eps.items()]
    caption = f"{MODELS.get(model, model)}, " + caption_for(groups, False, epsilons=by_eps, basesets=basesets)
    caption += (". Bold is each metric's best score per sampler within a base set; shaded is the"
                " setting with the highest mean of its macro and micro F1, each the"
                " harmonic mean of the precision and recall shown")
    caption += rf". Every 95\% t interval is within $\pm${cis.max().max():.3f}"
    return float_env(styled_tabular(table, css, corner=r"$\epsilon$", group_gap="1.5em"),
                     caption, "table:quality-by-eps", small=True)


# --- 4. Models compared --------------------------------------------------------

def model_comparison_latex(results, baseset="C2", sampler="unweighted", precomp=False,
                           models=None, empty=None):
    """Table 4: one row per model at one setting, under the empty T-box's scores."""
    models = [m for m, s in arms_in(results, precomp, models)
              if s == sampler and results.get((baseset, m, s, precomp))]
    rows, groups = {}, []
    if empty and baseset in empty:
        rows["Empty T-box"] = ["0"] + [cell([empty[baseset][q]], 3) for q in QUALITY]
    for model in models:
        runs = results[baseset, model, sampler, precomp]
        groups.append((MODELS.get(model, model), [runs]))
        rows[MODELS.get(model, model)] = ([cell([r["axioms"] for r in runs], 1)]
                                          + [cell([r[q] for r in runs], 3) for q in QUALITY])
    table = frame(rows, [("", "Axioms"), *QUALITY_COLS])
    caption = caption_for(groups, precomp, basesets=[baseset])
    caption = f"{baseset_tex(baseset)} base set, {sampler} sampling, {caption}"
    return float_env(styled_tabular(table), caption, f"table:models-{baseset.lower()}-{sampler}")


# --- 5. Sample budget and sampler refresh --------------------------------------

# Variant (submit.sh's third arm part) -> row label. The global arm is the paper's own.
BUDGET_ARMS = {"": "Global",
               "paclo-refreshce": r"$q_i$, refresh at CE",
               "paclo-refreshfail": r"$q_i$, refresh on fail"}
# The same, short enough for a narrow column; the caption spells them out.
BUDGET_ARMS_SHORT = {"": "Global", "paclo-refreshce": r"$q_i$-CE", "paclo-refreshfail": r"$q_i$-fail"}


def load_budget(epsilons, seeds=BUDGET_SEEDS, delta=0.1, arms=BUDGET_ARMS):
    """-> {(epsilon, variant): load()} for the budget experiment, one fixed delta."""
    return {(e, v): load(epsilon=e, variant=v, seeds=seeds, delta=delta) for e in epsilons for v in arms}


def budget_latex(by_arm, model="mistral", sampler="unweighted", basesets=BASESETS, arms=BUDGET_ARMS,
                 compact=False):
    """Table 5: samples spent and quality per base set, epsilon and budget arm.
    Empty counts the runs that stopped with nothing learned, the q_1 failure.
    compact: for the paper, no Empty column, short budget labels (BUDGET_ARMS_SHORT when
    arms is the default), the unit under the Time head and bare means with the intervals
    in the caption; one base set also drops that row level."""
    if compact and arms is BUDGET_ARMS:
        arms = BUDGET_ARMS_SHORT
    epsilons = sorted({e for e, _ in by_arm}, reverse=True)
    rows, groups, f1, printed, widest = {}, [], {}, {}, {}
    for b in basesets:
        for e in epsilons:
            for variant, label in arms.items():
                runs = (by_arm.get((e, variant)) or {}).get((b, model, sampler, False)) or []
                empty = f"{sum(r['counterexamples'] == 0 for r in runs)}/{len(runs)}" if runs else "--"
                if runs:
                    # From the means as printed, so ties stay ties.
                    m = printed[baseset_tex(b), f"{e:g}", label] = {
                        q: round(mean_ci([r[q] for r in runs])[0], 3) for q in QUALITY}
                    f1[baseset_tex(b), f"{e:g}", label] = {
                        kind: round(2 * p * r / (p + r), 3) if p + r else 0.0 for kind in ("Macro", "Micro")
                        for p, r in [(m[f"{kind} precision"], m[f"{kind} recall"])]}
                # compact: bare means, the intervals go in the caption.
                fmt = (lambda vals, d: "--" if mean_ci(vals)[0] is None else f"{mean_ci(vals)[0]:.{d}f}"
                       ) if compact else cell
                rows[baseset_tex(b), f"{e:g}", label] = (
                    [fmt([r["samples"] for r in runs], 0), fmt([r["counterexamples"] for r in runs], 1)]
                    + ([] if compact else [empty]) + [fmt([r["Total time (ms)"] for r in runs], 1)]
                    + [fmt([r[q] for r in runs], 3) for q in QUALITY])
                if runs:
                    widest[b, e, label] = (max(mean_ci([r[q] for r in runs])[1] or 0 for q in QUALITY),
                                           0 < sum(r["counterexamples"] == 0 for r in runs) < len(runs))
    for e in epsilons:
        for variant, label in arms.items():
            results = by_arm.get((e, variant)) or {}
            groups.append((f"{label} {e:g}", runs_per_baseset(results, model, sampler, False, basesets)))
    heads = ([("", "Samples"), ("", "CEs"), ("Time", "(min)")] if compact
             else [("", h) for h in ("Samples", "CEs", "Empty", "Time (min)")])
    table = frame(rows, [("Learning cost", *h) for h in heads]
                  + [("Learned quality", *c) for c in QUALITY_COLS])
    # Per base set, the macro and the micro F1 best are shaded separately.
    css = pd.DataFrame("", index=table.index, columns=table.columns)
    for b in basesets:
        for kind in ("Macro", "Micro"):
            scores = {row: s[kind] for row, s in f1.items() if row[0] == baseset_tex(b)}
            for row in (r for r, s in scores.items() if scores and s == max(scores.values())):
                css.loc[[row], table.columns.get_level_values(1) == kind] = "cellcolor:{gray!15};"
        # Bold: each metric's best within the base set.
        for q, col in zip(QUALITY, QUALITY_COLS):
            scores = {row: m[q] for row, m in printed.items() if row[0] == baseset_tex(b)}
            for row in (r for r, s in scores.items() if s == max(scores.values())):
                css.loc[row, ("Learned quality", *col)] += "textbf:--rwrap;"
    runs = [r for _, per_baseset in groups for rs in per_baseset for r in rs or []]
    seeds = sorted({r["seed"] for r in runs})
    single = compact and len(basesets) == 1
    caption = (f"{baseset_tex(basesets[0])} base set, " if single else "") + (
        f"{MODELS.get(model, model)}, {sampler} sampling, "
        + caption_for(groups, False, epsilons=epsilons, basesets=basesets))
    # The refresh re-derives each individual's base-set types; it moves the individual
    # weights only under weighted sampling, and the conclusion weights never.
    refresh = (" each individual's base-set types, which its premises are drawn from"
               + (" and its weight is computed from," if sampler == "weighted" else ",")
               + " against the initial ontology plus the hypothesis")
    refresh = (rf" $q_i$-CE also recomputes{refresh} after each counterexample;"
               r" $q_i$-fail does so after a round without one and retries that round once."
               if compact else
               rf" Refresh at CE recomputes{refresh} after each counterexample;"
               " refresh on fail does so after a round without one and retries that round once."
               " Empty: runs that ended with an empty hypothesis.")
    caption += (rf", $\delta$=0.1, seeds {', '.join(map(str, seeds)) or '--'}, no sample cap."
                r" Global: one Occam budget for the whole run. $q_i$: paclo's budget per"
                r" equivalence query, $\lceil \ln(\delta/i(i+1)) / \ln(1-\epsilon) \rceil$."
                + refresh
                + " Bold is each metric's best score" + ("." if single else " within a base set.")
                + (" Shaded:" if single else " Shaded, within each base set:")
                + " the highest macro F1 (macro columns) and the"
                " highest micro F1 (micro columns), each the harmonic mean of the precision"
                " and recall shown")
    if compact:
        # A row where some seeds learned nothing and some did has an interval that says
        # nothing about the others, so it is named rather than setting the bound.
        mixed = {k: w for k, (w, m) in widest.items() if m}
        bound = max((w for w, m in widest.values() if not m), default=0)
        caption += rf". Every score's 95\% t interval is within $\pm${bound:.3f}"
        if mixed:
            caption += ", except " + ", ".join(
                rf"{label} at $\epsilon$={e:g}" + ("" if single else f" on {baseset_tex(b)}") + rf" ($\pm${w:.2f})"
                for (b, e, label), w in mixed.items())
            caption += ", where some seeds learned nothing"
    if single:
        table, css = table.droplevel(0), css.droplevel(0)
    label = f"table:budget-refresh-{sampler}" + (f"-{basesets[0].lower()}" if single else "")
    return float_env(styled_tabular(table, css, corner=r"\textbf{Budget}"), caption,
                     label, small=True, fit=True)


# --- 6. Reasoner as oracle -----------------------------------------------------

# Variant (third arm part) -> budget label; scripts/run_reasoner_oracle.sh runs every one.
ORACLE_BUDGETS = {"": "Global", "perround": "Per round", "paclo": r"$q_i$"}


def load_reasoner(epsilons=(0.2, 0.01), budgets=ORACLE_BUDGETS):
    """-> {(epsilon, variant): load()} for the reasoner-as-oracle runs."""
    return {(e, v): load(epsilon=e, variant=v) for e in epsilons for v in budgets}


def reasoner_oracle_latex(by_arm, empty=None, reasoner=None, basesets=BASESETS,
                          budgets=ORACLE_BUDGETS, model="reasoner"):
    """Table 6: the learner with ELK on the target as its oracle, every budget, sampler
    and precomputation setting; the empty T-box and the reasoner's precomputation as
    reference rows. Its recall is the ceiling the LLM runs can reach."""
    epsilons = sorted({e for e, _ in by_arm}, reverse=True)
    cost = [("CEs", "counterexamples", 0), ("Samples", "samples", 0), ("Axioms", "axioms", 0)]
    recall = [q for q in QUALITY if q.endswith("recall")]
    rows, runs_seen, best = {}, [], defaultdict(float)
    for b in basesets:
        for name, base in (("Empty T-box", empty), ("Reasoner precomp.", reasoner)):
            if base and b in base:
                rows[baseset_tex(b), name, "", ""] = sum(
                    (["--"] * len(cost) + [cell([base[b][q]], 3) for q in recall] for _ in epsilons), [])
        for variant, label in budgets.items():
            for precomp in (False, True):
                for sampler in SAMPLERS:
                    cells = []
                    for e in epsilons:
                        runs = (by_arm.get((e, variant)) or {}).get((b, model, sampler, precomp)) or []
                        runs_seen += runs
                        cells += [cell([r[key] for r in runs], d) for _, key, d in cost]
                        cells += [cell([r[q] for r in runs], 3) for q in recall]
                        for q in recall:
                            if runs:
                                best[b, e, q] = max(best[b, e, q], round(mean_ci([r[q] for r in runs])[0], 3))
                    rows[baseset_tex(b), label, sampler, "yes" if precomp else "no"] = cells
    # In cell order: one block per epsilon.
    columns = [c for e in epsilons for c in
               [(rf"$\epsilon$={e:g}", "Learning cost", h) for h, _, _ in cost]
               + [(rf"$\epsilon$={e:g}", "Learned recall", q.split()[0]) for q in recall]]
    table = frame(rows, columns)
    # Bold: each base set's best learned recall per epsilon.
    css = pd.DataFrame("", index=table.index, columns=table.columns)
    for (b, e, q), top in best.items():
        col = (rf"$\epsilon$={e:g}", "Learned recall", q.split()[0])
        for row in table.index:
            if row[0] == baseset_tex(b) and row[2] and table.loc[[row], [col]].iloc[0, 0] == f"{top:.3f}":
                css.loc[[row], [col]] = "textbf:--rwrap;"
    precisions = [r[q] for r in runs_seen for q in QUALITY if q.endswith("precision") and r[q] is not None]
    low = [p for p in precisions if p < 1]
    prec_note = ("Precision is 1.000 in every run, so it is left out" if not low else
                 f"Precision is below 1 in {len(low)} figures, lowest {min(low):.3f}")
    seeds = sorted({r["seed"] for r in runs_seen if r["seed"] is not None})
    caption = (rf"The learner with ELK on the target ontology as its oracle, no LLM. Seed "
               f"{', '.join(map(str, seeds)) or '--'}, one run per row. {prec_note}."
               " Global: one Occam budget for the whole run; per round: a fresh budget for"
               r" every equivalence query; $q_i$: paclo's growing budget per equivalence query."
               " Samples: candidates examined; Axioms: logical axioms in the final hypothesis."
               " The empty T-box and the reasoner's precomputation (every entailed subsumption"
               " between class names) are the reference rows. Bold: each base set's best"
               r" learned recall at each $\epsilon$. Hypotheses: results/reasoner-oracle/")
    return float_env(styled_tabular(table, css, corner=r"\textbf{Precomp.}"), caption,
                     "table:reasoner-oracle", small=True, fit=True)
