"""Builds the paper's LaTeX tables from the job logs; latex_table_builder.ipynb shows them.

Run logs:      logs/<model>/<sampler>_<precomp|noprecomp>/<baseset>-<prompt>/exactl*-<job>.log
Baseline logs: logs/baselines/<name>.log, from org.experiments.EvaluateEmptyTBox and
               EvaluateReasonerPrecomputation.

Entry points, in notebook order: load, read_baseline, precomputation_latex,
precomp_disagreement, precomp_comparison_latex, eps_column_latex,
model_comparison_latex, load_budget, budget_latex, load_reasoner, reasoner_oracle_latex, show.
"""

import base64, glob, math, re, statistics, subprocess, tempfile
from collections import defaultdict
from pathlib import Path

import pandas as pd
from IPython.display import HTML, display
from scipy.stats import sem, t


# --- Settings -------------------------------------------------------------------

LOGS = Path(__file__).resolve().parent.parent / "logs"
BASELINES = LOGS / "baselines"

MODELS = {"mistral": "Mistral-7b",
          "mistral-small-24b": "Mistral-Small-24B",
          "llama31-8b": "Llama3.1-8B",
          "deepseek-r1-llama-8b": "DeepSeekR1-Llama-8B",
          "deepseekQwen-1.5b": "DeepSeekR1-Qwen-1.5B",
          "deepseek-r1-14b": "DeepSeekR1-Qwen-14B",
          "deepseek-r1-32b": "DeepSeekR1-Qwen-32B",
          "olmo-2-13b": "OLMo2-13B",
          "olmo3-7b-think": "OLMo3-7B-Think",
          "olmo3-7b-instruct": "OLMo3-7B-Instruct",
          "olmo3.1-32b-instruct": "OLMo3.1-32B-Instruct",
          "ministral-8b": "Ministral-8B"}
BASESETS = ["C1", "C2", "C3"]
SAMPLERS = ["weighted", "unweighted"]
# As PacloDataset.baseSetTag() names the dataset folders.
FOLDER_BASESET = {"class_names": "C1", "class_names_exists_thing": "C2",
                  "class_names_exists_partial": "C3"}

PAPER_SEEDS = range(0, 11)
# Seeds 11-13 are the budget experiment's (section 5 of the notebook).
BUDGET_SEEDS = (11, 12, 13)

# Job id -> why its run is left out of every table. Kept here, not by deleting the
# log, which the next `scripts/sync.sh olivia pull` would bring back.
# "Lossy resume": resumed from a Manchester checkpoint written before 2026-10-26,
# which had dropped most GCIs, so the run went on from a fraction of its hypothesis.
EXCLUDED_JOBS = {
    "2424865": "deepseekQwen-1.5b C1 seed 0 on the warm shared cache; rerun cold as 2426157",
    "4128469": "lossy resume: deepseek-r1-32b C2 weighted seed 0, 322 CEs -> 88 axioms",
    "4264450": "lossy resume: mistral C2 eps0.002 paclo-cap200000 seed 1, 237 CEs -> 79 axioms",
    "2429808": "lossy resume: deepseekQwen-1.5b C3 eps0.1 seed 0, 116 CEs -> 92 axioms",
    "4351180": "lossy resume: mistral C3 eps0.01 weighted paclo-refreshfail seed 13, 95 CEs -> 54 axioms",
    "4351181": "lossy resume: mistral C3 eps0.005 weighted paclo-refreshce seed 11, 34 CEs -> 24 axioms",
    "4351182": "lossy resume: mistral C3 eps0.005 weighted paclo-refreshfail seed 11, 52 CEs -> 36 axioms",
    "4351183": "lossy resume: mistral C3 eps0.005 weighted paclo-refreshfail seed 13, 81 CEs -> 55 axioms",
    # Olivia control for table 4's eps 0.2 Global row (Fox, seeds 11-13); same folder and seeds.
    "2702342": "Olivia control, mistral C2 eps0.2 global seed 11; died at 4 CEs on SQLITE_CORRUPT",
    "2702343": "Olivia control, mistral C2 eps0.2 global seed 12",
    "2702344": "Olivia control, mistral C2 eps0.2 global seed 13",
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


def load(epsilon=0.2, variant="", seeds=None, delta=None, prompt="nlp-advanced"):
    """-> {(baseset, model, sampler, precomp): [finished runs]} at this epsilon, variant
    and prompt (the config name after the base set, e.g. nlp-nofalse).
    variant="" is the paper's arms; the probing runs' variants never mix into them.
    seeds, delta: keep only these (None: any). The budget experiment's global arm shares
    the paper's folders, so the paper's tables pass PAPER_SEEDS."""
    results = defaultdict(list)
    for path in sorted(glob.glob(f"{LOGS}/*/*/*/exactl*-*.log")):
        if Path(path).stem.rsplit("-", 1)[-1] in EXCLUDED_JOBS:
            continue
        row = parsed(path)
        if row["epsilon"] != epsilon or row["variant"] != variant or row["prompt"] != prompt:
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


def table_label(name, basesets=BASESETS):
    """table:<name>, with a base-set suffix when not all of them, so a C2-only table and
    its all-base-set version can sit in one document."""
    suffix = "" if list(basesets) == BASESETS else "-" + "-".join(b.lower() for b in basesets)
    return f"table:{name}{suffix}"


def single_baseset(basesets, *frames, level=0):
    """(caption prefix, frames): with one base set its row level says nothing, so it is
    dropped and the caption names the base set instead."""
    if len(basesets) != 1:
        return "", frames
    return f"{baseset_tex(basesets[0])} base set, ", tuple(f.droplevel(level) for f in frames)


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
                    r" precomputation is in Table~\ref{" + table_label("precomputation", basesets) + "}")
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


def precomputation_latex(results, models=None, empty=None, reasoner=None, basesets=BASESETS,
                         name="precomputation", note=""):
    """Table 1: precomputation alone, between the empty T-box and the reasoner's.
    name: the label's stem, so a second such table does not clash with table 1's.
    note: a sentence added to the caption (e.g. the prompt)."""
    sources = {}
    if empty:
        sources["Empty T-box"] = [baseline_cells(empty.get(b)) for b in basesets]
    if reasoner:
        sources["ELK reasoner"] = [baseline_cells(reasoner.get(b)) for b in basesets]
    references = len(sources)
    arms = arms_in(results, True, models)
    for model in dict.fromkeys(m for m, _ in arms):
        # The sampler plays no part in precomputation, so pool both.
        sources[MODELS.get(model, model)] = [
            precomp_cells(sum((results.get((b, model, s, True)) or [] for m, s in arms if m == model), []))
            for b in basesets]

    rows = {(source, baseset_tex(b)): cells or ["--"] * 5
            for source, per_baseset in sources.items() for b, cells in zip(basesets, per_baseset)}
    table = frame(rows, [("", "Axioms"), *QUALITY_COLS])
    prefix, (table,) = single_baseset(basesets, table, level=1)
    caption = ("Just precomputation, before any learning: one membership query per ordered class pair."
               + (f" One learned hypothesis evaluated on the {prefix[:-2]}." if prefix else
                  " One learned hypothesis evaluated on each base set.")
               + (f" {note}" if note else ""))
    tabular = styled_tabular(table)
    if references and len(sources) > references:
        # A rule between the reference rows and the models, in place of the group space.
        first = re.escape(list(sources)[references])
        tabular = re.sub(rf"(?:\\addlinespace\n)?(?=(?:\\multirow\[c\]\{{\d+\}}\{{\*\}}\{{)?{first}[}} ])",
                         r"\\midrule\n", tabular, count=1)
    return float_env(tabular, caption, table_label(name, basesets))


def precomp_disagreement(results, model, reasoner, baseset="C1"):
    """(wrong, missed): subsumptions the model added that the reasoner did not, and the
    reverse. Every base set asks the same class pairs, so one decides it."""
    llm = next(r["precomputation"]["pairs"] for (c, m, _, p), runs in results.items()
               if (c, m, p) == (baseset, model, True)
               for r in runs if r["precomputation"] and "pairs" in r["precomputation"])
    truth = reasoner[baseset]["pairs"]
    return sorted(llm - truth), sorted(truth - llm)


# --- 1c. Prompt ablation -------------------------------------------------------

# Config name after the base set -> row label. nofalse is advanced minus rule 4 ("if
# unsure, answer False"); statement asks "Every X is a Y." instead of the subcategory question.
PROMPTS = {"nlp-advanced": "Advanced", "nlp-nofalse": "No rule 4",
           "nlp-simple": "Simple", "nlp-statement": "Statement"}
# submit.sh sysprompt=user with the DeepSeek model files' temperature: a model folder of its own.
SYSUSER = "-t0.6-sysuser"


def load_prompts(epsilon=0.2, variant="only"):
    """-> {prompt: load(...)} for each PROMPTS config."""
    return {p: load(epsilon=epsilon, variant=variant, prompt=p) for p in PROMPTS}


def prompt_ablation_latex(by_prompt, baseset="C2", models=None, empty=None, reasoner=None,
                          within=0.02):
    """Table 1c: table 1b's precomputation per model under each prompt, the sysuser
    runs as an Advanced row of their base model, with an F1 column (f1_score()). Per model,
    dark: the best F1; light: F1 within `within` of it, so a flat model is mostly shaded."""
    found = defaultdict(dict)
    for prompt, results in by_prompt.items():
        for (b, model, _, precomp), runs in results.items():
            if b != baseset or not precomp:
                continue
            sysuser = model.endswith(SYSUSER)
            label = PROMPTS[prompt] + (r", $T$=0.6, user role" if sysuser else "")
            base = model.removesuffix(SYSUSER)
            # The sampler plays no part in precomputation, so pool both.
            found[base].setdefault(label, []).extend(runs)

    rows, best, near, references = {}, [], [], 0
    f1_cell = lambda means: f"{f1_score(means):.3f}"
    for name, source in (("Empty T-box", empty), ("ELK reasoner", reasoner)):
        if source:
            row = source.get(baseset)
            rows[name, ""] = baseline_cells(row) + [f1_cell(row)] if row else ["--"] * 6
            references += 1
    order = [PROMPTS["nlp-advanced"], PROMPTS["nlp-advanced"] + r", $T$=0.6, user role",
             *list(PROMPTS.values())[1:]]
    rank = lambda m: (list(models or MODELS).index(m) if m in (models or MODELS) else len(MODELS), m)
    ordered = sorted((m for m in found if not models or m in models), key=rank)
    for model in ordered:
        f1 = {}
        for label in sorted(found[model], key=order.index):
            runs = found[model][label]
            key = (MODELS.get(model, model), label)
            ps = [r["precomputation"] for r in runs if r["precomputation"]]
            if ps:
                f1[key] = round(f1_score({q: statistics.mean(p[q] for p in ps) for q in QUALITY}), 3)
            rows[key] = (precomp_cells(runs) or ["--"] * 5) + [f"{f1[key]:.3f}" if key in f1 else "--"]
        if f1:
            top = max(f1.values())
            best += [k for k in f1 if f1[k] == top]
            # Rounded first: a gap of exactly `within` as printed counts as within.
            near += [k for k in f1 if f1[k] != top and round(top - f1[k], 3) <= within]

    table = frame(rows, [("", "Axioms"), *QUALITY_COLS, ("", "F1")])
    css = pd.DataFrame("", index=table.index, columns=table.columns)
    css.loc[near, :] = "cellcolor:{gray!12};"
    css.loc[best, :] = "cellcolor:{gray!35};"
    tabular = styled_tabular(table, css, corner=r"\textbf{Prompt}")
    if references and len(rows) > references:
        first = re.escape(MODELS.get(ordered[0], ordered[0]))
        tabular = re.sub(rf"(?:\\addlinespace\n)?(?=(?:\\multirow\[c\]\{{\d+\}}\{{\*\}}\{{)?{first}[}} ])",
                         r"\\midrule\n", tabular, count=1)
    caption = (f"{baseset_tex(baseset)} base set, just precomputation under each prompt, seed 0."
               " Statement is table~\\ref{" + table_label("precomputation-models", [baseset]) + "}'s"
               " prompt; No rule 4 drops its ``if you are unsure, answer False''; Simple is"
               " ``Answer with only True or False.''; Statement keeps Advanced but asks"
               " ``Every X is a Y.''; $T$=0.6, user role samples at temperature 0.6 with the"
               " instructions in the user turn. F1 is the mean of the macro and micro F1. Per model, dark"
               f" is the prompt with the highest F1 and light every prompt within {within:g} of it")
    return float_env(tabular, caption, table_label("prompt-ablation", [baseset]), small=True)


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
    prefix, (table, css) = single_baseset(basesets, table, css)

    groups = [(f"{sampler.capitalize()} {'with' if precomp else 'without'} precomp.",
               runs_per_baseset(results, model, sampler, precomp, basesets)) for precomp in (False, True)]
    caption = (f"{prefix}{MODELS.get(model, model)}, {sampler} sampling, "
               + caption_for(groups, None, basesets=basesets))
    caption += (". Shaded is the setting with the higher mean of its macro and micro F1,"
                " each the harmonic mean of the precision and recall shown")
    caption += rf". Every score's 95\% t interval is within $\pm${widest_score_ci(groups):.3f}"
    return float_env(styled_tabular(table, css, corner=r"\textbf{Precomp.}"),
                     caption, table_label("precomp-comparison", basesets), small=True)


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
    prefix, (table, css) = single_baseset(basesets, table, css)

    groups = [(f"{MODELS.get(model, model)}-{sampler}-eps{epsilon:.2f}",
               runs_per_baseset(results, model, sampler, False, basesets))
              for sampler in samplers for epsilon, results in by_eps.items()]
    caption = f"{prefix}{MODELS.get(model, model)}, " + caption_for(groups, False, epsilons=by_eps, basesets=basesets)
    caption += (". Bold is each metric's best score per sampler"
                + ("" if prefix else " within a base set") + "; shaded is the"
                " setting with the highest mean of its macro and micro F1, each the"
                " harmonic mean of the precision and recall shown")
    caption += rf". Every 95\% t interval is within $\pm${cis.max().max():.3f}"
    return float_env(styled_tabular(table, css, corner=r"$\epsilon$", group_gap="1.5em"),
                     caption, table_label("quality-by-eps", basesets), small=True)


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


def budget_quality_latex(by_arm, baseset="C2", model="mistral", empty=None, arms=BUDGET_ARMS_SHORT,
                         samplers=SAMPLERS):
    """Table 4 for one base set, learned quality only, a column group per sampler.
    CEs stays: a q_i row that stopped at once scores as the empty T-box, which is its
    reference row, first. Bare means; F1 is from the printed mean P and R (as f1_score()),
    and bold is the best macro and micro F1 per sampler, the empty T-box included."""
    epsilons = sorted({e for e, _ in by_arm}, reverse=True)
    samplers = [s for s in samplers if any((baseset, model, s, False) in (r or {}) for r in by_arm.values())]
    kinds = ("Macro", "Micro")
    cols = [c for s in samplers for c in [(s.capitalize(), "", "CEs")]
            + [(s.capitalize(), k, m) for k in kinds for m in ("Prec.", "Rec.", "F1")]]
    mean = lambda runs, key: mean_ci([r[key] for r in runs])[0]
    f1 = lambda p, r: 2 * p * r / (p + r) if p + r else 0.0

    def scores(means):
        """{quality: mean} -> P, R, F1 cells for macro then micro."""
        cells = []
        for k in kinds:
            p, r = round(means[f"{k} precision"], 3), round(means[f"{k} recall"], 3)
            cells += [f"{p:.3f}", f"{r:.3f}", f"{f1(p, r):.3f}"]
        return cells

    rows, groups, marks = {}, [], []
    if empty and baseset in empty:
        rows["--", "Empty T-box"] = sum((["0"] + scores(empty[baseset]) for _ in samplers), [])
    for e in epsilons:
        for variant, label in arms.items():
            row = []
            for s in samplers:
                runs = ((by_arm.get((e, variant)) or {}).get((baseset, model, s, False))) or []
                groups.append((f"{s} {label} {e:g}", [runs]))
                ces = [r["counterexamples"] for r in runs]
                mixed = 0 in ces and any(ces)
                short = 0 < len(runs) < len(BUDGET_SEEDS)
                marks += [mixed, short]
                # \rlap keeps the numbers aligned in the r column.
                mark = (r"\rlap{$^{\dagger" + (r"\ddagger" if short else "") + "}$}" if mixed
                        else r"\rlap{$^{\ddagger}$}" if short else "")
                row += [f"{mean(runs, 'counterexamples'):.1f}{mark}" if runs else "--"]
                row += scores({q: mean(runs, q) for q in QUALITY}) if runs else ["--"] * 6
            rows[f"{e:g}", label] = row
    table = frame(rows, cols)
    css = pd.DataFrame("", index=table.index, columns=table.columns)
    for s in samplers:
        for k in kinds:
            col = (s.capitalize(), k, "F1")
            values = table[col][table[col] != "--"]
            css.loc[values.index[values == values.max()], col] = "textbf:--rwrap;"
    single = len(samplers) == 1
    if single:
        # One sampler: its head goes in the caption instead.
        table, css = table.droplevel(0, axis=1), css.droplevel(0, axis=1)
    caption = (rf"{baseset_tex(baseset)} base set, {MODELS.get(model, model)},"
               + (f" {samplers[0]} sampling," if single else "")
               + r" learned quality per budget, $\delta$=0.1."
               + (r" $\dagger$ marks where some runs found no counterexample;"
                  r" the mean averages both, so the spread is wide." if any(marks[::2]) else "")
               + (rf" $\ddagger$: mean of the completed runs only, fewer than {len(BUDGET_SEEDS)}"
                  r" (the rest hit the 12\,h walltime)." if any(marks[1::2]) else "")
               + r" --: no run finished (12\,h walltime). Global: one Occam budget for the whole run;"
               r" $q_i$: paclo's budget per equivalence query,"
               r" $\lceil \ln(\delta/i(i+1)) / \ln(1-\epsilon) \rceil$, with the sampler refreshed"
               r" after each counterexample (CE) or after a failed round, which is retried once (fail)."
               " A run that found no counterexample scores as the empty T-box."
               " F1 from the mean precision and recall. Bold: the best macro and micro F1"
               + ("" if single else " per sampler"))
    # The reference row is no \multirow group, so styled_tabular puts no space after it.
    tabular = re.sub(r"(Empty T-box &.*\\\\)\n", lambda m: m[1] + "\n\\addlinespace\n",
                     styled_tabular(table, css, corner=r"\textbf{Budget}", group_gap="1.5em"))
    return float_env(tabular,
                     caption, f"table:budget-quality-{baseset.lower()}" + (f"-{samplers[0]}" if single else ""),
                     small=True)


def budget_oracle_latex(by_arm, baseset="C2", model="mistral", oracle="reasoner", sampler="unweighted",
                        empty=None, arms=BUDGET_ARMS_SHORT):
    """Table 4 with the reasoner as oracle beside the LLM: the LLM's columns as in
    budget_quality_latex, then the reasoner's CEs and recall (its precision is 1 by
    construction). scripts/run_reasoner_budget.sh runs the reasoner's arms."""
    epsilons = sorted({e for e, _ in by_arm}, reverse=True)
    kinds = ("Macro", "Micro")
    llm, ref = MODELS.get(model, model), "Reasoner oracle"
    cols = ([(llm, "", "CEs")] + [(llm, k, m) for k in kinds for m in ("Prec.", "Rec.", "F1")]
            + [(ref, "", "CEs")] + [(ref, k, "Rec.") for k in kinds])
    mean = lambda runs, key: mean_ci([r[key] for r in runs])[0]
    f1 = lambda p, r: 2 * p * r / (p + r) if p + r else 0.0

    def scores(means):
        cells = []
        for k in kinds:
            p, r = round(means[f"{k} precision"], 3), round(means[f"{k} recall"], 3)
            cells += [f"{p:.3f}", f"{r:.3f}", f"{f1(p, r):.3f}"]
        return cells

    def ces(runs, marks=None):
        """Mean CEs, marked as in table 4; marks=None (the oracle): unmarked."""
        counts = [r["counterexamples"] for r in runs]
        mixed, short = 0 in counts and any(counts), 0 < len(runs) < len(BUDGET_SEEDS)
        if marks is None:
            mixed = short = False
        else:
            marks += [mixed, short]
        mark = (r"\rlap{$^{\dagger" + (r"\ddagger" if short else "") + "}$}" if mixed
                else r"\rlap{$^{\ddagger}$}" if short else "")
        return f"{mean(runs, 'counterexamples'):.1f}{mark}"

    rows, marks, oracle_runs, oracle_only = {}, [], [], False
    if empty and baseset in empty:
        rows["--", "Empty T-box"] = (["0"] + scores(empty[baseset])
                                     + ["0"] + [f"{empty[baseset][f'{k} recall']:.3f}" for k in kinds])
    for e in epsilons:
        for variant, label in arms.items():
            arm = by_arm.get((e, variant)) or {}
            runs = arm.get((baseset, model, sampler, False)) or []
            row = ([ces(runs, marks)] + scores({q: mean(runs, q) for q in QUALITY})) if runs else ["--"] * 7
            o = arm.get((baseset, oracle, sampler, False)) or []
            oracle_runs += o
            oracle_only |= bool(o) and not runs
            # The oracle is unmarked: one seed is the plan for now, not a walltime loss.
            row += ([ces(o)] +[f"{mean(o, f'{k} recall'):.3f}" for k in kinds]) if o else ["--"] * 3
            rows[f"{e:g}", label] = row
    table = frame(rows, cols)
    css = pd.DataFrame("", index=table.index, columns=table.columns)
    for k in kinds:
        col = (llm, k, "F1")
        values = table[col][table[col] != "--"]
        css.loc[values.index[values == values.max()], col] = "textbf:--rwrap;"
    seeds = sorted({r["seed"] for r in oracle_runs})
    caption = (rf"{baseset_tex(baseset)} base set, {sampler} sampling, learned quality per budget,"
               r" $\delta$=0.1, " + llm + " beside the reasoner as oracle."
               + (r" $\dagger$ marks where some runs found no counterexample;"
                  r" the mean averages both, so the spread is wide." if any(marks[::2]) else "")
               + (rf" $\ddagger$: mean of the completed runs only, fewer than {len(BUDGET_SEEDS)}"
                  r" (the rest hit the 12\,h walltime)." if any(marks[1::2]) else "")
               + r" --: no run finished (12\,h walltime)"
               + (r"; the reasoner's number beside it shows only the ceiling." if oracle_only
                  else ".")
               + r" Global: one Occam budget for the whole run;"
               r" $q_i$: paclo's budget per equivalence query,"
               r" $\lceil \ln(\delta/i(i+1)) / \ln(1-\epsilon) \rceil$, with the sampler refreshed"
               r" after each counterexample (CE) or after a failed round, which is retried once (fail)."
               " A run that found no counterexample scores as the empty T-box."
               f" {llm}: seeds {', '.join(map(str, BUDGET_SEEDS))}; F1 from the mean precision and recall;"
               " bold: the best macro and micro F1."
               r" Reasoner oracle: the same learner with ELK on the target answering every query"
               + (f", seed{'s' if len(seeds) > 1 else ''} {', '.join(map(str, seeds))}" if seeds else "")
               + "; its precision is 1.000 in every run, so only recall is shown."
               + " It is the recall each budget reaches with a perfect oracle.")
    tabular = re.sub(r"(Empty T-box &.*\\\\)\n", lambda m: m[1] + "\n\\addlinespace\n",
                     styled_tabular(table, css, corner=r"\textbf{Budget}", group_gap="1.5em"))
    return float_env(tabular, caption, f"table:budget-oracle-{baseset.lower()}-{sampler}", small=True)


# Budget arm -> (colour, marker): slots 1-3 of the dataviz reference palette, validated
# (validate_palette.js, light mode, all pass). Aqua is under 3:1 on white, so every arm
# also has its own marker, and the numbers are in table 4b.
ARM_STYLE = {"": ("#2a78d6", "o"), "paclo-refreshce": ("#eb6834", "s"),
             "paclo-refreshfail": ("#1baf7a", "^")}
# Extra models drawn into budget_oracle_plot(compare=...), Global arm only.
MODEL_STYLE = {"olmo3-7b-instruct": ("#8b5cf6", "D"), "olmo3.1-32b-instruct": ("#c2410c", "v")}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e5e5e2"
# Serif with Computer Modern math, to sit next to the paper's body text.
PLOT_STYLE = {"font.family": "serif", "mathtext.fontset": "cm", "font.size": 9,
              "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 8,
              "ytick.labelsize": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
              "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED,
              "figure.facecolor": "white", "savefig.facecolor": "white"}
FIGURES = LOGS.parent / "figures"


def timeout_cone(ax, points, e, colour, floor=None, ceiling=None, label="12 h limit"):
    """For a cell whose jobs all hit the walltime: a fading cone from the last finished point
    of points [(epsilon, y)] to epsilon e. An outline of where the point might lie, not a
    bound: centred on the trend of the last two points (straight on the log axis), from no
    further gain (lower edge) to twice the trend (upper edge), within [floor, ceiling].
    -> (bottom, top) at e."""
    x0, y0 = points[-1]
    if len(points) > 1:
        xp, yp = points[-2]
        rise = (y0 - yp) * math.log(e / x0) / math.log(x0 / xp)
    else:
        rise = 0.0
    # Never a sliver: at least 3% of the axis either side of the centre.
    lo_ax, hi_ax = ax.get_ylim()
    half = max(abs(rise), 0.03 * (hi_ax - lo_ax))
    top, bottom = y0 + rise + half, y0 + rise - half
    if floor is not None:
        bottom = max(bottom, floor)
    if ceiling is not None:
        top = min(top, ceiling)
    steps = 40
    # Straight on the log axis: interpolate in log x.
    xs = [x0 * (e / x0) ** (i / steps) for i in range(steps + 1)]
    lo = [y0 + (bottom - y0) * i / steps for i in range(steps + 1)]
    hi = [y0 + (top - y0) * i / steps for i in range(steps + 1)]
    for i in range(steps):
        ax.fill_between(xs[i:i + 2], lo[i:i + 2], hi[i:i + 2], color=colour,
                        alpha=0.30 * (1 - i / steps) + 0.03, linewidth=0, zorder=1)
    for edge in (lo, hi):
        ax.plot(xs, edge, color=colour, linestyle=":", linewidth=1.0, zorder=2)
    if label:
        ax.annotate(label, (e, (top + bottom) / 2), xytext=(4, 0), textcoords="offset points",
                    ha="left", va="center", fontsize=7, color=colour, zorder=5)
    return bottom, top


def budget_oracle_plot(by_arm, baseset="C2", model="mistral", oracle="reasoner", sampler="unweighted",
                       empty=None, arms=BUDGET_ARMS_SHORT, path=None, sharey=True, metric="recall",
                       compare=None):
    """Table 4b as a figure: macro and micro recall against epsilon, a colour and marker
    per budget arm; the LLM solid with filled markers, the reasoner dashed with open ones;
    the empty T-box dotted. Bare means, as in table 4: a q_i arm's three seeds either stop
    at once or keep going, so its t interval spans most of the axis. Saved to figures/ as PDF.
    sharey: one y range for both panels, ticks on the left only; False fits each panel.
    metric="precision": the LLM only, since the reasoner and the empty T-box both score 1,
    drawn as one dotted line; saved as budget-precision-*.pdf.
    metric="f1": F1 from the mean precision and recall, as table 4b computes it; saved as
    budget-f1-*.pdf.
    compare: {model: {epsilon: load()}}, other LLMs on the Global budget (their own seeds),
    one solid line each; saved with a -models suffix so the paper's figure stays as it is."""
    import matplotlib.pyplot as plt
    from matplotlib import ticker
    from matplotlib.lines import Line2D
    plt.rcParams.update(PLOT_STYLE)
    epsilons = sorted({e for e, _ in by_arm}, reverse=True)
    llm = MODELS.get(model, model)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    precision, f1 = metric == "precision", metric == "f1"

    def score(means, kind):
        if not f1:
            return means[f"{kind} {metric}"]
        p, r = means[f"{kind} precision"], means[f"{kind} recall"]
        return 2 * p * r / (p + r) if p + r else 0.0

    def run_score(runs, kind):
        if not runs:
            return None
        return score({q: mean_ci([r[q] for r in runs])[0] for q in QUALITY}, kind)

    for ax, kind in zip(axes, ("Macro", "Micro")):
        base = score(empty[baseset], kind) if empty and baseset in empty else None
        if precision:
            ax.axhline(1.0, color=MUTED, linestyle=":", linewidth=1.1, zorder=1)
        elif base is not None:
            ax.axhline(base, color=MUTED, linestyle=":", linewidth=1.1, zorder=1)
            # Under the line, midway on the log axis between the two widest gaps' ends, where
            # no marker sits on it; the right end is kept for the timeout marks.
            ax.annotate("Empty T-box", ((epsilons[1] * epsilons[2]) ** 0.5, base),
                        xytext=(0, -3), textcoords="offset points", ha="center", va="top",
                        fontsize=7.5, color=MUTED)
        for variant in arms:
            colour, marker = ARM_STYLE[variant]
            for who in (model,) if precision else (model, oracle):
                points = []
                for e in epsilons:
                    arm = by_arm.get((e, variant)) or {}
                    runs = arm.get((baseset, who, sampler, False)) or []
                    mean = run_score(runs, kind)
                    if mean is not None:
                        points.append((e, mean))
                    elif (baseset, who, sampler, False) in arm and points:
                        timeout_cone(ax, points, e, colour, ceiling=1.0 if precision or f1 else None,
                                     floor=None if precision else base)
                if not points:
                    continue
                x, y = zip(*points)
                filled = who == model
                ax.plot(x, y, color=colour, marker=marker,
                            linestyle="-" if filled else "--", linewidth=1.4, markersize=5,
                            markerfacecolor=colour if filled else "white",
                            # A ring keeps the marks apart where two arms meet.
                            markeredgecolor="white" if filled else colour,
                            markeredgewidth=0.6 if filled else 1.2, zorder=3 if filled else 2)
        for other, other_by_eps in (compare or {}).items():
            colour, marker = MODEL_STYLE[other]
            points = [(e, run_score((other_by_eps.get(e) or {}).get((baseset, other, sampler, False)), kind))
                      for e in epsilons]
            points = [(e, y) for e, y in points if y is not None]
            if points:
                ax.plot(*zip(*points), color=colour, marker=marker, linewidth=1.4, markersize=5,
                        markeredgecolor="white", markeredgewidth=0.6, zorder=4)
        if precision:
            # Room above the line at 1, so markers on it aren't clipped.
            lo, hi = ax.get_ylim()
            ax.set_ylim(lo, max(hi, 1.0 + 0.04 * (1.0 - lo)))
        elif base is not None:
            # Room for the label under the empty T-box line.
            lo, hi = ax.get_ylim()
            ax.set_ylim(min(lo, base - 0.09 * (hi - lo)), hi)
        # Two decades apart, so log; high epsilon first, so the budget grows rightwards.
        ax.set_xscale("log")
        ax.set_xlim(max(epsilons) * 1.6, min(epsilons) / 1.6)
        ax.set_xticks(epsilons, [f"{e:g}" for e in epsilons])
        ax.xaxis.set_minor_locator(ticker.NullLocator())
        ax.set_xlabel(r"$\epsilon$ (larger budget $\rightarrow$)")
        ax.set_title(f"{kind} F1" if f1 else f"{kind} {metric}")
        ax.grid(axis="y", color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    # One y range for both panels, so macro and micro recall compare by eye; ticks on the left only.
    if sharey:
        lo, hi = min(ax.get_ylim()[0] for ax in axes), max(ax.get_ylim()[1] for ax in axes)
        for ax in axes:
            ax.set_ylim(lo, hi)
        axes[1].tick_params(axis="y", labelleft=False)
    arm_handles = [Line2D([], [], color=ARM_STYLE[v][0], marker=ARM_STYLE[v][1], markersize=5,
                          linewidth=1.4, markeredgecolor="white", markeredgewidth=0.6,
                          label=l) for v, l in arms.items()]
    arm_handles += [Line2D([], [], color=MODEL_STYLE[m][0], marker=MODEL_STYLE[m][1], markersize=5,
                           linewidth=1.4, markeredgecolor="white", markeredgewidth=0.6,
                           label=MODELS.get(m, m)) for m in compare or {}]
    # The arms are the LLM's; only the reasoner needs a key, its line style alone (a hollow
    # marker in the key read as a separate series).
    who_handles = ([Line2D([], [], color=MUTED, linewidth=1.1, linestyle=":",
                           label="Empty T-box, reasoner oracle")] if precision else
                   [Line2D([], [], color=MUTED, linewidth=1.4, linestyle="--", label="Reasoner oracle")])
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    handles = arm_handles + who_handles
    # One row: a fifth entry (a compare model) would otherwise wrap onto the panel titles.
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.0),
               ncol=max(4, len(handles)), frameon=False, fontsize=8, handlelength=2.6,
               columnspacing=1.6 if len(handles) <= 4 else 1.1, labelcolor=INK)
    name = "budget-precision" if precision else "budget-f1" if f1 else "budget-oracle"
    suffix = "-models" if compare else ""
    path = Path(path) if path else FIGURES / f"{name}-{baseset.lower()}-{sampler}{suffix}.pdf"
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    return fig


# Metric -> (colour, marker) for the per-arm figure, where colour no longer names the arm:
# indigo and burnt orange. validate_palette.js, light mode: all checks pass, CVD dE 25.7.
# (Muted pairs, e.g. slate and terracotta, fail its chroma floor: thin lines read as grey.)
METRIC_STYLE = {"Micro": ("#5b5fc7", "s"), "Macro": ("#e0703c", "o")}


def time_strip(ax, times, variant, epsilons, walltime_h=12):
    """A thin wall-time panel for one budget arm: one point per seed, log scale, seeds side
    by side, a run killed at the walltime as an X on its line (with a count if several),
    runs from Olivia open (they took 7-8x Fox's time on the same runs)."""
    from matplotlib import ticker
    cap = walltime_h * 60
    ax.axhline(cap, color=MUTED, linestyle=":", linewidth=0.9, zorder=1)
    for e in epsilons:
        runs = times.get((e, variant), [])
        killed = sum(m is None for _, m, _ in runs)
        for k, (seed, minutes, job) in enumerate(runs):
            # The seeds a constant factor apart, so three runs of one cell stay visible.
            x = e * 1.07 ** (k - (len(runs) - 1) / 2)
            olivia = CLUSTER.get(job[0]) == "Olivia"
            ax.plot([e if minutes is None else x], [cap if minutes is None else max(minutes, 0.02)],
                    marker="X" if minutes is None else "o", markersize=5.5 if minutes is None else 4,
                    color=MUTED, markerfacecolor="white" if olivia else MUTED,
                    markeredgecolor=MUTED if olivia else "white", markeredgewidth=1.0 if olivia else 0.5,
                    linestyle="none", zorder=3)
        if killed > 1:
            ax.annotate(f"{killed}" + r"$\times$", (e, cap), xytext=(6, 0), textcoords="offset points",
                        ha="left", va="center", fontsize=6.5, color=MUTED)
    ax.set_yscale("log")
    ticks = [(1 / 60, "1 s"), (1, "1 min"), (60, "1 h"), (cap, f"{walltime_h} h")]
    ax.set_yticks([t for t, _ in ticks], [l for _, l in ticks])
    ax.yaxis.set_minor_locator(ticker.NullLocator())
    ax.tick_params(axis="y", labelsize=7)
    ax.set_ylim(0.012, cap * 3)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def budget_oracle_arms_plot(by_arm, baseset="C2", model="mistral", oracle="reasoner", sampler="unweighted",
                            empty=None, arms=BUDGET_ARMS_SHORT, path=None, times=None, walltime_h=12):
    """budget_oracle_plot() split by arm instead of by metric: a panel per budget arm, one y
    axis, macro and micro recall in each; the LLM solid and filled, the reasoner dashed and
    open. A cell with jobs but no finished run gets a timeout_cone() per metric. (Shading the
    gap was tried: the macro and micro fills overlap into a muddy grey.)
    times: budget_times(); adds a thin wall-time strip under each panel, one point per seed.
    (A mean time on a second y axis was tried: it crossed the recall lines, and the q_i
    arms' bimodal times gave intervals reaching below zero.)"""
    import matplotlib.pyplot as plt
    from matplotlib import ticker
    from matplotlib.lines import Line2D
    plt.rcParams.update(PLOT_STYLE)
    epsilons = sorted({e for e, _ in by_arm}, reverse=True)
    llm = MODELS.get(model, model)
    strip_on = bool(times)
    if strip_on:
        fig, grid = plt.subplots(2, len(arms), figsize=(7.2, 3.7), sharey="row", sharex="col",
                                 gridspec_kw=dict(height_ratios=(3, 1.1), hspace=0.12))
        axes, strips = grid
    else:
        fig, axes = plt.subplots(1, len(arms), figsize=(7.2, 2.7), sharey=True)
        strips = [None] * len(arms)
    for ax, strip, (variant, label) in zip(axes, strips, arms.items()):
        cones = []
        for kind, (colour, marker) in METRIC_STYLE.items():
            key = f"{kind} recall"
            if empty and baseset in empty:
                ax.axhline(empty[baseset][key], color=colour, linestyle=":", linewidth=0.9, zorder=1)
            series = {}
            for who in (model, oracle):
                pts = []
                for e in epsilons:
                    arm = by_arm.get((e, variant)) or {}
                    runs = arm.get((baseset, who, sampler, False)) or []
                    m = mean_ci([r[key] for r in runs])[0]
                    if m is not None:
                        pts.append((e, m))
                    elif who == model and (baseset, who, sampler, False) in arm and pts:
                        # Jobs, none finished: a cone per metric, one label for both (below).
                        floor = empty[baseset][key] if empty and baseset in empty else None
                        cones.append((e, timeout_cone(ax, pts, e, colour, floor=floor, label=None)))
                series[who] = dict(pts)
                if not pts:
                    continue
                x, y = zip(*pts)
                filled = who == model
                ax.plot(x, y, color=colour, marker=marker, linestyle="-" if filled else "--",
                        linewidth=1.3, markersize=4.5, markerfacecolor=colour if filled else "white",
                        markeredgecolor="white" if filled else colour,
                        markeredgewidth=0.6 if filled else 1.1, zorder=3 if filled else 2)
        for e in {e for e, _ in cones}:
            # Right of the lowest cone's mouth: between the cones it lands on the macro baseline.
            bottom, top = min((span for x, span in cones if x == e), key=lambda span: span[0])
            mid = (bottom + top) / 2
            ax.annotate("12 h\nlimit", (e, mid), xytext=(5, 0), textcoords="offset points", ha="left",
                        va="center", fontsize=6.5, color=MUTED, linespacing=0.95, zorder=5)
        ax.set_title(label)
        ax.set_xscale("log")
        ax.set_xlim(max(epsilons) * 1.6, min(epsilons) / 1.6)
        ax.set_xticks(epsilons, [f"{e:g}" for e in epsilons])
        ax.tick_params(axis="x", labelsize=7)
        ax.xaxis.set_minor_locator(ticker.NullLocator())
        ax.set_xlabel(r"$\epsilon$")
        ax.grid(axis="y", color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        if strip is not None:
            ax.set_xlabel("")
            ax.tick_params(axis="x", labelbottom=False)
            time_strip(strip, times, variant, epsilons, walltime_h)
            strip.set_xlabel(r"$\epsilon$")
            strip.tick_params(axis="x", labelsize=7)
            # The two smallest epsilons are a third of a decade apart and their labels touch:
            # each leans away from the other.
            if len(epsilons) > 1:
                labels = strip.get_xticklabels()
                labels[-2].set_horizontalalignment("right")
                labels[-1].set_horizontalalignment("left")
    axes[0].set_ylabel("Recall")
    if strip_on:
        strips[0].set_ylabel("Wall time")
    handles = [Line2D([], [], color=c, marker=m, markersize=4.5, linewidth=1.3, markeredgecolor="white",
                      markeredgewidth=0.6, label=f"{k} recall") for k, (c, m) in METRIC_STYLE.items()]
    handles += [Line2D([], [], color=MUTED, linewidth=1.3, label=llm),
                Line2D([], [], color=MUTED, linewidth=1.3, linestyle="--", label="Reasoner oracle"),
                Line2D([], [], color=MUTED, linewidth=0.9, linestyle=":", label="Empty T-box")]
    if strip_on:
        recall_handles, handles = handles, []
        handles += [Line2D([], [], color=MUTED, marker="o", markersize=4, linestyle="none",
                           markeredgecolor="white", markeredgewidth=0.5, label="run finished"),
                    Line2D([], [], color=MUTED, marker="X", markersize=5.5, linestyle="none",
                           markeredgecolor="white", markeredgewidth=0.5, label=f"killed at {walltime_h} h"),
                    Line2D([], [], color=MUTED, marker="o", markersize=4, linestyle="none",
                           markerfacecolor="white", markeredgewidth=1.0, label="ran on Olivia")]
        # legend() fills columns first: interleave, so recall is the first row and time the second.
        rows = [recall_handles, handles]
        handles = [h for col in range(len(recall_handles)) for row in rows for h in row[col:col + 1]]
    fig.tight_layout(rect=(0, 0, 1, 0.80 if strip_on else 0.88))
    if strip_on:
        # tight_layout drops the gridspec's spacing; put the legend room and the strip gap back.
        fig.subplots_adjust(top=0.82, hspace=0.12)
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=5,
               frameon=False, fontsize=8, handlelength=2.4, columnspacing=1.4, labelcolor=INK)
    path = Path(path) if path else FIGURES / f"budget-oracle-arms-{baseset.lower()}-{sampler}.pdf"
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    return fig


def budget_oracle_arms_figure(by_arm, baseset="C2", model="mistral", oracle="reasoner", sampler="unweighted",
                              times=None, walltime_h=12):
    """The LaTeX for budget_oracle_arms_plot()'s PDF, with its caption."""
    llm = MODELS.get(model, model)
    seeds = sorted({r["seed"] for arm in by_arm.values()
                    for r in (arm or {}).get((baseset, oracle, sampler, False)) or []})
    caption = (rf"{baseset_tex(baseset)} base set, {sampler} sampling, $\delta$=0.1: recall per budget arm"
               r" (Global: one budget for the whole run; $q_i$: paclo's budget per equivalence query, the"
               r" sampler refreshed after each counterexample, CE, or after a failed round, fail)."
               rf" Solid, filled markers: {llm}, mean of seeds {', '.join(map(str, BUDGET_SEEDS))};"
               r" dashed, open markers: the same learner with the reasoner as oracle (seed"
               + ("s " if len(seeds) > 1 else " ") + ", ".join(map(str, seeds)) + "),"
               r" the recall each budget can reach. Dotted: the empty T-box; a $q_i$ run that found no"
               r" counterexample sits on it. Shaded cones: no $q_i$-fail run finished within the"
               r" 12\,h walltime at $\epsilon$=0.005; an outline of where the point might lie, not a"
               r" result or a bound, continuing the trend of the last two finished points from no"
               r" further gain (lower edge) to twice that trend (upper edge)."
               + (rf" Bottom: wall time of each {llm} run, one point per seed, log scale; $\times$ on"
                  rf" the {walltime_h}\,h line: killed at the walltime; open markers: run on Olivia,"
                  r" which took 7--8$\times$ as long as Fox for the same runs. Runs share a query cache,"
                  r" so a time shows the order of magnitude, not exact cost." if times else "")
               + r" Precision and the exact values are in Table~\ref{table:budget-oracle-"
               + f"{baseset.lower()}-{sampler}" + "}.")
    return "\n".join([r"\begin{figure*}[t]", r"\centering",
                      rf"\includegraphics[width=\textwidth]{{figures/budget-oracle-arms-{baseset.lower()}-{sampler}.pdf}}",
                      rf"\caption{{{caption}}}", rf"\label{{fig:budget-oracle-arms-{baseset.lower()}-{sampler}}}",
                      r"\end{figure*}"])


def budget_times(baseset="C2", model="mistral", sampler="unweighted", arms=BUDGET_ARMS_SHORT,
                 seeds=BUDGET_SEEDS, delta=0.1):
    """-> {(epsilon, variant): [(seed, minutes or None, job)]}, each seed's first job of the
    budget experiment, finished or not (None: no "Total time", i.e. killed at the walltime).
    First only: a later job of the same seed is a resume (the October ones are lossy)."""
    times = defaultdict(list)
    for path in sorted(glob.glob(f"{LOGS}/{model}/*/*/exactl*-*.log")):
        job = Path(path).stem.rsplit("-", 1)[-1]
        if job in EXCLUDED_JOBS:
            continue
        r = parsed(path)
        if (r["baseset"] != baseset or r["sampler"] != sampler or r["precomp"]
                or r["variant"] not in arms or r["seed"] not in seeds or r["delta"] not in (delta, None)):
            continue
        times[r["epsilon"], r["variant"]].append(
            (r["seed"], r["Total time (ms)"] if r["done"] else None, job))
    first = {}
    for cell, runs in times.items():
        by_seed = {}
        for run in sorted(runs, key=lambda x: int(x[2])):
            by_seed.setdefault(run[0], run)
        first[cell] = sorted(by_seed.values())
    return first


# Job id prefix -> cluster: Olivia's ids are 7 digits from 2..., Fox's from 4...
CLUSTER = {"2": "Olivia", "4": "Fox"}


def budget_time_plot(times, epsilons=None, arms=BUDGET_ARMS_SHORT, walltime_h=12, path=None,
                     baseset="C2", sampler="unweighted"):
    """Wall time of every run per epsilon and budget arm, one point per seed (the runs are
    bimodal, so a mean would hide them), log scale, the walltime as a line and a run killed
    at it drawn on that line. Runs from another cluster than most are marked."""
    import matplotlib.pyplot as plt
    from matplotlib import ticker
    from matplotlib.lines import Line2D
    plt.rcParams.update(PLOT_STYLE)
    epsilons = sorted(epsilons or {e for e, _ in times}, reverse=True)
    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    cap = walltime_h * 60
    ax.axhline(cap, color=MUTED, linestyle=":", linewidth=1.1, zorder=1)
    ax.annotate(f"{walltime_h} h walltime", (max(epsilons), cap), xytext=(0, 3),
                textcoords="offset points", ha="left", va="bottom", fontsize=7.5, color=MUTED)
    clusters = {CLUSTER.get(job[0], "?") for runs in times.values() for _, _, job in runs}
    main = max(clusters, key=lambda c: sum(CLUSTER.get(j[0]) == c for rs in times.values() for *_, j in rs))
    # The arms side by side at each epsilon, a constant factor apart on the log axis.
    shift = dict(zip(arms, (1.18, 1.0, 1 / 1.18)))
    for variant in arms:
        colour, marker = ARM_STYLE[variant]
        for e in epsilons:
            killed_here = sum(m is None for _, m, _ in times.get((e, variant), []))
            if killed_here > 1:
                # Killed runs sit on one spot: say how many.
                ax.annotate(f"{killed_here}" + r"$\times$", (e * shift[variant], cap), xytext=(0, 6),
                            textcoords="offset points", ha="center", va="bottom", fontsize=7, color=colour)
            for seed, minutes, job in times.get((e, variant), []):
                killed = minutes is None
                other = CLUSTER.get(job[0]) != main
                ax.plot([e * shift[variant]], [cap if killed else max(minutes, 0.02)],
                        marker="X" if killed else marker, markersize=6.5 if killed else 5,
                        color=colour, markerfacecolor="white" if other else colour,
                        markeredgecolor=colour if other else "white",
                        markeredgewidth=1.2 if other else 0.6, linestyle="none", zorder=3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(max(epsilons) * 1.6, min(epsilons) / 1.6)
    ax.set_xticks(epsilons, [f"{e:g}" for e in epsilons])
    ax.xaxis.set_minor_locator(ticker.NullLocator())
    ticks = [(1 / 60, "1 s"), (1, "1 min"), (10, "10 min"), (60, "1 h"), (cap, f"{walltime_h} h")]
    ax.set_yticks([t for t, _ in ticks], [l for _, l in ticks])
    ax.yaxis.set_minor_locator(ticker.NullLocator())
    ax.set_ylim(0.015, cap * 2.2)
    ax.set_xlabel(r"$\epsilon$ (larger budget $\rightarrow$)")
    ax.set_ylabel("Wall time per run")
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    handles = [Line2D([], [], color=ARM_STYLE[v][0], marker=ARM_STYLE[v][1], markersize=5, linestyle="none",
                      markeredgecolor="white", markeredgewidth=0.6, label=l) for v, l in arms.items()]
    extra = [Line2D([], [], color=MUTED, marker="X", markersize=6.5, linestyle="none",
                    markeredgecolor="white", markeredgewidth=0.6, label="killed at walltime")]
    others = sorted(clusters - {main})
    if others:
        extra.append(Line2D([], [], color=MUTED, marker="o", markersize=5, linestyle="none",
                            markerfacecolor="white", markeredgewidth=1.2, label=f"ran on {', '.join(others)}"))
    # legend() fills columns first: interleave so the arms make the first row.
    rows = [handles, extra]
    handles = [h for col in range(3) for row in rows for h in row[col:col + 1]]
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False,
               fontsize=7.5, handlelength=1.2, columnspacing=1.0, labelcolor=INK)
    path = Path(path) if path else FIGURES / f"budget-time-{baseset.lower()}-{sampler}.pdf"
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    return fig


def budget_time_figure(times, baseset="C2", sampler="unweighted", model="mistral", walltime_h=12):
    """The LaTeX for budget_time_plot()'s PDF, with its caption."""
    llm = MODELS.get(model, model)
    jobs = [j for runs in times.values() for *_, j in runs]
    olivia = sorted({e for (e, _), runs in times.items() for *_, j in runs if CLUSTER.get(j[0]) == "Olivia"})
    caption = (rf"{baseset_tex(baseset)} base set, {sampler} sampling, {llm}, $\delta$=0.1: wall time of"
               rf" each run of Table~\ref{{table:budget-quality-{baseset.lower()}-{sampler}}}, one point per"
               rf" seed ({', '.join(map(str, BUDGET_SEEDS))}), log scale. A $q_i$ run either stops within"
               rf" seconds, when its first rounds find no counterexample, or runs for hours. $\times$ on the"
               rf" {walltime_h}\,h line: killed at the walltime."
               + (rf" Open markers ($\epsilon$={', '.join(f'{e:g}' for e in olivia)}): run on Olivia, which"
                  r" took 7--8$\times$ as long as Fox for the same $\epsilon$=0.2 runs, so those times are"
                  r" not comparable with the rest." if olivia else "")
               + " Runs share a query cache, so a later run can reuse earlier answers and finish faster:"
               r" times show the cost order of magnitude, not exact cost.")
    return "\n".join([r"\begin{figure}[t]", r"\centering",
                      rf"\includegraphics[width=\linewidth]{{figures/budget-time-{baseset.lower()}-{sampler}.pdf}}",
                      rf"\caption{{{caption}}}", rf"\label{{fig:budget-time-{baseset.lower()}-{sampler}}}",
                      r"\end{figure}"])


def budget_oracle_figure(by_arm, baseset="C2", model="mistral", oracle="reasoner", sampler="unweighted"):
    """The LaTeX for budget_oracle_plot()'s PDF, with its caption."""
    llm = MODELS.get(model, model)
    seeds = sorted({r["seed"] for arm in by_arm.values()
                    for r in (arm or {}).get((baseset, oracle, sampler, False)) or []})
    caption = (rf"{baseset_tex(baseset)} base set, {sampler} sampling, $\delta$=0.1: recall per budget,"
               rf" {llm} (solid, filled markers; mean of seeds {', '.join(map(str, BUDGET_SEEDS))})"
               r" against the same learner with the reasoner as oracle"
               r" (dashed, open markers; seed" + ("s " if len(seeds) > 1 else " ")
               + ", ".join(map(str, seeds)) + r"), which is the recall each budget can reach."
               r" Dotted: the empty T-box; a $q_i$ run that found no counterexample sits on it."
               rf" Shaded cone: {llm} runs that did not finish within the 12\,h walltime ($q_i$-fail"
               r" at $\epsilon$=0.005); an outline of where the point might lie, not a result or a"
               r" bound. It continues the trend of the arm's last two finished points, from no"
               r" further gain (lower edge) to twice that trend (upper edge)."
               r" Precision and the exact values are in Table~\ref{table:budget-oracle-"
               + f"{baseset.lower()}-{sampler}" + "}.")
    return "\n".join([r"\begin{figure*}[t]", r"\centering",
                      rf"\includegraphics[width=\textwidth]{{figures/budget-oracle-{baseset.lower()}-{sampler}.pdf}}",
                      rf"\caption{{{caption}}}", rf"\label{{fig:budget-oracle-{baseset.lower()}-{sampler}}}",
                      r"\end{figure*}"])



def budget_precision_figure(baseset="C2", model="mistral", sampler="unweighted"):
    """The LaTeX for budget_oracle_plot(metric="precision")'s PDF, with its caption."""
    llm = MODELS.get(model, model)
    name = f"budget-precision-{baseset.lower()}-{sampler}"
    caption = (rf"{baseset_tex(baseset)} base set, {sampler} sampling, $\delta$=0.1: precision per budget,"
               rf" {llm}, mean of seeds {', '.join(map(str, BUDGET_SEEDS))}."
               r" Dotted: precision 1, where the empty T-box and the reasoner as oracle sit in every"
               r" run; a $q_i$ run that found no counterexample sits on it too."
               rf" Shaded cone: {llm} runs that did not finish within the 12\,h walltime ($q_i$-fail"
               r" at $\epsilon$=0.005); an outline continuing the arm's last two finished points, not"
               r" a result or a bound. Recall is in Figure~\ref{fig:budget-oracle-"
               + f"{baseset.lower()}-{sampler}" + "}.")
    return "\n".join([r"\begin{figure*}[t]", r"\centering",
                      rf"\includegraphics[width=\textwidth]{{figures/{name}.pdf}}",
                      rf"\caption{{{caption}}}", rf"\label{{fig:{name}}}", r"\end{figure*}"])


def budget_f1_figure(by_arm, baseset="C2", model="mistral", oracle="reasoner", sampler="unweighted"):
    """The LaTeX for budget_oracle_plot(metric="f1")'s PDF, with its caption."""
    llm = MODELS.get(model, model)
    name = f"budget-f1-{baseset.lower()}-{sampler}"
    seeds = sorted({r["seed"] for arm in by_arm.values()
                    for r in (arm or {}).get((baseset, oracle, sampler, False)) or []})
    caption = (rf"{baseset_tex(baseset)} base set, {sampler} sampling, $\delta$=0.1: F1 per budget,"
               r" from the mean precision and recall,"
               rf" {llm} (solid, filled markers; seeds {', '.join(map(str, BUDGET_SEEDS))})"
               r" against the same learner with the reasoner as oracle"
               r" (dashed, open markers; seed" + ("s " if len(seeds) > 1 else " ")
               + ", ".join(map(str, seeds)) + r"; precision 1, so its F1 follows its recall)."
               r" Dotted: the empty T-box; a $q_i$ run that found no counterexample sits on it."
               rf" Shaded cone: {llm} runs that did not finish within the 12\,h walltime ($q_i$-fail"
               r" at $\epsilon$=0.005); an outline continuing the arm's last two finished points, not"
               r" a result or a bound. The exact values are in Table~\ref{table:budget-oracle-"
               + f"{baseset.lower()}-{sampler}" + "}.")
    return "\n".join([r"\begin{figure*}[t]", r"\centering",
                      rf"\includegraphics[width=\textwidth]{{figures/{name}.pdf}}",
                      rf"\caption{{{caption}}}", rf"\label{{fig:{name}}}", r"\end{figure*}"])

# --- 6. Reasoner as oracle -----------------------------------------------------

# Variant (third arm part) -> budget label; scripts/run_reasoner_oracle.sh runs every one.
ORACLE_BUDGETS = {"": "Global", "perround": "Per round", "paclo": r"$q_i$"}


def load_reasoner(epsilons=(0.2, 0.01), budgets=ORACLE_BUDGETS, seeds=(0,)):
    """-> {(epsilon, variant): load()} for the reasoner-as-oracle runs.
    Seed 0 only: the budget table's reasoner runs (seeds 11-13) share the Global folders."""
    return {(e, v): load(epsilon=e, variant=v, seeds=seeds) for e in epsilons for v in budgets}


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
