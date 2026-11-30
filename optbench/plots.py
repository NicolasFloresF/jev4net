"""Comparison figures (PNG + PDF) under ``<root>/plots``.

Each figure answers one question:

* ``heatmap_constructive``  how far from optimal is each model on each problem (raw, argmax)?
* ``heatmap_selection``     how often does each model pick the best candidate?
* ``heatmap_meta``          accuracy / closed SBS-VBS gap on the meta-decisions
* ``encoding_effect``       does precomputing the arithmetic (assisted) help? (mean over models)
* ``decoding_effect``       does a probability-guided beam beat argmax? (mean over models)
* ``vs_greedy``             per model: share of instances better / equal / worse than greedy
* ``cost_vs_gap``           what does quality cost? (per model, all constructive tasks)
* ``calibration``           does the probability of the chosen option predict agreement with the optimum?
* ``size_scaling``          gap vs instance size, models (median) against the greedy baseline

Palette: the validated default categorical/sequential/status steps (light mode, print).
"""

from __future__ import annotations

import json
import glob
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from . import report  # noqa: E402

SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SEQ = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
GOOD, NEUTRAL, CRIT = "#0ca30c", "#c3c2b7", "#d03b3b"
SEQ_CMAP = LinearSegmentedColormap.from_list("seq", SEQ)

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED,
    "text.color": INK, "axes.grid": False, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 9, "axes.titlesize": 10,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "legend.frameon": False,
})


def _save(fig, root, name, out):
    d = os.path.join(root, "plots")
    os.makedirs(d, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(d, f"{name}.{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    out.append(os.path.join(d, f"{name}.png"))


def _short(m):
    if m == "classical:best":
        return "◆ best classical"
    if m in ("classical:first_option", "classical:last_option"):
        return "◆ always " + m.split(":")[1].replace("_", " ")
    return m.replace("classical:", "◆ ").split("/")[-1]


def _task_label(r):
    lab = f"{r['code']} {r['task'].replace('_', ' ')}"
    if r.get("size") and r["size"] != "default":
        lab += f" ({r['size']})"
    return lab


SCALING_SIZES = ("small", "medium", "large")  # scaling-grid variants: shown in size_scaling only


def _task_key(s):
    code = s.split()[0]
    digits = "".join(c for c in code[1:] if c.isdigit())
    return (int(digits or 0), code, s)


def _model_order(models):
    return sorted(models, key=lambda m: (not m.startswith("classical:"), m))


def _matrix(rows, value, models, tasks):
    M = [[None] * len(tasks) for _ in models]
    for r in rows:
        v = r.get(value)
        lab = _task_label(r)
        if v is not None and r["model"] in models and lab in tasks:
            M[models.index(r["model"])][tasks.index(lab)] = v
    return M


def _draw(ax, M, models, tasks, fmt="{:.0%}", reverse=False, lo=0.0, hi=1.0, labels_y=True, title=None):
    for i, row in enumerate(M):
        for j, v in enumerate(row):
            if v is None:
                ax.add_patch(plt.Rectangle((j, i), 1, 1, color=SURFACE, ec=GRID, lw=0.5))
                ax.text(j + 0.5, i + 0.5, "–", ha="center", va="center", color=MUTED, fontsize=7)
                continue
            t = 0 if hi == lo else (min(max(v, lo), hi) - lo) / (hi - lo)
            t = 1 - t if reverse else t
            ax.add_patch(plt.Rectangle((j + 0.03, i + 0.03), 0.94, 0.94, color=SEQ_CMAP(t), lw=0))
            ink = "#ffffff" if t > 0.55 else INK
            txt = fmt.format(v) if not (fmt == "{:.0%}" and v > 9.995) else ">999%"
            ax.text(j + 0.5, i + 0.5, txt, ha="center", va="center", color=ink, fontsize=7)
    ax.set_xlim(0, len(tasks))
    ax.set_ylim(len(models), 0)
    ax.set_xticks([j + 0.5 for j in range(len(tasks))], tasks, rotation=40, ha="right")
    ax.set_yticks([i + 0.5 for i in range(len(models))], [_short(m) for m in models] if labels_y else [])
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    if title:
        ax.set_title(title)


def _heatmap(rows, value, title, root, name, out, fmt="{:.0%}", reverse=False, vmax=None):
    tasks = sorted({_task_label(r) for r in rows}, key=_task_key)
    models = _model_order({r["model"] for r in rows})
    if not tasks or not models:
        return
    M = _matrix(rows, value, models, tasks)
    vals = [v for row in M for v in row if v is not None]
    if not vals:
        return
    hi = vmax if vmax is not None else max(vals)
    fig, ax = plt.subplots(figsize=(1.0 + 0.95 * len(tasks), 0.8 + 0.32 * len(models)))
    _draw(ax, M, models, tasks, fmt, reverse, min(0.0, min(vals)), hi, title=title)
    _save(fig, root, name, out)


def _overview(rows, root, out):
    """Every problem in one figure: three panels (one metric each) sharing the model rows."""
    cons = [r for r in rows if r["mode"] == "constructive" and r.get("encoding") == "raw"
            and r.get("decoding") == "argmax" and r.get("size") not in SCALING_SIZES]
    sel = [r for r in rows if r["mode"] == "selection" and r.get("encoding") == "raw" and r.get("size") not in SCALING_SIZES]
    meta = [r for r in rows if r["mode"] == "meta" and not r.get("shots") and r.get("encoding") in ("raw", "features")]
    panels = [
        ("Constructive: mean optimality gap (lower is better)", cons, "mean_gap", True, "exact"),
        ("Selection: best-candidate hit rate (higher is better)", sel, "hit_rate", False, None),
        ("Meta: balanced accuracy (higher is better)", meta, "balanced_accuracy", False, "vbs"),
    ]
    panels = [p for p in panels if p[1]]
    if not panels:
        return
    models = sorted({r["model"] for _, rs, *_ in panels for r in rs if r["kind"] == "model"})
    ref_rows = ["classical:random", "classical:first_option", "classical:greedy", "classical:best"]
    synth: dict[str, list] = {}
    for title, rs, value, rev, skip in panels:
        synth[title] = []
        by_task = defaultdict(list)
        for r in rs:
            by_task[_task_label(r)].append(r)
        for lab, trs in by_task.items():
            # only identity fields: a full row would carry other metrics into this panel
            proto = {k: trs[0].get(k) for k in ("code", "task", "size", "mode")}
            cl = {r["model"]: r.get(value) for r in trs if r["kind"] == "classical" and r.get(value) is not None
                  and not r["model"].endswith((":exact", ":vbs"))}
            if value == "hit_rate":  # random pick among k candidates
                ks = [r.get("mean_k") for r in trs if r.get("mean_k")]
                if ks:
                    synth[title].append({**proto, "model": "classical:random", "kind": "classical", value: 1 / (sum(ks) / len(ks))})
            if "classical:random" in cl:
                synth[title].append({**proto, "model": "classical:random", "kind": "classical", value: cl["classical:random"]})
            for nm in ("classical:greedy", "classical:first_option"):
                if nm in cl:
                    synth[title].append({**proto, "model": nm, "kind": "classical", value: cl[nm]})
            others = {k: v for k, v in cl.items() if k not in ("classical:random", "classical:first_option",
                                                                 "classical:last_option")}
            if others:
                best = min(others.values()) if rev else max(others.values())
                synth[title].append({**proto, "model": "classical:best", "kind": "classical", value: best})
    names = ref_rows + models
    widths = [len({_task_label(r) for r in rs}) for _, rs, *_ in panels]
    fig, axes = plt.subplots(1, len(panels), figsize=(2.2 + 0.62 * sum(widths), 1.2 + 0.30 * len(names)),
                             gridspec_kw={"width_ratios": widths, "wspace": 0.04}, squeeze=False)
    for k, (ax, (title, rs, value, rev, _)) in enumerate(zip(axes[0], panels)):
        tasks = sorted({_task_label(r) for r in rs}, key=_task_key)
        M = _matrix([r for r in rs if r["kind"] == "model"] + synth[title], value, names, tasks)
        # one colour scale for every panel: darker = higher value (0% lightest, >=100% darkest)
        _draw(ax, M, names, tasks, reverse=False, lo=0.0, hi=1.0, labels_y=(k == 0), title=None)
        ax.set_title(title, fontsize=9)
        ax.axhline(len(ref_rows), color=AXIS, lw=1.2)
    fig.suptitle("All problems at a glance — darker = higher value in every panel (0% lightest, 100% or more darkest); "
                 "raw encoding, argmax / zero-shot; ◆ best classical excludes the exact solver and the VBS oracle", y=1.04, x=0.01, ha="left", fontweight="bold", fontsize=10)
    _save(fig, root, "overview_all_problems", out)


def _paired(rows, key, a, b, title, root, name, out, value="mean_gap",
            xlabel="mean optimality gap (lower is better), averaged over models", labels=None, keyfn=None, xlim=None):
    """Mean over models of `value` for variant a vs b, per task (dot plot)."""
    acc = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["kind"] != "model" or r.get(value) is None:
            continue
        k = keyfn(r.get(key)) if keyfn else r.get(key)
        acc[_task_label(r)][k].append(r[value])
    tasks = [t for t in sorted(acc) if acc[t].get(a) and acc[t].get(b)]
    if not tasks:
        return
    fig, ax = plt.subplots(figsize=(6.4, 0.6 + 0.38 * len(tasks)))
    for i, t in enumerate(tasks):
        va = sum(acc[t][a]) / len(acc[t][a])
        vb = sum(acc[t][b]) / len(acc[t][b])
        ax.plot([va, vb], [i, i], color=AXIS, lw=2, zorder=1)
        la, lb = (labels or (str(a), str(b)))
        ax.scatter([va], [i], s=46, color=CAT[0], zorder=2, edgecolor=SURFACE, linewidth=1.5, label=la if i == 0 else None)
        ax.scatter([vb], [i], s=46, color=CAT[1], zorder=2, edgecolor=SURFACE, linewidth=1.5, label=lb if i == 0 else None)
    ax.set_yticks(range(len(tasks)), tasks)
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel(xlabel)
    if xlim:
        ax.set_xlim(*xlim)
    ax.grid(axis="x")
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", ncol=2, bbox_to_anchor=(1, 1.0))
    ax.set_title(title, pad=18)
    _save(fig, root, name, out)


# ----------------------------------------------------------------------------- meta decisions

def _meta_base(rows):
    return [r for r in rows if r["mode"] == "meta" and not r.get("shots") and r.get("encoding") in ("raw", "features")]


def _best_classical(trs, value="balanced_accuracy"):
    cl = [(r[value], r["model"]) for r in trs if r["kind"] == "classical" and r.get(value) is not None
          and not r["model"].endswith((":vbs", ":random"))]
    return max(cl) if cl else (None, None)


def meta_balanced(rows, root, out):
    """Small multiples: balanced accuracy per model, against chance and the best classical baseline."""
    meta = _meta_base(rows)
    tasks = sorted({_task_label(r) for r in meta}, key=_task_key)
    models = [r["model"] for r in meta if r["kind"] == "model"]
    if not tasks or not models:
        return
    avg = defaultdict(list)
    for r in meta:
        if r["kind"] == "model" and r.get("balanced_accuracy") is not None:
            avg[r["model"]].append(r["balanced_accuracy"])
    order = sorted(avg, key=lambda m: -sum(avg[m]) / len(avg[m]))
    ncol = min(3, len(tasks))
    nrow = (len(tasks) + ncol - 1) // ncol
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.3 * ncol, 1.2 + 0.24 * max(8, len(order)) * nrow), sharey=True, squeeze=False)
    for k, t in enumerate(tasks):
        ax = axes[k // ncol][k % ncol]
        trs = [r for r in meta if _task_label(r) == t]
        chance = next((r.get("chance_balanced") for r in trs if r.get("chance_balanced")), None)
        best, best_name = _best_classical(trs)
        for i, m in enumerate(order):
            r = next((r for r in trs if r["model"] == m), None)
            if r is None or r.get("balanced_accuracy") is None:
                continue
            v = r["balanced_accuracy"]
            above = chance is None or v > chance + 0.02
            ax.scatter([v], [i], s=30, zorder=3, color=CAT[0] if above else SURFACE,
                       edgecolor=CAT[0] if above else MUTED, linewidth=1.2)
        if chance is not None:
            ax.axvline(chance, color=MUTED, lw=1, ls="--", zorder=1)
        if best is not None:
            ax.axvline(best, color=CAT[1], lw=1.6, zorder=2)
            ax.text(best, -0.65, f" {_short(best_name)[2:]} ", color=CAT[1], fontsize=7, va="bottom",
                    ha="right" if best > 0.7 else "left")
        ax.set_xlim(0, 1.02)
        ax.set_ylim(len(order) - 0.3, -1.0)  # best model on top
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        ax.grid(axis="x")
        ax.set_axisbelow(True)
        ax.set_title(t, fontsize=9)
    for k in range(len(tasks), nrow * ncol):
        axes[k // ncol][k % ncol].axis("off")
    for row in axes:
        row[0].set_yticks(range(len(order)), [_short(m) for m in order])
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker="o", ls="", color=CAT[0], label="model above chance"),
               Line2D([], [], marker="o", ls="", markerfacecolor=SURFACE, markeredgecolor=MUTED, color=MUTED,
                      label="model at or below chance"),
               Line2D([], [], color=MUTED, ls="--", label="chance = always the same answer (1/#classes)"),
               Line2D([], [], color=CAT[1], lw=1.6, label="best classical baseline")]
    fig.legend(handles=handles, loc="upper left", ncol=4, bbox_to_anchor=(0.01, 1.0), fontsize=8)
    fig.suptitle("Meta decisions: balanced accuracy, zero-shot", x=0.01, y=1.04, ha="left", fontweight="bold", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    _save(fig, root, "meta_balanced_accuracy", out)


def meta_constant(rows, root, out):
    meta = [r for r in _meta_base(rows) if r["kind"] == "model"]
    # reference row: how dominant the most common TRUE answer is (a model can legitimately match it)
    from collections import Counter
    for tag in {r["tag"] for r in meta}:
        p = os.path.join(root, tag, "_classical.json")
        if os.path.exists(p):
            truth = json.load(open(p)).get("truth") or []
            if truth:
                proto = next(r for r in meta if r["tag"] == tag)
                meta.append({k: proto.get(k) for k in ("code", "task", "size", "mode", "tag")} |
                            {"model": "classical:ground truth", "kind": "classical",
                             "top_answer_share": max(Counter(truth).values()) / len(truth)})
    if meta:
        _heatmap(meta, "top_answer_share", "Meta decisions: share of instances given the model's most common answer "
                 "(100% = same answer every time)", root, "meta_constant_answers", out, vmax=1.0)


def meta_budget(root, out):
    """O9b: does P(feasible) rise with the budget? The ideal response is a step at 0%."""
    files = glob.glob(os.path.join(root, "O9b-*__meta__raw", "*", "results.jsonl"))
    curves = {}
    for f in files:
        recs = [r for r in report.read_jsonl(f) if r.get("p_true") is not None and r.get("delta") is not None]
        if not recs:
            continue
        by = defaultdict(list)
        for r in recs:
            by[round(r["delta"], 2)].append(r["p_true"])
        curves[recs[0]["model"]] = {d: sum(v) / len(v) for d, v in by.items()}
    if not curves:
        return
    xs = sorted({d for c in curves.values() for d in c})
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    ax.step([xs[0] - 0.05] + xs + [xs[-1] + 0.05], [0] + [1.0 if x > 0 else 0.0 for x in xs] + [1], where="mid",
            color=AXIS, lw=1.2, ls="--", label="ideal (feasible iff budget >= optimum)")
    for m, c in curves.items():
        ax.plot(xs, [c.get(x) for x in xs], color=GRID, lw=1)
    mean = [sum(c[x] for c in curves.values() if x in c) / sum(1 for c in curves.values() if x in c) for x in xs]
    ax.plot(xs, mean, color=CAT[0], lw=2, marker="o", ms=4, label="mean over models")
    best = max(curves, key=lambda m: sum(curves[m].get(x, 0) * (1 if x > 0 else -1) for x in xs))
    ax.plot(xs, [curves[best].get(x) for x in xs], color=CAT[1], lw=1.6, marker="o", ms=3, label=f"most responsive: {_short(best)}")
    ax.set_xticks(xs, [f"{x:+.0%}" for x in xs])
    ax.set_ylim(-0.03, 1.03)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel("budget relative to the optimal design cost")
    ax.set_ylabel("mean P(feasible)")
    ax.grid(True)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", fontsize=7)
    ax.set_title("O9b: does the model's answer follow the budget? (grey: individual models)")
    _save(fig, root, "meta_budget_response", out)


def meta_solver_gap(rows, root, out):
    """O10 / O10a: fraction of the SBS -> VBS runtime gap closed (0 = always-best-on-average, 1 = oracle)."""
    rs = [r for r in _meta_base(rows) if r.get("closed_gap") is not None and not r["model"].endswith((":vbs", ":sbs"))]
    tasks = sorted({_task_label(r) for r in rs}, key=_task_key)
    if not tasks:
        return
    order = sorted({r["model"] for r in rs}, key=lambda m: (not m.startswith("classical:"), m))
    fig, axes = plt.subplots(1, len(tasks), figsize=(max(7.0, 3.4 * len(tasks)), 1.0 + 0.24 * max(8, len(order))),
                             sharey=True, squeeze=False)
    for ax, t in zip(axes[0], tasks):
        for i, m in enumerate(order):
            r = next((r for r in rs if r["model"] == m and _task_label(r) == t), None)
            if r is None:
                continue
            v = max(-1.0, r["closed_gap"])
            c = CAT[1] if m.startswith("classical:") else CAT[0]
            ax.plot([0, v], [i, i], color=GRID, lw=1.5, zorder=1)
            ax.scatter([v], [i], s=28, color=c, zorder=2, edgecolor=SURFACE, linewidth=1)
        ax.axvline(0, color=MUTED, lw=1, ls="--")
        ax.axvline(1, color=MUTED, lw=1, ls=":")
        ax.set_xlim(-1.05, 1.05)
        ax.set_title(t, fontsize=9)
        ax.grid(axis="x")
        ax.set_axisbelow(True)
        ax.set_xlabel("closed SBS→VBS gap")
    axes[0][0].set_yticks(range(len(order)), [_short(m) for m in order])
    axes[0][0].invert_yaxis()
    fig.suptitle("Solver selection: share of the runtime gap closed\n0 = always the best-on-average solver (SBS), "
                 "1 = per-instance oracle (VBS); values below -1 shown at -1", x=0.01, y=1.06, ha="left",
                 fontweight="bold", fontsize=10)
    fig.tight_layout()
    _save(fig, root, "meta_solver_gap", out)


def meta_figures(rows, root, out):
    meta_balanced(rows, root, out)
    meta_constant(rows, root, out)
    meta_budget(root, out)
    meta_solver_gap(rows, root, out)
    allm = [r for r in rows if r["mode"] == "meta"]
    _paired([r for r in allm if r.get("encoding") in ("raw", "features")], "shots", "zero", "few",
            "Meta decisions: effect of solved examples in the prompt", root, "meta_shots_effect", out,
            value="balanced_accuracy", xlabel="balanced accuracy (higher is better), averaged over models",
            labels=("zero-shot", "with solved examples"), keyfn=lambda k: "few" if k else "zero", xlim=(0, 1))
    _paired([r for r in allm if not r.get("shots") and r.get("encoding") in ("features", "described")], "encoding",
            "features", "described", "Meta decisions: features only vs. features + problem description", root,
            "meta_description_effect", out, value="balanced_accuracy",
            xlabel="balanced accuracy (higher is better), averaged over models", xlim=(0, 1))


# ----------------------------------------------------------------------------- diagnostics

def _diags(root):
    out = {}
    for p in glob.glob(os.path.join(root, "*", "_diagnostics.json")):
        d = json.load(open(p))
        out[d["tag"]] = d
    return out


def _spearman_txt(xs, ys):
    pairs = [(x, y) for x, y in zip(xs, ys) if x is not None and y is not None]
    if len(pairs) < 4:
        return ""
    rho = report.spearman([p[0] for p in pairs], [p[1] for p in pairs])
    return f"  (Spearman ρ = {rho:+.2f}, n = {len(pairs)})" if rho is not None else ""


def characteristics_table(rows, root):
    """One row per problem: model-free characteristics + model outcomes. Returns the rows."""
    diags = _diags(root)
    cons = [r for r in rows if r["mode"] == "constructive" and r.get("decoding") == "argmax"
            and r.get("size") not in SCALING_SIZES]
    by_tag = defaultdict(list)
    for r in cons:
        by_tag[r["tag"]].append(r)
    table = []
    for tag, trs in by_tag.items():
        if trs[0].get("encoding") != "raw":
            continue
        d = diags.get(tag, {})
        ch = d.get("characteristics", {})
        get = lambda m: next((r.get("mean_gap") for r in trs if r["model"] == m), None)  # noqa: E731
        model_gaps = sorted(r["mean_gap"] for r in trs if r["kind"] == "model" and r.get("mean_gap") is not None)
        # assisted encoding gain: median over models of (raw gap - assisted gap)
        twin = tag.replace("__raw__", "__assisted__")
        gains = []
        for r in trs:
            if r["kind"] != "model" or r.get("mean_gap") is None:
                continue
            a = next((x for x in by_tag.get(twin, []) if x["model"] == r["model"] and x.get("mean_gap") is not None), None)
            if a:
                gains.append(r["mean_gap"] - a["mean_gap"])
        firsts = [m["first_share"] for m in d.get("models", {}).values()]
        # departure cost: model-free (kappa0) and implied by the runs (pooled over models)
        mods = list(d.get("models", {}).values())
        dep_n = sum(m.get("departures") or 0 for m in mods)
        k_model = sum(m.get("excess_gap_sum") or 0.0 for m in mods) / dep_n if dep_n else None
        rates = sorted(m["departure_rate"] for m in mods if m.get("departure_rate") is not None)
        g_gap = get("classical:greedy")
        excess = sorted(r["mean_gap"] - g_gap for r in trs
                        if r["kind"] == "model" and r.get("mean_gap") is not None and g_gap is not None)
        table.append({
            "problem": _task_label(trs[0]), "tag": tag,
            "random_gap": get("classical:random"), "greedy_gap": get("classical:greedy"),
            "first_option_gap": get("classical:first_option"),
            "myopic_alignment": ch.get("myopic_alignment"), "options_per_step": ch.get("options_per_step"),
            "steps_per_instance": ch.get("steps_per_instance"),
            "label_symmetry": ch.get("label_symmetry"), "infeasible_hidden": ch.get("infeasible_hidden"),
            "median_model_gap": model_gaps[len(model_gaps) // 2] if model_gaps else None,
            "best_model_gap": model_gaps[0] if model_gaps else None,
            "median_assisted_gain": sorted(gains)[len(gains) // 2] if gains else None,
            "median_first_option_share": sorted(firsts)[len(firsts) // 2] if firsts else None,
            "kappa0": ch.get("kappa0"), "kappa0_median": ch.get("kappa0_median"),
            "kappa0_infeasible": ch.get("kappa0_infeasible"), "kappa_model": k_model,
            "median_departure_rate": rates[len(rates) // 2] if rates else None,
            "median_excess_gap": excess[len(excess) // 2] if excess else None,
        })
    table.sort(key=lambda r: _task_key(r["problem"]))
    if table:
        import csv

        with open(os.path.join(root, "problem_characteristics.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(table[0]))
            w.writeheader()
            w.writerows(table)
        _departure_summary(table, root)
    return table


_TEX_VARIANT = {"k-center": "$k$-cent.", "k-median": "$k$-med.", "2.4GHz": "2.4\\,GHz", "5GHz": "5\\,GHz"}


def _departure_summary(table, root):
    """departure_cost.txt (Spearman checks for Sec. VII) and table_characteristics.tex (Table III rows)."""
    def col(k):
        return [t.get(k) for t in table]

    lines = ["Departure cost, constructive raw/argmax variants (default sizes), n = %d" % len(table), ""]
    for a, b, what in (("kappa0", "median_excess_gap", "kappa_0 vs median gap above greedy"),
                       ("kappa0", "kappa_model", "kappa_0 vs kappa implied by the model runs"),
                       ("median_departure_rate", "median_excess_gap", "departure rate vs median gap above greedy"),
                       ("random_gap", "median_excess_gap", "random-policy gap vs median gap above greedy")):
        xs, ys = col(a), col(b)
        pairs = [(x, y) for x, y in zip(xs, ys) if x is not None and y is not None]
        rho = report.spearman([p[0] for p in pairs], [p[1] for p in pairs]) if len(pairs) >= 3 else None
        lines.append(f"  Spearman {what:48s} rho = {rho:+.2f} (n = {len(pairs)})" if rho is not None
                     else f"  Spearman {what:48s} n/a")
    lines += ["", f"  {'problem':40s} {'kappa0':>8s} {'k_model':>8s} {'infeas0':>8s} {'dep.rate':>8s} {'excess':>8s}"]
    f1 = lambda v, m=100: "--" if v is None else f"{m * v:.1f}"  # noqa: E731
    for t in table:
        lines.append(f"  {t['problem'][:40]:40s} {f1(t['kappa0']):>8s} {f1(t['kappa_model']):>8s} "
                     f"{f1(t['kappa0_infeasible']):>8s} {f1(t['median_departure_rate']):>8s} {f1(t['median_excess_gap']):>8s}")
    lines.append("\n  kappa in percentage points of gap per departure; infeas0, dep.rate in %; excess = median model gap - greedy gap (pp)")
    with open(os.path.join(root, "departure_cost.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")

    def num(v, fmt, scale=1.0):
        return "--" if v is None else fmt.format(scale * v)

    rows = []
    for t in table:
        lab = t["problem"]
        rid = lab.split()[0]
        if "(" in lab:
            v = lab.split("(")[-1].rstrip(")")
            rid += " " + _TEX_VARIANT.get(v, v)
        yn = lambda b: "--" if b is None else ("yes" if b else "no")  # noqa: E731
        rows.append(" & ".join([
            f"{rid:14s}", num(t["random_gap"], "{:.0f}", 100), num(t["greedy_gap"], "{:.0f}", 100),
            num(t["myopic_alignment"], "{:.2f}"),
            num(t["options_per_step"], "{:.1f}"), num(t["steps_per_instance"], "{:.1f}"),
            yn(t["label_symmetry"]), yn(t["infeasible_hidden"]),
            num(t["kappa0"], "{:.1f}", 100), num(t["kappa_model"], "{:.1f}", 100)]) + " \\\\")
    with open(os.path.join(root, "table_characteristics.tex"), "w") as f:
        f.write("% ID & Rand. gap & Greedy gap & Myopic align. & Opt./dec. & Dec./inst. & Symm. & Hidden & kappa_0 & kappa_m\n")
        f.write("\n".join(rows) + "\n")


def difficulty_drivers(table, root, out):
    """Small multiples: median model gap per problem vs each candidate difficulty driver."""
    pts = [t for t in table if t.get("median_model_gap") is not None]
    if len(pts) < 3:
        return
    drivers = [
        ("random_gap", "random policy gap (forgiveness)", True),
        ("greedy_gap", "greedy gap (one-step headroom)", True),
        ("first_option_gap", "'always first option' gap", True),
        ("myopic_alignment", "myopic alignment (greedy = optimal step)", False),
        ("options_per_step", "options per decision", True),
        ("steps_per_instance", "decisions per instance", True),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 6.6), squeeze=False)
    y = [max(1e-3, t["median_model_gap"]) for t in pts]
    for ax, (key, lab, logx) in zip(axes.flat, drivers):
        xs = [t.get(key) for t in pts]
        for t, x, yy in zip(pts, xs, y):
            if x is None:
                continue
            xv = max(1e-3, x) if logx else x
            c = CAT[1] if t.get("label_symmetry") else CAT[0]
            ax.scatter([xv], [yy], s=34, color=c, edgecolor=SURFACE, linewidth=1.2, zorder=3)
            ax.annotate(t["problem"].split()[0] + (f" {t['problem'].split('(')[-1][:-1]}" if "(" in t["problem"] else ""),
                        (xv, yy), xytext=(4, 2), textcoords="offset points", fontsize=6.5, color=INK2)
        if logx:
            ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(lab)
        ax.grid(True, which="major")
        ax.set_axisbelow(True)
        ax.set_title(_spearman_txt(xs, y).strip() or " ", fontsize=8, fontweight="normal", color=INK2)
    for row in axes:
        row[0].set_ylabel("median model gap (log)")
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([], [], marker="o", ls="", color=CAT[0], label="options have meaning (paths, nodes, tiers)"),
                        Line2D([], [], marker="o", ls="", color=CAT[1], label="options are interchangeable symbols (hosts, channels, satellites)")],
               loc="upper left", ncol=2, bbox_to_anchor=(0.01, 0.995), fontsize=8)
    fig.suptitle("What makes a problem hard for decision models? (constructive, raw, argmax; one point per problem)",
                 x=0.01, y=1.04, ha="left", fontweight="bold", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    _save(fig, root, "difficulty_drivers", out)


def defaults_vs_models(rows, root, out):
    """Per problem: every model's gap (grey) against random, always-first, always-last and greedy."""
    cons = [r for r in rows if r["mode"] == "constructive" and r.get("encoding") == "raw"
            and r.get("decoding") == "argmax" and r.get("size") not in SCALING_SIZES]
    tasks = sorted({_task_label(r) for r in cons}, key=_task_key)
    if not tasks:
        return
    refs = [("classical:random", "random", CAT[7], "x"), ("classical:first_option", "always first option", CAT[3], "s"),
            ("classical:last_option", "always last option", CAT[4], "D"), ("classical:greedy", "greedy", CAT[2], "o")]
    fig, ax = plt.subplots(figsize=(7.2, 0.9 + 0.42 * len(tasks)))
    for i, t in enumerate(tasks):
        trs = [r for r in cons if _task_label(r) == t]
        mg = [max(1e-3, r["mean_gap"]) for r in trs if r["kind"] == "model" and r.get("mean_gap") is not None]
        ax.scatter(mg, [i] * len(mg), s=16, color=AXIS, zorder=2, label="models" if i == 0 else None)
        for m, lab, c, mk in refs:
            v = next((r.get("mean_gap") for r in trs if r["model"] == m), None)
            if v is None:
                continue
            if m == "classical:greedy":  # ring on top, so a default that equals greedy stays visible inside it
                ax.scatter([max(1e-3, v)], [i], s=110, marker="o", facecolor="none", edgecolor=c, linewidth=1.8,
                           zorder=4, label=lab if i == 0 else None)
            else:
                ax.scatter([max(1e-3, v)], [i], s=40, marker=mk, color=c, zorder=3,
                           edgecolor=SURFACE if mk != "x" else None, linewidth=0.8 if mk != "x" else 1.6,
                           label=lab if i == 0 else None)
    ax.set_xscale("log")
    ax.set_yticks(range(len(tasks)), tasks)
    ax.invert_yaxis()
    ax.set_xlabel("mean optimality gap (log scale; lower is better; 0 shown at 0.1%)")
    ax.grid(axis="x")
    ax.set_axisbelow(True)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=5, fontsize=7)
    ax.set_title("Where do models sit relative to naive defaults?", pad=24)
    _save(fig, root, "defaults_vs_models", out)


def positional_bias(root, out):
    diags = _diags(root)
    rows = []
    for tag, d in diags.items():
        if "__raw__" not in tag:
            continue
        parts = tag.split("__")
        size = parts[1] if len(parts) > 4 else "default"
        if size in SCALING_SIZES:
            continue
        code, task = parts[0].split("-", 1)
        base = {"code": code, "task": task, "size": size}
        exp = []
        for m, v in d.get("models", {}).items():
            rows.append({**base, "model": m, "kind": "model", "first_share": v["first_share"]})
            exp.append(v["expected_first"])
        if exp:
            rows.append({**base, "model": "classical:uniform", "kind": "classical", "first_share": sum(exp) / len(exp)})
    if rows:
        _heatmap(rows, "first_share", "Share of decisions where the model picked the FIRST listed option "
                 "(◆ uniform = expected if choosing at random)", root, "positional_bias", out, vmax=1.0)


def step_agreement(rows, root, out):
    cons = [r for r in rows if r["mode"] == "constructive" and r.get("encoding") == "raw" and r.get("decoding") == "argmax"
            and r.get("size") not in SCALING_SIZES and r["kind"] == "model"]
    if not cons:
        return
    tasks = sorted({_task_label(r) for r in cons}, key=_task_key)
    models = sorted({r["model"] for r in cons})
    fig, axes = plt.subplots(1, 2, figsize=(2.0 + 1.25 * len(tasks), 1.2 + 0.30 * len(models)),
                             gridspec_kw={"wspace": 0.04}, squeeze=False)
    for k, (value, title) in enumerate([("agree_greedy", "Step agrees with greedy"),
                                         ("agree_oracle", "Step agrees with the optimal solution")]):
        ax = axes[0][k]
        _draw(ax, _matrix(cons, value, models, tasks), models, tasks, labels_y=(k == 0))
        ax.set_title(title, fontsize=9)
    fig.suptitle("Per-decision agreement (constructive, raw, argmax) — darker = higher", x=0.01, y=1.08,
                 ha="left", fontweight="bold", fontsize=10)
    _save(fig, root, "step_agreement", out)


def diagnostic_figures(rows, root, out):
    table = characteristics_table(rows, root)
    difficulty_drivers(table, root, out)
    defaults_vs_models(rows, root, out)
    positional_bias(root, out)
    step_agreement(rows, root, out)


def all_figures(root: str) -> list[str]:
    rows = report.collect(root)
    out: list[str] = []
    cons = [r for r in rows if r["mode"] == "constructive"]
    base = [r for r in cons if r.get("encoding") == "raw" and r.get("decoding") == "argmax"
            and r.get("size") not in SCALING_SIZES
            and (r["kind"] == "model" or r["model"] in ("classical:greedy", "classical:greedy_beam3"))]
    _heatmap(base, "mean_gap", "Mean optimality gap — constructive, raw encoding, argmax (lower is better)",
             root, "heatmap_constructive", out, vmax=1.0)
    sel = [r for r in rows if r["mode"] == "selection" and r.get("encoding") == "raw" and r.get("size") not in SCALING_SIZES]
    _heatmap(sel, "hit_rate", "Best-candidate hit rate — selection, raw encoding (higher is better)",
             root, "heatmap_selection", out, vmax=1.0)
    meta = [r for r in rows if r["mode"] == "meta" and not r.get("shots") and r.get("encoding") in ("raw", "features")]
    _heatmap(meta, "balanced_accuracy", "Balanced accuracy — meta-decisions, zero-shot (higher is better; "
             "always answering the majority class scores 1/#classes)", root, "heatmap_meta", out, vmax=1.0)
    _overview(rows, root, out)
    meta_figures(rows, root, out)
    diagnostic_figures(rows, root, out)
    from .plots_modes import all_mode_figures

    all_mode_figures(root, out)
    _paired([r for r in cons if r.get("decoding") == "argmax"], "encoding", "raw", "assisted",
            "Effect of precomputed consequences (assisted encoding)", root, "encoding_effect", out)
    _paired([r for r in cons if r.get("encoding") == "raw"], "decoding", "argmax", "beam:3",
            "Effect of a probability-guided beam (width 3)", root, "decoding_effect", out)

    # better / equal / worse than greedy, per model
    agg = defaultdict(lambda: [0, 0, 0])
    for tdir in glob.glob(os.path.join(root, "*", "*", "results.jsonl")):
        for r in report.read_jsonl(tdir):
            v = r.get("vs_greedy")
            if v:
                agg[r["model"]][["better", "equal", "worse"].index(v)] += 1
    if agg:
        models = sorted(agg, key=lambda m: -(agg[m][0] - agg[m][2]) / max(1, sum(agg[m])))
        fig, ax = plt.subplots(figsize=(6.4, 0.6 + 0.32 * len(models)))
        for i, m in enumerate(models):
            b, e, w = (x / max(1, sum(agg[m])) for x in agg[m])
            ax.barh(i, b, color=GOOD, height=0.62, edgecolor=SURFACE, linewidth=2, label="better than greedy" if i == 0 else None)
            ax.barh(i, e, left=b, color=NEUTRAL, height=0.62, edgecolor=SURFACE, linewidth=2, label="equal" if i == 0 else None)
            ax.barh(i, w, left=b + e, color=CRIT, height=0.62, edgecolor=SURFACE, linewidth=2, label="worse" if i == 0 else None)
        ax.set_yticks(range(len(models)), [_short(m) for m in models])
        ax.invert_yaxis()
        ax.set_xlim(0, 1)
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        ax.legend(ncol=3, loc="lower left", bbox_to_anchor=(0, 1.0))
        ax.set_title("Instances where the model beats, ties or loses to greedy (all constructive runs)", pad=20)
        _save(fig, root, "vs_greedy", out)

    # cost vs gap per model
    pm = defaultdict(lambda: {"cost": [], "gap": []})
    for r in base:
        if r["kind"] == "model" and r.get("mean_gap") is not None:
            pm[r["model"]]["cost"].append(r.get("cost_per_instance") or 0.0)
            pm[r["model"]]["gap"].append(r["mean_gap"])
    if pm and any(sum(v["cost"]) > 0 for v in pm.values()):
        fig, ax = plt.subplots(figsize=(6.4, 4.2))
        for m, v in pm.items():
            x = sum(v["cost"]) / len(v["cost"])
            y = sum(v["gap"]) / len(v["gap"])
            ax.scatter([max(x, 1e-7)], [y], s=48, color=CAT[0], edgecolor=SURFACE, linewidth=1.5, zorder=2)
            ax.annotate(_short(m), (max(x, 1e-7), y), xytext=(5, 3), textcoords="offset points", fontsize=7, color=INK2)
        ax.set_xscale("log")
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        ax.set_xlabel("API cost per instance (USD, log scale)")
        ax.set_ylabel("mean gap over constructive tasks")
        ax.grid(True)
        ax.set_axisbelow(True)
        ax.set_title("Quality vs cost per model")
        _save(fig, root, "cost_vs_gap", out)

    # calibration (pooled steps with an oracle label)
    bins = defaultdict(lambda: [0, 0])
    per_model = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for tdir in glob.glob(os.path.join(root, "*", "*", "results.jsonl")):
        for r in report.read_jsonl(tdir):
            if r["model"].startswith("mock/"):
                continue
            for s in r.get("steps", []) or []:
                if s.get("forced") or not s.get("oracle"):
                    continue
                b = min(9, int(s["p"] * 10))
                hit = 1 if s["chosen"] == s["oracle"] else 0
                bins[b][0] += hit
                bins[b][1] += 1
                per_model[r["model"]][b][0] += hit
                per_model[r["model"]][b][1] += 1
    if bins:
        fig, ax = plt.subplots(figsize=(4.6, 4.2))
        ax.plot([0, 1], [0, 1], color=AXIS, lw=1, ls="--", label="perfect calibration")
        for m, bb in per_model.items():
            xs = [(b + 0.5) / 10 for b in sorted(bb) if bb[b][1] >= 10]
            ys = [bb[b][0] / bb[b][1] for b in sorted(bb) if bb[b][1] >= 10]
            ax.plot(xs, ys, color=GRID, lw=1)
        xs = [(b + 0.5) / 10 for b in sorted(bins)]
        ys = [bins[b][0] / bins[b][1] for b in sorted(bins)]
        ax.plot(xs, ys, color=CAT[0], lw=2, marker="o", ms=4, label="all models (pooled)")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("probability of the chosen option")
        ax.set_ylabel("share matching the optimal solution's step")
        ax.legend(loc="upper left")
        ax.grid(True)
        ax.set_axisbelow(True)
        ax.set_title("Step-level calibration (grey: individual models)")
        _save(fig, root, "calibration", out)

    # size scaling: median model gap vs greedy, per problem, over size labels
    sized = [r for r in cons if r.get("size") in ("small", "medium", "large") and r.get("encoding") == "raw" and r.get("decoding") == "argmax"]
    fams = sorted({r["code"] for r in sized})
    fams = [f for f in fams if len({r["size"] for r in sized if r["code"] == f}) >= 2]
    if fams:
        fig, axes = plt.subplots(1, len(fams), figsize=(3.0 * len(fams), 2.8), squeeze=False)
        for ax, f in zip(axes[0], fams):
            rs = [r for r in sized if r["code"] == f]
            sizes = list(dict.fromkeys(r["size"] for r in rs))
            med, gr = [], []
            for s in sizes:
                g = sorted(r["mean_gap"] for r in rs if r["size"] == s and r["kind"] == "model" and r.get("mean_gap") is not None)
                med.append(g[len(g) // 2] if g else None)
                gg = [r["mean_gap"] for r in rs if r["size"] == s and r["model"] == "classical:greedy"]
                gr.append(gg[0] if gg else None)
            x = range(len(sizes))
            ax.plot(x, med, color=CAT[0], lw=2, marker="o", ms=4, label="models (median)")
            ax.plot(x, gr, color=CAT[1], lw=2, marker="o", ms=4, label="greedy")
            ax.set_xticks(list(x), sizes, rotation=20)
            ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
            ax.set_title(f"{f}", fontsize=9)
            ax.grid(axis="y")
            ax.set_axisbelow(True)
        axes[0][0].legend(loc="upper left")
        axes[0][0].set_ylabel("mean gap")
        fig.suptitle("Gap vs instance size", x=0.01, ha="left", fontweight="bold")
        fig.tight_layout()
        _save(fig, root, "size_scaling", out)
    return out
