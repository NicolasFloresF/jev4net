"""Explanatory figures per strategy, built from the per-decision records (no API calls).

Constructive (one decision per step)
  constructive_error_onset      where along the episode do choices stop matching greedy / the optimum?
  constructive_confidence       is the model less confident on the steps it gets wrong?
  constructive_instance_gaps    is a bad mean driven by a few catastrophic instances?
  constructive_breadth          does step accuracy fall as the number of options grows?

Selection (best of K)
  selection_outcomes            picked the best / a valid but worse / an invalid candidate
  selection_margin              is the best candidate found more often when it is clearly better?
  selection_position            is the choice biased toward a candidate letter (A..E are shuffled)?

Meta (one decision about the instance)
  meta_confusion                what is predicted for each true answer (pooled over models)
  meta_hardness_runtime         O11: predicted level vs. measured solve time
  meta_by_family                O10 / O11: accuracy per MILP family (which problem the instance comes from)
"""

from __future__ import annotations

import glob
import json
import math
import os
from collections import Counter, defaultdict

import matplotlib.pyplot as plt

from . import report
from .plots import (AXIS, CAT, CRIT, GOOD, GRID, INK, INK2, MUTED, NEUTRAL, SCALING_SIZES, SEQ_CMAP, SURFACE,
                    _draw, _matrix, _save, _short, _task_key)
import matplotlib.ticker as mtick


# ----------------------------------------------------------------------------- loading


def _tasks(root):
    for tp in sorted(glob.glob(os.path.join(root, "*", "_task.json"))):
        yield os.path.dirname(tp), json.load(open(tp))


def _label(task):
    lab = f"{task['code']} {task['name'].replace('_', ' ')}"
    size = task.get("size_label")
    if size and size != "default":
        lab += f" ({size})"
    return lab


def _records(root, keep):
    """{problem label: {model: [records]}} for the task variants that pass `keep(task)`."""
    out: dict = defaultdict(dict)
    for tdir, task in _tasks(root):
        if not keep(task):
            continue
        for rp in glob.glob(os.path.join(tdir, "*", "results.jsonl")):
            recs = [r for r in report.read_jsonl(rp) if "error" not in r]
            if recs:
                out[_label(task)][recs[0]["model"]] = recs
    return dict(sorted(out.items(), key=lambda kv: _task_key(kv[0])))


def _constructive(task):
    return (task["mode"] == "constructive" and task.get("encoding") == "raw" and task.get("decoding") == "argmax"
            and task.get("size_label") not in SCALING_SIZES)


def _selection(task):
    return task["mode"] == "selection" and task.get("encoding") == "raw" and task.get("size_label") not in SCALING_SIZES


def _meta(task):
    return task["mode"] == "meta" and not task.get("shots") and task.get("encoding") in ("raw", "features")


def _grid(n, ncol=3, w=3.4, h=2.6):
    ncol = min(ncol, n)
    nrow = math.ceil(n / ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(w * ncol, h * nrow), squeeze=False)
    for k in range(n, nrow * ncol):
        axes[k // ncol][k % ncol].axis("off")
    return fig, [axes[k // ncol][k % ncol] for k in range(n)]


def _pct(ax, axis="y"):
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(mtick.PercentFormatter(1.0))


def _title(fig, text, y=1.02):
    fig.suptitle(text, x=0.01, y=y, ha="left", fontweight="bold", fontsize=10)


# ----------------------------------------------------------------------------- constructive


def constructive_error_onset(root, out, bins=5):
    data = _records(root, _constructive)
    if not data:
        return
    fig, axes = _grid(len(data))
    for ax, (prob, by_model) in zip(axes, data.items()):
        agg = {"oracle": [[0, 0] for _ in range(bins)], "greedy": [[0, 0] for _ in range(bins)]}
        for recs in by_model.values():
            for r in recs:
                steps = r.get("steps") or []
                n = len(steps)
                for i, s in enumerate(steps):
                    if s.get("forced"):
                        continue
                    b = min(bins - 1, int(bins * i / max(1, n)))
                    if s.get("oracle"):
                        agg["oracle"][b][0] += int(s["chosen"] == s["oracle"])
                        agg["oracle"][b][1] += 1
                    agg["greedy"][b][0] += int(s["chosen"] == s["greedy"])
                    agg["greedy"][b][1] += 1
        xs = [(b + 0.5) / bins for b in range(bins)]
        for key, c, lab in (("oracle", CAT[0], "matches the optimal solution"), ("greedy", CAT[1], "matches greedy")):
            pts = [(x, h / t) for x, (h, t) in zip(xs, agg[key]) if t]  # short episodes leave some bins empty
            ax.plot([p[0] for p in pts], [p[1] for p in pts], color=c, lw=2, marker="o", ms=3.5, label=lab)
        ax.set_ylim(0, 1.02)
        ax.set_xlim(0, 1)
        _pct(ax)
        _pct(ax, "x")
        ax.grid(True)
        ax.set_axisbelow(True)
        ax.set_title(prob, fontsize=9)
    axes[0].legend(loc="lower left", fontsize=7)
    for ax in axes:
        ax.set_xlabel("progress through the episode", fontsize=8)
    _title(fig, "Constructive: share of decisions that match the optimal solution / greedy, along the episode "
                "(all models pooled)")
    fig.tight_layout()
    _save(fig, root, "constructive_error_onset", out)


def constructive_confidence(root, out):
    data = _records(root, _constructive)
    rows = []
    for prob, by_model in data.items():
        right, wrong = [], []
        for recs in by_model.values():
            for r in recs:
                for s in r.get("steps") or []:
                    if s.get("forced") or not s.get("oracle"):
                        continue
                    (right if s["chosen"] == s["oracle"] else wrong).append(s["p"])
        if right and wrong:
            rows.append((prob, sum(right) / len(right), sum(wrong) / len(wrong), len(right) / (len(right) + len(wrong))))
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(6.6, 0.8 + 0.42 * len(rows)))
    for i, (prob, pr, pw, acc) in enumerate(rows):
        ax.plot([pw, pr], [i, i], color=AXIS, lw=2, zorder=1)
        ax.scatter([pr], [i], s=46, color=GOOD, zorder=2, edgecolor=SURFACE, linewidth=1.2,
                   label="steps matching the optimum" if i == 0 else None)
        ax.scatter([pw], [i], s=46, color=CRIT, zorder=2, edgecolor=SURFACE, linewidth=1.2,
                   label="steps that differ" if i == 0 else None)
        ax.text(1.01, i, f"{acc:.0%} match", va="center", fontsize=7, color=INK2, transform=ax.get_yaxis_transform())
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    _pct(ax, "x")
    ax.set_xlabel("mean probability the model gave to the option it chose")
    ax.grid(axis="x")
    ax.set_axisbelow(True)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=7)
    ax.set_title("Constructive: is the model less confident when it is wrong? (all models pooled)", pad=22)
    _save(fig, root, "constructive_confidence", out)


def constructive_instance_gaps(root, out):
    data = _records(root, _constructive)
    if not data:
        return
    probs = list(data)
    fig, ax = plt.subplots(figsize=(7.2, 0.9 + 0.45 * len(probs)))
    for i, prob in enumerate(probs):
        gaps = [max(1e-3, r["gap"]) for recs in data[prob].values() for r in recs if r.get("gap") is not None]
        greedy = [max(1e-3, r["greedy_gap"]) for recs in list(data[prob].values())[:1] for r in recs
                  if r.get("greedy_gap") is not None]
        if gaps:
            bp = ax.boxplot([gaps], positions=[i], vert=False, widths=0.5, whis=(5, 95), showfliers=True,
                            patch_artist=True, flierprops={"marker": ".", "markersize": 3, "markerfacecolor": MUTED,
                                                           "markeredgecolor": MUTED})
            for b in bp["boxes"]:
                b.set(facecolor="#cde2fb", edgecolor=CAT[0], linewidth=1)
            for k in ("medians",):
                for m in bp[k]:
                    m.set(color=CAT[0], linewidth=2)
            for k in ("whiskers", "caps"):
                for m in bp[k]:
                    m.set(color=AXIS)
            infeasible = sum(1 for recs in data[prob].values() for r in recs if not r.get("feasible"))
            tot = sum(len(recs) for recs in data[prob].values())
            if infeasible:
                ax.text(1.01, i, f"{infeasible / tot:.0%} infeasible", va="center", fontsize=7, color=CRIT,
                        transform=ax.get_yaxis_transform())
        if greedy:
            g = sorted(greedy)[len(greedy) // 2]
            ax.scatter([g], [i], marker="|", s=220, color=CAT[1], linewidth=2.5, zorder=3,
                       label="greedy (median instance)" if i == 0 else None)
    ax.set_xscale("log")
    ax.set_yticks(range(len(probs)), probs)
    ax.invert_yaxis()
    ax.set_xlabel("per-instance optimality gap (log; 0 shown at 0.1%); box = 25–75%, whiskers = 5–95%")
    ax.grid(axis="x")
    ax.set_axisbelow(True)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=7)
    ax.set_title("Constructive: spread of the gap across instances (all models pooled)", pad=20)
    _save(fig, root, "constructive_instance_gaps", out)


def constructive_breadth(root, out):
    data = _records(root, _constructive)
    edges = [(2, 2), (3, 3), (4, 4), (5, 8), (9, 16), (17, 64), (65, 10_000)]
    hit = [[0, 0] for _ in edges]
    chance = [[0.0, 0] for _ in edges]
    for by_model in data.values():
        for recs in by_model.values():
            for r in recs:
                for s in r.get("steps") or []:
                    if s.get("forced") or not s.get("oracle"):
                        continue
                    k = s["n_opts"]
                    for j, (lo, hi) in enumerate(edges):
                        if lo <= k <= hi:
                            hit[j][0] += int(s["chosen"] == s["oracle"])
                            hit[j][1] += 1
                            chance[j][0] += 1 / k
                            chance[j][1] += 1
    idx = [j for j in range(len(edges)) if hit[j][1] >= 5]
    if len(idx) < 2:
        return
    labels = [f"{edges[j][0]}" if edges[j][0] == edges[j][1] else f"{edges[j][0]}–{edges[j][1] if edges[j][1] < 10_000 else ''}"
              for j in idx]
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    x = range(len(idx))
    ax.plot(x, [hit[j][0] / hit[j][1] for j in idx], color=CAT[0], lw=2, marker="o", ms=4, label="models (pooled)")
    ax.plot(x, [chance[j][0] / chance[j][1] for j in idx], color=MUTED, lw=1.2, ls="--", label="random choice")
    for xi, j in zip(x, idx):
        ax.text(xi, 0.02, f"n={hit[j][1]}", ha="center", fontsize=6.5, color=MUTED)
    ax.set_xticks(list(x), labels)
    ax.set_ylim(0, 1.02)
    _pct(ax)
    ax.set_xlabel("number of options at the decision")
    ax.set_ylabel("share matching the optimal solution")
    ax.grid(True)
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", fontsize=7)
    ax.set_title("Constructive: accuracy vs. breadth of the decision")
    _save(fig, root, "constructive_breadth", out)


# ----------------------------------------------------------------------------- selection


def selection_outcomes(root, out):
    data = _records(root, _selection)
    rows = []
    for prob, by_model in data.items():
        recs = [r for v in by_model.values() for r in v if "skipped" not in r and "hit" in r]
        if not recs:
            continue
        best = sum(1 for r in recs if r["hit"]) / len(recs)
        invalid = sum(1 for r in recs if not r["chosen_feasible"]) / len(recs)
        has_invalid = sum(1 for r in recs if any(v is None for v in r["candidate_objectives"].values())) / len(recs)
        kk = sum(r["k"] for r in recs) / len(recs)
        rows.append((prob, best, 1 - best - invalid, invalid, 1 / kk, has_invalid))
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(7.0, 0.9 + 0.42 * len(rows)))
    for i, (prob, b, v, inv, rnd, hi) in enumerate(rows):
        ax.barh(i, b, color=GOOD, height=0.62, edgecolor=SURFACE, linewidth=2, label="picked the best" if i == 0 else None)
        ax.barh(i, v, left=b, color=NEUTRAL, height=0.62, edgecolor=SURFACE, linewidth=2,
                label="valid but not the best" if i == 0 else None)
        ax.barh(i, inv, left=b + v, color=CRIT, height=0.62, edgecolor=SURFACE, linewidth=2,
                label="invalid (infeasible) plan" if i == 0 else None)
        ax.plot([rnd, rnd], [i - 0.36, i + 0.36], color=INK, lw=1.4, label="random pick of the best" if i == 0 else None)
        if hi:
            ax.text(1.01, i, f"{hi:.0%} of sets contain an invalid plan", va="center", fontsize=6.5, color=INK2,
                    transform=ax.get_yaxis_transform())
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    _pct(ax, "x")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=4, fontsize=7)
    ax.set_title("Selection: what kind of candidate was picked? (all models pooled)", pad=22)
    _save(fig, root, "selection_outcomes", out)


def selection_margin(root, out, nbins=4):
    data = _records(root, _selection)
    pts = []  # (relative margin best vs runner-up, hit, 1/k)
    for by_model in data.values():
        for recs in by_model.values():
            for r in recs:
                if "skipped" in r or "hit" not in r:
                    continue
                vals = sorted(v for v in r["candidate_objectives"].values() if v is not None)
                if r["sense"] == "max":
                    vals = vals[::-1]
                if len(vals) < 2:
                    continue
                m = abs(vals[1] - vals[0]) / max(1e-9, abs(vals[0]))
                pts.append((m, int(r["hit"]), 1 / r["k"]))
    if len(pts) < 2 * nbins:
        return
    pts.sort()
    size = len(pts) / nbins
    bins = [pts[int(i * size):int((i + 1) * size)] for i in range(nbins)]
    xs = range(nbins)
    labs = [f"{b[0][0]:.1%}–{b[-1][0]:.1%}" for b in bins]
    fig, ax = plt.subplots(figsize=(5.8, 3.6))
    ax.plot(xs, [sum(p[1] for p in b) / len(b) for b in bins], color=CAT[0], lw=2, marker="o", ms=4,
            label="models (pooled)")
    ax.plot(xs, [sum(p[2] for p in b) / len(b) for b in bins], color=MUTED, lw=1.2, ls="--", label="random pick")
    ax.set_xticks(list(xs), labs, fontsize=7)
    ax.set_ylim(0, 1.02)
    _pct(ax)
    ax.set_xlabel("how much better the best candidate is than the runner-up (quartiles)")
    ax.set_ylabel("share picking the best")
    ax.grid(True)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", fontsize=7)
    ax.set_title("Selection: is the best plan found more often when it is clearly better?")
    _save(fig, root, "selection_margin", out)


def selection_position(root, out):
    data = _records(root, _selection)
    by_model = defaultdict(Counter)
    for bm in data.values():
        for m, recs in bm.items():
            for r in recs:
                if "chosen" in r and r.get("k", 0) >= 5:
                    by_model[m][r["chosen"]] += 1
    if not by_model:
        return
    letters = ["A", "B", "C", "D", "E"]
    models = sorted(by_model)
    M = []
    for m in models:
        tot = sum(by_model[m][l] for l in letters) or 1
        M.append([by_model[m][l] / tot for l in letters])
    fig, ax = plt.subplots(figsize=(1.6 + 0.9 * len(letters), 0.9 + 0.3 * len(models)))
    _draw(ax, M, models, [f"candidate {l}" for l in letters], lo=0.0, hi=0.6)
    ax.set_title("Selection: share of picks per candidate letter (candidates are shuffled; unbiased = 20% each)")
    _save(fig, root, "selection_position", out)


# ----------------------------------------------------------------------------- meta


def meta_confusion(root, out):
    data = _records(root, _meta)
    if not data:
        return
    fig, axes = _grid(len(data), ncol=3, w=3.6, h=3.3)
    for ax, (prob, by_model) in zip(axes, data.items()):
        recs = [r for v in by_model.values() for r in v if "pred" in r]
        labels = sorted({r["truth"] for r in recs} | {r["pred"] for r in recs},
                        key=lambda s: (not s.isdigit(), int(s) if s.isdigit() else 0, s))
        if len(labels) > 12:  # keep the classes that occur most
            top = [l for l, _ in Counter([r["truth"] for r in recs] + [r["pred"] for r in recs]).most_common(12)]
            labels = [l for l in labels if l in top]
        idx = {l: i for i, l in enumerate(labels)}
        M = [[0] * len(labels) for _ in labels]
        for r in recs:
            if r["truth"] in idx and r["pred"] in idx:
                M[idx[r["truth"]]][idx[r["pred"]]] += 1
        for i, row in enumerate(M):
            tot = sum(row) or 1
            for j, v in enumerate(row):
                t = v / tot
                ax.add_patch(plt.Rectangle((j, i), 0.96, 0.96, color=SEQ_CMAP(t) if v else SURFACE,
                                           ec=GRID if not v else None, lw=0.5))
                if v and len(labels) <= 6:
                    ax.text(j + 0.48, i + 0.48, f"{t:.0%}", ha="center", va="center", fontsize=6.5,
                            color="#ffffff" if t > 0.55 else INK)
        short = [l[:10] for l in labels]
        ax.set_xlim(0, len(labels))
        ax.set_ylim(len(labels), 0)
        ax.set_xticks([j + 0.48 for j in range(len(labels))], short, rotation=45, ha="right", fontsize=6.5)
        ax.set_yticks([i + 0.48 for i in range(len(labels))], short, fontsize=6.5)
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_xlabel("predicted", fontsize=8)
        ax.set_ylabel("true", fontsize=8)
        ax.set_title(prob, fontsize=9)
    _title(fig, "Meta: confusion matrices, row-normalised (all models pooled); one dark column = everyone gives the "
                "same answer")
    fig.tight_layout()
    _save(fig, root, "meta_confusion", out)


def meta_hardness_runtime(root, out):
    data = _records(root, lambda t: _meta(t) and t["name"] == "hardness" and t.get("args", {}).get("question", "ordinal") != "binary")
    pts = [(r["seconds"], r.get("expected_level"), r["model"]) for bm in data.values() for v in bm.values() for r in v
           if r.get("expected_level") is not None and r.get("seconds") is not None]
    if len(pts) < 5:
        return
    fig, ax = plt.subplots(figsize=(5.8, 3.8))
    ax.scatter([max(1e-3, p[0]) for p in pts], [p[1] for p in pts], s=10, color=AXIS, alpha=0.6, label="model × instance")
    # mean predicted level per runtime decade
    dec = defaultdict(list)
    for s, lv, _ in pts:
        dec[math.floor(math.log10(max(1e-3, s)))].append((s, lv))
    xs = sorted(dec)
    ax.plot([10 ** (x + 0.5) for x in xs], [sum(v for _, v in dec[x]) / len(dec[x]) for x in xs], color=CAT[0], lw=2,
            marker="o", ms=4, label="mean prediction per decade")
    rho = report.spearman([p[0] for p in pts], [p[1] for p in pts])
    ax.set_xscale("log")
    ax.set_xlabel("measured time to prove optimality (s, log)")
    ax.set_ylabel("predicted level (probability-weighted)")
    ax.grid(True)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", fontsize=7)
    ax.set_title(f"O11: predicted hardness vs. measured runtime (Spearman ρ = {rho:+.2f})" if rho is not None
                 else "O11: predicted hardness vs. measured runtime")
    _save(fig, root, "meta_hardness_runtime", out)


def meta_by_family(root, out):
    data = _records(root, lambda t: _meta(t) and t["name"] in ("solver_selection", "hardness"))
    rows = []
    for prob, bm in data.items():
        for m, recs in bm.items():
            fam = defaultdict(list)
            for r in recs:
                if r.get("family") and "correct" in r:
                    fam[r["family"]].append(1.0 if r["correct"] else 0.0)
            for f, v in fam.items():
                rows.append({"code": f, "task": prob, "size": "default", "model": m, "kind": "model",
                             "acc": sum(v) / len(v), "_prob": prob})
    probs = sorted({r["_prob"] for r in rows}, key=_task_key)
    if not probs:
        return
    fams = sorted({r["code"] for r in rows}, key=lambda s: _task_key(s + " x"))
    models = sorted({r["model"] for r in rows})
    fig, axes = plt.subplots(1, len(probs), figsize=(1.8 + 0.75 * len(fams) * len(probs), 1.1 + 0.3 * len(models)),
                             squeeze=False, gridspec_kw={"wspace": 0.05})
    for k, (ax, p) in enumerate(zip(axes[0], probs)):
        rs = [r for r in rows if r["_prob"] == p]
        M = [[None] * len(fams) for _ in models]
        for r in rs:
            M[models.index(r["model"])][fams.index(r["code"])] = r["acc"]
        _draw(ax, M, models, [f"from {f}" for f in fams], labels_y=(k == 0))
        ax.set_title(p, fontsize=9)
    _title(fig, "Meta: accuracy by the problem family the MILP instance comes from", y=1.04)
    _save(fig, root, "meta_by_family", out)


def all_mode_figures(root, out):
    for fn in (constructive_error_onset, constructive_confidence, constructive_instance_gaps, constructive_breadth,
               selection_outcomes, selection_margin, selection_position,
               meta_confusion, meta_hardness_runtime, meta_by_family):
        try:
            fn(root, out)
        except Exception as e:  # one figure never blocks the others
            print(f"  figure {fn.__name__} failed: {type(e).__name__}: {e}")
