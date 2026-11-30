"""Aggregate run records into tables (CSV + Markdown) and a JSON summary.

One row per (task tag, model) plus rows for the classical references of each task
(``classical:<name>``), so every model is positioned against established practice.
"""

from __future__ import annotations

import glob
import json
import math
import os
import statistics as st
from collections import Counter, defaultdict

from .core import gap


def read_jsonl(path):
    """Records of a JSONL file, skipping a line still being written by a running sweep."""
    out = []
    with open(path) as f:
        for l in f:
            try:
                out.append(json.loads(l))
            except json.JSONDecodeError:
                continue
    return out


def _mean(xs):
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return sum(xs) / len(xs) if xs else None


def _median(xs):
    xs = [x for x in xs if x is not None]
    return st.median(xs) if xs else None


def ece(probs, hits, bins=10):
    if not probs:
        return None
    tot, err = len(probs), 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        idx = [i for i, p in enumerate(probs) if lo <= p < hi or (b == bins - 1 and p == 1.0)]
        if idx:
            err += len(idx) / tot * abs(sum(probs[i] for i in idx) / len(idx) - sum(hits[i] for i in idx) / len(idx))
    return err


def auroc(scores, labels):
    pos = [s for s, l in zip(scores, labels) if l]
    neg = [s for s, l in zip(scores, labels) if not l]
    if not pos or not neg:
        return None
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def macro_f1(pred, truth):
    labels = set(truth) | set(pred)
    fs = []
    for l in labels:
        tp = sum(1 for p, t in zip(pred, truth) if p == l and t == l)
        fp = sum(1 for p, t in zip(pred, truth) if p == l and t != l)
        fn = sum(1 for p, t in zip(pred, truth) if p != l and t == l)
        if tp + fp + fn:
            fs.append(2 * tp / (2 * tp + fp + fn))
    return sum(fs) / len(fs) if fs else None


def qwk(pred, truth):
    try:
        p = [int(x) for x in pred]
        t = [int(x) for x in truth]
    except ValueError:
        return None
    k = max(p + t) + 1
    if k < 2:
        return None
    O = [[0] * k for _ in range(k)]
    for a, b in zip(t, p):
        O[a][b] += 1
    n = len(t)
    ht, hp = Counter(t), Counter(p)
    num = den = 0.0
    for i in range(k):
        for j in range(k):
            w = (i - j) ** 2 / (k - 1) ** 2
            num += w * O[i][j]
            den += w * ht[i] * hp[j] / n
    return 1 - num / den if den else None


def spearman(x, y):
    if len(x) < 3:
        return None

    def rank(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2
            i = j + 1
        return r

    rx, ry = rank(x), rank(y)
    mx, my = _mean(rx), _mean(ry)
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    vx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    vy = math.sqrt(sum((b - my) ** 2 for b in ry))
    return cov / (vx * vy) if vx and vy else None


# ----------------------------------------------------------------------------- per-mode summaries


def summarise_constructive(recs):
    ok = [r for r in recs if "error" not in r]
    steps = [s for r in ok for s in r.get("steps", []) if not s.get("forced")]
    with_orc = [s for s in steps if s.get("oracle")]
    tal = [r["tally"] for r in ok]
    vs = Counter(r.get("vs_greedy") for r in ok if r.get("vs_greedy"))
    nv = sum(vs.values()) or 1
    feas = [r for r in ok if r.get("feasible")]
    gaps = [r["gap"] for r in feas if r.get("gap") is not None]
    return {
        "n": len(ok), "errors": len(recs) - len(ok) + sum(t.get("errors", 0) > 0 for t in tal),
        "feasible_rate": len(feas) / len(ok) if ok else None,
        "mean_gap": _mean(gaps), "median_gap": _median(gaps),
        "optimal_rate": (sum(1 for g in gaps if g <= 1e-6) / len(ok)) if ok else None,
        "greedy_gap": _mean([r.get("greedy_gap") for r in ok]),
        "better_than_greedy": vs["better"] / nv, "equal_to_greedy": vs["equal"] / nv, "worse_than_greedy": vs["worse"] / nv,
        "agree_greedy": _mean([1.0 if s["chosen"] == s["greedy"] else 0.0 for s in steps]),
        "agree_oracle": _mean([1.0 if s["chosen"] == s["oracle"] else 0.0 for s in with_orc]),
        "mean_p_chosen": _mean([s["p"] for s in steps]),
        "ece_vs_oracle": ece([s["p"] for s in with_orc], [1.0 if s["chosen"] == s["oracle"] else 0.0 for s in with_orc]),
        "mean_entropy": _mean([s["entropy"] for s in steps]),
        "violations": _mean([r.get("violations", 0) for r in feas]),
        "calls_per_instance": _mean([t["calls"] for t in tal]),
        "cost_per_instance": _mean([t["cost"] for t in tal]), "total_cost": sum(t["cost"] for t in tal),
        "latency_per_call_s": (sum(t["latency_s"] for t in tal) / max(1, sum(t["calls"] - t["cached"] for t in tal))),
        "max_request_bytes": max([t["max_request_bytes"] for t in tal], default=0),
        "requests_over_32kb": sum(t["over_32kb"] for t in tal),
        "primary": _mean(gaps), "primary_name": "mean gap",
    }


def summarise_selection(recs):
    ok = [r for r in recs if "error" not in r and "skipped" not in r]
    tal = [r["tally"] for r in ok]
    return {
        "n": len(ok), "errors": len(recs) - len(ok),
        "hit_rate": _mean([1.0 if r["hit"] else 0.0 for r in ok]),
        "valid_choice_rate": _mean([1.0 if r["chosen_feasible"] else 0.0 for r in ok]),
        "mean_regret": _mean([r["regret"] for r in ok if r.get("regret") is not None]),
        "random_regret": _mean([r["random_expected_regret"] for r in ok]),
        "mean_gap": _mean([r.get("gap_to_opt") for r in ok]),
        "mean_p_chosen": _mean([r["p_chosen"] for r in ok]),
        "ece": ece([r["p_chosen"] for r in ok], [1.0 if r["hit"] else 0.0 for r in ok]),
        "mean_k": _mean([r["k"] for r in ok]),
        "cost_per_instance": _mean([t["cost"] for t in tal]), "total_cost": sum(t["cost"] for t in tal),
        "max_request_bytes": max([t["max_request_bytes"] for t in tal], default=0),
        "requests_over_32kb": sum(t["over_32kb"] for t in tal),
        "primary": _mean([1.0 if r["hit"] else 0.0 for r in ok]), "primary_name": "hit rate",
    }


def _meta_core(pred, truth, extra, dists=None):
    out = {"n": len(truth), "accuracy": _mean([1.0 if p == t else 0.0 for p, t in zip(pred, truth)]),
           "macro_f1": macro_f1(pred, truth)}
    # balanced accuracy (mean recall over the true classes): always answering the majority class
    # scores 1/#classes, so skewed label sets (O11 binary, ASlib) cannot look good by default
    rec = [_mean([1.0 if p == t else 0.0 for p, t in zip(pred, truth) if t == c]) for c in sorted(set(truth))]
    out["balanced_accuracy"] = _mean(rec)
    # a constant answer scores exactly 1/#classes in balanced accuracy; how often does the model
    # give its single most frequent answer? (100% = the same answer for every instance)
    out["n_classes"] = len(set(truth))
    out["chance_balanced"] = 1 / len(set(truth)) if truth else None
    out["top_answer_share"] = (max(Counter(pred).values()) / len(pred)) if pred else None
    out["distinct_answers"] = len(set(pred))
    if set(truth) <= {"true", "false"} and dists:
        p = [d.get("true", 0.0) for d in dists]
        y = [1.0 if t == "true" else 0.0 for t in truth]
        out["auroc"] = auroc(p, y)
        out["brier"] = _mean([(a - b) ** 2 for a, b in zip(p, y)])
        out["logloss"] = _mean([-math.log(max(1e-6, a if b else 1 - a)) for a, b in zip(p, y)])
        out["ece"] = ece([max(a, 1 - a) for a in p], [1.0 if (a >= 0.5) == bool(b) else 0.0 for a, b in zip(p, y)])
    elif dists:
        out["logloss"] = _mean([-math.log(max(1e-6, d.get(t, 0.0))) for d, t in zip(dists, truth)])
        out["ece"] = ece([max(d.values()) for d in dists], [1.0 if max(d, key=d.get) == t else 0.0 for d, t in zip(dists, truth)])
    if extra and "par10" in extra[0]:
        par = [e["par10"] for e in extra]
        m = _mean([pp[p] for pp, p in zip(par, pred)])
        vbs = _mean([min(pp.values()) for pp in par])
        out["par10"] = m
        out["par10_vbs"] = vbs
    if all(t.isdigit() for t in truth):
        out["mae_levels"] = _mean([abs(int(p) - int(t)) for p, t in zip(pred, truth)])
        out["qwk"] = qwk(pred, truth)
        if dists:
            out["spearman"] = spearman([sum(int(k) * v for k, v in d.items()) for d in dists], [int(t) for t in truth])
    return out


def summarise_meta(recs):
    ok = [r for r in recs if "error" not in r]
    tal = [r["tally"] for r in ok]
    out = _meta_core([r["pred"] for r in ok], [r["truth"] for r in ok], [r for r in ok], [r["dist"] for r in ok])
    out.update({"errors": len(recs) - len(ok), "cost_per_instance": _mean([t["cost"] for t in tal]),
                "total_cost": sum(t["cost"] for t in tal),
                "max_request_bytes": max([t["max_request_bytes"] for t in tal], default=0),
                "requests_over_32kb": sum(t["over_32kb"] for t in tal)})
    return out


def _closed_gap(rows):
    """Fill closed_gap = (PAR10_sbs - PAR10_x) / (PAR10_sbs - PAR10_vbs) when an SBS row exists."""
    sbs = next((r for r in rows if r["model"] == "classical:sbs"), None)
    if not sbs or sbs.get("par10") is None:
        return
    for r in rows:
        if r.get("par10") is not None and r.get("par10_vbs") is not None:
            den = sbs["par10"] - r["par10_vbs"]
            r["closed_gap"] = (sbs["par10"] - r["par10"]) / den if den > 0 else None
            r["primary"], r["primary_name"] = r["closed_gap"], "closed SBS-VBS gap"


# ----------------------------------------------------------------------------- collection


def collect(root: str) -> list[dict]:
    rows = []
    for tdir in sorted(glob.glob(os.path.join(root, "*"))):
        tpath = os.path.join(tdir, "_task.json")
        if not os.path.exists(tpath):
            continue
        task = json.load(open(tpath))
        mode, tag = task["mode"], task["tag"]
        base = {"tag": tag, "code": task["code"], "task": task["name"], "mode": mode, "encoding": task.get("encoding"),
                "decoding": task.get("decoding"), "shots": task.get("shots", 0), "k": task.get("k"),
                "size": task.get("size_label") or "default"}
        trows = []
        done_ids: set = set()
        for rpath in sorted(glob.glob(os.path.join(tdir, "*", "results.jsonl"))):
            recs = {}
            for r in read_jsonl(rpath):
                recs[r["id"]] = r if r["id"] not in recs or "error" in recs[r["id"]] else recs[r["id"]]
            recs = list(recs.values())
            if not recs:
                continue
            model = recs[0]["model"]
            done_ids.update(r["id"] for r in recs if "error" not in r)
            summ = {"constructive": summarise_constructive, "selection": summarise_selection, "meta": summarise_meta}[mode](recs)
            trows.append({**base, "model": model, "kind": "model", "style": recs[0].get("style"), **summ})
        # classical references
        ref_path = os.path.join(tdir, "_reference.jsonl")
        if mode == "constructive" and os.path.exists(ref_path):
            refs = read_jsonl(ref_path)
            if done_ids:  # partial sweep: baselines on the instances the models have reached so far
                refs = [r for r in refs if r["id"] in done_ids] or refs
            names = sorted({k for r in refs for k, v in r["baselines"].items() if isinstance(v, (int, float))} - {"random_feasible_rate", "lp_bound", "lower_bound"})
            for nm in names + ["exact"]:
                gaps = []
                for r in refs:
                    v = r["exact"].get("value") if nm == "exact" else r["baselines"].get(nm)
                    gaps.append(gap(v, r["best_known"], r["sense"]))
                ok = [g for g in gaps if g is not None]
                trows.append({**base, "model": f"classical:{nm}", "kind": "classical", "n": len(refs),
                              "feasible_rate": len(ok) / len(refs) if refs else None, "mean_gap": _mean(ok),
                              "median_gap": _median(ok), "optimal_rate": sum(1 for g in ok if g <= 1e-6) / len(refs) if refs else None,
                              "primary": _mean(ok), "primary_name": "mean gap",
                              "proven_optimal_refs": sum(1 for r in refs if r["optimal"]) / len(refs) if refs else None})
            from .diagnose import default_policy_rows

            trows += default_policy_rows(tdir, base, refs)
        cpath = os.path.join(tdir, "_classical.json")
        if mode == "meta" and os.path.exists(cpath):
            c = json.load(open(cpath))
            for nm, pred in c["predictions"].items():
                if len(pred) != len(c["truth"]):
                    continue
                trows.append({**base, "model": f"classical:{nm}", "kind": "classical",
                              **_meta_core(pred, c["truth"], c["extra"]), "primary_name": "accuracy"})
                trows[-1]["primary"] = trows[-1]["accuracy"]
            ex = c.get("extra") or []
            if ex and "par10" in ex[0]:
                vbs = [min(e["par10"].values()) for e in ex]
                trows.append({**base, "model": "classical:vbs", "kind": "classical", "n": len(ex), "accuracy": 1.0,
                              "par10": _mean(vbs), "par10_vbs": _mean(vbs)})
        for r in trows:
            if r.get("primary") is None and "accuracy" in r:
                r["primary"], r["primary_name"] = r["accuracy"], "accuracy"
        _closed_gap(trows)
        rows += trows
    return rows


def _fmt(v):
    if v is None:
        return "–"
    if isinstance(v, float):
        if abs(v) >= 100:
            return f"{v:.0f}"
        return f"{v:.3f}"
    return str(v)


def write(root: str, rows: list[dict] | None = None) -> dict:
    rows = rows if rows is not None else collect(root)
    os.makedirs(root, exist_ok=True)
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    import csv

    with open(os.path.join(root, "report.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    cols = {
        "constructive": ["model", "n", "feasible_rate", "mean_gap", "median_gap", "optimal_rate", "better_than_greedy",
                         "worse_than_greedy", "agree_greedy", "agree_oracle", "mean_p_chosen", "ece_vs_oracle",
                         "violations", "calls_per_instance", "cost_per_instance", "requests_over_32kb"],
        "selection": ["model", "n", "hit_rate", "valid_choice_rate", "mean_regret", "random_regret", "mean_gap",
                      "mean_p_chosen", "ece", "cost_per_instance", "requests_over_32kb"],
        "meta": ["model", "n", "accuracy", "balanced_accuracy", "macro_f1", "auroc", "brier", "logloss", "ece", "par10", "closed_gap",
                 "mae_levels", "qwk", "spearman", "cost_per_instance", "requests_over_32kb"],
    }
    lines = ["# optbench report", "", "Gaps are relative to the best known solution (proven optimal unless the "
             "`classical:exact` row has a positive gap). `classical:*` rows are the references for each task.", ""]
    by_tag = defaultdict(list)
    for r in rows:
        by_tag[r["tag"]].append(r)
    for tag, rs in by_tag.items():
        mode = rs[0]["mode"]
        lines += [f"## {tag}", ""]
        c = cols[mode]
        lines.append("| " + " | ".join(c) + " |")
        lines.append("|" + "---|" * len(c))
        rs = sorted(rs, key=lambda r: (r["kind"] != "classical", r["model"]))
        for r in rs:
            lines.append("| " + " | ".join(_fmt(r.get(k)) for k in c) + " |")
        lines.append("")
    with open(os.path.join(root, "report.md"), "w") as f:
        f.write("\n".join(lines))
    summary = {"tasks": len(by_tag), "rows": len(rows),
               "total_cost_usd": sum(r.get("total_cost") or 0 for r in rows)}
    with open(os.path.join(root, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    return summary
