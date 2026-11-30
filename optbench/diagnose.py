"""Diagnostics: why a model does well or badly on a problem.

For every constructive task (argmax runs) this module

* replays each model's recorded choices to recover the **position** of the chosen option in the
  list it was shown (positional / constant-answer defaults),
* computes two model-free **default policies**: always the first listed option (for O3 this is
  First-Fit, for O2 it is "always yes"), and always the last one,
* computes model-independent **problem characteristics** on the optimal trajectory:
  - ``myopic_alignment``  share of optimal steps that the greedy (one-step) choice also takes
  - ``options_per_step``  breadth of each decision
  - ``steps_per_instance``
  - ``label_symmetry``    the options are interchangeable symbols (hosts, channels, satellites)
  - ``infeasible_hidden`` the harness filters or refuses infeasible options
  - ``kappa0``            model-free departure cost: mean gap increase when greedy departs from its
                          choice at ONE step and then continues greedily (every alternative)
* computes, per model, the **departure rate** (share of non-forced steps whose choice differs from
  greedy) and ``kappa_model``, the gap above greedy per departure implied by the recorded runs.

Set ``OPTBENCH_KAPPA_ALTS=k`` to sample k alternatives per step instead of all (default 0 = all).
Results are cached per task in ``_diagnostics.json`` and recomputed only when results change.
"""

from __future__ import annotations

import glob
import json
import os
import random
import time

from . import report, runner
from .core import gap

DIAG_VERSION = 2  # bump when the cached _diagnostics.json gains fields
KAPPA_ALTS = int(os.environ.get("OPTBENCH_KAPPA_ALTS", "0"))  # 0 = every alternative (exact)

# Hand-coded structural traits (documented in README): interchangeable option labels, and whether
# the harness hides/refuses infeasible options (so a default answer is always valid).
TRAITS = {
    "O1": {"label_symmetry": False, "infeasible_hidden": False},
    "O2": {"label_symmetry": False, "infeasible_hidden": True},
    "O3": {"label_symmetry": True, "infeasible_hidden": True},
    "O4": {"label_symmetry": False, "infeasible_hidden": True},
    "O5": {"label_symmetry": False, "infeasible_hidden": False},
    "O6": {"label_symmetry": True, "infeasible_hidden": False},
    "O7": {"label_symmetry": False, "infeasible_hidden": True},
    "O8": {"label_symmetry": True, "infeasible_hidden": True},
}


def _policy(problem, inst, pick):
    st = problem.start(inst)
    while not problem.done(inst, st):
        opts = problem.options(inst, st)
        if not opts:
            return None
        st = problem.apply(inst, st, pick(opts).label)
    return problem.objective(inst, st)


def _replay(problem, inst, steps):
    """Positions (index, n_options) of the recorded choices, or None if the replay diverges."""
    st = problem.start(inst)
    out = []
    for s in steps:
        if problem.done(inst, st):
            return None
        opts = problem.options(inst, st)
        labels = [o.label for o in opts]
        if s["chosen"] not in labels:
            return None
        out.append((labels.index(s["chosen"]), len(labels)))
        st = problem.apply(inst, st, s["chosen"])
    return out


def _characteristics(problem, inst, ref):
    """Myopic alignment and decision shape along the optimal trajectory."""
    st = problem.start(inst)
    agree = steps = opts_n = 0
    while not problem.done(inst, st):
        opts = problem.options(inst, st)
        if not opts:
            break
        orc = problem.oracle(inst, st, ref)
        lab = orc if orc in {o.label for o in opts} else problem.greedy_label(inst, st, opts)
        if len(opts) > 1:
            steps += 1
            opts_n += len(opts)
            agree += int(problem.greedy_label(inst, st, opts) == lab)
        st = problem.apply(inst, st, lab)
    return {"steps": steps, "options": opts_n, "agree": agree}


def _finish_greedy(problem, inst, st):
    guard = 0
    while not problem.done(inst, st):
        guard += 1
        if guard > 100000:
            return None
        opts = problem.options(inst, st)
        if not opts:
            return None
        st = problem.apply(inst, st, problem.greedy_label(inst, st, opts))
    return problem.objective(inst, st)


def _departure_cost(problem, inst, best_known, rng, alts=KAPPA_ALTS):
    """Gap increases when greedy departs from its choice at a single step and then continues greedily.

    Returns (deltas, n_infeasible): one delta (fraction, like ``gap``) per feasible departure, over every
    step of the greedy trajectory with at least two options and up to ``alts`` sampled alternatives.
    """
    g_gap = gap(_finish_greedy(problem, inst, problem.start(inst)), best_known, problem.sense)
    if g_gap is None:
        return [], 0
    deltas, infeasible = [], 0
    st = problem.start(inst)
    while not problem.done(inst, st):
        opts = problem.options(inst, st)
        if not opts:
            break
        glab = problem.greedy_label(inst, st, opts)
        others = [o.label for o in opts if o.label != glab]
        if alts and len(others) > alts:
            others = rng.sample(others, alts)
        for lab in others:
            d = gap(_finish_greedy(problem, inst, problem.apply(inst, st, lab)), best_known, problem.sense)
            if d is None:
                infeasible += 1
            else:
                deltas.append(d - g_gap)
        st = problem.apply(inst, st, glab)
    return deltas, infeasible


def _stale(tdir: str) -> bool:
    d = os.path.join(tdir, "_diagnostics.json")
    if not os.path.exists(d):
        return True
    try:
        if json.load(open(d)).get("version") != DIAG_VERSION:
            return True
    except (OSError, ValueError):
        return True
    t = os.path.getmtime(d)
    return any(os.path.getmtime(p) > t for p in glob.glob(os.path.join(tdir, "*", "results.jsonl")))


def diagnose_task(tdir: str, log=print) -> dict | None:
    task = json.load(open(os.path.join(tdir, "_task.json")))
    if task["mode"] != "constructive" or task.get("decoding") != "argmax":
        return None
    root = os.path.dirname(tdir)
    prep = runner.prepare(task, root, log=lambda *_: None)
    prob = prep["problem"]
    insts = {i["id"]: i for i in prep["instances"]}
    refs = prep["refs"]
    out = {"version": DIAG_VERSION, "tag": task["tag"], "code": task["code"], "first_option": {}, "last_option": {},
           "models": {}}
    # default policies and characteristics (model-independent)
    agree = steps = opts_n = 0
    for iid, inst in insts.items():
        out["first_option"][iid] = _policy(prob, inst, lambda o: o[0])
        out["last_option"][iid] = _policy(prob, inst, lambda o: o[-1])
        c = _characteristics(prob, inst, refs[iid])
        agree += c["agree"]
        steps += c["steps"]
        opts_n += c["options"]
    # model-free departure cost (kappa_0)
    rng = random.Random(0)
    deltas, n_inf = [], 0
    for iid, inst in insts.items():
        ds, k = _departure_cost(prob, inst, refs[iid]["best_known"], rng)
        deltas += ds
        n_inf += k
    out["characteristics"] = {
        "myopic_alignment": agree / steps if steps else None,
        "options_per_step": opts_n / steps if steps else None,
        "steps_per_instance": steps / len(insts) if insts else None,
        "kappa0": sum(deltas) / len(deltas) if deltas else None,
        "kappa0_median": sorted(deltas)[len(deltas) // 2] if deltas else None,
        "kappa0_infeasible": n_inf / (len(deltas) + n_inf) if (deltas or n_inf) else None,
        "kappa0_departures": len(deltas) + n_inf,
        "kappa_alts": KAPPA_ALTS,
        **TRAITS.get(task["code"], {}),
    }
    # model positions
    for rpath in glob.glob(os.path.join(tdir, "*", "results.jsonl")):
        recs = [r for r in report.read_jsonl(rpath) if "error" not in r and r.get("steps")]
        if not recs:
            continue
        # departures from greedy and the gap they cost (implied kappa for this model)
        dep = nonforced = 0
        excess_sum, excess_dep = 0.0, 0
        for r in recs:
            ns = [st for st in r["steps"] if not st.get("forced")]
            k = sum(1 for st in ns if st["chosen"] != st["greedy"])
            dep += k
            nonforced += len(ns)
            if r.get("gap") is not None and r.get("greedy_gap") is not None:
                excess_sum += r["gap"] - r["greedy_gap"]
                excess_dep += k
        dep_stats = {"departure_rate": dep / nonforced if nonforced else None, "departures": excess_dep,
                     "excess_gap_sum": excess_sum,
                     "kappa_model": excess_sum / excess_dep if excess_dep else None}
        hist = [0] * 10  # relative position deciles (0 = first listed, 9 = last)
        first = n = 0
        expected = 0.0
        same_as_first_policy = 0
        for r in recs:
            inst = insts.get(r["id"])
            if inst is None:
                continue
            pos = _replay(prob, inst, r["steps"])
            if pos is None:
                continue
            for i, k in pos:
                if k < 2:
                    continue
                n += 1
                first += int(i == 0)
                expected += 1.0 / k
                hist[min(9, int(10 * i / (k - 1)) if k > 1 else 0)] += 1
            same_as_first_policy += int(all(i == 0 for i, k in pos if k >= 2))
        if n:
            out["models"][recs[0]["model"]] = {"first_share": first / n, "steps": n, "expected_first": expected / n,
                                               "position_hist": [h / n for h in hist],
                                               "always_first_instances": same_as_first_policy / len(recs),
                                               **dep_stats}
    with open(os.path.join(tdir, "_diagnostics.json"), "w") as f:
        json.dump(out, f, default=str)
    return out


def run(root: str, force: bool = False, log=print) -> int:
    n = 0
    t0 = time.time()
    for tp in sorted(glob.glob(os.path.join(root, "*", "_task.json"))):
        tdir = os.path.dirname(tp)
        task = json.load(open(tp))
        if task["mode"] != "constructive" or task.get("decoding") != "argmax":
            continue
        if not force and not _stale(tdir):
            continue
        try:
            if diagnose_task(tdir, log):
                n += 1
        except Exception as e:  # diagnostics never block the report
            log(f"  diagnose {os.path.basename(tdir)} failed: {type(e).__name__}: {e}")
    if n:
        log(f"diagnostics updated for {n} task variants ({time.time() - t0:.0f}s)")
    return n


def default_policy_rows(tdir: str, base: dict, refs: list[dict]) -> list[dict]:
    """classical:first_option / classical:last_option rows for report.collect."""
    p = os.path.join(tdir, "_diagnostics.json")
    if not os.path.exists(p):
        return []
    d = json.load(open(p))
    rows = []
    for nm in ("first_option", "last_option"):
        vals = d.get(nm) or {}
        gaps = [gap(vals.get(r["id"]), r["best_known"], r["sense"]) for r in refs if r["id"] in vals]
        ok = [g for g in gaps if g is not None]
        if gaps:
            rows.append({**base, "model": f"classical:{nm}", "kind": "classical", "n": len(gaps),
                         "feasible_rate": len(ok) / len(gaps), "mean_gap": report._mean(ok),
                         "median_gap": report._median(ok), "primary": report._mean(ok), "primary_name": "mean gap"})
    return rows
