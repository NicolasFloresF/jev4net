"""Reference solutions (exact MILP + classical baselines), computed once per instance and cached.

The cache key is a hash of the instance content, so changing generator arguments never reuses a
stale reference. ``best_known`` is the best *achievable* value among the exact solve and the
baselines: when the MILP hits its time limit a heuristic can be better, and gaps are measured
against the best known solution (``optimal`` records whether it is proven optimal).
"""

from __future__ import annotations

import hashlib
import json
import os

from .topo import DATA_DIR

REF_DIR = os.environ.get("OPTBENCH_REF_DIR", os.path.join(DATA_DIR, "cache", "refs"))
NOT_ACHIEVABLE = {"lp_bound", "lower_bound", "random", "random_feasible_rate", "ffd_offline_bound"}


def inst_hash(inst: dict) -> str:
    return hashlib.sha1(json.dumps(inst, sort_keys=True, default=str).encode()).hexdigest()[:12]


def reference_for(problem, inst: dict, time_limit_s: float = 120.0, beams: tuple[int, ...] = (3,),
                  refresh: bool = False) -> dict:
    path = os.path.join(REF_DIR, problem.name, f"{inst['id']}-{inst_hash(inst)}.json")
    if not refresh and os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    ex = problem.exact(inst, time_limit_s)
    bl = problem.baselines(inst, beams) if hasattr(problem, "baselines") else {}
    vals = [ex.get("value")] + [v for k, v in bl.items() if k not in NOT_ACHIEVABLE and isinstance(v, (int, float))]
    vals = [v for v in vals if v is not None]
    best = None
    if vals:
        best = min(vals) if problem.sense == "min" else max(vals)
    ref = {"exact": ex, "baselines": bl, "best_known": best,
           "optimal": ex.get("status") == "optimal" and best is not None and abs(best - ex["value"]) <= 1e-6 * max(1, abs(best)),
           "instance_hash": inst_hash(inst)}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(ref, f, default=str)
    return ref
