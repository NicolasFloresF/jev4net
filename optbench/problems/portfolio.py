"""O10 — Solver selection and O11 — instance hardness, on the benchmark's own network MILPs.

The pool is built from the exact formulations of O1-O9 at several sizes (plus any MPS directory
you add, e.g. SNDlib-MIPs or Distributional MIPLIB). ``optbench label`` solves every instance with
each backend of the portfolio (HiGHS, CBC, SCIP, CP-SAT via OR-Tools; one thread, fixed time
limit) and records runtimes; PAR10 counts an unsolved run as 10x the time limit.

* **O10 solver_selection** (choice): which backend proves optimality fastest? Metrics: accuracy,
  PAR10, and the fraction of the single-best-solver (SBS) -> virtual-best-solver (VBS) gap closed.
  Classical baselines: SBS, per-solver random-forest runtime regression (the ASlib standard), random.
* **O11 hardness** (score, 5 levels; or noul with ``question: binary``): how long will the
  reference solver (SCIP) take? Baselines: majority level, a size rule on log(non-zeros) fitted on
  the pool, random forest.
* **O10-aslib**: the same selection question on an ASlib scenario (default MIP-2016), a
  cross-domain control with published labels.

Runtimes depend on the machine: label on the machine whose results you report, and keep the
labels file with the paper's artefacts.
"""

from __future__ import annotations

import json
import math
import os
import random
import time

from .. import milp
from ..client import choice, noul, score
from ..core import MetaProblem
from ..topo import DATA_DIR

POOL_DIR = os.path.join(DATA_DIR, "portfolio")
LABELS = os.path.join(POOL_DIR, "labels.jsonl")

SOLVER_TEXT = {
    "HIGHS": "HiGHS (open-source; dual simplex, branch-and-cut, strong presolve)",
    "CBC": "COIN-OR CBC (open-source; classic branch-and-cut with Clp)",
    "SCIP": "SCIP (open-source; constraint-integer programming, extensive cutting planes and heuristics)",
    "SAT": "CP-SAT (OR-Tools; lazy clause generation SAT-based search; integer models, scales continuous ones)",
}

# family -> list of generator-argument dicts (sizes), instances per setting
DEFAULT_GRID = {
    "O1": [{"n_demands": 10, "max_nodes": 20}, {"n_demands": 30, "max_nodes": 30}, {"n_demands": 60, "max_nodes": 40}],
    "O2": [{"max_nodes": 12}, {"max_nodes": 18}],
    "O3": [{"n_vms": 20}, {"n_vms": 40}, {"n_vms": 70}],
    "O4": [{"n_chains": 3}, {"n_chains": 6}, {"n_chains": 9, "max_nodes": 30}],
    "O5": [{"k": 3, "max_nodes": 30}, {"k": 5, "max_nodes": 74, "min_nodes": 40}, {"k": 4, "objective": "max", "max_nodes": 50}],
    "O6": [{"n_aps": 15}, {"n_aps": 25}, {"band": "5ghz", "n_aps": 20}],
    "O7": [{"n_tasks": 40}, {"n_tasks": 100}, {"n_tasks": 200}],
    "O8": [{"n_users": 4, "n_epochs": 10}, {"n_users": 8, "n_epochs": 15}],
    "O9": [{"max_nodes": 11}, {"max_nodes": 16}],
}


def _family_problem(code: str, args: dict):
    from . import REGISTRY

    cls = {p.code: p for p in REGISTRY.values()}[code]
    return cls(**args)


def build_pool(grid: dict | None = None, per_setting: int = 3, seed: int = 0, mps_dirs: list[str] | None = None,
               out_dir: str = POOL_DIR) -> list[dict]:
    """Generate MILPs, write them as MPS and compute static features. Returns the index."""
    grid = grid or DEFAULT_GRID
    os.makedirs(os.path.join(out_dir, "mps"), exist_ok=True)
    index_path = os.path.join(out_dir, "index.jsonl")
    done = set()
    if os.path.exists(index_path):
        done = {json.loads(l)["id"] for l in open(index_path)}
    index = [json.loads(l) for l in open(index_path)] if os.path.exists(index_path) else []
    with open(index_path, "a") as fidx:
        for fam, settings in grid.items():
            for k, args in enumerate(settings):
                prob = _family_problem(fam, args)
                for inst in prob.instances(per_setting, seed + 31 * k):
                    iid = f"{inst['id']}-g{k}"
                    if iid in done:
                        continue
                    built = prob.build_milp(inst)
                    if built is None:
                        continue
                    s, _ = built
                    proto = milp.to_proto(s)
                    path = os.path.join(out_dir, "mps", f"{iid}.mps")
                    milp.write_mps(s, path)
                    feats = milp.proto_features(proto)
                    row = {"id": iid, "family": fam, "family_title": prob.title, "setting": args,
                           "mps": os.path.relpath(path, DATA_DIR),
                           "features": feats}
                    fidx.write(json.dumps(row) + "\n")
                    fidx.flush()
                    index.append(row)
        for d in mps_dirs or []:
            for fn in sorted(os.listdir(d)):
                if not fn.endswith(".mps"):
                    continue
                iid = f"mps-{os.path.basename(d.rstrip('/'))}-{fn[:-4]}"
                if iid in done:
                    continue
                proto = milp.proto_from_mps(os.path.join(d, fn))
                row = {"id": iid, "family": f"mps:{os.path.basename(d.rstrip('/'))}", "family_title": "external MPS",
                       "setting": {}, "mps": os.path.join(d, fn), "features": milp.proto_features(proto)}
                fidx.write(json.dumps(row) + "\n")
                index.append(row)
    return index


def label_pool(time_limit_s: float = 60.0, backends: list[str] | None = None, out_dir: str = POOL_DIR,
               labels_path: str | None = None, progress=print) -> list[dict]:
    backends = backends or milp.PORTFOLIO
    labels_path = labels_path or os.path.join(out_dir, "labels.jsonl")
    index = [json.loads(l) for l in open(os.path.join(out_dir, "index.jsonl"))]
    have = {}
    if os.path.exists(labels_path):
        for l in open(labels_path):
            r = json.loads(l)
            have[r["id"]] = r
    with open(labels_path, "a") as fl:
        for k, row in enumerate(index):
            old = have.get(row["id"], {})
            prev = old.get("runs", {}) if old.get("time_limit_s") == time_limit_s else {}  # never mix limits
            todo = [b for b in backends if b not in prev]
            if not todo:
                continue
            mps = row["mps"] if os.path.isabs(row["mps"]) else os.path.join(DATA_DIR, row["mps"])
            proto = milp.proto_from_mps(mps)
            runs = dict(prev)
            for b in todo:
                t0 = time.perf_counter()
                r = milp.solve_proto(proto, b, time_limit_s)
                runs[b] = {"status": r.status, "seconds": round(r.seconds or (time.perf_counter() - t0), 4),
                           "value": r.value}
            out = {**row, "time_limit_s": time_limit_s, "runs": runs}
            fl.write(json.dumps(out) + "\n")
            fl.flush()
            have[row["id"]] = out
            progress(f"[{k + 1}/{len(index)}] {row['id']}: " +
                     ", ".join(f"{b} {runs[b]['status'][:4]} {runs[b]['seconds']:.2f}s" for b in backends))
    return list(have.values())


def load_labels(path: str | None = None) -> list[dict]:
    path = path or LABELS
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} missing - run `python -m optbench label` first")
    rows = {}
    for l in open(path):
        r = json.loads(l)
        rows[r["id"]] = r  # last write wins (resumed runs)
    return list(rows.values())


def par10(run: dict, cutoff: float) -> float:
    return run["seconds"] if run["status"] == "optimal" and run["seconds"] <= cutoff else 10 * cutoff


def _numeric(feats: dict) -> dict:
    return {k: v for k, v in feats.items() if isinstance(v, (int, float))}


def _fmt(feats: dict) -> dict:
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in feats.items()}


def _split(rows, seed, pool_frac=0.4):
    rng = random.Random(seed)
    rows = sorted(rows, key=lambda r: r["id"])
    rng.shuffle(rows)
    k = max(2, int(len(rows) * pool_frac))
    return rows[k:], rows[:k]


def _rf_features(rows, keys):
    return [[float(_numeric(r["features"]).get(k, 0.0)) for k in keys] for r in rows]


# ----------------------------------------------------------------------------- O10


class SolverSelection(MetaProblem):
    code = "O10"
    name = "solver_selection"
    title = "MILP solver selection"

    @property
    def backends(self):
        return self.args.get("backends", milp.PORTFOLIO)

    def items(self, n, seed):
        rows = load_labels(self.args.get("labels"))
        rows = [r for r in rows if all(b in r["runs"] for b in self.backends)]
        rows = [r for r in rows if any(r["runs"][b]["status"] == "optimal" for b in self.backends)]
        for r in rows:
            c = r["time_limit_s"]
            r["par10"] = {b: par10(r["runs"][b], c) for b in self.backends}
            r["best"] = min(self.backends, key=lambda b: r["par10"][b])
        test, pool = _split(rows, seed)
        return test[:n], pool

    def _inst(self, r, encoding):
        f = _fmt({k: v for k, v in r["features"].items() if k != "lp_status"})
        if encoding == "described":
            return {"problem_family": r["family_title"], "generator_setting": r["setting"], "features": f}
        return {"features": f}

    def encode(self, item, encoding, shots):
        state = {"goal": "Choose the MILP solver that will prove this instance optimal fastest (single thread, "
                         f"{item['time_limit_s']:g} s limit).",
                 "instance": self._inst(item, encoding)}
        if shots:
            state["solved_examples"] = [{**self._inst(s, encoding), "fastest_solver": s["best"]} for s in shots]
        q = choice("Which solver will prove this instance optimal fastest?", {b: SOLVER_TEXT.get(b, b) for b in self.backends})
        return state, q

    def truth(self, item):
        return item["best"]

    def extra(self, item, pred, dist):
        return {"par10_pred": item["par10"][pred], "par10_vbs": item["par10"][item["best"]], "par10": item["par10"],
                "family": item["family"]}

    def classical(self, test, pool):
        sbs = min(self.backends, key=lambda b: sum(r["par10"][b] for r in pool))
        out = {"sbs": [sbs] * len(test)}
        try:
            import numpy as np
            from sklearn.ensemble import RandomForestRegressor

            keys = sorted({k for r in pool for k in _numeric(r["features"])})
            X, Xt = _rf_features(pool, keys), _rf_features(test, keys)
            preds = {}
            for b in self.backends:
                y = [math.log10(max(1e-3, r["par10"][b])) for r in pool]
                rf = RandomForestRegressor(n_estimators=200, random_state=0).fit(X, y)
                preds[b] = rf.predict(Xt)
            out["rf_regression"] = [min(self.backends, key=lambda b: preds[b][i]) for i in range(len(test))]
        except Exception:  # pragma: no cover
            pass
        rng = random.Random(0)
        out["random"] = [rng.choice(self.backends) for _ in test]
        return out


# ----------------------------------------------------------------------------- O11


class Hardness(MetaProblem):
    code = "O11"
    name = "hardness"
    title = "MILP instance hardness"

    @property
    def solver(self):
        return self.args.get("solver", "SCIP")

    def levels(self, cutoff):
        cuts = [c for c in (0.1, 1.0, 10.0) if c < cutoff]
        names, lo = [], 0.0
        for c in cuts:
            names.append(f"proved optimal in {lo:g} to {c:g} s" if lo else f"proved optimal in under {c:g} s")
            lo = c
        names.append(f"proved optimal in {lo:g} s to {cutoff:g} s")
        names.append(f"not proved optimal within {cutoff:g} s")
        return cuts, names

    def level_of(self, run, cutoff):
        cuts, names = self.levels(cutoff)
        if run["status"] != "optimal":
            return len(names) - 1
        for i, c in enumerate(cuts):
            if run["seconds"] < c:
                return i
        return len(cuts)

    def items(self, n, seed):
        rows = [r for r in load_labels(self.args.get("labels")) if self.solver in r["runs"]]
        for r in rows:
            r["level"] = self.level_of(r["runs"][self.solver], r["time_limit_s"])
        test, pool = _split(rows, seed)
        return test[:n], pool

    @property
    def binary(self):
        return self.args.get("question", "ordinal") == "binary"

    def encode(self, item, encoding, shots):
        cutoff = item["time_limit_s"]
        inst = SolverSelection._inst(self, item, encoding)
        state = {"goal": f"Predict how long {SOLVER_TEXT.get(self.solver, self.solver).split(' (')[0]} (single thread) "
                         f"needs to prove this MILP optimal, with a {cutoff:g} s limit.",
                 "instance": inst}
        _, names = self.levels(cutoff)
        if shots:
            state["solved_examples"] = [{**SolverSelection._inst(self, s, encoding),
                                         "outcome": (("solved" if s["level"] < len(names) - 1 else "not solved")
                                                     if self.binary else names[s["level"]])} for s in shots]
        if self.binary:
            return state, noul(f"Will it be proved optimal within {cutoff:g} s?",
                               true="Yes, optimality is proved within the limit.", false="No, the limit is reached first.")
        return state, score("How long will it take?", names)

    def truth(self, item):
        _, names = self.levels(item["time_limit_s"])
        if self.binary:
            return "true" if item["level"] < len(names) - 1 else "false"
        return str(item["level"])

    def extra(self, item, pred, dist):
        out = {"family": item["family"], "seconds": item["runs"][self.solver]["seconds"]}
        if not self.binary:
            out["expected_level"] = round(sum(int(k) * v for k, v in dist.items()), 4)
        return out

    def classical(self, test, pool):
        truth_pool = [self.truth(r) for r in pool]
        maj = max(set(truth_pool), key=truth_pool.count)
        out = {"majority": [maj] * len(test)}
        # size rule: thresholds on log10(non-zeros) fitted by matching the pool's level frequencies
        xs = sorted(math.log10(1 + r["features"]["n_nonzeros"]) for r in pool)
        labs = sorted(set(truth_pool), key=lambda s: (s not in ("true", "false"), s))
        if self.binary:
            frac_true = truth_pool.count("true") / len(truth_pool)
            thr = xs[min(len(xs) - 1, int(frac_true * len(xs)))]
            out["size_rule"] = ["true" if math.log10(1 + r["features"]["n_nonzeros"]) < thr else "false" for r in test]
        else:
            levels = sorted(int(t) for t in truth_pool)
            def rule(r):
                x = math.log10(1 + r["features"]["n_nonzeros"])
                rank = sum(1 for v in xs if v <= x) / len(xs)
                return str(levels[min(len(levels) - 1, int(rank * len(levels)))])
            out["size_rule"] = [rule(r) for r in test]
        try:
            from sklearn.ensemble import RandomForestClassifier

            keys = sorted({k for r in pool for k in _numeric(r["features"])})
            rf = RandomForestClassifier(n_estimators=200, random_state=0).fit(_rf_features(pool, keys), truth_pool)
            out["rf"] = list(rf.predict(_rf_features(test, keys)))
        except Exception:  # pragma: no cover
            pass
        return out


# ----------------------------------------------------------------------------- ASlib control


def _arff(path):
    attrs, data, in_data = [], [], False
    for line in open(path, errors="replace"):
        s = line.strip()
        if not s or s.startswith("%"):
            continue
        low = s.lower()
        if low.startswith("@attribute"):
            attrs.append(s.split()[1].strip("'\""))
        elif low.startswith("@data"):
            in_data = True
        elif in_data:
            data.append([x.strip().strip("'\"") for x in s.split(",")])
    return attrs, data


class AslibSelection(MetaProblem):
    code = "O10a"
    name = "aslib_selection"
    title = "Algorithm selection (ASlib control)"

    def _load(self):
        sc = self.args.get("scenario", "MIP-2016")
        d = os.path.join(DATA_DIR, "aslib", sc)
        desc = open(os.path.join(d, "description.txt")).read()
        cutoff = float(next(l.split(":")[1] for l in desc.splitlines() if l.startswith("algorithm_cutoff_time")))
        a_attrs, a_rows = _arff(os.path.join(d, "algorithm_runs.arff"))
        perf = next(x for x in a_attrs if x not in ("instance_id", "repetition", "algorithm", "runstatus"))
        ia, aa, ra, sa = (a_attrs.index(x) for x in ("instance_id", "algorithm", perf, "runstatus"))
        runs: dict = {}
        for r in a_rows:
            ok = r[sa] == "ok"
            rt = float(r[ra]) if r[ra] not in ("?", "") else cutoff
            runs.setdefault(r[ia], {})[r[aa]] = rt if ok and rt <= cutoff else 10 * cutoff
        f_attrs, f_rows = _arff(os.path.join(d, "feature_values.arff"))
        fnames = [x for x in f_attrs if x not in ("instance_id", "repetition")]
        feats = {}
        for r in f_rows:
            vals = dict(zip(f_attrs, r))
            feats[vals["instance_id"]] = {k: (float(vals[k]) if vals[k] not in ("?", "") else None) for k in fnames}
        algos = sorted({a for v in runs.values() for a in v})
        keep = [k for k in fnames if sum(1 for f in feats.values() if f.get(k) is None) < 0.2 * len(feats)]
        keep = [k for k in keep if len({f.get(k) for f in feats.values()}) > 1][: self.args.get("max_features", 40)]
        return sc, cutoff, runs, feats, algos, keep

    def items(self, n, seed):
        sc, cutoff, runs, feats, algos, keep = self._load()
        self.algos, self.cutoff, self.scenario = algos, cutoff, sc
        rows = []
        for iid, rr in runs.items():
            if iid not in feats or len(rr) < len(algos):
                continue
            if all(v >= 10 * cutoff for v in rr.values()):
                continue
            rows.append({"id": f"{sc}:{iid}", "par10": rr, "best": min(algos, key=lambda a: rr[a]),
                         "features": {k: feats[iid].get(k) for k in keep}})
        test, pool = _split(rows, seed)
        return test[:n], pool

    @staticmethod
    def _lab(a):
        return a.replace(" ", "_")[:60]

    def encode(self, item, encoding, shots):
        f = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in item["features"].items()}
        state = {"goal": f"Choose the algorithm that solves this {self.scenario} instance fastest "
                         f"(cutoff {self.cutoff:g} s; unsolved runs count 10x the cutoff).",
                 "instance_features": f}
        if shots:
            state["solved_examples"] = [{"features": {k: (round(v, 4) if isinstance(v, float) else v)
                                                      for k, v in s["features"].items()},
                                         "fastest": self._lab(s["best"])} for s in shots]
        q = choice("Which algorithm will solve this instance fastest?", {self._lab(a): f"algorithm {a}" for a in self.algos})
        return state, q

    def truth(self, item):
        return self._lab(item["best"])

    def extra(self, item, pred, dist):
        lab2a = {self._lab(a): a for a in self.algos}
        return {"par10_pred": item["par10"][lab2a[pred]], "par10_vbs": item["par10"][item["best"]],
                "par10": {self._lab(a): v for a, v in item["par10"].items()}, "family": self.scenario}

    def classical(self, test, pool):
        sbs = min(self.algos, key=lambda a: sum(r["par10"][a] for r in pool))
        out = {"sbs": [self._lab(sbs)] * len(test)}
        try:
            from sklearn.ensemble import RandomForestRegressor

            keys = list(pool[0]["features"])
            X = [[r["features"].get(k) or 0.0 for k in keys] for r in pool]
            Xt = [[r["features"].get(k) or 0.0 for k in keys] for r in test]
            preds = {}
            for a in self.algos:
                rf = RandomForestRegressor(n_estimators=200, random_state=0).fit(X, [math.log10(max(1e-3, r["par10"][a])) for r in pool])
                preds[a] = rf.predict(Xt)
            out["rf_regression"] = [self._lab(min(self.algos, key=lambda a: preds[a][i])) for i in range(len(test))]
        except Exception:  # pragma: no cover
            pass
        rng = random.Random(0)
        out["random"] = [self._lab(rng.choice(self.algos)) for _ in test]
        return out
