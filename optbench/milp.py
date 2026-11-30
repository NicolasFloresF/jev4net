"""Thin layer over OR-Tools' linear solver.

Every exact reference in the benchmark is a MILP built with ``pywraplp``. Building it once and
exporting the model proto lets the same instance be (a) solved for the reference optimum,
(b) re-solved by each backend of the solver portfolio (O10/O11), and (c) written as MPS so it
can be inspected or solved elsewhere.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Any

from ortools.linear_solver import linear_solver_pb2, pywraplp

# Backends available in the OR-Tools wheel. CP-SAT ("SAT") solves pure-integer models only
# (continuous variables are scaled/rejected); failures there count as timeouts in PAR10.
PORTFOLIO = ["HIGHS", "CBC", "SCIP", "SAT"]

_STATUS = {
    pywraplp.Solver.OPTIMAL: "optimal",
    pywraplp.Solver.FEASIBLE: "feasible",
    pywraplp.Solver.INFEASIBLE: "infeasible",
    pywraplp.Solver.UNBOUNDED: "unbounded",
    pywraplp.Solver.ABNORMAL: "abnormal",
    pywraplp.Solver.NOT_SOLVED: "not_solved",
    pywraplp.Solver.MODEL_INVALID: "model_invalid",
}


def new_solver(backend: str = "SCIP") -> pywraplp.Solver:
    s = pywraplp.Solver.CreateSolver(backend)
    if s is None:
        raise RuntimeError(f"OR-Tools backend {backend!r} is not available")
    s.SuppressOutput()
    return s


@dataclass
class SolveResult:
    status: str
    value: float | None
    bound: float | None
    seconds: float
    values: dict[str, float] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.status in ("optimal", "feasible") and self.value is not None

    @property
    def optimal(self) -> bool:
        return self.status == "optimal"

    def as_dict(self) -> dict[str, Any]:
        return {"status": self.status, "value": self.value, "bound": self.bound, "seconds": round(self.seconds, 4)}


def solve(s: pywraplp.Solver, time_limit_s: float = 120.0, threads: int = 1,
          keep: list[pywraplp.Variable] | None = None) -> SolveResult:
    s.SetTimeLimit(int(time_limit_s * 1000))
    try:
        s.SetNumThreads(threads)
    except Exception:  # some backends ignore it
        pass
    t0 = time.perf_counter()
    st = s.Solve()
    dt = time.perf_counter() - t0
    status = _STATUS.get(st, str(st))
    value = bound = None
    vals: dict[str, float] = {}
    if status in ("optimal", "feasible"):
        value = s.Objective().Value()
        try:
            bound = s.Objective().BestBound()
        except Exception:
            bound = None
        for v in keep or []:
            vals[v.name()] = v.solution_value()
    return SolveResult(status, value, bound, dt, vals)


def to_proto(s: pywraplp.Solver) -> linear_solver_pb2.MPModelProto:
    p = linear_solver_pb2.MPModelProto()
    s.ExportModelToProto(p)
    return p


def write_mps(s: pywraplp.Solver, path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        f.write(s.ExportModelAsMpsFormat(False, False))


def proto_from_mps(path: str) -> linear_solver_pb2.MPModelProto:
    from ortools.linear_solver.python import model_builder as mb

    m = mb.Model()
    if not m.import_from_mps_file(path):
        raise ValueError(f"cannot read MPS file {path}")
    return m.export_to_proto()


def solve_proto(proto: linear_solver_pb2.MPModelProto, backend: str, time_limit_s: float) -> SolveResult:
    s = new_solver(backend)
    err = s.LoadModelFromProto(proto)
    if err:
        return SolveResult("load_error", None, None, 0.0)
    try:
        return solve(s, time_limit_s=time_limit_s, threads=1)
    except Exception as e:  # pragma: no cover - backend crash
        return SolveResult(f"error:{type(e).__name__}", None, None, 0.0)


def proto_features(proto: linear_solver_pb2.MPModelProto, lp_probe: bool = True) -> dict[str, float]:
    """ASlib-style static features of a MILP, plus a cheap LP-relaxation probe."""
    import math

    vars_ = proto.variable
    n = len(vars_)
    n_int = sum(1 for v in vars_ if v.is_integer)
    n_bin = sum(1 for v in vars_ if v.is_integer and v.lower_bound >= 0 and v.upper_bound <= 1)
    cons = proto.constraint
    m = len(cons)
    nnz = sum(len(c.var_index) for c in cons)
    coefs = [abs(c) for con in cons for c in con.coefficient if c != 0]
    objs = [abs(v.objective_coefficient) for v in vars_ if v.objective_coefficient != 0]
    n_eq = sum(1 for c in cons if c.lower_bound == c.upper_bound)
    rhs = [abs(b) for c in cons for b in (c.lower_bound, c.upper_bound) if math.isfinite(b) and b != 0]

    def lrange(xs):
        return round(math.log10(max(xs) / min(xs)), 3) if xs else 0.0

    f = {
        "n_vars": n,
        "n_binary": n_bin,
        "n_general_int": n_int - n_bin,
        "n_continuous": n - n_int,
        "n_constraints": m,
        "n_nonzeros": nnz,
        "density": round(nnz / max(1, n * m), 6),
        "vars_per_constraint": round(nnz / max(1, m), 3),
        "pct_equality": round(100 * n_eq / max(1, m), 2),
        "coef_log10_range": lrange(coefs),
        "obj_log10_range": lrange(objs),
        "rhs_log10_range": lrange(rhs),
    }
    if lp_probe:
        relaxed = linear_solver_pb2.MPModelProto()
        relaxed.CopyFrom(proto)
        for v in relaxed.variable:
            v.is_integer = False
        r = solve_proto(relaxed, "GLOP", 30.0)
        f["lp_seconds"] = round(r.seconds, 4)
        f["lp_status"] = r.status
    return f
