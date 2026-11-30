"""O7 — Edge inference offloading (generalised assignment of SLM/LLM requests to compute tiers).

Inference requests arrive in a scheduling window and are sent to a BlueField-3 DPU, an edge GPU
server or the cloud. Latency = network RTT + output_tokens x per-token decode time of that target
for the request's model size; each edge target has a busy-time budget per window (the cloud has
none). Cost = latency (ms) + ``slo_penalty_ms`` for each request that misses its SLO. Only targets
that can run the model and still have budget are offered.

The default profile is illustrative: replace ``targets`` in the task args with the per-token times
measured on your own testbed (e.g. the BlueField-3 runs of the DPU offloading paper).

Exact reference: GAP MILP (offline, whole window known). Classical baselines: greedy lowest cost,
local-first (nearest tier that meets the SLO), cloud-only.
"""

from __future__ import annotations

import random

from .. import milp
from ..client import choice
from ..core import Option, Problem

DEFAULT_TARGETS = {
    # name: rtt_ms, decode ms/token per model size, busy-time budget per window (ms)
    "dpu1": {"kind": "BlueField-3 DPU", "rtt_ms": 0.3, "ms_per_token": {"1B": 12, "3B": 30}, "budget_ms": 400},
    "dpu2": {"kind": "BlueField-3 DPU", "rtt_ms": 0.3, "ms_per_token": {"1B": 12, "3B": 30}, "budget_ms": 400},
    "edge1": {"kind": "edge GPU server", "rtt_ms": 2.0, "ms_per_token": {"1B": 3, "3B": 6, "8B": 12}, "budget_ms": 500},
    "edge2": {"kind": "edge GPU server", "rtt_ms": 2.5, "ms_per_token": {"1B": 3, "3B": 6, "8B": 12}, "budget_ms": 500},
    "cloud": {"kind": "regional cloud", "rtt_ms": 35.0, "ms_per_token": {"1B": 3, "3B": 6, "8B": 12}, "budget_ms": None},
}
SLO_CLASSES = {"interactive": 150, "standard": 300, "background": 800}


class EdgeOffloading(Problem):
    code = "O7"
    name = "edge_offloading"
    title = "Edge inference offloading"
    sense = "min"
    objective_name = "latency + SLO penalty (ms)"
    selection_instructions = ("Which candidate assignment gives the lowest total latency plus SLO-violation "
                              "penalty without exceeding any target's busy-time budget?")

    def instances(self, n, seed):
        a = self.args
        N = a.get("n_tasks", 40)
        targets = a.get("targets", DEFAULT_TARGETS)
        pen = a.get("slo_penalty_ms", 1000)
        out = []
        for i in range(n):
            rng = random.Random(seed * 15485863 + i)
            tasks = []
            for t in range(N):
                size = rng.choices(["1B", "3B", "8B"], weights=[4, 4, 2])[0]
                slo = rng.choices(list(SLO_CLASSES), weights=[3, 4, 3])[0]
                tasks.append({"model": size, "tokens": rng.randint(4, 64), "slo_class": slo, "slo_ms": SLO_CLASSES[slo]})
            out.append({"id": f"O7-{N}t-s{seed}-{i:03d}", "targets": targets, "tasks": tasks, "penalty": pen})
        return out

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def svc(inst, t, j):
        tg = inst["targets"][j]
        mpt = tg["ms_per_token"].get(inst["tasks"][t]["model"])
        return None if mpt is None else inst["tasks"][t]["tokens"] * mpt

    def cost(self, inst, t, j):
        s = self.svc(inst, t, j)
        lat = inst["targets"][j]["rtt_ms"] + s
        return lat + (inst["penalty"] if lat > inst["tasks"][t]["slo_ms"] else 0)

    def build_milp(self, inst):
        s = milp.new_solver("SCIP")
        T = range(len(inst["tasks"]))
        J = list(inst["targets"])
        x = {(t, j): s.BoolVar("") for t in T for j in J if self.svc(inst, t, j) is not None}
        for t in T:
            s.Add(sum(v for (tt, j), v in x.items() if tt == t) == 1)
        for j in J:
            b = inst["targets"][j]["budget_ms"]
            if b is not None:
                s.Add(sum(self.svc(inst, t, j) * v for (t, jj), v in x.items() if jj == j) <= b)
        s.Minimize(sum(self.cost(inst, t, j) * v for (t, j), v in x.items()))

        def decode():
            return [next(j for j in J if (t, j) in x and x[(t, j)].solution_value() > 0.5) for t in T]

        return s, decode

    def _policy(self, inst, pick):
        st = self.start(inst)
        while not self.done(inst, st):
            opts = self.options(inst, st)
            if not opts:
                return None
            st = self.apply(inst, st, pick(st, opts))
        return self.objective(inst, st)

    def extra_baselines(self, inst):
        order = list(inst["targets"])

        def local_first(st, opts):
            t = len(st["decisions"])
            labs = [o.label for o in opts]
            ok = [j for j in sorted(labs, key=lambda j: inst["targets"][j]["rtt_ms"])
                  if inst["targets"][j]["rtt_ms"] + self.svc(inst, t, j) <= inst["tasks"][t]["slo_ms"]]
            return ok[0] if ok else min(labs, key=lambda j: self.cost(inst, t, j))

        cloud = "cloud" if "cloud" in order else order[-1]
        return {"local_first": self._policy(inst, local_first),
                "cloud_only": self._policy(inst, lambda st, opts: cloud if cloud in [o.label for o in opts] else opts[0].label)}

    # ------------------------------------------------------------------ constructive
    def start(self, inst):
        return {"decisions": [], "used": {j: 0.0 for j in inst["targets"]}}

    def done(self, inst, st):
        return len(st["decisions"]) == len(inst["tasks"])

    def options(self, inst, st):
        t = len(st["decisions"])
        task = inst["tasks"][t]
        out = []
        for j, tg in inst["targets"].items():
            s = self.svc(inst, t, j)
            if s is None:
                continue
            b = tg["budget_ms"]
            if b is not None and st["used"][j] + s > b:
                continue
            lat = tg["rtt_ms"] + s
            left = "unlimited" if b is None else f"{b - st['used'][j]:.0f} ms of budget left"
            out.append(Option(j, f"{j} ({tg['kind']}, RTT {tg['rtt_ms']} ms, {tg['ms_per_token'][task['model']]} ms/token "
                                 f"for {task['model']}, {left})",
                              f"latency {lat:.0f} ms ({'meets' if lat <= task['slo_ms'] else 'MISSES'} the "
                              f"{task['slo_ms']} ms SLO), uses {s:.0f} ms of busy time"))
        return out

    def apply(self, inst, st, label):
        t = len(st["decisions"])
        used = dict(st["used"])
        used[label] += self.svc(inst, t, label)
        return {"decisions": st["decisions"] + [label], "used": used}

    def _total(self, inst, decisions):
        return round(sum(self.cost(inst, t, j) for t, j in enumerate(decisions)), 3)

    def objective(self, inst, st):
        for j, tg in inst["targets"].items():
            if tg["budget_ms"] is not None and st["used"][j] > tg["budget_ms"] + 1e-9:
                return None
        return self._total(inst, st["decisions"]) if self.done(inst, st) else None

    def partial(self, inst, st):
        return self._total(inst, st["decisions"])

    def greedy_score(self, inst, st, opt):
        return self.cost(inst, len(st["decisions"]), opt.label)

    def oracle(self, inst, st, ref):
        sol = (ref.get("exact") or {}).get("solution")
        return sol[len(st["decisions"])] if sol else None

    def encode(self, inst, st, opts, encoding):
        t = len(st["decisions"])
        task = inst["tasks"][t]
        rest = inst["tasks"][t + 1:]
        state = {
            "goal": "Send each inference request, as it arrives, to a compute target so that total latency is as "
                    f"low as possible; every request that misses its SLO costs an extra {inst['penalty']} ms. "
                    "Latency = RTT + output tokens x per-token time. Edge targets have a limited busy-time budget "
                    "in this window; the cloud has none.",
            "targets": {j: {"kind": tg["kind"], "rtt_ms": tg["rtt_ms"], "ms_per_token": tg["ms_per_token"],
                            "budget_left_ms": None if tg["budget_ms"] is None else round(tg["budget_ms"] - st["used"][j], 1)}
                        for j, tg in inst["targets"].items()},
            "request": {"model": task["model"], "output_tokens": task["tokens"], "slo_ms": task["slo_ms"]},
            "requests_still_to_come": {"count": len(rest),
                                       "by_slo": {c: sum(1 for r in rest if r["slo_class"] == c) for c in SLO_CLASSES}},
        }
        crit = {o.label: o.text + (f"; {o.assisted}" if encoding == "assisted" else "") for o in opts}
        return state, choice(f"Where should this {task['model']} request ({task['tokens']} tokens, SLO {task['slo_ms']} ms) run?", crit)

    def selection_context(self, inst, encoding, cands=None):
        return {"goal": "Each candidate sends every request to a target. Pick the one with the lowest total latency "
                        f"plus {inst['penalty']} ms per missed SLO, without exceeding any target's busy-time budget.",
                "targets": inst["targets"],
                "requests": [f"R{t + 1}: {x['model']}, {x['tokens']} tokens, SLO {x['slo_ms']} ms"
                             for t, x in enumerate(inst["tasks"])]}

    def describe(self, inst, st, encoding):
        d = {"assignment": {f"R{t + 1}": j for t, j in enumerate(st["decisions"])}}
        if encoding == "assisted":
            d["busy_time_used_ms"] = {j: round(v) for j, v in st["used"].items()}
        return d

    def candidates(self, inst, ref, k, rng):
        valid = super().candidates(inst, ref, max(2, k - 1), rng)
        out = list(valid)
        if len(out) < k:  # over-budget but fast: everything on the fastest-RTT capable target
            dec, used = [], {j: 0.0 for j in inst["targets"]}
            for t in range(len(inst["tasks"])):
                j = min((j for j in inst["targets"] if self.svc(inst, t, j) is not None),
                        key=lambda j: self.cost(inst, t, j))
                dec.append(j)
                used[j] += self.svc(inst, t, j)
            out.append({"decisions": dec, "used": used})
        return out[:k]
