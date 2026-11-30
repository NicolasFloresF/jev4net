"""O1 — Traffic-engineering path assignment (unsplittable, k candidate paths per demand).

Each demand (largest first) is routed on one of its k shortest IGP paths; the goal is the lowest
maximum link utilisation (MLU). Exact reference: path-based MILP (min U, x_{d,p} binary). The LP
relaxation of the same model is a lower bound; demands are rescaled so that bound equals
``target_mlu`` — the unsplittable optimum then sits at or above it.

Decision per step: choice over P1..Pk. Raw encoding shows every directed link's capacity and
current load; assisted adds, per path, the bottleneck and network MLU the path would produce.
"""

from __future__ import annotations

import random

from .. import milp, topo as T
from ..client import choice
from ..core import Option, Problem


class TEPaths(Problem):
    code = "O1"
    name = "te_paths"
    title = "TE path assignment"
    sense = "min"
    objective_name = "MLU"
    selection_instructions = ("Which candidate routing gives the lowest maximum link utilisation "
                              "over the whole network?")

    def instances(self, n, seed):
        a = self.args
        names = a.get("topologies") or T.repetita_names(max_nodes=a.get("max_nodes", 30), min_nodes=a.get("min_nodes", 0))
        nd, k = a.get("n_demands", 20), a.get("k", 4)
        target = a.get("target_mlu", 0.9)
        rng = random.Random(seed)
        out = []
        combos = [(t, tm) for t in names for tm in range(5)]
        rng.shuffle(combos)
        i = 0
        while len(out) < n and i < len(combos) * 2:
            t, tm = combos[i % len(combos)]
            i += 1
            topo = T.load_repetita(t, tm) if not t.startswith("waxman") else T.waxman(int(t[6:]), seed + i)
            if not topo.demands:
                continue
            g = topo.graph()
            dem = sorted(topo.demands.items(), key=lambda kv: -kv[1])[:nd]
            demands, paths = [], []
            for (s, d), v in dem:
                ps = T.k_paths(g, s, d, k)
                demands.append([s, d, v])
                paths.append(ps)
            arcs = [[x, y, c] for x, y, c, *_ in topo.links] + [[y, x, c] for x, y, c, *_ in topo.links]
            inst = {"id": f"O1-{t}-tm{tm}-{nd}d", "topology": t, "arcs": arcs, "demands": demands, "paths": paths,
                    "n_nodes": len(topo.nodes)}
            lp = self._lp_mlu(inst)
            if not lp or lp <= 0:
                continue
            for dmd in inst["demands"]:
                dmd[2] = round(dmd[2] * target / lp, 4)
            out.append(inst)
        return out

    # ------------------------------------------------------------------ model
    @staticmethod
    def _arc_index(inst):
        return {(a, b): i for i, (a, b, _) in enumerate(inst["arcs"])}

    def _model(self, inst, relax=False, backend="SCIP"):
        s = milp.new_solver("GLOP" if relax else backend)
        ai = self._arc_index(inst)
        U = s.NumVar(0, s.infinity(), "U")
        x = []
        load = [[] for _ in inst["arcs"]]
        for d, (src, dst, v) in enumerate(inst["demands"]):
            xs = []
            for p, path in enumerate(inst["paths"][d]):
                var = s.NumVar(0, 1, f"x_{d}_{p}") if relax else s.BoolVar(f"x_{d}_{p}")
                xs.append(var)
                for a, b in zip(path, path[1:]):
                    load[ai[(a, b)]].append(v * var)
            s.Add(sum(xs) == 1)
            x.append(xs)
        for i, (_, _, cap) in enumerate(inst["arcs"]):
            if load[i]:
                s.Add(sum(load[i]) <= cap * U)
        s.Minimize(U)
        return s, x

    def _lp_mlu(self, inst):
        s, _ = self._model(inst, relax=True)
        r = milp.solve(s, 30)
        return r.value

    def build_milp(self, inst):
        s, x = self._model(inst)

        def decode():
            return [max(range(len(xs)), key=lambda p: xs[p].solution_value()) for xs in x]

        return s, decode

    def extra_baselines(self, inst):
        st = self.start(inst)
        while not self.done(inst, st):
            st = self.apply(inst, st, "P1")
        return {"shortest_path": self.objective(inst, st), "lp_bound": self._lp_mlu(inst)}

    # ------------------------------------------------------------------ constructive
    def start(self, inst):
        return {"decisions": [], "load": {f"{a}>{b}": 0.0 for a, b, _ in inst["arcs"]}}

    def done(self, inst, st):
        return len(st["decisions"]) == len(inst["demands"])

    def _after(self, inst, st, p):
        d = len(st["decisions"])
        v = inst["demands"][d][2]
        path = inst["paths"][d][p]
        caps = {f"{a}>{b}": c for a, b, c in inst["arcs"]}
        load = dict(st["load"])
        for a, b in zip(path, path[1:]):
            load[f"{a}>{b}"] += v
        bott = max(load[f"{a}>{b}"] / caps[f"{a}>{b}"] for a, b in zip(path, path[1:]))
        mlu = max(load[k] / caps[k] for k in load)
        return load, bott, mlu

    def options(self, inst, st):
        d = len(st["decisions"])
        out = []
        for p, path in enumerate(inst["paths"][d]):
            _, bott, mlu = self._after(inst, st, p)
            out.append(Option(f"P{p + 1}", f"via {' > '.join(path)} ({len(path) - 1} hops)",
                              f"if chosen: busiest link on this path at {bott:.0%}, network MLU {mlu:.0%}"))
        return out

    def apply(self, inst, st, label):
        p = int(label[1:]) - 1
        load, _, _ = self._after(inst, st, p)
        return {"decisions": st["decisions"] + [p], "load": load}

    def objective(self, inst, st):
        caps = {f"{a}>{b}": c for a, b, c in inst["arcs"]}
        return round(max(st["load"][k] / caps[k] for k in caps), 6)

    partial = objective

    def greedy_score(self, inst, st, opt):
        p = int(opt.label[1:]) - 1
        _, bott, mlu = self._after(inst, st, p)
        return mlu + 1e-3 * bott + 1e-6 * len(inst["paths"][len(st["decisions"])][p])

    def oracle(self, inst, st, ref):
        sol = (ref.get("exact") or {}).get("solution")
        return f"P{sol[len(st['decisions'])] + 1}" if sol else None

    def _links(self, inst, st):
        return [f"{a}>{b} cap {T.gbps(c)} load {T.gbps(st['load'][f'{a}>{b}'])}" for a, b, c in inst["arcs"]]

    def encode(self, inst, st, opts, encoding):
        d = len(st["decisions"])
        src, dst, v = inst["demands"][d]
        rest = inst["demands"][d + 1:]
        state = {
            "goal": "Route every traffic demand on one candidate path so that the maximum link "
                    "utilisation (load/capacity) over all links is as low as possible. Demands are "
                    "routed one at a time, largest first; a demand cannot be split.",
            "links": self._links(inst, st),
            "demand_to_route": {"from": src, "to": dst, "volume": T.gbps(v)},
            "demands_still_to_route": f"{len(rest)} demands, {T.gbps(sum(r[2] for r in rest))} in total",
        }
        crit = {o.label: (o.text + (f"; {o.assisted}" if encoding == "assisted" else "")) for o in opts}
        return state, choice(f"Which path should carry the {T.gbps(v)} demand from {src} to {dst}?", crit)

    # ------------------------------------------------------------------ selection
    def selection_context(self, inst, encoding, cands=None):
        return {"goal": "Each candidate routes all demands below; pick the routing with the lowest "
                        "maximum link utilisation.",
                "links": [f"{a}>{b} cap {T.gbps(c)}" for a, b, c in inst["arcs"]],
                "demands": [f"{s}>{d} {T.gbps(v)}" for s, d, v in inst["demands"]]}

    def describe(self, inst, st, encoding):
        routes = [" > ".join(inst["paths"][d][p]) for d, p in enumerate(st["decisions"])]
        if encoding == "assisted":
            # loads are summed for the model, but not divided by capacity: the objective itself is
            # never handed over in selection mode, otherwise the choice would be a lookup.
            return {"routes": routes,
                    "link_loads": [f"{k} {T.gbps(v)}" for k, v in st["load"].items() if v > 0]}
        return {"routes": routes}
