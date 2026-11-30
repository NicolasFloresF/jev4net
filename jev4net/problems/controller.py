"""O5 — SDN controller placement (k-median or k-center on a REPETITA topology).

Controllers are added one at a time until k are placed. Objective: average (k-median) or worst
case (k-center) switch-to-nearest-controller latency over minimum-delay paths.

Exact reference: k-median / k-center MILP. Classical baselines: greedy marginal gain, farthest-
first traversal (Gonzalez, the 2-approximation for k-center), and highest degree.
"""

from __future__ import annotations

import random

import networkx as nx

from .. import milp, topo as T
from ..client import choice
from ..core import Option, Problem


class ControllerPlacement(Problem):
    code = "O5"
    name = "controller_placement"
    title = "SDN controller placement"
    sense = "min"

    @property
    def kind(self):
        return self.args.get("objective", "avg")

    @property
    def objective_name(self):
        return "avg latency (ms)" if self.kind == "avg" else "worst-case latency (ms)"

    @property
    def selection_instructions(self):
        w = "average" if self.kind == "avg" else "worst-case"
        return f"Which candidate controller set gives the lowest {w} switch-to-controller latency?"

    def instances(self, n, seed):
        a = self.args
        names = a.get("topologies") or T.repetita_names(max_nodes=a.get("max_nodes", 40), min_nodes=a.get("min_nodes", 15))
        k = a.get("k", 3)
        rng = random.Random(seed)
        rng.shuffle(names)
        out = []
        for t in names[:n]:
            topo = T.load_repetita(t, 0)
            g = topo.graph()
            dist = dict(nx.all_pairs_dijkstra_path_length(g, weight="delay"))
            D = {x: {y: round(dist[x][y], 3) for y in topo.nodes} for x in topo.nodes}
            out.append({"id": f"O5-{t}-k{k}-{self.kind}", "topology": t, "nodes": topo.nodes, "k": k, "delay": D,
                        "links": [[x, y, round(dl, 2)] for x, y, _, dl, _ in topo.links],
                        "degree": dict(g.degree())})
        return out

    def _value(self, inst, chosen):
        if not chosen:
            return float("inf")
        D = inst["delay"]
        lat = [min(D[v][c] for c in chosen) for v in inst["nodes"]]
        return round(sum(lat) / len(lat) if self.kind == "avg" else max(lat), 9)

    def build_milp(self, inst):
        s = milp.new_solver("SCIP")
        V, D = inst["nodes"], inst["delay"]
        y = {j: s.BoolVar(f"y_{j}") for j in V}
        s.Add(sum(y.values()) == inst["k"])
        if self.kind == "avg":  # k-median: the LP assigns each switch to its nearest open site
            x = {(i, j): s.NumVar(0, 1, "") for i in V for j in V}
            for i in V:
                s.Add(sum(x[(i, j)] for j in V) == 1)
                for j in V:
                    s.Add(x[(i, j)] <= y[j])
            s.Minimize(sum(D[i][j] * x[(i, j)] for i in V for j in V) / len(V))
        else:  # k-center
            Tm = s.NumVar(0, s.infinity(), "T")
            x = {(i, j): s.BoolVar("") for i in V for j in V}
            for i in V:
                s.Add(sum(x[(i, j)] for j in V) == 1)
                for j in V:
                    s.Add(x[(i, j)] <= y[j])
                s.Add(sum(D[i][j] * x[(i, j)] for j in V) <= Tm)
            s.Minimize(Tm)

        def decode():
            return [j for j in V if y[j].solution_value() > 0.5]

        return s, decode

    def extra_baselines(self, inst):
        V, D, k = inst["nodes"], inst["delay"], inst["k"]
        first = min(V, key=lambda v: max(D[v].values()))
        ff = [first]
        while len(ff) < k:
            ff.append(max(V, key=lambda v: min(D[v][c] for c in ff)))
        deg = sorted(V, key=lambda v: -inst["degree"][v])[:k]
        return {"farthest_first": self._value(inst, ff), "highest_degree": self._value(inst, deg)}

    # ------------------------------------------------------------------ constructive
    def start(self, inst):
        return {"decisions": []}

    def done(self, inst, st):
        return len(st["decisions"]) == inst["k"]

    def options(self, inst, st):
        cur = self._value(inst, st["decisions"])
        out = []
        for v in inst["nodes"]:
            if v in st["decisions"]:
                continue
            new = st["decisions"] + [v]
            D = inst["delay"]
            lat = [min(D[u][c] for c in new) for u in inst["nodes"]]
            now = "" if cur == float("inf") else f" (now {cur:.1f} ms)"
            out.append(Option(v, f"node {v} (degree {inst['degree'][v]})",
                              f"if added: average latency {sum(lat) / len(lat):.1f} ms, worst case {max(lat):.1f} ms{now}"))
        return out

    def apply(self, inst, st, label):
        return {"decisions": st["decisions"] + [label]}

    def objective(self, inst, st):
        return self._value(inst, st["decisions"]) if self.done(inst, st) else None

    def partial(self, inst, st):
        return self._value(inst, st["decisions"])

    def greedy_score(self, inst, st, opt):
        return self._value(inst, st["decisions"] + [opt.label])

    def signature(self, st):
        return ",".join(sorted(st["decisions"]))

    def oracle(self, inst, st, ref):
        sol = (ref.get("exact") or {}).get("solution")
        if not sol:
            return None
        left = [v for v in sol if v not in st["decisions"]]
        if not left:
            return None
        return min(left, key=lambda v: self._value(inst, st["decisions"] + [v]))

    def encode(self, inst, st, opts, encoding):
        w = "average" if self.kind == "avg" else "worst-case (maximum)"
        state = {
            "goal": f"Place {inst['k']} SDN controllers on network nodes so that the {w} latency from every "
                    "switch (node) to its nearest controller, along minimum-delay paths, is as low as possible. "
                    "Controllers are placed one at a time.",
            "links_delay_ms": [f"{a}-{b} {d}" for a, b, d in inst["links"]],
            "controllers_placed": st["decisions"],
            "controllers_still_to_place": inst["k"] - len(st["decisions"]) - 1,
        }
        crit = {o.label: o.text + (f"; {o.assisted}" if encoding == "assisted" else "") for o in opts}
        return state, choice(f"Where should controller {len(st['decisions']) + 1} of {inst['k']} go?", crit)

    def selection_context(self, inst, encoding, cands=None):
        w = "average" if self.kind == "avg" else "worst-case"
        return {"goal": f"Each candidate is a set of {inst['k']} controller locations. Pick the one with the lowest "
                        f"{w} latency from a switch to its nearest controller.",
                "links_delay_ms": [f"{a}-{b} {d}" for a, b, d in inst["links"]]}

    def describe(self, inst, st, encoding):
        d = {"controllers": sorted(st["decisions"])}
        if encoding == "assisted":  # nearest-controller latency per switch, not aggregated
            D = inst["delay"]
            d["switch_latency_ms"] = {v: round(min(D[v][c] for c in st["decisions"]), 1) for v in inst["nodes"]}
        return d
