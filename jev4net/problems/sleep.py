"""O2 — Energy-aware link sleeping (binary decision per link).

Off-peak traffic (the REPETITA matrix scaled so the optimal multi-commodity flow MLU equals
``load_level``) must stay below ``threshold`` utilisation. Links are offered one at a time, least
used first (under IGP shortest-path routing); for each the model answers a noul: switch it off?

A "yes" that would break feasibility (no routing keeps every link below the threshold, or the
graph disconnects) is refused by the harness and counted as a *violation* — the link stays on, as
a safety-checked controller would do. Objective: number of links switched off (maximise).

Exact reference: MILP with on/off binaries and source-aggregated multi-commodity flow.
Classical baseline: the same greedy order, switching off whenever the LP check passes.
"""

from __future__ import annotations

import random

import networkx as nx

from .. import milp, topo as T
from ..client import noul
from ..core import Option, Problem


class LinkSleeping(Problem):
    code = "O2"
    name = "link_sleeping"
    title = "Energy-aware link sleeping"
    sense = "max"
    question_type = "noul"
    objective_name = "links off"
    selection_instructions = ("Which candidate switches off the most links while every remaining link "
                              "can still carry the traffic below the utilisation threshold?")

    def __init__(self, **args):
        super().__init__(**args)
        self._memo: dict = {}

    def instances(self, n, seed):
        a = self.args
        names = a.get("topologies") or T.repetita_names(max_nodes=a.get("max_nodes", 16), min_nodes=a.get("min_nodes", 7))
        level, thr = a.get("load_level", 0.3), a.get("threshold", 0.7)
        rng = random.Random(seed)
        combos = [(t, tm) for t in names for tm in range(5)]
        rng.shuffle(combos)
        out = []
        for t, tm in combos:
            if len(out) >= n:
                break
            topo = T.load_repetita(t, tm)
            if not topo.demands or len(topo.links) < len(topo.nodes):
                continue
            links = [[x, y, c] for x, y, c, *_ in topo.links]
            dem = [[s, d, v] for (s, d), v in topo.demands.items() if v > 0]
            inst = {"id": f"O2-{t}-tm{tm}", "topology": t, "nodes": topo.nodes, "links": links, "demands": dem,
                    "threshold": thr}
            u = self._mlu(inst, frozenset())
            if not u:
                continue
            for d in dem:
                d[2] = round(d[2] * level / u, 5)
            # offer links least-used first under IGP shortest-path routing
            g = topo.graph()
            use = {tuple(sorted((x, y))): 0.0 for x, y, _ in links}
            for s, d, v in dem:
                p = nx.shortest_path(g, s, d, weight="weight")
                for x, y in zip(p, p[1:]):
                    use[tuple(sorted((x, y)))] += v
            cap = {tuple(sorted((x, y))): c for x, y, c in links}
            inst["order"] = sorted(range(len(links)), key=lambda i: use[tuple(sorted(links[i][:2]))] / cap[tuple(sorted(links[i][:2]))])
            self._memo.clear()
            out.append(inst)
        return out

    # ------------------------------------------------------------------ LP / MILP
    def _flow_model(self, s, inst, active_vars=None, off=frozenset()):
        nodes = inst["nodes"]
        srcs = sorted({d[0] for d in inst["demands"]})
        dem = {}
        for a, b, v in inst["demands"]:
            dem.setdefault(a, {})[b] = dem.get(a, {}).get(b, 0.0) + v
        arcs = []
        for i, (a, b, c) in enumerate(inst["links"]):
            if i in off:
                continue
            arcs += [(i, a, b, c), (i, b, a, c)]
        f = {(src, k): s.NumVar(0, s.infinity(), "") for src in srcs for k in range(len(arcs))}
        for src in srcs:
            for v in nodes:
                out_ = [f[(src, k)] for k, (_, a, b, _) in enumerate(arcs) if a == v]
                in_ = [f[(src, k)] for k, (_, a, b, _) in enumerate(arcs) if b == v]
                rhs = sum(dem[src].values()) if v == src else -dem[src].get(v, 0.0)
                s.Add(sum(out_) - sum(in_) == rhs)
        return arcs, f, srcs

    def _mlu(self, inst, off: frozenset) -> float | None:
        key = (inst["id"], off)
        if key in self._memo:
            return self._memo[key]
        g = nx.Graph()
        g.add_nodes_from(inst["nodes"])
        g.add_edges_from((a, b) for i, (a, b, _) in enumerate(inst["links"]) if i not in off)
        if not nx.is_connected(g):
            self._memo[key] = None
            return None
        s = milp.new_solver("GLOP")
        arcs, f, srcs = self._flow_model(s, inst, off=off)
        U = s.NumVar(0, s.infinity(), "U")
        for k, (_, a, b, c) in enumerate(arcs):
            s.Add(sum(f[(src, k)] for src in srcs) <= c * U)
        s.Minimize(U)
        r = milp.solve(s, 30)
        val = round(r.value, 6) if r.ok else None
        self._memo[key] = val
        return val

    def build_milp(self, inst):
        s = milp.new_solver("SCIP")
        thr = inst["threshold"]
        y = [s.BoolVar(f"on_{i}") for i in range(len(inst["links"]))]
        arcs, f, srcs = self._flow_model(s, inst)
        for k, (i, a, b, c) in enumerate(arcs):
            s.Add(sum(f[(src, k)] for src in srcs) <= thr * c * y[i])
        s.Maximize(sum(1 - v for v in y))

        def decode():
            return [i for i, v in enumerate(y) if v.solution_value() < 0.5]

        return s, decode

    # ------------------------------------------------------------------ constructive
    def start(self, inst):
        return {"decisions": [], "off": [], "violations": 0, "mlu": self._mlu(inst, frozenset())}

    def done(self, inst, st):
        return len(st["decisions"]) == len(inst["order"])

    def _cur(self, inst, st):
        return inst["order"][len(st["decisions"])]

    def _if_off(self, inst, st):
        return self._mlu(inst, frozenset(st["off"] + [self._cur(inst, st)]))

    def options(self, inst, st):
        u = self._if_off(inst, st)
        txt = ("cannot be routed: the network would disconnect" if u is None
               else f"lowest achievable MLU would become {u:.0%} (threshold {inst['threshold']:.0%})")
        return [Option("true", "switch the link off", txt), Option("false", "keep the link on", "")]

    def apply(self, inst, st, label):
        i = self._cur(inst, st)
        st2 = {"decisions": st["decisions"] + [label == "true"], "off": list(st["off"]),
               "violations": st["violations"], "mlu": st["mlu"]}
        if label == "true":
            u = self._if_off(inst, st)
            if u is not None and u <= inst["threshold"] + 1e-9:
                st2["off"].append(i)
                st2["mlu"] = u
            else:
                st2["violations"] += 1
        return st2

    def objective(self, inst, st):
        u = self._mlu(inst, frozenset(st["off"]))
        return float(len(st["off"])) if (u is not None and u <= inst["threshold"] + 1e-9) else None

    def partial(self, inst, st):
        return float(len(st["off"]))

    def greedy_score(self, inst, st, opt):
        if opt.label == "false":
            return 0.5
        u = self._if_off(inst, st)
        return 0.0 if (u is not None and u <= inst["threshold"] + 1e-9) else 1.0

    def oracle(self, inst, st, ref):
        sol = (ref.get("exact") or {}).get("solution")
        if sol is None:
            return None
        return "true" if self._cur(inst, st) in set(sol) else "false"

    def signature(self, st):
        return ",".join(map(str, sorted(st["off"]))) + f"|{len(st['decisions'])}"

    def encode(self, inst, st, opts, encoding):
        i = self._cur(inst, st)
        a, b, c = inst["links"][i]
        state = {
            "goal": "Switch off as many links as possible to save energy during off-peak hours, while "
                    f"all traffic can still be routed with every link below {inst['threshold']:.0%} "
                    "utilisation. Links are offered one at a time; a refused unsafe switch-off is a violation.",
            "links_on": [f"{x}-{y} cap {T.gbps(cc)}" for j, (x, y, cc) in enumerate(inst["links"]) if j not in st["off"]],
            "links_already_off": [f"{x}-{y}" for j, (x, y, _) in enumerate(inst["links"]) if j in st["off"]],
            "traffic_demands": [f"{s}>{d} {T.gbps(v)}" for s, d, v in inst["demands"] if v >= 1e-4],
            "links_still_to_decide": len(inst["order"]) - len(st["decisions"]) - 1,
        }
        if encoding == "assisted":
            state["current_lowest_mlu"] = f"{st['mlu']:.0%}" if st["mlu"] is not None else "n/a"
            state["if_switched_off"] = opts[0].assisted
        q = noul(f"Should link {a}-{b} (capacity {T.gbps(c)}) be switched off now?",
                 true="Switch it off: the remaining links can still carry all traffic below the threshold, "
                      "and doing so does not stop more links from being switched off later.",
                 false="Keep it on: switching it off would overload or disconnect the network, or it is "
                       "needed to switch other links off.")
        return state, q

    # ------------------------------------------------------------------ selection
    def candidates(self, inst, ref, k, rng):
        """Candidate sleep sets: optimal, greedy, and random safe sets (all feasible), plus unsafe
        ones that switch off one link too many (infeasible, scored as None)."""
        cands, seen = [], set()

        def add(off):
            key = tuple(sorted(off))
            if key not in seen:
                seen.add(key)
                cands.append({"decisions": [], "off": list(key), "violations": 0, "mlu": self._mlu(inst, frozenset(key))})

        sol = (ref.get("exact") or {}).get("solution")
        if sol is not None:
            add(sol)
        g = self.rollout(inst, None, "greedy", rng)
        add(g["off"])
        tries = 0
        while len(cands) < k and tries < 30:
            tries += 1
            order = list(range(len(inst["links"])))
            rng.shuffle(order)
            off = []
            for i in order:
                u = self._mlu(inst, frozenset(off + [i]))
                if u is not None and u <= inst["threshold"] and rng.random() < 0.7:
                    off.append(i)
            if rng.random() < 0.35 and off:  # an unsafe variant: one more link off
                extra = [i for i in range(len(inst["links"])) if i not in off]
                if extra:
                    off.append(rng.choice(extra))
            add(off)
        return cands[:k]

    def selection_context(self, inst, encoding, cands=None):
        return {"goal": f"Pick the candidate that switches off the most links while all traffic can still be "
                        f"routed below {inst['threshold']:.0%} utilisation on every remaining link. A candidate "
                        "that overloads or disconnects the network is invalid.",
                "links": [f"{a}-{b} cap {T.gbps(c)}" for a, b, c in inst["links"]],
                "traffic_demands": [f"{s}>{d} {T.gbps(v)}" for s, d, v in inst["demands"] if v >= 1e-4]}

    def describe(self, inst, st, encoding):
        d = {"links_off": [f"{inst['links'][i][0]}-{inst['links'][i][1]}" for i in st["off"]]}
        if encoding == "assisted":
            d["number_off"] = len(st["off"])
        return d
