"""O4 — Service function chain (VNF) placement.

Several chains (ingress -> VNF_1 -> ... -> VNF_L -> egress) are placed one VNF at a time on a
REPETITA topology whose nodes host a few compute cores each. Traffic between consecutive hops uses
the minimum-delay path (propagation delay from node coordinates). Goal: minimum total chain
latency, subject to node core capacity. Only nodes with enough free cores are offered.

Exact reference: MILP with a layered unit flow per chain (tight LP) and shared node capacity.
Classical baselines: nearest node (myopic) and look-ahead greedy (delay from the previous hop plus
delay to the egress).
"""

from __future__ import annotations

import random

import networkx as nx

from .. import milp, topo as T
from ..client import choice
from ..core import Option, Problem

VNF_TYPES = {"firewall": 2, "nat": 1, "ids": 4, "load-balancer": 1, "cache": 2, "dpi": 3}


class SFCPlacement(Problem):
    code = "O4"
    name = "sfc_placement"
    title = "SFC / VNF placement"
    sense = "min"
    objective_name = "total chain latency (ms)"
    selection_instructions = "Which candidate placement gives the lowest total chain latency without overloading any node?"

    def instances(self, n, seed):
        a = self.args
        names = a.get("topologies") or T.repetita_names(max_nodes=a.get("max_nodes", 20), min_nodes=a.get("min_nodes", 10))
        nc, L, slack = a.get("n_chains", 4), a.get("chain_len", 3), a.get("capacity_slack", 1.3)
        rng = random.Random(seed)
        out = []
        for i in range(n):
            t = names[rng.randrange(len(names))]
            topo = T.load_repetita(t, 0)
            g = topo.graph()
            dist = dict(nx.all_pairs_dijkstra_path_length(g, weight="delay"))
            nodes = topo.nodes
            chains = []
            for _ in range(nc):
                src, dst = rng.sample(nodes, 2)
                vnfs = [rng.choice(list(VNF_TYPES)) for _ in range(L)]
                chains.append({"ingress": src, "egress": dst, "vnfs": vnfs})
            need = sum(VNF_TYPES[v] for c in chains for v in c["vnfs"])
            # compute pools of 4 or 8 cores on a random subset of nodes, just enough for `slack`
            caps = {v: 0 for v in nodes}
            order = rng.sample(nodes, len(nodes))
            k = 0
            while sum(caps.values()) < need * slack:
                caps[order[k % len(order)]] += rng.choice([4, 4, 8])
                k += 1
            while not self._packs(chains, caps):
                caps[rng.choice(nodes)] += 4
            D = {a_: {b: round(dist[a_][b], 3) for b in nodes} for a_ in nodes}
            out.append({"id": f"O4-{t}-{nc}x{L}-s{seed}-{i:03d}", "topology": t, "nodes": nodes, "caps": caps,
                        "links": [[x, y, round(dl, 2)] for x, y, _, dl, _ in topo.links], "delay": D, "chains": chains})
        return out

    @staticmethod
    def _packs(chains, caps):
        needs = sorted((VNF_TYPES[v] for c in chains for v in c["vnfs"]), reverse=True)
        free = sorted(caps.values(), reverse=True)
        for nd in needs:
            for j, f in enumerate(free):
                if f >= nd:
                    free[j] -= nd
                    break
            else:
                return False
        return True

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def slots(inst):
        return [(c, i) for c, ch in enumerate(inst["chains"]) for i in range(len(ch["vnfs"]))]

    @staticmethod
    def need(inst, c, i):
        return VNF_TYPES[inst["chains"][c]["vnfs"][i]]

    # ------------------------------------------------------------------ model
    def build_milp(self, inst):
        s = milp.new_solver("SCIP")
        N = [v for v in inst["nodes"] if inst["caps"][v] > 0]
        D = inst["delay"]
        x = {}
        cost = []
        for c, ch in enumerate(inst["chains"]):
            L = len(ch["vnfs"])
            for i in range(L):
                for n in N:
                    x[(c, i, n)] = s.BoolVar(f"x{c}_{i}_{n}")
                s.Add(sum(x[(c, i, n)] for n in N) == 1)
            cost += [D[ch["ingress"]][n] * x[(c, 0, n)] for n in N]
            cost += [D[n][ch["egress"]] * x[(c, L - 1, n)] for n in N]
            for i in range(L - 1):
                z = {(n, m): s.NumVar(0, 1, "") for n in N for m in N}
                for n in N:
                    s.Add(sum(z[(n, m)] for m in N) == x[(c, i, n)])
                for m in N:
                    s.Add(sum(z[(n, m)] for n in N) == x[(c, i + 1, m)])
                cost += [D[n][m] * z[(n, m)] for n in N for m in N if D[n][m] > 0]
        for n in N:
            s.Add(sum(self.need(inst, c, i) * x[(c, i, n)] for c, i in self.slots(inst)) <= inst["caps"][n])
        s.Minimize(sum(cost))

        def decode():
            return [max(N, key=lambda n: x[(c, i, n)].solution_value()) for c, i in self.slots(inst)]

        return s, decode

    def extra_baselines(self, inst):
        st = self.start(inst)
        while not self.done(inst, st):
            opts = self.options(inst, st)
            if not opts:
                return {"nearest": None}
            prev = self._prev(inst, st)
            st = self.apply(inst, st, min(opts, key=lambda o: inst["delay"][prev][o.label]).label)
        return {"nearest": self.objective(inst, st)}

    # ------------------------------------------------------------------ constructive
    def start(self, inst):
        return {"decisions": [], "free": dict(inst["caps"])}

    def done(self, inst, st):
        return len(st["decisions"]) == len(self.slots(inst))

    def _slot(self, inst, st):
        return self.slots(inst)[len(st["decisions"])]

    def _prev(self, inst, st):
        c, i = self._slot(inst, st)
        return inst["chains"][c]["ingress"] if i == 0 else st["decisions"][-1]

    def options(self, inst, st):
        c, i = self._slot(inst, st)
        need = self.need(inst, c, i)
        prev = self._prev(inst, st)
        eg = inst["chains"][c]["egress"]
        D = inst["delay"]
        return [Option(n, f"node {n} ({st['free'][n]} free cores)",
                       f"+{D[prev][n]:.1f} ms from the previous hop {prev}, {D[n][eg]:.1f} ms from here to the "
                       f"egress {eg}, {st['free'][n] - need} cores left after")
                for n in inst["nodes"] if st["free"][n] >= need]

    def apply(self, inst, st, label):
        c, i = self._slot(inst, st)
        free = dict(st["free"])
        free[label] -= self.need(inst, c, i)
        return {"decisions": st["decisions"] + [label], "free": free}

    def _latency(self, inst, decisions, complete_only=False):
        D = inst["delay"]
        tot, k = 0.0, 0
        for ch in inst["chains"]:
            L = len(ch["vnfs"])
            seg = decisions[k:k + L]
            k += L
            if not seg:
                break
            hops = [ch["ingress"]] + seg + ([ch["egress"]] if len(seg) == L else [])
            tot += sum(D[a][b] for a, b in zip(hops, hops[1:]))
        return round(tot, 4)

    def objective(self, inst, st):
        if any(v < 0 for v in st["free"].values()):
            return None
        return self._latency(inst, st["decisions"]) if self.done(inst, st) else None

    def partial(self, inst, st):
        return self._latency(inst, st["decisions"])

    def greedy_score(self, inst, st, opt):
        c, _ = self._slot(inst, st)
        D = inst["delay"]
        return D[self._prev(inst, st)][opt.label] + D[opt.label][inst["chains"][c]["egress"]]

    def oracle(self, inst, st, ref):
        sol = (ref.get("exact") or {}).get("solution")
        return sol[len(st["decisions"])] if sol else None

    def encode(self, inst, st, opts, encoding):
        c, i = self._slot(inst, st)
        ch = inst["chains"][c]
        placed = st["decisions"][len(st["decisions"]) - i:] if i else []
        state = {
            "goal": "Place each virtual network function of each service chain on a node with enough free "
                    "cores so that the total latency of all chains (ingress -> VNFs in order -> egress, along "
                    "minimum-delay paths) is as low as possible.",
            "links_delay_ms": [f"{a}-{b} {d}" for a, b, d in inst["links"]],
            "nodes_free_cores": {n: st["free"][n] for n in inst["nodes"] if st["free"][n] > 0},
            "current_chain": {"ingress": ch["ingress"], "egress": ch["egress"],
                              "vnfs": [f"{v} ({VNF_TYPES[v]} cores)" for v in ch["vnfs"]],
                              "already_placed": placed},
            "vnf_to_place": f"{ch['vnfs'][i]} ({VNF_TYPES[ch['vnfs'][i]]} cores), position {i + 1} of {len(ch['vnfs'])}",
            "chains_after_this_one": [{"ingress": x["ingress"], "egress": x["egress"], "vnfs": x["vnfs"]}
                                      for x in inst["chains"][c + 1:]],
        }
        crit = {o.label: o.text + (f"; {o.assisted}" if encoding == "assisted" else "") for o in opts}
        return state, choice(f"On which node should the {ch['vnfs'][i]} of chain {ch['ingress']}->{ch['egress']} run?", crit)

    # ------------------------------------------------------------------ selection
    def selection_context(self, inst, encoding, cands=None):
        return {"goal": "Each candidate places every VNF of every chain. Pick the one with the lowest total "
                        "chain latency that does not use more cores than a node has.",
                "links_delay_ms": [f"{a}-{b} {d}" for a, b, d in inst["links"]],
                "node_cores": {n: c for n, c in inst["caps"].items() if c > 0},
                "chains": [{"ingress": c["ingress"], "egress": c["egress"],
                            "vnfs": [f"{v} ({VNF_TYPES[v]} cores)" for v in c["vnfs"]]} for c in inst["chains"]]}

    def describe(self, inst, st, encoding):
        out, k = [], 0
        for ch in inst["chains"]:
            L = len(ch["vnfs"])
            out.append(" > ".join([ch["ingress"]] + st["decisions"][k:k + L] + [ch["egress"]]))
            k += L
        if encoding == "assisted":
            used = {n: inst["caps"][n] - f for n, f in st["free"].items() if inst["caps"][n] - f > 0}
            return {"chains": out, "cores_used_per_node": used}
        return {"chains": out}

    def candidates(self, inst, ref, k, rng):
        valid = super().candidates(inst, ref, max(2, k - 1), rng)
        out = list(valid)
        if valid and len(out) < k:  # an over-subscribed but low-latency candidate: everything at the closest node
            base = valid[0]
            dec = list(base["decisions"])
            for j, (c, i) in enumerate(self.slots(inst)):
                ch = inst["chains"][c]
                dec[j] = min(inst["nodes"], key=lambda n: inst["delay"][ch["ingress"]][n] + inst["delay"][n][ch["egress"]])
            free = dict(inst["caps"])
            for j, (c, i) in enumerate(self.slots(inst)):
                free[dec[j]] -= self.need(inst, c, i)
            out.append({"decisions": dec, "free": free})
        return out[:k]
