"""O6 — Wi-Fi channel assignment (weighted minimum co-channel interference).

Access points in a floor area are given channels one at a time (highest interference degree
first). Interference between two APs on the same channel decays with distance as (10 m / d)^3
(log-distance path loss, exponent 3; capped at 1, ignored beyond 60 m). Variation: the 2.4 GHz band
(three non-overlapping channels) or 5 GHz (eight 20 MHz channels, with more APs).

Exact reference: MILP (weighted max-k-cut form). Classical baselines: greedy least added
interference, and least-congested channel (fewest neighbours on it) — what AP auto-channel does.
"""

from __future__ import annotations

import math
import random

from .. import milp
from ..client import choice
from ..core import Option, Problem

BANDS = {"2.4ghz": ["ch1", "ch6", "ch11"],
         "5ghz": ["ch36", "ch40", "ch44", "ch48", "ch149", "ch153", "ch157", "ch161"]}


class ChannelAssignment(Problem):
    code = "O6"
    name = "channel_assignment"
    title = "Wi-Fi channel assignment"
    sense = "min"
    objective_name = "co-channel interference"
    selection_instructions = "Which candidate channel plan has the lowest total co-channel interference?"

    def instances(self, n, seed):
        a = self.args
        band = a.get("band", "2.4ghz")
        N = a.get("n_aps", 20 if band == "2.4ghz" else 30)
        W, H = a.get("width_m", 100 if band == "2.4ghz" else 80), a.get("height_m", 60 if band == "2.4ghz" else 50)
        out = []
        for i in range(n):
            rng = random.Random(seed * 104729 + i)
            pos = []
            while len(pos) < N:
                p = (round(rng.uniform(0, W), 1), round(rng.uniform(0, H), 1))
                if all(math.dist(p, q) >= 5 for q in pos):
                    pos.append(p)
            names = [f"AP{j + 1}" for j in range(N)]
            w = {}
            for x in range(N):
                for y in range(x + 1, N):
                    d = math.dist(pos[x], pos[y])
                    if d < 60:
                        val = min(1.0, (10 / d) ** 3)
                        if val >= 0.01:
                            w[f"{names[x]}|{names[y]}"] = round(val, 4)
            deg = {v: 0.0 for v in names}
            for k, v in w.items():
                a_, b_ = k.split("|")
                deg[a_] += v
                deg[b_] += v
            order = sorted(names, key=lambda v: -deg[v])
            out.append({"id": f"O6-{band}-{N}ap-s{seed}-{i:03d}", "band": band, "channels": BANDS[band],
                        "aps": names, "pos": dict(zip(names, pos)), "w": w, "order": order})
        return out

    @staticmethod
    def _nbrs(inst):
        nb: dict[str, dict[str, float]] = {v: {} for v in inst["aps"]}
        for k, v in inst["w"].items():
            a, b = k.split("|")
            nb[a][b] = v
            nb[b][a] = v
        return nb

    def _interf(self, inst, assign):
        return round(sum(v for k, v in inst["w"].items()
                         if (lambda a, b: a in assign and b in assign and assign[a] == assign[b])(*k.split("|"))), 9)

    def build_milp(self, inst):
        # SCIP proves 2.4 GHz instances optimal in about a second; with eight channels the LP bound
        # is weak and CP-SAT finds much better plans in the same time (the reference is then
        # "best known", see the report's optimality column).
        s = milp.new_solver(self.args.get("exact_backend", "SCIP" if inst["band"] == "2.4ghz" else "SAT"))
        C, A = inst["channels"], inst["aps"]
        x = {(a, c): s.BoolVar("") for a in A for c in C}
        for a in A:
            s.Add(sum(x[(a, c)] for c in C) == 1)
        s.Add(x[(inst["order"][0], C[0])] == 1)  # symmetry breaking
        obj = []
        for k, v in inst["w"].items():
            a, b = k.split("|")
            y = s.NumVar(0, 1, "")
            for c in C:
                s.Add(y >= x[(a, c)] + x[(b, c)] - 1)
            obj.append(v * y)
        s.Minimize(sum(obj))

        def decode():
            return {a: next(c for c in C if x[(a, c)].solution_value() > 0.5) for a in A}

        return s, decode

    def extra_baselines(self, inst):
        nb = self._nbrs(inst)
        assign: dict[str, str] = {}
        for a in inst["order"]:
            cnt = {c: sum(1 for b in nb[a] if assign.get(b) == c) for c in inst["channels"]}
            assign[a] = min(inst["channels"], key=lambda c: cnt[c])
        return {"least_congested": self._interf(inst, assign)}

    # ------------------------------------------------------------------ constructive
    def start(self, inst):
        return {"decisions": [], "assign": {}}

    def done(self, inst, st):
        return len(st["decisions"]) == len(inst["aps"])

    def _cur(self, inst, st):
        return inst["order"][len(st["decisions"])]

    def options(self, inst, st):
        a = self._cur(inst, st)
        nb = self._nbrs(inst)
        out = []
        for c in inst["channels"]:
            same = [(b, w) for b, w in nb[a].items() if st["assign"].get(b) == c]
            near = min((math.dist(inst["pos"][a], inst["pos"][b]) for b, _ in same), default=None)
            txt = (f"adds interference {sum(w for _, w in same):.2f} from {len(same)} neighbouring APs already on {c}"
                   + (f" (nearest {near:.0f} m)" if near is not None else ""))
            out.append(Option(c, f"channel {c[2:]}", txt))
        return out

    def apply(self, inst, st, label):
        a = self._cur(inst, st)
        return {"decisions": st["decisions"] + [label], "assign": {**st["assign"], a: label}}

    def objective(self, inst, st):
        return self._interf(inst, st["assign"]) if self.done(inst, st) else None

    def partial(self, inst, st):
        return self._interf(inst, st["assign"])

    def greedy_score(self, inst, st, opt):
        a = self._cur(inst, st)
        nb = self._nbrs(inst)
        added = sum(w for b, w in nb[a].items() if st["assign"].get(b) == opt.label)
        used = sum(1 for v in st["assign"].values() if v == opt.label)
        return added + 1e-6 * used

    def oracle(self, inst, st, ref):
        sol = (ref.get("exact") or {}).get("solution")
        if not sol:
            return None
        # channels are interchangeable: map the optimal colouring onto the labels used so far
        perm: dict[str, str] = {}
        for ap, c in st["assign"].items():
            perm.setdefault(sol[ap], c)
        a = self._cur(inst, st)
        if sol[a] in perm:
            return perm[sol[a]]
        free = [c for c in inst["channels"] if c not in perm.values()]
        return free[0] if free else None

    def signature(self, st):
        # canonical up to channel relabelling
        canon, seen = [], {}
        for c in st["decisions"]:
            seen.setdefault(c, len(seen))
            canon.append(seen[c])
        return str(canon)

    def encode(self, inst, st, opts, encoding):
        a = self._cur(inst, st)
        state = {
            "goal": f"Give every Wi-Fi access point one of the channels {', '.join(c[2:] for c in inst['channels'])} so "
                    "that total interference between APs sharing a channel is as low as possible. Interference "
                    "between two APs on the same channel falls with distance as (10 m / distance)^3 and is "
                    "negligible beyond 60 m. APs are assigned one at a time.",
            "access_points_xy_m": {v: list(inst["pos"][v]) for v in inst["aps"]},
            "channels_assigned": {v: c[2:] for v, c in st["assign"].items()},
            "ap_to_assign": a,
        }
        crit = {o.label: o.text + (f"; {o.assisted}" if encoding == "assisted" else "") for o in opts}
        return state, choice(f"Which channel should {a} use?", crit)

    def selection_context(self, inst, encoding, cands=None):
        return {"goal": "Each candidate gives every access point a channel. Pick the plan with the lowest total "
                        "interference between APs on the same channel; interference between two such APs is "
                        "(10 m / distance)^3, negligible beyond 60 m.",
                "access_points_xy_m": {v: list(inst["pos"][v]) for v in inst["aps"]}}

    def describe(self, inst, st, encoding):
        plan = {c[2:]: [a for a in inst["aps"] if st["assign"].get(a) == c] for c in inst["channels"]}
        if encoding == "assisted":
            nb = self._nbrs(inst)
            pairs = sorted(((w, f"{a}-{b}") for a in inst["aps"] for b, w in nb[a].items()
                            if a < b and st["assign"][a] == st["assign"][b]), reverse=True)[:8]
            return {"plan": plan, "strongest_cochannel_pairs": [p for _, p in pairs]}
        return {"plan": plan}
