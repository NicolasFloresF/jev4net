"""O9 — Capacitated network design (SNDlib-style modular link dimensioning).

Install integer numbers of capacity modules on candidate links so that all demands can be routed
(splittable multi-commodity flow) at minimum installation cost. Two decision forms:

* **O9 design_selection** (selection mode): pick the cheapest *valid* plan among K candidates —
  the optimum, LP round-up, shortest-path dimensioning, greedy module removal, and cheaper but
  under-provisioned plans that cannot carry the traffic. Raw shows each plan's modules; assisted
  adds its cost and capacity totals, never whether it is valid.
* **O9b design_feasibility** (meta, noul): can every demand be carried within budget B? B is set at
  -30%..+30% around the optimum. Assisted adds the LP lower bound and a heuristic upper bound.

Instances: REPETITA topologies (module = ``module_gbps``, cost proportional to link length) or
SNDlib native-format files (``sndlib_dir``; all module types, pre-installed capacity and setup
costs are honoured).
"""

from __future__ import annotations

import glob
import math
import os
import random
import re

import networkx as nx

from .. import milp, topo as T
from ..client import noul
from ..core import MetaProblem, Problem

# ----------------------------------------------------------------------------- instances


def parse_sndlib(path: str) -> dict:
    """Parse an SNDlib native-format network file (NODES / LINKS / DEMANDS sections)."""
    txt = open(path).read()

    def section(name):
        m = re.search(name + r"\s*\((.*?)\n\s*\)", txt, re.S)
        return [l.strip() for l in m.group(1).splitlines() if l.strip() and not l.strip().startswith("#")] if m else []

    nodes = [l.split()[0] for l in section("NODES")]
    links = []
    for l in section("LINKS"):
        m = re.match(r"(\S+)\s*\(\s*(\S+)\s+(\S+)\s*\)\s*(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s*\((.*)\)", l)
        if not m:
            continue
        _, a, b, pre_cap, pre_cost, _rc, setup, mods = m.groups()
        nums = [float(x) for x in mods.split()]
        links.append({"a": a, "b": b, "pre_cap": float(pre_cap), "setup": float(setup),
                      "modules": [[nums[i], nums[i + 1]] for i in range(0, len(nums) - 1, 2)]})
    demands = []
    for l in section("DEMANDS"):
        m = re.match(r"(\S+)\s*\(\s*(\S+)\s+(\S+)\s*\)\s*(\S+)\s+(\S+)", l)
        if m and float(m.group(5)) > 0:
            demands.append([m.group(2), m.group(3), float(m.group(5))])
    return {"nodes": nodes, "links": links, "demands": demands}


def design_instances(args: dict, n: int, seed: int, prefix: str) -> list[dict]:
    out = []
    if args.get("sndlib_dir"):
        files = sorted(glob.glob(os.path.join(args["sndlib_dir"], "*.txt")))
        for f in files[:n]:
            net = parse_sndlib(f)
            net.update({"id": f"{prefix}-{os.path.basename(f)[:-4]}", "kmax": args.get("kmax", 8),
                        "unit": args.get("unit", "")})
            out.append(net)
        return out
    names = args.get("topologies") or T.repetita_names(max_nodes=args.get("max_nodes", 14), min_nodes=args.get("min_nodes", 7))
    M = args.get("module_gbps", 10.0)
    load = args.get("load", 1.0)
    rng = random.Random(seed)
    combos = [(t, tm) for t in names for tm in range(5)]
    rng.shuffle(combos)
    for t, tm in combos[:n]:
        topo = T.load_repetita(t, tm)
        links = []
        for a, b, _cap, dl, _w in topo.links:
            km = dl * 200.0
            links.append({"a": a, "b": b, "pre_cap": 0.0, "setup": 0.0,
                          "modules": [[M, round(1.0 + km / 100.0, 2)]]})
        dem = [[s, d, v] for (s, d), v in topo.demands.items() if v > 0]
        tot = sum(v for _, _, v in dem)
        f = load * M * len(topo.nodes) / tot
        dem = [[s, d, round(v * f, 4)] for s, d, v in dem if v * f >= 0.01 * M]
        out.append({"id": f"{prefix}-{t}-tm{tm}", "nodes": topo.nodes, "links": links, "demands": dem,
                    "kmax": args.get("kmax", 8), "unit": "Gbit/s"})
    return out


# ----------------------------------------------------------------------------- models


def _flow(s, inst, cap_expr):
    """Source-aggregated multi-commodity flow; link capacity (both directions together) <= cap_expr[e]."""
    srcs = sorted({d[0] for d in inst["demands"]})
    dem: dict = {}
    for a, b, v in inst["demands"]:
        dem.setdefault(a, {})
        dem[a][b] = dem[a].get(b, 0.0) + v
    arcs = []
    for e, l in enumerate(inst["links"]):
        arcs += [(e, l["a"], l["b"]), (e, l["b"], l["a"])]
    f = {(src, k): s.NumVar(0, s.infinity(), "") for src in srcs for k in range(len(arcs))}
    for src in srcs:
        for v in inst["nodes"]:
            out_ = [f[(src, k)] for k, (_, a, b) in enumerate(arcs) if a == v]
            in_ = [f[(src, k)] for k, (_, a, b) in enumerate(arcs) if b == v]
            rhs = sum(dem[src].values()) if v == src else -dem[src].get(v, 0.0)
            s.Add(sum(out_) - sum(in_) == rhs)
    for e in range(len(inst["links"])):
        s.Add(sum(f[(src, k)] for src in srcs for k, (ee, _, _) in enumerate(arcs) if ee == e) <= cap_expr[e])


def design_model(inst, relax=False, backend="SCIP"):
    s = milp.new_solver("GLOP" if relax else backend)
    y, z, cap, cost = [], [], [], []
    for e, l in enumerate(inst["links"]):
        ye = [(s.NumVar(0, inst["kmax"], "") if relax else s.IntVar(0, inst["kmax"], f"y{e}_{m}"))
              for m in range(len(l["modules"]))]
        y.append(ye)
        cap.append(l["pre_cap"] + sum(c * v for (c, _), v in zip(l["modules"], ye)))
        cst = sum(k * v for (_, k), v in zip(l["modules"], ye))
        if l["setup"] > 0:
            ze = s.NumVar(0, 1, "") if relax else s.BoolVar("")
            for v in ye:
                s.Add(v <= inst["kmax"] * ze)
            cst = cst + l["setup"] * ze
            z.append(ze)
        cost.append(cst)
    _flow(s, inst, cap)
    s.Minimize(sum(cost))
    return s, y


def plan_cost(inst, plan) -> float:
    c = 0.0
    for l, ye in zip(inst["links"], plan):
        c += sum(k * v for (_, k), v in zip(l["modules"], ye))
        if l["setup"] > 0 and any(ye):
            c += l["setup"]
    return round(c, 4)


def plan_feasible(inst, plan) -> bool:
    s = milp.new_solver("GLOP")
    caps = [l["pre_cap"] + sum(c * v for (c, _), v in zip(l["modules"], ye)) for l, ye in zip(inst["links"], plan)]
    U = s.NumVar(0, s.infinity(), "U")
    _flow(s, inst, [c * U for c in caps])
    s.Minimize(U)
    r = milp.solve(s, 30)
    return r.ok and r.value <= 1.0 + 1e-6


def sp_dimensioning(inst, factor=1.0):
    """Route every demand on its cheapest path (cost per unit of capacity) and round loads up."""
    g = nx.Graph()
    for e, l in enumerate(inst["links"]):
        c, k = min(l["modules"], key=lambda m: m[1] / m[0])
        g.add_edge(l["a"], l["b"], w=k / c, e=e)
    load = [0.0] * len(inst["links"])
    for a, b, v in inst["demands"]:
        p = nx.shortest_path(g, a, b, weight="w")
        for x, y_ in zip(p, p[1:]):
            load[g[x][y_]["e"]] += v
    plan = []
    for l, ld in zip(inst["links"], load):
        need = max(0.0, ld * factor - l["pre_cap"])
        m = min(range(len(l["modules"])), key=lambda i: l["modules"][i][1] / l["modules"][i][0])
        ye = [0] * len(l["modules"])
        ye[m] = min(inst["kmax"], math.ceil(need / l["modules"][m][0] - 1e-9)) if need > 0 else 0
        plan.append(ye)
    return plan


def greedy_drop(inst, plan):
    plan = [list(x) for x in plan]
    improved = True
    while improved:
        improved = False
        order = sorted(((l["modules"][m][1], e, m) for e, l in enumerate(inst["links"]) for m in range(len(l["modules"]))
                        if plan[e][m] > 0), reverse=True)
        for _, e, m in order:
            plan[e][m] -= 1
            if plan_feasible(inst, plan):
                improved = True
                break
            plan[e][m] += 1
    return plan


def design_reference(inst, time_limit_s=120.0, threads=4) -> dict:
    s, y = design_model(inst)
    r = milp.solve(s, time_limit_s, threads=threads)
    out = r.as_dict()
    if r.ok:
        out["solution"] = [[int(round(v.solution_value())) for v in ye] for ye in y]
    lp, _ = design_model(inst, relax=True)
    out["lp_bound"] = milp.solve(lp, 60).value
    sp = sp_dimensioning(inst)
    out["sp_dimensioning"] = plan_cost(inst, sp) if plan_feasible(inst, sp) else None
    gd = greedy_drop(inst, sp)
    out["greedy_drop"] = plan_cost(inst, gd)
    out["greedy_drop_plan"] = gd
    return out


def _links_text(inst):
    unit = inst.get("unit", "")
    out = []
    for l in inst["links"]:
        mods = ", ".join(f"{c:g}{unit and ' ' + unit} for {k:g}" for c, k in l["modules"])
        extra = (f"; already has {l['pre_cap']:g}" if l["pre_cap"] else "") + (f"; setup {l['setup']:g}" if l["setup"] else "")
        out.append(f"{l['a']}-{l['b']}: module {mods}{extra}")
    return out


# ----------------------------------------------------------------------------- O9 selection


class DesignSelection(Problem):
    code = "O9"
    name = "design_selection"
    title = "Network design (pick the cheapest valid plan)"
    sense = "min"
    modes = ("selection",)
    objective_name = "installation cost"
    selection_instructions = "Which candidate is the cheapest plan that can still carry every demand?"

    def instances(self, n, seed):
        return design_instances(self.args, n, seed, "O9")

    def exact(self, inst, time_limit_s=120.0):
        return design_reference(inst, time_limit_s, int(self.args.get("exact_threads", 4)))

    def build_milp(self, inst):
        s, y = design_model(inst)
        return s, (lambda: [[int(round(v.solution_value())) for v in ye] for ye in y])

    def baselines(self, inst, beams=(3,), seed=0):
        sp = sp_dimensioning(inst)
        gd = greedy_drop(inst, sp)
        return {"sp_dimensioning": plan_cost(inst, sp) if plan_feasible(inst, sp) else None,
                "greedy_drop": plan_cost(inst, gd)}

    def objective(self, inst, st):
        return plan_cost(inst, st["decisions"]) if plan_feasible(inst, st["decisions"]) else None

    def candidates(self, inst, ref, k, rng):
        ex = ref.get("exact") or {}
        plans = []
        if ex.get("solution"):
            plans.append(ex["solution"])
        lp, y = design_model(inst, relax=True)
        if milp.solve(lp, 60).ok:
            plans.append([[min(inst["kmax"], math.ceil(v.solution_value() - 1e-6)) for v in ye] for ye in y])
        sp = sp_dimensioning(inst)
        plans.append(sp)
        plans.append(ex.get("greedy_drop_plan") or greedy_drop(inst, sp))
        uniq = []
        for p in plans:
            if p not in uniq and plan_feasible(inst, p):
                uniq.append(p)
        valid = uniq[: max(2, k - 2)]
        # cheaper, under-provisioned plans: remove one module from a used link of a valid plan
        bad = []
        for base in valid:
            used = [(e, m) for e, ye in enumerate(base) for m, v in enumerate(ye) if v > 0]
            rng.shuffle(used)
            for e, m in used:
                p = [list(x) for x in base]
                p[e][m] -= 1
                if p not in valid and p not in bad and not plan_feasible(inst, p):
                    bad.append(p)
                    break
            if len(valid) + len(bad) >= k:
                break
        return [{"decisions": p} for p in (valid + bad)[:k]]

    def selection_context(self, inst, encoding, cands=None):
        return {"goal": "Each candidate installs capacity modules on links. A plan is valid only if every demand can be "
                        "routed (traffic may be split over several paths) without exceeding any link's installed "
                        "capacity, counting both directions together. Pick the cheapest valid plan.",
                "links": _links_text(inst),
                "demands": [f"{a}>{b} {v:g}" for a, b, v in inst["demands"]]}

    def describe(self, inst, st, encoding):
        mods = {f"{l['a']}-{l['b']}": (ye[0] if len(ye) == 1 else ye) for l, ye in zip(inst["links"], st["decisions"]) if any(ye)}
        d = {"modules_per_link": mods}
        if encoding == "assisted":
            d["total_cost"] = plan_cost(inst, st["decisions"])
            d["total_installed_capacity"] = round(sum(l["pre_cap"] + sum(c * v for (c, _), v in zip(l["modules"], ye))
                                                      for l, ye in zip(inst["links"], st["decisions"])), 2)
        return d

    def signature(self, st):
        return str(st["decisions"])


# ----------------------------------------------------------------------------- O9b feasibility


class DesignFeasibility(MetaProblem):
    code = "O9b"
    name = "design_feasibility"
    title = "Network design budget feasibility"
    deltas = (-0.3, -0.15, -0.05, 0.05, 0.15, 0.3)

    def items(self, n, seed):
        from ..refs import reference_for

        base = DesignSelection(**self.args)
        nets = design_instances(self.args, max(1, math.ceil(n / len(self.deltas))) + 4, seed, "O9")
        items = []
        for net in nets:
            ref = reference_for(base, net, self.args.get("time_limit_s", 120))
            ex = ref["exact"]
            if ex.get("value") is None:
                continue
            opt, bound = ex["value"], ex.get("bound") or ex["value"]
            for dl in self.deltas:
                B = round(opt * (1 + dl), 2)
                if B >= opt - 1e-6:
                    truth = "true"
                elif B < bound - 1e-6:
                    truth = "false"
                else:
                    continue  # between bound and incumbent: unknown, skip
                items.append({"id": f"{net['id']}-b{dl:+.2f}", "net": net, "budget": B, "truth": truth, "delta": dl,
                              "lp": ex.get("lp_bound"), "ub": ex.get("greedy_drop"), "opt": opt})
        rng = random.Random(seed)
        rng.shuffle(items)
        split = max(1, len(items) // 3)
        return items[split:split + n] if len(items) > split else items, items[:split]

    def encode(self, item, encoding, shots):
        net = item["net"]
        state = {"goal": "Decide whether capacity modules can be installed on the links below, for a total cost of at "
                         "most the budget, so that every demand can be routed (traffic may be split over paths; "
                         "both directions of a link share its capacity).",
                 "links": _links_text(net),
                 "demands": [f"{a}>{b} {v:g}" for a, b, v in net["demands"]],
                 "budget": item["budget"]}
        if encoding == "assisted":
            state["lp_relaxation_lower_bound"] = round(item["lp"], 2) if item["lp"] else None
            state["heuristic_plan_cost"] = item["ub"]
        if shots:
            state["solved_examples"] = [{"budget_vs_heuristic_plan": f"{s['budget'] / s['ub']:.2f}x" if s["ub"] else None,
                                         "budget_vs_lp_bound": f"{s['budget'] / s['lp']:.2f}x" if s["lp"] else None,
                                         "feasible": s["truth"] == "true"} for s in shots]
        q = noul("Can every demand be carried by a plan that costs no more than the budget?",
                 true="Yes, some plan within the budget carries all demands.",
                 false="No, every plan that carries all demands costs more than the budget.")
        return state, q

    def truth(self, item):
        return item["truth"]

    def extra(self, item, pred, dist):
        return {"delta": item["delta"], "p_true": dist.get("true")}

    def classical(self, test, pool):
        out = {"lp_rule": [], "heuristic_rule": [], "midpoint_rule": []}
        for it in test:
            lp, ub, B = it["lp"] or 0, it["ub"] or math.inf, it["budget"]
            out["lp_rule"].append("true" if B >= lp else "false")
            out["heuristic_rule"].append("true" if B >= ub else "false")
            out["midpoint_rule"].append("true" if B >= (lp + ub) / 2 else "false")
        return out
