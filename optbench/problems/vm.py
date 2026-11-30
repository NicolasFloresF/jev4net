"""O3 — Online VM placement (two-dimensional bin packing: vCPU and memory).

VMs arrive one at a time and are placed on an open host that fits, or on a new host; the goal is
the fewest hosts. The model faces the *online* problem; the reference is the *offline* optimum
(MILP), so the gap is a competitive ratio. Only hosts that can fit the VM are offered — a real
scheduler filters infeasible hosts, so the decision is about packing quality, not arithmetic.

VM sizes follow Azure general-purpose / compute / memory-optimised families (2-32 vCPU at 2, 4 or
8 GB per vCPU). A CSV of the Azure Packing Trace 2020 VM types (columns ``core``, ``memory`` as
fractions of a machine) can be passed as ``vm_types_csv`` instead.

Classical baselines: First-Fit, Best-Fit (online) and First-Fit-Decreasing (offline).
"""

from __future__ import annotations

import csv
import math
import random

from .. import milp
from ..client import choice
from ..core import Option, Problem

SKUS = [  # (vCPU, GB per vCPU, weight) – Azure D (4), F (2), E (8) series
    (2, 4, 6), (4, 4, 6), (8, 4, 4), (16, 4, 2), (32, 4, 1),
    (2, 2, 3), (4, 2, 3), (8, 2, 2), (16, 2, 1),
    (2, 8, 2), (4, 8, 2), (8, 8, 2), (16, 8, 1), (32, 8, 0.5),
]


class VMPlacement(Problem):
    code = "O3"
    name = "vm_placement"
    title = "Online VM placement"
    sense = "min"
    objective_name = "hosts"
    selection_instructions = "Which candidate placement uses the fewest hosts?"

    def instances(self, n, seed):
        a = self.args
        nv = a.get("n_vms", 30)
        hc, hm = a.get("host_cpu", 32), a.get("host_mem", 128)
        types = None
        if a.get("vm_types_csv"):
            with open(a["vm_types_csv"]) as f:
                types = [(max(1, round(float(r["core"]) * hc)), max(1, round(float(r["memory"]) * hm)))
                         for r in csv.DictReader(f)]
        out = []
        for i in range(n):
            rng = random.Random(seed * 7919 + i)
            vms = []
            while len(vms) < nv:
                if types:
                    c, m = rng.choice(types)
                else:
                    c, g, _ = rng.choices(SKUS, weights=[s[2] for s in SKUS])[0]
                    m = c * g
                if c <= hc and m <= hm:  # SKUs larger than a host are never offered
                    vms.append([c, m])
            out.append({"id": f"O3-{nv}vm-s{seed}-{i:03d}", "host_cpu": hc, "host_mem": hm, "vms": vms})
        return out

    # ------------------------------------------------------------------ model
    def lower_bound(self, inst):
        hc, hm = inst["host_cpu"], inst["host_mem"]
        return max(math.ceil(sum(v[0] for v in inst["vms"]) / hc), math.ceil(sum(v[1] for v in inst["vms"]) / hm))

    def ffd(self, inst):
        hc, hm = inst["host_cpu"], inst["host_mem"]
        order = sorted(range(len(inst["vms"])), key=lambda i: -(inst["vms"][i][0] / hc + inst["vms"][i][1] / hm))
        hosts: list[list[int]] = []
        assign = [0] * len(inst["vms"])
        for i in order:
            c, m = inst["vms"][i]
            for h, (uc, um) in enumerate(hosts):
                if uc + c <= hc and um + m <= hm:
                    hosts[h] = [uc + c, um + m]
                    assign[i] = h
                    break
            else:
                hosts.append([c, m])
                assign[i] = len(hosts) - 1
        return len(hosts), assign

    def build_milp(self, inst):
        hc, hm = inst["host_cpu"], inst["host_mem"]
        ub, _ = self.ffd(inst)
        nv = len(inst["vms"])
        s = milp.new_solver("SCIP")
        y = [s.BoolVar(f"y{b}") for b in range(ub)]
        x = [[s.BoolVar(f"x{i}_{b}") for b in range(ub)] for i in range(nv)]
        for i in range(nv):
            s.Add(sum(x[i]) == 1)
            for b in range(ub):
                if b > i:  # symmetry breaking: VM i only on hosts 0..i
                    s.Add(x[i][b] == 0)
        for b in range(ub):
            s.Add(sum(inst["vms"][i][0] * x[i][b] for i in range(nv)) <= hc * y[b])
            s.Add(sum(inst["vms"][i][1] * x[i][b] for i in range(nv)) <= hm * y[b])
            if b + 1 < ub:
                s.Add(y[b] >= y[b + 1])
        s.Add(sum(y) >= self.lower_bound(inst))
        s.Minimize(sum(y))

        def decode():
            return [max(range(ub), key=lambda b: x[i][b].solution_value()) for i in range(nv)]

        return s, decode

    def extra_baselines(self, inst):
        out = {"first_fit": None, "ffd_offline": float(self.ffd(inst)[0]), "lower_bound": float(self.lower_bound(inst))}
        st = self.start(inst)
        while not self.done(inst, st):
            st = self.apply(inst, st, self.options(inst, st)[0].label)  # options are in opening order
        out["first_fit"] = self.objective(inst, st)
        return out

    # ------------------------------------------------------------------ constructive
    def start(self, inst):
        return {"decisions": [], "hosts": []}

    def done(self, inst, st):
        return len(st["decisions"]) == len(inst["vms"])

    def options(self, inst, st):
        hc, hm = inst["host_cpu"], inst["host_mem"]
        c, m = inst["vms"][len(st["decisions"])]
        out = []
        for h, (uc, um) in enumerate(st["hosts"]):
            if uc + c <= hc and um + m <= hm:
                out.append(Option(f"H{h + 1}", f"host H{h + 1} (in use: {uc}/{hc} vCPU, {um}/{hm} GB)",
                                  f"after placing: {(uc + c) / hc:.0%} vCPU, {(um + m) / hm:.0%} memory; "
                                  f"left {hc - uc - c} vCPU, {hm - um - m} GB"))
        out.append(Option("NEW", "open a new empty host",
                           f"hosts in use would become {len(st['hosts']) + 1}; new host left with "
                           f"{hc - c} vCPU, {hm - m} GB"))
        return out

    def apply(self, inst, st, label):
        c, m = inst["vms"][len(st["decisions"])]
        hosts = [list(h) for h in st["hosts"]]
        if label == "NEW":
            hosts.append([c, m])
            h = len(hosts) - 1
        else:
            h = int(label[1:]) - 1
            hosts[h][0] += c
            hosts[h][1] += m
        return {"decisions": st["decisions"] + [h], "hosts": hosts}

    def objective(self, inst, st):
        hc, hm = inst["host_cpu"], inst["host_mem"]
        if any(uc > hc or um > hm for uc, um in st["hosts"]):
            return None  # overloaded host (only selection candidates can be like this)
        return float(len(st["hosts"]))

    def partial(self, inst, st):  # fewer hosts, then fuller hosts
        hc, hm = inst["host_cpu"], inst["host_mem"]
        waste = sum((hc - uc) / hc + (hm - um) / hm for uc, um in st["hosts"])
        return len(st["hosts"]) + 1e-3 * waste

    def greedy_score(self, inst, st, opt):  # Best-Fit: least normalised slack left behind
        hc, hm = inst["host_cpu"], inst["host_mem"]
        c, m = inst["vms"][len(st["decisions"])]
        if opt.label == "NEW":
            return 10.0
        uc, um = st["hosts"][int(opt.label[1:]) - 1]
        return (hc - uc - c) / hc + (hm - um - m) / hm

    def oracle(self, inst, st, ref):
        sol = (ref.get("exact") or {}).get("solution")
        if not sol:
            return None
        i = len(st["decisions"])
        # map the optimal bins onto hosts in the order the oracle opened them
        mapping: dict[int, int] = {}
        for j, h in enumerate(st["decisions"]):
            mapping.setdefault(sol[j], h)
        b = sol[i]
        if b in mapping:
            return f"H{mapping[b] + 1}"
        return "NEW"

    def encode(self, inst, st, opts, encoding):
        hc, hm = inst["host_cpu"], inst["host_mem"]
        c, m = inst["vms"][len(st["decisions"])]
        rest = inst["vms"][len(st["decisions"]) + 1:]
        state = {
            "goal": f"Place virtual machines, as they arrive, on identical hosts ({hc} vCPU, {hm} GB each) "
                    "using as few hosts as possible. A VM cannot be moved once placed and future VMs are unknown.",
            "hosts_in_use": [f"H{h + 1}: {uc}/{hc} vCPU, {um}/{hm} GB used" for h, (uc, um) in enumerate(st["hosts"])],
            "arriving_vm": f"{c} vCPU, {m} GB",
            "vms_still_to_arrive": len(rest),
        }
        crit = {o.label: o.text + (f"; {o.assisted}" if encoding == "assisted" else "") for o in opts}
        return state, choice(f"Where should the arriving VM ({c} vCPU, {m} GB) be placed?", crit)

    # ------------------------------------------------------------------ selection
    def candidates(self, inst, ref, k, rng):
        """Valid placements (oracle, greedy, noisy rollouts) plus invalid ones that save a host by
        overloading another — so the choice needs a capacity check, not just counting hosts."""
        valid = super().candidates(inst, ref, max(2, k - k // 2), rng)
        out = list(valid)
        for base in valid:
            if len(out) >= k:
                break
            hosts = base["hosts"]
            if len(hosts) < 2:
                continue
            src = min(range(len(hosts)), key=lambda h: hosts[h][0] + hosts[h][1] / 4)
            dst = rng.choice([h for h in range(len(hosts)) if h != src])
            dec = [dst if h == src else h for h in base["decisions"]]
            remap = {h: j for j, h in enumerate(sorted(set(dec)))}
            dec = [remap[h] for h in dec]
            new_hosts = [[0, 0] for _ in remap]
            for i, h in enumerate(dec):
                new_hosts[h][0] += inst["vms"][i][0]
                new_hosts[h][1] += inst["vms"][i][1]
            out.append({"decisions": dec, "hosts": new_hosts})
        return out[:k]

    def selection_context(self, inst, encoding, cands=None):
        return {"goal": f"Each candidate assigns every VM to a host ({inst['host_cpu']} vCPU, {inst['host_mem']} GB "
                        "each). Pick the valid candidate that uses the fewest hosts.",
                "vms": [f"VM{i + 1}: {c} vCPU, {m} GB" for i, (c, m) in enumerate(inst["vms"])]}

    def describe(self, inst, st, encoding):
        groups: dict[int, list[str]] = {}
        for i, h in enumerate(st["decisions"]):
            groups.setdefault(h, []).append(f"VM{i + 1}")
        d = {f"host{h + 1}": vms for h, vms in sorted(groups.items())}
        if encoding == "assisted":
            d = {"hosts": d, "host_usage": [f"host{h + 1}: {uc} vCPU, {um} GB" for h, (uc, um) in enumerate(st["hosts"])]}
        return d

    def signature(self, st):
        # host labels are arbitrary: canonicalise the partition
        groups: dict[int, list[int]] = {}
        for i, h in enumerate(st["decisions"]):
            groups.setdefault(h, []).append(i)
        return str(sorted(groups.values()))
