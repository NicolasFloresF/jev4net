"""Problem abstraction and the three ways a decision model is put to work on it.

* **constructive** – the model makes one typed decision per step; the harness applies it,
  updates the state and asks again (argmax, or a beam guided by the model's probabilities).
* **selection** – the model picks the best of K complete candidate solutions.
* **meta** – one decision about the instance (feasibility, solver choice, hardness level).

Problems implement the hooks below. States are plain JSON-able dicts so they can be copied for
beams, hashed for de-duplication and logged.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import random
from dataclasses import dataclass, field
from typing import Any

from . import client as C

# ----------------------------------------------------------------------------- basic types


@dataclass
class Option:
    label: str           # wire label (choice key) or "true"/"false" for noul problems
    text: str            # description shown to the model (raw encoding)
    assisted: str = ""   # extra precomputed consequences, appended in the assisted encoding


def json_size(x: Any) -> int:
    return len(json.dumps(x, separators=(",", ":")))


def gap(value: float | None, opt: float | None, sense: str) -> float | None:
    """Relative optimality gap (>= 0 when the reference really is optimal)."""
    if value is None or opt is None:
        return None
    if sense == "min":
        d = value - opt
    else:
        d = opt - value
    if abs(d) <= 1e-6 * max(1.0, abs(opt)):  # rounding noise, not a gap
        return 0.0
    denom = abs(opt) if abs(opt) > 1e-9 else 1.0
    return d / denom


class Problem:
    code = "O?"
    name = "problem"
    title = ""
    sense = "min"                    # "min" or "max"
    question_type = "choice"         # constructive question type: "choice" or "noul"
    modes: tuple[str, ...] = ("constructive", "selection")
    objective_name = "objective"

    def __init__(self, **args):
        self.args = args

    # -- instances & references -------------------------------------------------------------
    def instances(self, n: int, seed: int) -> list[dict]:
        raise NotImplementedError

    def build_milp(self, inst: dict):
        """Return (solver, decode) where decode(solver_result) -> solution object, or None."""
        return None

    def exact(self, inst: dict, time_limit_s: float = 120.0) -> dict:
        from . import milp

        built = self.build_milp(inst)
        if built is None:
            return {"status": "n/a", "value": None, "bound": None}
        s, decode = built
        r = milp.solve(s, time_limit_s=time_limit_s, threads=int(self.args.get("exact_threads", 4)))
        out = r.as_dict()
        if out.get("value") is not None:
            out["value"] = round(out["value"], 9)
        if r.ok:
            out["solution"] = decode()
        return out

    def extra_baselines(self, inst: dict) -> dict[str, float | None]:
        return {}

    # -- constructive hooks --------------------------------------------------------------------
    def start(self, inst: dict) -> dict:
        raise NotImplementedError

    def done(self, inst: dict, state: dict) -> bool:
        raise NotImplementedError

    def options(self, inst: dict, state: dict) -> list[Option]:
        raise NotImplementedError

    def apply(self, inst: dict, state: dict, label: str) -> dict:
        raise NotImplementedError

    def objective(self, inst: dict, state: dict) -> float | None:
        raise NotImplementedError

    def partial(self, inst: dict, state: dict) -> float:
        """Objective of a partial solution, for the classical beam (lower is better after sign)."""
        v = self.objective(inst, state)
        if v is None:
            return math.inf if self.sense == "min" else -math.inf
        return v

    def greedy_score(self, inst: dict, state: dict, opt: Option) -> float:
        raise NotImplementedError

    def oracle(self, inst: dict, state: dict, ref: dict) -> str | None:
        return None

    def encode(self, inst: dict, state: dict, options: list[Option], encoding: str) -> tuple[Any, dict]:
        raise NotImplementedError

    def signature(self, state: dict) -> str:
        return hashlib.md5(json.dumps(state.get("decisions", state), sort_keys=True).encode()).hexdigest()

    # -- selection hooks -------------------------------------------------------------------------
    selection_instructions = "Which candidate solution is the best one?"

    def candidates(self, inst: dict, ref: dict, k: int, rng: random.Random) -> list[dict]:
        """Complete solutions (final states). Default: oracle/greedy/epsilon-greedy/random rollouts."""
        pols = ["oracle", "greedy", "eps0.2", "eps0.5", "random", "random", "eps0.5", "random"]
        out, seen = [], set()
        tries = 0
        while len(out) < k and tries < 6 * k:
            pol = pols[tries % len(pols)]
            tries += 1
            st = self.rollout(inst, ref, pol, rng)
            if st is None or self.objective(inst, st) is None:
                continue
            sig = self.signature(st)
            if sig in seen:
                continue
            seen.add(sig)
            out.append(st)
        return out

    def describe(self, inst: dict, state: dict, encoding: str) -> str:
        return json.dumps(state.get("decisions"))

    def selection_context(self, inst: dict, encoding: str, cands: list[dict] | None = None) -> dict:
        return {}

    # -- generic helpers ---------------------------------------------------------------------------
    def greedy_label(self, inst: dict, state: dict, opts: list[Option]) -> str:
        return min(opts, key=lambda o: self.greedy_score(inst, state, o)).label

    def rollout(self, inst: dict, ref: dict | None, policy: str, rng: random.Random) -> dict | None:
        st = self.start(inst)
        guard = 0
        while not self.done(inst, st):
            guard += 1
            if guard > 100000:
                return None
            opts = self.options(inst, st)
            if not opts:
                return None
            lab = None
            if policy == "oracle" and ref is not None:
                lab = self.oracle(inst, st, ref)
            elif policy == "greedy":
                lab = self.greedy_label(inst, st, opts)
            elif policy.startswith("eps"):
                eps = float(policy[3:])
                lab = rng.choice(opts).label if rng.random() < eps else self.greedy_label(inst, st, opts)
            if lab is None or lab not in {o.label for o in opts}:
                lab = rng.choice(opts).label if policy != "oracle" else self.greedy_label(inst, st, opts)
            st = self.apply(inst, st, lab)
        return st

    def greedy_beam(self, inst: dict, width: int) -> float | None:
        """Classical beam: expand every option, keep the `width` best partial objectives."""
        beam = [self.start(inst)]
        sign = 1 if self.sense == "min" else -1
        while not all(self.done(inst, s) for s in beam):
            children = []
            for s in beam:
                if self.done(inst, s):
                    children.append(s)
                    continue
                opts = self.options(inst, s)
                opts = sorted(opts, key=lambda o: self.greedy_score(inst, s, o))[: max(width, 2)]
                for o in opts:
                    children.append(self.apply(inst, s, o.label))
            uniq = {}
            for c in children:
                uniq.setdefault(self.signature(c), c)
            children = list(uniq.values())
            children.sort(key=lambda c: sign * self.partial(inst, c))
            beam = children[:width]
            if not beam:
                return None
        vals = [self.objective(inst, s) for s in beam]
        vals = [v for v in vals if v is not None]
        if not vals:
            return None
        return min(vals) if self.sense == "min" else max(vals)

    def baselines(self, inst: dict, beams: tuple[int, ...] = (3,), seed: int = 0) -> dict[str, float | None]:
        rng = random.Random(seed)
        out: dict[str, float | None] = {}
        g = self.rollout(inst, None, "greedy", rng)
        out["greedy"] = self.objective(inst, g) if g is not None else None
        rs = []
        for _ in range(5):
            r = self.rollout(inst, None, "random", rng)
            rs.append(self.objective(inst, r) if r is not None else None)
        ok = [x for x in rs if x is not None]
        out["random"] = sum(ok) / len(ok) if ok else None
        out["random_feasible_rate"] = len(ok) / len(rs)
        for b in beams:
            out[f"greedy_beam{b}"] = self.greedy_beam(inst, b)
        out.update(self.extra_baselines(inst))
        return out


# ----------------------------------------------------------------------------- asking a model


def _safe_id(i: int) -> str:
    return f"opt_{i}"


async def ask(cl, state: Any, question: dict, style: str = "native", hint: dict | None = None):
    """Ask one question. Returns (distribution over labels, Decision, request body).

    ``style="noul-per-option"`` turns a choice (or score) into one noul per option in the same
    request (they are answered independently) and renormalises — for models that only answer
    yes/no questions.
    """
    if style == "native" or question["type"] == "noul":
        qs = {"q": question}
        d = await cl.decide(state, qs, hint={"q": hint or {}})
        if d.error or "q" not in d.answers:
            return None, d, cl.body(state, qs)
        return C.distribution(d.answers["q"], question), d, cl.body(state, qs)

    if question["type"] == "choice":
        labels = list(question["criteria"].keys())
        descs = list(question["criteria"].values())
    else:
        labels = [str(i) for i in range(len(question["criteria"]))]
        descs = list(question["criteria"])
    qs, h = {}, {}
    for i, (lab, desc) in enumerate(zip(labels, descs)):
        qs[_safe_id(i)] = C.noul(
            f"{question['instructions']} Is the answer this option: [{lab}] {desc}?",
            true=f"[{lab}] is the right answer.", false=f"[{lab}] is not the right answer.")
        if hint:
            h[_safe_id(i)] = {"oracle": "true" if hint.get("oracle") == lab else "false",
                              "greedy": "true" if hint.get("greedy") == lab else "false"}
    d = await cl.decide(state, qs, hint=h)
    if d.error:
        return None, d, cl.body(state, qs)
    ps = {lab: float(d.answers.get(_safe_id(i), {}).get("noul", 0.0)) for i, lab in enumerate(labels)}
    z = sum(ps.values())
    dist = {k: (v / z if z > 0 else 1 / len(ps)) for k, v in ps.items()}
    return dist, d, cl.body(state, qs)


def _entropy(dist: dict[str, float]) -> float:
    return -sum(p * math.log(p) for p in dist.values() if p > 0)


@dataclass
class Tally:
    calls: int = 0
    cached: int = 0
    errors: int = 0
    cost: float = 0.0
    latency_s: float = 0.0
    input_tokens: int = 0
    max_request_bytes: int = 0
    over_32kb: int = 0
    first_error: str | None = None

    def add(self, d: C.Decision, body: dict):
        self.calls += 1
        self.cached += int(d.cached)
        if d.error:
            self.errors += 1
            self.first_error = self.first_error or d.error
        self.cost += d.cost or 0.0
        self.latency_s += d.latency_s or 0.0
        self.input_tokens += d.input_tokens or 0
        nb = json_size(body)
        self.max_request_bytes = max(self.max_request_bytes, nb)
        self.over_32kb += int(nb > 32_000)

    def as_dict(self):
        return dict(self.__dict__)


# ----------------------------------------------------------------------------- constructive


async def run_constructive(problem: Problem, inst: dict, ref: dict, cl, decoding: str = "argmax",
                           encoding: str = "raw", style: str = "native") -> dict:
    tally = Tally()
    steps: list[dict] = []
    width = int(decoding.split(":")[1]) if decoding.startswith("beam") else 1

    # beam items: (state, logp)
    beam: list[tuple[dict, float]] = [(problem.start(inst), 0.0)]
    dead_end = False
    while not all(problem.done(inst, s) for s, _ in beam):
        children: list[tuple[dict, float]] = []
        for s, lp in beam:
            if problem.done(inst, s):
                children.append((s, lp))
                continue
            opts = problem.options(inst, s)
            if not opts:
                dead_end = True
                continue
            labels = [o.label for o in opts]
            greedy = problem.greedy_label(inst, s, opts)
            orc = problem.oracle(inst, s, ref)
            if len(opts) == 1 and problem.question_type == "choice":
                dist = {labels[0]: 1.0}
                forced = True
            else:
                forced = False
                state_json, q = problem.encode(inst, s, opts, encoding)
                dist, d, body = await ask(cl, state_json, q, style, {"oracle": orc, "greedy": greedy})
                tally.add(d, body)
                if dist is None:  # API error: fall back to greedy so the episode completes, flag it
                    dist = {lab: (1.0 if lab == greedy else 0.0) for lab in labels}
            if width == 1:
                lab = max(labels, key=lambda l: dist.get(l, 0.0))
                steps.append({
                    "chosen": lab, "p": round(dist.get(lab, 0.0), 4), "n_opts": len(opts),
                    "greedy": greedy, "oracle": orc, "forced": forced,
                    "p_oracle": round(dist.get(orc, 0.0), 4) if orc else None,
                    "entropy": round(_entropy(dist), 4),
                })
                children.append((problem.apply(inst, s, lab), lp))
            else:
                ranked = sorted(labels, key=lambda l: -dist.get(l, 0.0))[:width]
                for lab in ranked:
                    children.append((problem.apply(inst, s, lab), lp + math.log(max(dist.get(lab, 0.0), 1e-6))))
        uniq: dict[str, tuple[dict, float]] = {}
        for c, lp in children:
            k = problem.signature(c)
            if k not in uniq or uniq[k][1] < lp:
                uniq[k] = (c, lp)
        beam = sorted(uniq.values(), key=lambda t: -t[1])[:width]
        if not beam:
            break

    finals = [(s, lp, problem.objective(inst, s)) for s, lp in beam if problem.done(inst, s)]
    feas = [f for f in finals if f[2] is not None]
    res: dict[str, Any] = {"tally": tally.as_dict(), "dead_end": dead_end and not feas}
    if not feas:
        res.update({"objective": None, "feasible": False})
    else:
        best = (min if problem.sense == "min" else max)(feas, key=lambda f: f[2])
        top = max(feas, key=lambda f: f[1])
        res.update({"objective": best[2], "feasible": True, "objective_top_logp": top[2],
                    "violations": best[0].get("violations", 0)})
    if width == 1:
        res["steps"] = steps
    return res


# ----------------------------------------------------------------------------- selection


async def run_selection(problem: Problem, inst: dict, ref: dict, cl, k: int = 5, encoding: str = "raw",
                        style: str = "native", seed: int = 0) -> dict:
    rng = random.Random(seed)
    cands = problem.candidates(inst, ref, k, rng)
    if len(cands) < 2:
        return {"skipped": "fewer than 2 distinct candidates"}
    rng.shuffle(cands)
    labels = [chr(ord("A") + i) for i in range(len(cands))]
    objs = [problem.objective(inst, c) for c in cands]
    valid = [(l, o) for l, o in zip(labels, objs) if o is not None]
    best_lab, best_obj = (min if problem.sense == "min" else max)(valid, key=lambda t: t[1])
    ctx = problem.selection_context(inst, encoding, cands)
    plans = {l: problem.describe(inst, c, encoding) for l, c in zip(labels, cands)}
    state = {**ctx, "candidates": plans}
    q = C.choice(problem.selection_instructions,
                 {l: f"Candidate {l}" for l in labels})
    tally = Tally()
    dist, d, body = await ask(cl, state, q, style, {"oracle": best_lab, "greedy": None})
    tally.add(d, body)
    if dist is None:
        return {"tally": tally.as_dict(), "error": d.error}
    chosen = max(labels, key=lambda l: dist.get(l, 0.0))
    chosen_obj = objs[labels.index(chosen)]
    opt = ref.get("exact", {}).get("value")
    return {
        "tally": tally.as_dict(), "k": len(cands), "chosen": chosen, "best": best_lab,
        "hit": chosen_obj == best_obj, "p_chosen": round(dist[chosen], 4),
        "p_best": round(dist.get(best_lab, 0.0), 4),
        "objective": chosen_obj, "best_candidate": best_obj,
        "regret": gap(chosen_obj, best_obj, problem.sense) if chosen_obj is not None else None,
        "candidate_objectives": dict(zip(labels, objs)),
        "dist": {k_: round(v, 4) for k_, v in dist.items()},
        "chosen_feasible": chosen_obj is not None,
        "gap_to_opt": gap(chosen_obj, opt, problem.sense) if chosen_obj is not None else None,
        "random_expected_regret": sum(gap(o, best_obj, problem.sense) for o in objs if o is not None) / max(1, len(valid)),
    }


# ----------------------------------------------------------------------------- meta


class MetaProblem:
    code = "O?"
    name = "meta"
    title = ""
    modes = ("meta",)

    def __init__(self, **args):
        self.args = args

    def items(self, n: int, seed: int) -> tuple[list[dict], list[dict]]:
        """Return (test items, pool of labelled examples for in-context shots / classical baselines)."""
        raise NotImplementedError

    def encode(self, item: dict, encoding: str, shots: list[dict]) -> tuple[Any, dict]:
        raise NotImplementedError

    def truth(self, item: dict) -> str:
        raise NotImplementedError

    def extra(self, item: dict, pred: str, dist: dict[str, float]) -> dict:
        return {}

    def classical(self, test: list[dict], pool: list[dict]) -> dict[str, list[str]]:
        """Classical predictions per baseline name, aligned with `test`."""
        return {}


async def run_meta(problem: MetaProblem, item: dict, pool: list[dict], cl, encoding: str = "features",
                   shots: int = 0, style: str = "native", seed: int = 0) -> dict:
    rng = random.Random(f"{seed}-{item['id']}")
    ex = rng.sample(pool, min(shots, len(pool))) if shots else []
    state, q = problem.encode(item, encoding, ex)
    truth = problem.truth(item)
    tally = Tally()
    dist, d, body = await ask(cl, state, q, style, {"oracle": truth, "greedy": None})
    tally.add(d, body)
    if dist is None:
        return {"tally": tally.as_dict(), "error": d.error, "truth": truth}
    pred = max(dist, key=dist.get)
    return {"tally": tally.as_dict(), "truth": truth, "pred": pred, "correct": pred == truth,
            "dist": {k: round(v, 5) for k, v in dist.items()}, **problem.extra(item, pred, dist)}
