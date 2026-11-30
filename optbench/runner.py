"""Running tasks: prepare instances + references once, then evaluate each model (resumable)."""

from __future__ import annotations

import asyncio
import itertools
import json
import os
import re
import time
from typing import Any

from . import client as C
from . import core, problems
from .core import MetaProblem, Problem, gap
from .refs import reference_for

# ----------------------------------------------------------------------------- task specs

VARIANT_KEYS = ("mode", "encoding", "decoding", "shots", "k", "sizes")


def expand(task: dict) -> list[dict]:
    """Cross-product of list-valued variant fields -> concrete task specs with readable tags."""
    lists = {k: (task[k] if isinstance(task.get(k), list) else [task.get(k)]) for k in VARIANT_KEYS}
    out = []
    for combo in itertools.product(*(lists[k] for k in VARIANT_KEYS)):
        t = {k: v for k, v in task.items() if k not in VARIANT_KEYS}
        t.update({k: v for k, v in zip(VARIANT_KEYS, combo) if v is not None})
        size = t.pop("sizes", None)
        args = dict(task.get("args") or {})
        size_label = None
        if isinstance(size, dict):
            size = dict(size)
            size_label = size.pop("label", None) or "-".join(f"{k}{v}" for k, v in size.items())
            args.update(size)
        t["args"] = args
        t["size_label"] = str(size_label) if size_label else None
        prob = problems.REGISTRY[t["name"]]
        mode = t.get("mode") or ("meta" if issubclass(prob, MetaProblem) else prob.modes[0])
        if mode not in prob.modes:
            continue  # e.g. a selection-only problem in a sweep that lists both modes
        t["mode"] = mode
        t.setdefault("encoding", "features" if mode == "meta" else "raw")
        if mode == "constructive":
            t.setdefault("decoding", "argmax")
        parts = [t.get("tag") or f"{prob.code}-{t['name']}"]
        if size_label:
            parts.append(str(size_label))
        parts.append(mode)
        parts.append(t["encoding"])
        if mode == "constructive":
            parts.append(t["decoding"].replace(":", ""))
        if mode == "selection":
            parts.append(f"k{t.get('k', 5)}")
        if mode == "meta" and t.get("shots"):
            parts.append(f"{t['shots']}shot")
        t["tag"] = "__".join(parts)
        t["code"] = prob.code
        out.append(t)
    return out


def safe(model: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", model)


# ----------------------------------------------------------------------------- preparation

_PREP: dict[str, Any] = {}


def prepare(task: dict, out_root: str, log=print) -> dict:
    """Instances + references (exact, baselines) or meta items + classical predictions."""
    key = json.dumps([task["name"], task["args"], task.get("n"), task.get("seed", 0), task["mode"] == "meta"], sort_keys=True)
    if key not in _PREP:
        _PREP[key] = _compute(task, log)
    prep = _PREP[key]
    _write_task_files(task, prep, out_root)
    return prep


def _compute(task: dict, log) -> dict:
    prob = problems.get(task["name"], **task["args"])
    n, seed = task.get("n", 20), task.get("seed", 0)
    t0 = time.time()
    if isinstance(prob, MetaProblem):
        test, pool = prob.items(n, seed)
        classical = prob.classical(test, pool)
        prep = {"problem": prob, "items": test, "pool": pool, "classical": classical}
        log(f"  prepared {task['tag']}: {len(test)} items, pool {len(pool)} ({time.time() - t0:.1f}s)")
    else:
        insts = prob.instances(n, seed)
        refs = {}
        for i, inst in enumerate(insts):
            refs[inst["id"]] = reference_for(prob, inst, task.get("time_limit_s", 120), tuple(task.get("beams", (3,))))
        prep = {"problem": prob, "instances": insts, "refs": refs}
        n_opt = sum(1 for r in refs.values() if r.get("optimal"))
        log(f"  prepared {task['tag']}: {len(insts)} instances, {n_opt} proven optimal ({time.time() - t0:.1f}s)")
    return prep


def _write_task_files(task: dict, prep: dict, out_root: str) -> None:
    prob = prep["problem"]
    tdir = os.path.join(out_root, task["tag"])
    os.makedirs(tdir, exist_ok=True)
    with open(os.path.join(tdir, "_task.json"), "w") as f:
        json.dump({k: v for k, v in task.items()}, f, indent=1, default=str)
    if "refs" in prep:
        with open(os.path.join(tdir, "_reference.jsonl"), "w") as f:
            for inst in prep["instances"]:
                r = prep["refs"][inst["id"]]
                f.write(json.dumps({"id": inst["id"], "sense": prob.sense, "best_known": r["best_known"],
                                    "optimal": r["optimal"], "exact": {k: v for k, v in r["exact"].items()
                                                                        if k not in ("solution", "greedy_drop_plan")},
                                    "baselines": r["baselines"]}, default=str) + "\n")
    else:
        with open(os.path.join(tdir, "_classical.json"), "w") as f:
            json.dump({"truth": [prob.truth(it) for it in prep["items"]], "ids": [it["id"] for it in prep["items"]],
                       "predictions": prep["classical"],
                       "extra": [prob.extra(it, prob.truth(it), {prob.truth(it): 1.0}) for it in prep["items"]]},
                      f, default=str)


# ----------------------------------------------------------------------------- evaluation


def _style(task: dict, model: str, capabilities: dict | None, qtype: str) -> str:
    if task.get("style"):
        return task["style"]
    if qtype != "noul" and C.is_noul_only(model, capabilities):
        return "noul-per-option"
    if qtype == "score" and capabilities and not capabilities.get(model, {}).get("score", True):
        return "noul-per-option"
    return "native"


def _qtype(task, prob) -> str:
    if task["mode"] == "selection":
        return "choice"
    if task["mode"] == "meta":
        if prob.name == "hardness":
            return "noul" if prob.binary else "score"
        return "noul" if prob.name == "design_feasibility" else "choice"
    return prob.question_type


async def _one(task, prep, cl, inst_or_item, style) -> dict:
    prob = prep["problem"]
    seed = task.get("seed", 0)
    if task["mode"] == "meta":
        r = await core.run_meta(prob, inst_or_item, prep["pool"], cl, task["encoding"], task.get("shots", 0), style, seed)
        r["id"] = inst_or_item["id"]
        return r
    inst = inst_or_item
    ref = prep["refs"][inst["id"]]
    if task["mode"] == "selection":
        r = await core.run_selection(prob, inst, ref, cl, task.get("k", 5), task["encoding"], style, seed)
    else:
        r = await core.run_constructive(prob, inst, ref, cl, task["decoding"], task["encoding"], style)
    bk = ref["best_known"]
    r["id"] = inst["id"]
    r["best_known"] = bk
    r["optimal_ref"] = ref["optimal"]
    r["sense"] = prob.sense
    if "objective" in r:
        r["gap"] = gap(r["objective"], bk, prob.sense)
    g = ref["baselines"].get("greedy")
    if task["mode"] == "constructive":
        r["greedy"] = g
        r["greedy_gap"] = gap(g, bk, prob.sense)
        if r.get("objective") is not None and g is not None:
            d = (r["objective"] - g) * (1 if prob.sense == "min" else -1)
            r["vs_greedy"] = "better" if d < -1e-9 else ("worse" if d > 1e-9 else "equal")
    return r


async def run_task(task: dict, model: str, out_root: str, capabilities: dict | None = None,
                   cache: C.Cache | None = None, concurrency: int = 8, log=print, limit: int | None = None) -> str:
    prep = prepare(task, out_root, log)
    prob = prep["problem"]
    style = _style(task, model, capabilities, _qtype(task, prob))
    mdir = os.path.join(out_root, task["tag"], safe(model))
    os.makedirs(mdir, exist_ok=True)
    path = os.path.join(mdir, "results.jsonl")
    done = set()
    if os.path.exists(path):
        for l in open(path):
            r = json.loads(l)
            if not r.get("error") and not r.get("tally", {}).get("errors"):
                done.add(r["id"])
    units = prep["items"] if task["mode"] == "meta" else prep["instances"]
    if limit:
        units = units[:limit]
    todo = [u for u in units if u["id"] not in done]
    if not todo:
        return path
    cl = C.make_client(model, cache=cache, seed=task.get("seed", 0), provider=task.get("provider"))
    sem = asyncio.Semaphore(concurrency)
    lock = asyncio.Lock()
    t0 = time.time()
    n_done = 0

    async def go(u):
        nonlocal n_done
        async with sem:
            try:
                r = await _one(task, prep, cl, u, style)
            except Exception as e:  # keep the sweep alive; the record is retried on resume
                r = {"id": u["id"], "error": f"{type(e).__name__}: {e}"}
            r.update({"model": model, "tag": task["tag"], "style": style})
            async with lock:
                with open(path, "a") as f:
                    f.write(json.dumps(r, default=str) + "\n")
                n_done += 1
    await asyncio.gather(*(go(u) for u in todo))
    await cl.close()
    with open(os.path.join(mdir, "meta.json"), "w") as f:
        json.dump({"model": model, "tag": task["tag"], "style": style, "n": len(units),
                   "finished": time.strftime("%Y-%m-%d %H:%M:%S"), "seconds": round(time.time() - t0, 1)}, f)
    log(f"  {task['tag']} / {model}: {n_done} new records ({time.time() - t0:.1f}s)")
    return path


def first_request(task: dict, model: str, out_root: str, capabilities=None) -> dict:
    """The exact body of the first request a task would send (no API call)."""
    prep = prepare(task, out_root, log=lambda *_: None)
    prob = prep["problem"]
    style = _style(task, model, capabilities, _qtype(task, prob))
    cl = C.MockClient("mock/oracle")
    captured = {}

    class _Captured(Exception):
        pass

    class Spy:
        model = cl.model

        def body(self, state, qs):
            return {"model": model, "state": state, "questions": qs}

        async def decide(self, state, qs, hint=None, timeout_s=0):
            captured.setdefault("body", self.body(state, qs))
            raise _Captured

        async def close(self):
            pass

    unit = (prep["items"] if task["mode"] == "meta" else prep["instances"])[0]
    try:
        asyncio.run(_one(task, prep, Spy(), unit, style))
    except _Captured:
        pass
    return captured.get("body", {})
