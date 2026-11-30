"""Command line: python -m optbench <command> ...

  list                                   tasks and their decision modes
  run      --task NAME --model M [...]   one task, one model (all variant flags available)
  preview  --task NAME --model M [...]   print the exact first request, no API call
  prepare  CONFIG                        instances + exact references + baselines (CPU only)
  label    [--time-limit 60]             build the MILP pool and time the solver portfolio (O10/O11)
  check    CONFIG                        2-question pre-flight per model: which question types work?
  estimate CONFIG                        API calls, tokens and cost of a sweep (dry run with a mock)
  sweep    CONFIG [--models ...] [--only REGEX] [--limit N]
  report   ROOT                          tables (report.md / report.csv) + comparison figures
"""

from __future__ import annotations

import argparse
import glob
import asyncio
import json
import os
import re
import shutil
import sys
import tempfile
import time

import yaml

from . import client as C
from . import problems, report, runner

JEV_USD_PER_M_INPUT = 0.042  # from OpenRouter's Jev tutorial example (476 tokens -> $0.000019992)


def _load(cfg_path):
    cfg = yaml.safe_load(open(cfg_path))
    d = cfg.get("defaults", {})
    tasks = []
    for t in cfg["tasks"]:
        t = {**{k: v for k, v in d.items() if k in ("n", "seed", "time_limit_s", "beams")}, **t}
        tasks += runner.expand(t)
    uniq = {}
    for t in tasks:  # e.g. decoding variants collapse in selection mode
        uniq.setdefault(t["tag"], t)
    return cfg, d, list(uniq.values())


def _caps(path):
    if path and os.path.exists(path):
        return json.load(open(path))
    return None


def _task_from_args(a) -> dict:
    t = {"name": a.task, "args": json.loads(a.args) if a.args else {}, "n": a.n, "seed": a.seed,
         "time_limit_s": a.time_limit}
    for k in ("mode", "encoding", "decoding", "k", "shots"):
        v = getattr(a, k)
        if v is not None:
            t[k] = v
    return runner.expand(t)[0]


# ----------------------------------------------------------------------------- commands


def cmd_list(a):
    for name, cls in problems.REGISTRY.items():
        modes = getattr(cls, "modes", ())
        print(f"{cls.code:5s} {name:22s} {', '.join(modes):26s} {cls.title}")


def cmd_run(a):
    t = _task_from_args(a)
    cache = C.Cache(os.path.join(a.out, "_cache.sqlite")) if not a.model.startswith("mock/") else None
    asyncio.run(runner.run_task(t, a.model, a.out, _caps(a.capabilities), cache, a.concurrency, limit=a.limit))
    report.write(a.out)
    rows = [r for r in report.collect(a.out) if r["tag"] == t["tag"]]
    for r in sorted(rows, key=lambda r: r["kind"]):
        print(f"{r['model']:40s} {r.get('primary_name', '')}: {report._fmt(r.get('primary'))}")


def cmd_preview(a):
    t = _task_from_args(a)
    body = runner.first_request(t, a.model, tempfile.mkdtemp(), _caps(a.capabilities))
    s = json.dumps(body, indent=2)
    print(s)
    print(f"\n# {len(json.dumps(body, separators=(',', ':')))} bytes (Jev's slower long-input mode starts near 32 KB)",
          file=sys.stderr)


def cmd_prepare(a):
    cfg, d, tasks = _load(a.config)
    out = d.get("out", "runs")
    seen = set()
    for t in tasks:
        if re.search(a.only or "", t["tag"]) is None:
            continue
        key = (t["name"], json.dumps(t["args"], sort_keys=True), t.get("n"), t["mode"] == "meta")
        if key in seen:
            continue
        seen.add(key)
        print(f"[prepare] {t['tag']}")
        runner.prepare(t, out)


def cmd_label(a):
    from .problems import portfolio as P

    grid = json.load(open(a.grid)) if a.grid else None
    print("building the MILP pool ...")
    idx = P.build_pool(grid, per_setting=a.per_setting, seed=a.seed, mps_dirs=a.mps_dir)
    print(f"{len(idx)} instances; timing {', '.join(a.backends or P.milp.PORTFOLIO)} with a {a.time_limit:g}s limit")
    P.label_pool(a.time_limit, a.backends)


async def _check_model(model, sem):
    st = {"ticket": "Router R3 reports interface flaps on ge-0/0/1 every few minutes since 09:00."}
    qs = {
        "noul": C.noul("Is this a fault?", true="It reports a fault.", false="It does not report a fault."),
        "choice": C.choice("Which layer is affected?", {"physical": "Cabling/optics", "routing": "Control plane"}),
        "score": C.score("How severe is it?", ["minor", "major", "critical"]),
    }
    res = {}
    async with sem:
        cl = C.DecisionsClient(model)
        d = await cl.decide(st, qs)
        if not d.error:
            res = {k: k in d.answers for k in qs}
            res["latency_s"] = round(d.latency_s, 2)
            res["cost"] = d.cost
        else:
            res["joint_error"] = d.error
            for k, q in qs.items():
                d1 = await cl.decide(st, {k: q})
                res[k] = not d1.error and k in d1.answers
                if d1.error:
                    res[f"{k}_error"] = d1.error[:200]
        await cl.close()
    return model, res


def cmd_check(a):
    cfg, d, _ = _load(a.config)
    models = [m for m in (a.models or cfg["models"]) if not m.startswith("mock/")]

    async def go():
        sem = asyncio.Semaphore(4)
        return dict(await asyncio.gather(*(_check_model(m, sem) for m in models)))

    caps = asyncio.run(go())
    path = a.capabilities or os.path.join(d.get("out", "runs"), "capabilities.json")
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    json.dump(caps, open(path, "w"), indent=1)
    for m, r in caps.items():
        flags = " ".join(f"{k}:{'ok' if r.get(k) else 'NO'}" for k in ("noul", "choice", "score"))
        print(f"{m:40s} {flags}  {r.get('joint_error', '')[:80]}")
    print(f"\nwritten to {path}; models without choice/score are run with one noul per option")


def cmd_estimate(a):
    """Dry run with mock/oracle on `--sample` instances per task, extrapolated to the configured n."""
    cfg, d, tasks = _load(a.config)
    models = [m for m in (a.models or cfg["models"]) if not m.startswith("mock/")]
    prices = cfg.get("prices_usd_per_m_input") or {}
    tmp = tempfile.mkdtemp()
    tot_calls = tot_tok = 0.0
    print(f"{'task variant':72s} {'n':>4s} {'calls':>8s} {'M tok':>7s} {'max KB':>7s}")
    for t in tasks:
        if a.only and not re.search(a.only, t["tag"]):
            continue
        n_full = t.get("n", 20)
        ts = {**t, "n": min(n_full, a.sample)}
        asyncio.run(runner.run_task(ts, "mock/oracle", tmp, log=lambda *_: None))
        recs = [json.loads(l) for l in open(os.path.join(tmp, t["tag"], "mock_oracle", "results.jsonl"))]
        recs = [r for r in recs if "tally" in r]
        if not recs:
            continue
        f = n_full / len(recs)
        calls = f * sum(r["tally"]["calls"] for r in recs)
        toks = f * sum(r["tally"]["input_tokens"] for r in recs)
        mx = max(r["tally"]["max_request_bytes"] for r in recs)
        tot_calls += calls
        tot_tok += toks
        print(f"{t['tag'][:72]:72s} {n_full:4d} {calls:8.0f} {toks / 1e6:7.2f} {mx / 1000:7.1f}" + ("  > 32 KB" if mx > 32000 else ""))
    total = sum(tot_tok / 1e6 * prices.get(m, JEV_USD_PER_M_INPUT) for m in models)
    print(f"\nper model: {tot_calls:,.0f} calls, ~{tot_tok / 1e6:.1f} M input tokens (request bytes / 4)")
    print(f"{len(models)} models: {tot_calls * len(models):,.0f} calls, ~${total:,.2f} "
          f"(${JEV_USD_PER_M_INPUT}/M input tokens unless `prices_usd_per_m_input` says otherwise; "
          "beams that revisit states and reruns are served from the cache)")
    shutil.rmtree(tmp, ignore_errors=True)


def cmd_sweep(a):
    cfg, d, tasks = _load(a.config)
    out = d.get("out", "runs")
    models = a.models or cfg["models"]
    caps = _caps(a.capabilities or os.path.join(out, "capabilities.json"))
    if caps:
        skip = [m for m, r in caps.items() if not any(r.get(k) for k in ("noul", "choice", "score"))]
        if skip:
            print("skipping models that answered nothing in `check`:", ", ".join(skip))
            models = [m for m in models if m not in skip]
    tasks = [t for t in tasks if not a.only or re.search(a.only, t["tag"])]
    cache = C.Cache(os.path.join(out, "_cache.sqlite"))
    print(f"{len(tasks)} task variants x {len(models)} models -> {out}")
    for t in tasks:  # references first (CPU), so model runs only wait on the API
        runner.prepare(t, out)

    async def go():
        sem = asyncio.Semaphore(d.get("parallel_models", 4))

        async def one(t, m):
            async with sem:
                await runner.run_task(t, m, out, caps, cache, d.get("concurrency", 8), limit=a.limit)

        for t in tasks:
            await asyncio.gather(*(one(t, m) for m in models))

    t0 = time.time()
    asyncio.run(go())
    print(f"sweep done in {time.time() - t0:.0f}s")
    s = report.write(out)
    try:
        from . import plots

        plots.all_figures(out)
    except Exception as e:  # figures are a convenience; tables are the source of truth
        print("figures failed:", e)
    print(json.dumps(s))


def cmd_report(a):
    """Works on a sweep that is still running: it reads whatever records exist so far."""
    if not a.fast:
        from . import diagnose

        diagnose.run(a.root)  # cached per task; only tasks with new results are replayed
    rows = report.collect(a.root)
    s = report.write(a.root, rows)
    from . import plots

    figs = plots.all_figures(a.root)
    # progress: records per task variant against the instances it will have
    tot_done = tot_all = 0
    for tdir in sorted(glob.glob(os.path.join(a.root, "*", "_task.json"))):
        task = json.load(open(tdir))
        n = task.get("n", 20)
        res = glob.glob(os.path.join(os.path.dirname(tdir), "*", "results.jsonl"))
        done = sum(len({r["id"] for r in report.read_jsonl(p) if "error" not in r}) for p in res)
        tot_done += done
        tot_all += n * max(1, len(res))
    if tot_all:
        print(f"progress: {tot_done}/{tot_all} (instance, model) results so far ({tot_done / tot_all:.0%}) "
              "for the task variants started")
    print(json.dumps(s), f"\n{len(figs)} figures in {os.path.join(a.root, 'plots')}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="optbench", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("list")

    for name in ("run", "preview"):
        q = sub.add_parser(name)
        q.add_argument("--task", required=True)
        q.add_argument("--model", required=True)
        q.add_argument("--n", type=int, default=10)
        q.add_argument("--seed", type=int, default=0)
        q.add_argument("--mode", choices=["constructive", "selection", "meta"])
        q.add_argument("--encoding")
        q.add_argument("--decoding", help="argmax or beam:<width>")
        q.add_argument("--k", type=int, help="candidates in selection mode")
        q.add_argument("--shots", type=int, help="in-context examples (meta tasks)")
        q.add_argument("--args", help='generator arguments as JSON, e.g. \'{"n_demands": 30}\'')
        q.add_argument("--time-limit", type=float, default=120.0)
        q.add_argument("--out", default="runs/adhoc")
        q.add_argument("--limit", type=int)
        q.add_argument("--concurrency", type=int, default=8)
        q.add_argument("--capabilities")

    for name in ("prepare", "check", "estimate", "sweep"):
        q = sub.add_parser(name)
        q.add_argument("config")
        q.add_argument("--only", help="regex on task tags")
        q.add_argument("--models", nargs="*")
        q.add_argument("--limit", type=int)
        q.add_argument("--capabilities")
        q.add_argument("--sample", type=int, default=3, help="estimate: instances simulated per task")

    q = sub.add_parser("label")
    q.add_argument("--time-limit", type=float, default=60.0)
    q.add_argument("--per-setting", type=int, default=3)
    q.add_argument("--seed", type=int, default=0)
    q.add_argument("--backends", nargs="*")
    q.add_argument("--mps-dir", nargs="*", help="extra MPS directories (SNDlib-MIPs, Distributional MIPLIB, ...)")
    q.add_argument("--grid", help="JSON file: {family: [generator args, ...]}")

    q = sub.add_parser("report")
    q.add_argument("root")
    q.add_argument("--fast", action="store_true", help="skip the diagnostics replay")

    a = p.parse_args(argv)
    {"list": cmd_list, "run": cmd_run, "preview": cmd_preview, "prepare": cmd_prepare, "label": cmd_label,
     "check": cmd_check, "estimate": cmd_estimate, "sweep": cmd_sweep, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
