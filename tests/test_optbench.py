"""Offline tests: references are right, scorers are right, the request shape matches the API docs.

    python -m pytest -q tests
"""

import asyncio
import json
import random

import pytest

from optbench import client as C
from optbench import core, problems, report
from optbench.problems.design import parse_sndlib
from optbench.refs import reference_for

SMALL = {
    "te_paths": {"n_demands": 8, "max_nodes": 14},
    "link_sleeping": {"max_nodes": 11},
    "vm_placement": {"n_vms": 12},
    "sfc_placement": {"n_chains": 2, "max_nodes": 14},
    "controller_placement": {"k": 2, "max_nodes": 20},
    "channel_assignment": {"n_aps": 10},
    "edge_offloading": {"n_tasks": 12},
    "leo_association": {"n_users": 2, "n_epochs": 5},
}


def _setup(name):
    p = problems.get(name, **SMALL[name])
    inst = p.instances(1, 0)[0]
    return p, inst, reference_for(p, inst, 60)


@pytest.mark.parametrize("name", list(SMALL))
def test_oracle_replays_optimum_and_greedy_mock_equals_greedy(name):
    p, inst, ref = _setup(name)
    assert ref["exact"]["status"] == "optimal"
    st = p.rollout(inst, ref, "oracle", random.Random(0))
    assert p.objective(inst, st) == pytest.approx(ref["exact"]["value"], rel=1e-6, abs=1e-6)
    # no baseline may beat a proven optimum
    for k, v in ref["baselines"].items():
        if k in ("lp_bound", "lower_bound", "random", "random_feasible_rate") or v is None:
            continue
        assert core.gap(v, ref["exact"]["value"], p.sense) >= -1e-6, k
    r = asyncio.run(core.run_constructive(p, inst, ref, C.MockClient("mock/greedy")))
    assert r["objective"] == pytest.approx(ref["baselines"]["greedy"])
    r = asyncio.run(core.run_constructive(p, inst, ref, C.MockClient("mock/oracle"), decoding="beam:2"))
    assert core.gap(r["objective"], ref["best_known"], p.sense) == pytest.approx(0, abs=1e-6)


@pytest.mark.parametrize("name", list(SMALL) + ["design_selection"])
def test_selection_oracle_hits(name):
    p = problems.get(name, **(SMALL.get(name) or {"max_nodes": 11}))
    inst = p.instances(1, 0)[0]
    ref = reference_for(p, inst, 60)
    r = asyncio.run(core.run_selection(p, inst, ref, C.MockClient("mock/oracle"), k=4))
    if "skipped" not in r:
        assert r["hit"] and r["regret"] == pytest.approx(0, abs=1e-9)


def test_noul_per_option_adapter_recovers_choice():
    p, inst, ref = _setup("te_paths")
    r = asyncio.run(core.run_constructive(p, inst, ref, C.MockClient("mock/oracle"), style="noul-per-option"))
    assert core.gap(r["objective"], ref["best_known"], p.sense) == pytest.approx(0, abs=1e-6)


def test_request_matches_documented_shape():
    q = {"team": C.choice("Which team should own this ticket?", {"payments": "Checkout", "frontend": "Rendering"}),
         "is_bug": C.noul("Is it a defect?", true="Broken behaviour.", false="A question."),
         "urgency": C.score("How urgent?", ["later", "this week", "now"])}
    body = C.DecisionsClient("typesafe/jev-1.14", api_key="x").body({"ticket": "t"}, q)
    assert body["questions"]["team"] == {"type": "choice", "instructions": "Which team should own this ticket?",
                                         "criteria": {"payments": "Checkout", "frontend": "Rendering"}}
    assert body["questions"]["is_bug"]["criteria"] == {"true": "Broken behaviour.", "false": "A question."}
    assert body["questions"]["urgency"]["criteria"] == ["later", "this week", "now"]
    ans = {"type": "score", "score": 1.99, "confidence": 0.99, "probabilities": {"0": 0, "1": 0.2, "2": 0.8}}
    assert C.distribution(ans, q["urgency"]) == {"0": 0.0, "1": 0.2, "2": 0.8}
    assert C.distribution({"type": "noul", "noul": 0.96}, q["is_bug"])["true"] == 0.96


def test_sndlib_parser():
    txt = """?SNDlib native format; type: network; version: 1.0
# network toy
NODES (
  A ( 0.0 0.0 )
  B ( 1.0 0.0 )
  C ( 1.0 1.0 )
)
LINKS (
  L1 ( A B ) 0.00 0.00 0.00 5.00 ( 10.00 3.00 40.00 9.00 )
  L2 ( B C ) 2.00 0.00 0.00 0.00 ( 10.00 2.00 )
)
DEMANDS (
  D1 ( A C ) 1 7.00 UNLIMITED
  D2 ( C B ) 1 0.00 UNLIMITED
)
"""
    import tempfile

    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
        f.write(txt)
    net = parse_sndlib(f.name)
    assert net["nodes"] == ["A", "B", "C"]
    assert net["links"][0] == {"a": "A", "b": "B", "pre_cap": 0.0, "setup": 5.0, "modules": [[10.0, 3.0], [40.0, 9.0]]}
    assert net["demands"] == [["A", "C", 7.0]]


def test_metrics():
    assert report.auroc([0.9, 0.8, 0.2], [1, 1, 0]) == 1.0
    assert report.qwk(["0", "1", "2"], ["0", "1", "2"]) == pytest.approx(1.0)
    assert report.ece([1.0, 1.0], [1.0, 0.0]) == pytest.approx(0.5)
    assert core.gap(11, 10, "min") == pytest.approx(0.1) and core.gap(9, 10, "max") == pytest.approx(0.1)
