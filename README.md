# optbench — decision models on network optimization problems

The optimization track of the SystemOne evaluation (companion to the FCAPS benchmark `fmbench`).
Decision models (TypeSafe Jev and the other models on OpenRouter's Decisions API) return a probability
distribution over typed answers, never a solution vector, and handle quantities poorly. So each
optimization problem is broken into **decisions** that the harness composes into a solution and scores
against an **exact MILP optimum** and **classical baselines**.

## Three ways to put a decision model to work

| Mode | What the model decides | Scored by | LLM4Opt usage mode |
|---|---|---|---|
| **constructive** | one `choice` (or `noul`) per step; the harness applies it and asks again | optimality gap of the final solution vs. best known; feasibility; better/equal/worse than greedy | LLM as solver |
| **selection** | the best of K complete candidate solutions (optimal, heuristic, perturbed, some invalid) | hit rate, regret vs. best candidate, valid-choice rate | LLM as solver / evaluator |
| **meta** | one decision about the instance: budget feasibility (`noul`), which solver (`choice`), how hard (`score`) | accuracy, AUROC/Brier/ECE, PAR10 and closed SBS→VBS gap, QWK | algorithm selection |

Constructive mode also supports `decoding: beam:3`: the model's probabilities steer a beam (log-probability
ranked, final pick by objective) — something chat models cannot offer. The classical beam with the same
width (`classical:greedy_beam3`) is the matching comparator.

## Problems

| # | Task name | Decision per step | Data | Exact reference | Classical baselines |
|---|---|---|---|---|---|
| O1 | `te_paths` | choice: 1 of k shortest paths per demand | REPETITA topologies + traffic matrices (rescaled so the LP bound is 90 % MLU) | path MILP, min MLU | shortest path, greedy min-MLU, beam |
| O2 | `link_sleeping` | noul: switch this link off? (unsafe "yes" refused, counted as violation) | REPETITA, off-peak traffic | on/off MILP + multi-commodity flow | greedy with LP check |
| O3 | `vm_placement` | choice: host that fits, or a new host | Azure-like SKUs (or Azure Packing Trace CSV) | 2-D bin-packing MILP (offline) | First-Fit, Best-Fit, FFD (offline) |
| O4 | `sfc_placement` | choice: node for the next VNF | REPETITA, delays from coordinates | layered-flow MILP | nearest, look-ahead greedy |
| O5 | `controller_placement` | choice: next controller site | REPETITA | k-median / k-center MILP | greedy, farthest-first, highest degree |
| O6 | `channel_assignment` | choice: channel for the next AP | synthetic floor plans, 2.4 GHz / 5 GHz | max-k-cut MILP (CP-SAT for 5 GHz → best known) | greedy, least-congested channel |
| O7 | `edge_offloading` | choice: DPU / edge GPU / cloud | illustrative tier profile (replace with measured) | GAP MILP (offline) | greedy cost, local-first, cloud-only |
| O8 | `leo_association` | choice: satellite per terminal per epoch | Walker-delta 72×22 shell (or TLEs via SGP4) | time-expanded flow MILP | max elevation, sticky, sticky max-remaining-visibility |
| O9 | `design_selection` | selection only: cheapest valid plan | REPETITA (or SNDlib native files) | modular design MILP | SP dimensioning, greedy module removal |
| O9b | `design_feasibility` | noul: can it be done within budget B? | as O9, B = OPT × (1 ± 5–30 %) | MILP optimum | LP-bound rule, heuristic rule, midpoint |
| O10 | `solver_selection` | choice: HiGHS / CBC / SCIP / CP-SAT | the O1–O9 MILPs (+ any MPS folder) | measured runtimes (VBS) | SBS, random-forest regression |
| O11 | `hardness` | score: runtime level (or noul: solved in time?) | same pool | measured runtime | majority, size rule, random forest |
| O10a | `aslib_selection` | choice: algorithm | ASlib MIP-2016, SAT11-INDU | ASlib runs | SBS, random-forest regression |

`python -m optbench list` prints the same table from the code.

### Encodings

* **raw** — only the state (capacities, loads, positions, delays...). The model does the arithmetic.
* **assisted** — each option also carries its *immediate* consequences (resulting MLU, residual cores,
  added interference, remaining visibility...) — exactly the information the greedy baseline uses. The
  gap between raw and assisted shows whether failures are arithmetic or judgment, the same idea as the
  two OpenRCA runs in fmbench. In **selection** mode assisted never hands over the objective itself
  (otherwise the choice is a lookup) — it adds partial sums, and candidates include invalid plans so
  the choice still needs a feasibility judgment.

## Reproducing the paper

The sweep reported in the jev4net paper (17 models, 97 configurations each) is published as a release
of this repository, because its outputs do not fit in git:

| Release file | Contents |
|---|---|
| `runs-optimization.tgz` | `runs/optimization/`: every `results.jsonl`, `_reference.jsonl`, `_task.json` and the reports |
| `cache.sqlite.gz` | every model response of the sweep, keyed by request hash (lets a rerun skip the API) |
| `portfolio-mps.tgz` | the 72 MILPs of `data/portfolio/mps/` behind O10 and O11 |

The tables and figures are rebuilt from the records alone, without an API key:

```bash
uv sync                                  # exact versions from uv.lock
bash scripts/fetch_data.sh all           # REPETITA and ASlib at the pinned commits
tar xzf runs-optimization.tgz            # from the release
uv run python -m optbench report runs/optimization
```

Solver labels (`data/portfolio/labels.jsonl`) and MILP references (`data/cache/refs/`) are kept in git,
since runtimes depend on the machine and time-limited solves are not deterministic. See `data/README.md`.

## Quick start

```bash
uv sync                                 # or: pip install -e ".[dev]"
bash scripts/fetch_data.sh all          # REPETITA + ASlib
python -m pytest -q tests               # 21 offline checks (about 5 s)

python -m optbench sweep configs/smoke.yaml      # every task and variant with mock models, no key needed
python -m optbench report runs/smoke

export OPENROUTER_API_KEY=sk-or-...
python -m optbench preview --task te_paths --model typesafe/jev-1.14 --encoding assisted   # exact request
python -m optbench run --task te_paths --model typesafe/jev-1.14 --n 5                     # one task
```

### Full sweep (17 models)

```bash
python -m optbench label --time-limit 60                 # MILP pool + solver runtimes (O10/O11); machine-specific
python -m optbench prepare configs/optimization.yaml     # instances, exact optima, baselines (CPU only)
python -m optbench estimate configs/optimization.yaml    # calls, tokens and cost before spending anything
python -m optbench check configs/optimization.yaml       # which question types each model answers
python -m optbench sweep configs/optimization.yaml       # resumable; --only REGEX, --models ..., --limit N
```

Models that only answer yes/no questions (found by `check`, e.g. `respan/*`) are run automatically with
one noul per option in the same request, renormalised (`style: noul-per-option` in the records).
Requests are cached in `runs/<out>/_cache.sqlite`, so reruns, resumed sweeps and beams that revisit a
state cost nothing.

## Outputs

`runs/<out>/<task-variant>/<model>/results.jsonl` — one record per instance (objective, gap, per-step
choices with probabilities, greedy/oracle labels, calls, cost, latency, request size).
`_reference.jsonl` / `_classical.json` — exact solutions and classical baselines for that task.

`report.md` / `report.csv` — one row per (task variant, model), plus `classical:*` rows.
`plots/` (PNG + PDF):

| Figure | Question |
|---|---|
| `heatmap_constructive` | gap per model and problem (raw, argmax) |
| `heatmap_selection`, `heatmap_meta` | hit rate; accuracy |
| `encoding_effect`, `decoding_effect` | raw vs assisted; argmax vs beam |
| `vs_greedy` | share of instances better / equal / worse than greedy |
| `cost_vs_gap` | quality vs API cost |
| `calibration` | does P(chosen) predict agreement with the optimal solution's step? |
| `size_scaling` | gap vs instance size against greedy |

## Things to keep in mind when reading results

* **Online vs offline.** O3, O7 and O8 are online for the model (future arrivals unknown) but the MILP
  reference is offline; their gaps are competitive ratios, and greedy carries the same handicap.
* **Best known vs optimal.** Gaps are relative to the best achievable value among the MILP and the
  baselines. `classical:exact` with a gap > 0, or `proven_optimal_refs` < 1, flags instances where the
  MILP hit its time limit (typical for 5 GHz channel assignment).
* **Agreement with the oracle** compares each step with the step the reference optimal solution takes;
  alternative optima exist, so it is a lower bound on "good" moves.
* **Solver runtimes** (O10/O11) depend on the machine: label on the machine you report, and keep
  `data/portfolio/labels.jsonl` with the artefacts. `data/portfolio_test/labels.jsonl` (48 MILPs, 5 s
  limit) only feeds the smoke test; a new `label` run never mixes time limits.
* **O7 profile** is illustrative; put your measured per-token times in the task `args.targets`.
* **Request size.** Jev switches to a slower, less accurate mode above about 32 KB; every record
  stores the largest request, and `report` counts requests over 32 KB.

## Adding a problem

Subclass `core.Problem` (instances, `build_milp`, start/options/apply/objective, `greedy_score`,
`oracle`, `encode`; optionally `candidates`/`describe` for selection) or `core.MetaProblem`, register
it in `problems/__init__.py`, and add an oracle/greedy test to `tests/`.

## Departure cost (kappa)

`report` also computes, per constructive problem (raw encoding, argmax):

- `kappa0`, the model-free departure cost. Greedy departs from its choice at one step, then continues
  greedily. kappa0 is the mean gap increase over all steps, alternatives and instances.
- `kappa_model`, the gap above greedy per departure implied by the model runs. It is pooled over models,
  and a departure is a non-forced step whose choice differs from greedy.
- `median_departure_rate` and `median_excess_gap` (median model gap minus greedy gap).

They are added to `problem_characteristics.csv`. `departure_cost.txt` holds the Spearman checks used in
the paper, and `table_characteristics.tex` holds the rows of the characteristics table. Set
`OPTBENCH_KAPPA_ALTS=k` to sample k alternatives per step instead of using all of them.
