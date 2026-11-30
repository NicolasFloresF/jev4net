# Data

| Path | In git | Source |
|---|---|---|
| `repetita/` | no | [REPETITA](https://github.com/svissicchio/Repetita), commit `9426854`, topologies from the Internet Topology Zoo with traffic matrices. Fetched by `scripts/fetch_data.sh repetita`. |
| `aslib/` | no | [ASlib](https://github.com/coseal/aslib_data), commit `551b22b`, scenarios MIP-2016, SAT11-INDU, CSP-2010 and MAXSAT12-PMS. Fetched by `scripts/fetch_data.sh aslib`. |
| `portfolio/index.jsonl` | yes | The 72 MILPs of the O10/O11 pool: family, generator setting and static features. Built by `optbench label`. |
| `portfolio/labels.jsonl` | yes | The same MILPs with HiGHS, CBC, SCIP and CP-SAT runtimes (one thread, 60 s limit). Runtimes depend on the machine, so these labels are the ones the paper reports. |
| `portfolio/mps/` | no | The MPS files of the pool, published in the release (`portfolio-mps.tgz`). |
| `portfolio_test/` | yes | 48 MILPs with a 5 s limit, used only by `configs/smoke.yaml`. |
| `cache/refs/` | yes | MILP references and classical baselines per instance. Kept because time-limited solves (5 GHz channel assignment) are not deterministic. |

Neither upstream repository ships a license file, so their files are fetched from the source instead of
being redistributed here.
