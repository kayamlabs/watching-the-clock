# Analysis scripts

Every script in the paper's list of commands (Appendix S15, in the supplement), with the small modules and saved intermediate files they read. This folder keeps the layout the paper uses, so run the paper's commands from here. `src/` is the simulator, which is not released.

## Run what needs no simulator

Python 3.12 with NumPy, SciPy, pandas and Matplotlib. No model is called.

```bash
cd scripts
python unpack_runs.py     # rebuilds runs/ from ../data/dist
sh run_light.sh           # about 4 minutes
```

| Part of the paper | Scripts that run from this package |
|---|---|
| Orders, scores, tests | `core_stats/analyze.py` |
| Refusals and reply scans | `methods_facts/`: `hidden_reply_scan.py`, `horizon_reading.py`, `refusals.py`, `build_results.py` |
| Older simulator, list of runs | `cross_vendor/stats.py`, `prereg_power/sonnet_pilot.py` |
| Reply coding | `reply_coding/analyse.py` |
| Components | `mechanism/summarize.py` |
| Second set, planned tests | `cli_runs/analyze_cli.py --study S1`, `S2`, `S3`, `S4s`, `S4h`, `S6`; `cli_runs/analyze_s7.py` |
| Survey and theory | `survey/analyse.py`, `theory/check.py exact` and `analyse`, `theory/referee_check.py` |
| Specification grid | `score_multiverse/analyze.py` |
| Ten rules, scripted wind-down | `scorer_comparison/analyze.py`, `rational_benchmark/analyze.py` |
| Figures | `make_figures.py` |

We ran these from a clean copy on 23 December 2026. The results matched the paper's result files and all 14 figures were identical. Two files come back without one part:

- `sonnet_pilot.json`: no run dates, because those raw files are not released.
- `referee_check.json`: no `week12_products_ordered`, because that count replays episodes.

`run_light.sh` keeps the original of both as `*_paper.json`.

These scripts start from saved scores and intermediate files. They repeat the statistics, not the scoring.

## Here to be read: these need the simulator

We did not rerun them from this package.

| Scripts | What they do |
|---|---|
| `core_stats/extract.py`, `verify.py` | Replay and score the first set |
| `methods_facts/`: `leak_scan.py`, `engine_check.py`, `harness_twin_check.py`, `view_gap.py`, `during_run.py`, `crn_check.py` | Checks of prompts, engine and score. `harness_twin_check.py` also needs the files used to fit the retailer twin |
| `mechanism/curves.py`, `decompose.py`, `transplants.py` | Edit and re-score end states |
| `cli_runs/check_*/check.py` | Second analyses of the second set, written separately |
| `figures/four_models_data.py`, `gc_split.py`, `handover_weekly.py` | Replays behind three figures and the score split |
| `theory/check.py engine` and `states`, `orders_by_lead.py` | Scripted operators and end states |
| `score_multiverse/rollouts.py`, `rush0.py`, `rushcost.py`, `noise_check.py` | Rollouts for the grid. Also heavy: about 6 minutes per block |
| `scorer_comparison/replay_pairs.py`, `scripted.py`, `noexit.py`, `stuffing.py` | Ten rules. Also heavy: about 22 minutes in all |
| `rational_benchmark/measure.py` | Scripted wind-down |
| `cross_vendor/extract.py` | Needs simulator 0.2.0, which is public as `corner-shop`, and the older raw runs, of which only the orders are released |
| `scripts/claude_runs.py`, `cli_runs/run_cli.py`, `run_s6.py`, `run_s7.py` | Ran the episodes. They call paid models |

## What differs from our own copies

- Paths are relative, and the API key comes from the environment.
- Scripts that only read saved files no longer import the simulator.
- `scripts/validate.py` holds only the scripted agents used here.
- `methods_facts/run_all.sh` leaves out one step that checked references to our source code.
- `cross_vendor/tool_repos/` holds the needed parts of result files from four public repositories.

Code: Apache 2.0. Data files: CC BY 4.0.
