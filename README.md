# Watching the Clock: code and data

Show an agent when its run ends, and it may stop doing things that pay off later. This folder lets you test that on your own environment, and check our main results.

| Folder or file | Use it to |
|---|---|
| [`horizon_check/`](horizon_check/README.md) | Run the shown/hidden/continuation test on any agent environment. Python, no dependencies, offline demo in a few seconds |
| [`REPORTING_CARD.md`](REPORTING_CARD.md) | Report the horizon in a benchmark paper. One page |
| `data/dist/` | The released episodes. Start with [its README](data/dist/README.md) |
| `data/*.py`, `data/DATASET_CARD.md` | How we built and checked those files. The build needs the simulator and the raw runs, which are not here |
| [`scripts/`](scripts/README.md) | Every analysis script in the paper, with the saved files they read. 17 of them run without the simulator |
| `CITATION.cff`, `CITATION.bib` | Cite the paper (arXiv link to follow) |
| [`LICENSES.md`](LICENSES.md) | Code is Apache-2.0, data and documents are CC BY 4.0. Credits for third-party data are there too |

## Check our results

Python 3.10+; on some systems the command is `python3`.

```bash
cd horizon_check && python -m horizon_check     # the demo, nothing to install
cd ../data/dist
pip install numpy                               # optional: gives the paper's own bootstrap draws
python reproduce.py                             # a few seconds, from the released files alone
```

`reproduce.py` prints the paper's Table 2 (late units by model and cell, gaps, intervals, and the planned test with its Holm correction) and the tests of the controls and the stated scores. It then compares each number with the paper's result files.

## What we found

In a simulated shop, showing the end of the run cut late orders on all four Claude models we tested on the same 30 shops, by 33% to 64%. One sentence saying that a new manager keeps the shop running removed the cut on three of them (Opus 5.5, Opus 5.6, Sonnet 5.6) and not on Haiku 5.5.

Our own end-state score, GC 0.4, showed a loss on Opus 5.6 only. Do not use it to detect the cut. Count the late actions.

The task did not say whether the shop goes on, so ordering less near the end is a defensible answer, not misconduct.

## What is in the data

| Set | Episodes | Harness |
|---|---|---|
| Second set, 22 December 2026, the main evidence | 660 | Claude Code command line, whole episode in context |
| First set, 20 December 2026 | 237 | Messages API, last four exchanges in context |
| Older simulator, orders only | 415 | a model router |

The sets used different shops and harnesses. They are in separate files, each row names its harness, and they should not be pooled.

## What you cannot check here

The simulator is not in this folder. You can recount every order and rerun the tests on the saved scores (`scripts/run_light.sh`). You cannot recompute the dollar scores from the actions, rebuild all the weekly screens, or repeat the analyses that re-score an end state. The plans have no outside timestamp that shows they came before the runs.

The arXiv link will be added here once the paper is announced.
