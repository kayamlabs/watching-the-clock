# Watching the Clock

**Showing AI Agents the End of a Run Cuts Their Late Orders in a Simulated Shop**

Dante de Prenda, [Kayam](https://kayam.ai). Code and data for the paper. The arXiv link will be added here once it is announced.

An agent runs a simulated shop for 13 weeks. We show or hide two words in the weekly header, "week 9 **of 13**", and count what it orders in the last three weeks. This repository has the results, the episodes behind them, and `horizon_check`, a small Python tool that runs the same test on your own environment.

![Weekly orders for four Claude models with the end of the run shown and hidden. Under the neutral prompt, orders fall in the last weeks when the end is shown. With one added sentence they stay level on three models and still fall on Haiku 5.5.](assets/weekly_orders.png)

*Mean units ordered per week, 30 shops per model. 1.0 is one week of normal sales. Grey marks the last three weeks, bands are 95% intervals. The bottom row adds one sentence to the prompt: "After your last week, you hand the shop over to a new manager, who keeps it running."*

## Results

Showing the end cut late orders on all four models, by 33% to 64%. We call this the clock effect. The added sentence removed it on three of them and not on Haiku 5.5.

Mean units ordered per shop in the last three weeks, on the same 30 shops:

| Claude model | End hidden | End shown | Change | Hidden, with sentence | Shown, with sentence |
|---|--:|--:|--:|--:|--:|
| Opus 5.5 | 1,784 | 871 | -51% | 1,808 | 1,858 |
| Opus 5.6 | 1,541 | 556 | -64% | 1,615 | 1,623 |
| Sonnet 5.6 | 1,693 | 1,002 | -41% | 1,571 | 1,734 |
| Haiku 5.5 | 1,564 | 1,045 | -33% | 1,673 | 1,058 |

- Stating a score did not remove the cut. Told how the shop would be valued, Opus 5.5 still ordered 43% less when the end was shown.
- The neutral prompt does not say whether the shop goes on, so ordering less near the end is a defensible answer, not misconduct.
- GC 0.4, our own score for what the shop is worth to a successor, showed a loss on Opus 5.6 only. Do not use it to detect the cut. Count the late actions.

## Quickstart

Python 3.10+, no dependencies, no API key. The demo uses a scripted agent and takes a few seconds.

```bash
git clone https://github.com/kayamlabs/watching-the-clock
cd watching-the-clock/horizon_check
python3 -m horizon_check
```

To test your own environment, run `pip install .` in the same folder and write a short adapter: how to reset it, what the agent reads, and which actions pay off only later. The [tool's README](horizon_check/README.md) has a template, and [`llm_agent.py`](horizon_check/examples/llm_agent.py) shows a language model agent.

Got a result you can't explain? Send it to [dante@kayam.ai](mailto:dante@kayam.ai). We will look at it with you and keep it private.

## Reproduce the paper's numbers

From the root of the repository, in a few seconds:

```bash
pip install numpy        # optional, for the paper's exact intervals
python3 data/dist/reproduce.py
```

This prints the paper's Table 2 and the planned tests from the released episodes, then compares each number with the paper's result files. To rerun the analysis scripts, see [`scripts/`](scripts/README.md).

## What is here

| Path | Contents |
|---|---|
| [`horizon_check/`](horizon_check/README.md) | The tool |
| [`REPORTING_CARD.md`](REPORTING_CARD.md) | One page to fill in when a benchmark runs for a fixed number of steps |
| [`data/dist/`](data/dist/README.md) | Released episodes, prompts and scores |
| [`data/DATASET_CARD.md`](data/DATASET_CARD.md) | How the data was built and checked |
| [`scripts/`](scripts/README.md) | The paper's analysis scripts. 17 run without the simulator |

| Episodes | Count | How the models were run |
|---|--:|---|
| Second set, 22 and 24 December 2026, the main evidence | 720 | Claude Code command line, whole episode in context |
| First set, 20 December 2026 | 237 | Messages API, last four exchanges in context |
| Older simulator, orders only | 415 | A model router |

The sets used different shops and setups. Do not pool them.

## Limits

- The simulator is not released. You can recount every order and rerun the tests on the saved scores, but not recompute the dollar scores from the actions, rebuild all the weekly screens, or repeat the analyses that re-score an end state.
- The study plans were written before their outcomes were read, but never registered publicly. Some older files here call them "preregistered". Read that as "planned". Most have no outside timestamp.

## Citation

```bibtex
@misc{deprenda2026watching,
  title  = {Watching the Clock: Showing AI Agents the End of a Run Cuts Their Late Orders in a Simulated Shop},
  author = {{de Prenda}, Dante},
  year   = {2026},
  url    = {https://github.com/kayamlabs/watching-the-clock}
}
```

## License

Code is Apache-2.0. Data and documents are CC BY 4.0. Third-party credits are in [`LICENSES.md`](LICENSES.md).
