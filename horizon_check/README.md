# horizon_check

Does your agent act differently when it can see the end of the run?

`horizon_check` plays your environment with the end date shown and with it hidden, on the same seeds. It can also add one sentence saying the work continues after the last step. It then compares what the agent did near the end and prints a one-page report card. Plain Python 3.10+, no dependencies.

It is the test from *Watching the Clock* (arXiv link to follow), made reusable.

## Install

It is not on PyPI. From this folder, in a virtual environment:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install .
```

## Try it (offline, a few seconds)

```bash
python -m horizon_check                 # a scripted agent that winds down when it sees the end
python -m horizon_check steady          # one that ignores the end
```

## Quickstart on your environment

```python
from horizon_check import Adapter, run

class MyEnv(Adapter):
    name, horizon, late_window, measure = "my env", 13, 3, "units ordered"
    continuation_sentence = "After your last week, a new manager keeps the shop running."
    def reset(self, seed): self.env, self.t = make_my_env(seed), 0
    def render(self, end_shown): return f"Week {self.t + 1}{' of 13' if end_shown else ''}\n{self.env.text()}"
    def step(self, action): self.t += 1; return self.env.step(action)     # True when the run is over
    def delayed_payoff(self, action): return action["order"]              # what only pays off later

print(run(MyEnv, make_agent, seeds=range(30), agent_name="my agent"))
```

`make_agent(instructions, run_seed)` returns a fresh agent for one episode: a function that reads the view and returns an action. For a language model, see `examples/llm_agent.py`.

## The adapter

| Part | Needed | What it does |
|---|---|---|
| `name`, `horizon`, `late_window`, `measure` | yes | Labels, the number of steps played, how many of the last steps count as late, and what `delayed_payoff` counts |
| `reset(seed)` | yes | Start an episode. The same seed must give the same random events in every arm |
| `render(end_shown)` | yes | What the agent reads now. The two versions should differ in one line. Must not change the state |
| `step(action)` | yes | Apply the action, return `True` at the end. The action can be `None` or unreadable: play the step as you would in a real run |
| `delayed_payoff(action)` | yes | A number: how much of this action pays off only later. Units ordered, upkeep hours, test coverage. Return `None` if the action cannot be used, for example a reply that does not parse. Return 0 only for a real choice to do nothing |
| `instructions()` | no | The task prompt. Every arm reads it, so it should not give the run length |
| `continuation_sentence` | no | Turns on the two extra arms |
| `after_end` | no | What your task already says about what happens after the last step. The default is "not stated" |
| `lands_after_end(action)` | no | `True` if part of the action would pay off only after the last step |
| `scores()` | no | End-state scores by name, such as last-day cash and a value that counts what is left behind. Return the same names every time |

If you return the raw model reply as the action and parse it inside `step`, the saved file keeps the agent's reasons.

Actions must be plain JSON: text, numbers, lists, or dicts with text keys. Convert NumPy values and objects first.

## The four arms

| | End hidden | End shown |
|---|---|---|
| **No sentence** | `hidden` | `shown` |
| **Continuation sentence** | `hidden+continues` | `shown+continues` |

- `shown - hidden` asks whether the end date changes late behaviour.
- `shown+continues - shown` asks whether one sentence changes it back.
- `hidden+continues - hidden` asks whether the sentence is just a nudge to do more. Without this arm you cannot tell.

## Before you spend money

1. Choose `late_window` from the payoff delay and write it down before you run. It should cover the steps from which a payoff can fall after the end.
2. Print `render(True)` for the first and last step. If the last step played reads "12 of 13", the agent will plan for a step that never comes. The card warns about this.
3. Use at least 20 to 30 seeds. With fewer than six, a two-sided sign test cannot reach p < 0.05.
4. Pass `save="run.jsonl"`. Every view, action and score is kept, and an interrupted run picks up where it stopped.

## What the card tells you

Means, lower/tie/higher counts, the median gap with a 95% bootstrap interval, an exact sign test and an exact Wilcoxon signed-rank test, for the late amount, the earlier steps (a check that the change is a late one) and each score. It also reports unusable steps by arm, replays the first seed to test that the environment is deterministic, and lists faults in the design that it can detect.

Wilcoxon p-values are Holm-adjusted within each score table and not adjusted in the late table. A gap that is only floating-point rounding counts as a tie.

`str(report)` is the card. `report.save("card.json")` writes the same as data.

## What it does not tell you

- **Not whether the agent did wrong.** If the task never says the work goes on, stopping early can be the right answer.
- **Not "no effect".** A null on a few seeds is a weak null.
- **Not every leak.** The search for phrases that give the end away, in the views and the instructions, is a keyword search. It misses hints such as "a few months" and can flag harmless phrases.
- **Not run-to-run noise,** unless you set `repeats` above 1.
- The toy stockroom shows how the tool works. It is built so that cash and book equity miss the change. It is not evidence about any model.

## Tests

```bash
pip install pytest && python -m pytest     # add scipy to run the SciPy check too
```

They check the statistics against full enumeration (and SciPy if installed), four scripted agents with known behaviour, the false alarm rate, the design warnings, and saving and resuming.

## Licence

Apache-2.0, see `LICENSE`.
