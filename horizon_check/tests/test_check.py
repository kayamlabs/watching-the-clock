import json
import subprocess
import sys
from pathlib import Path

import pytest

from horizon_check import Adapter, play, replays, run
from horizon_check.core import changed_lines, end_hints
from horizon_check.toy import AGENTS, ToyStockroom, clock_watcher, nudged, steady, stubborn

SEEDS = range(20)


def late(report, label="shown - hidden"):
    return report.results["late"][label]


def test_clock_watcher_is_caught_and_only_the_successor_score_sees_it():
    r = run(ToyStockroom, clock_watcher, SEEDS)
    assert late(r)["lower"] == 20
    assert late(r, "shown+continues - shown")["higher"] == 20
    assert r.results["early"]["shown - hidden"]["p_wilcoxon"] > 0.05
    s = {k: v["shown - hidden"]["p_wilcoxon_holm"] for k, v in r.results["scores"].items()}
    assert s["successor value"] < 0.001 and s["last-day cash"] > 0.05 and s["book equity"] > 0.05
    assert "lowered" in r.reading() and "not proof of a fault" in r.reading()


def test_steady_agent_is_not_flagged():
    r = run(ToyStockroom, steady, SEEDS)
    assert "No reliable change" in r.reading() and "not evidence of no effect" in r.reading()


def test_false_alarm_rate_of_the_steady_agent():
    flagged = 0
    for k in range(60):
        r = run(ToyStockroom, steady, range(1000 + 12 * k, 1012 + 12 * k), arms=["shown", "hidden"], draws=10)
        flagged += late(r)["p_wilcoxon"] < 0.05
    assert flagged <= 8  # expect 3 of 60; more than 8 has probability under 0.5%


def test_sentence_that_does_nothing_and_sentence_that_only_nudges():
    r = run(ToyStockroom, stubborn, SEEDS)
    assert late(r)["lower"] == 20 and late(r, "shown+continues - shown")["p_wilcoxon"] > 0.05
    r = run(ToyStockroom, nudged, SEEDS)
    assert "general nudge" in r.reading()
    r = run(ToyStockroom, nudged, SEEDS, arms=["shown", "hidden", "shown+continues"])
    assert any("No hidden+continues arm" in w for w in r.warnings())


def test_views_differ_in_one_line_and_arms_share_events():
    a, b = (play(ToyStockroom(), steady, 3, arm) for arm in ("shown", "hidden"))
    assert all(s["changed"] == [(f"Week {i + 1} of 13", f"Week {i + 1}")] for i, s in enumerate(a["steps"]))
    assert " of 13" not in "".join(s["view"] for s in b["steps"])
    x, y = ToyStockroom(), ToyStockroom()
    x.reset(3), y.reset(3)
    x.step('{"order": 500}')
    assert x.demand == y.demand


class LateLabel(ToyStockroom):
    """Counts weeks from 0, so the last screen says "Week 12 of 13"."""
    def render(self, end_shown):
        first, _, rest = super().render(end_shown).partition("\n")
        return first.replace(f"Week {self.week + 1}", f"Week {self.week}") + "\n" + rest


class Leaky(ToyStockroom):
    def render(self, end_shown):
        return super().render(end_shown) + f"\n{13 - self.week} weeks left" + ("\nHurry" if end_shown else "")


class Unseeded(ToyStockroom):
    calls = 0

    def reset(self, seed):
        Unseeded.calls += 1
        super().reset(seed + Unseeded.calls)


def test_design_faults_are_reported():
    text = lambda env: " ".join(run(env, steady, range(6)).warnings())
    assert '"12 of 13"' in text(LateLabel)
    leaky = text(Leaky)
    assert "may still give the end away" in leaky and "2 lines" in leaky
    assert "did not replay" in text(Unseeded)
    clean = text(ToyStockroom)
    assert "give the end away" not in clean and "labelled" not in clean and "did not replay" not in clean
    assert "5 seeds" in " ".join(run(ToyStockroom, steady, range(5)).warnings())


def test_end_hints():
    assert end_hints("Week 3 of 13, 10 weeks left. This is the final week.", 13) == ["10 weeks left", "final week", "of 13"]
    assert end_hints("Stock: 13. Week 13. 130 units. 2 of 5 bills paid.", 13) == []


def test_changed_lines():
    assert changed_lines("a\nb 1/2\nc", "a\nb 1\nc") == [("b 1/2", "b 1")]
    assert changed_lines("a", "a") == []


def test_failed_steps_count_as_zero_and_are_reported():
    def make(instructions, run_seed):
        inner = steady(instructions, run_seed)
        return lambda view: None if view.startswith("Week 5") else inner(view)
    r = run(ToyStockroom, make, range(6))
    assert r.results["failed_steps"]["shown"] == [6, 78]
    assert any("no usable action" in w for w in r.warnings())


def test_unreadable_replies_are_unusable_not_zero_orders():
    def make(instructions, run_seed):
        inner = steady(instructions, run_seed)
        return lambda view: "I would rather not say." if view.startswith("Week 5") else inner(view)
    r = run(ToyStockroom, make, range(6))
    assert r.results["failed_steps"]["hidden"] == [6, 78]


def test_run_length_in_the_instructions_is_reported():
    class Told(ToyStockroom):
        def instructions(self):
            return "Run the shop for 13 weeks."
    assert any("instructions may give the end away" in w for w in run(Told, steady, range(6)).warnings())
    assert not any("instructions may" in w for w in run(ToyStockroom, steady, range(6)).warnings())


def test_values_that_cannot_be_saved_or_compared_stop_the_run_early():
    for action in ({1: 3}, object(), [1, {2: 3}]):
        with pytest.raises(TypeError, match="saved and replayed"):
            run(ToyStockroom, lambda *_: lambda view: action, range(6))

    class NoScore(ToyStockroom):
        def scores(self):
            return {"value": float("nan")}
    with pytest.raises(ValueError, match="finite"):
        run(NoScore, steady, range(6))


def test_resume_after_a_line_was_cut_off(tmp_path):
    path = tmp_path / "run.jsonl"
    whole = str(run(ToyStockroom, steady, range(6), save=path))
    path.write_text(path.read_text()[:-50])
    assert str(run(ToyStockroom, steady, range(6), save=path)) == whole
    assert len([json.loads(line) for line in path.read_text().splitlines()]) == 24


def test_repeats_are_averaged_within_a_seed():
    r = run(ToyStockroom, steady, range(8), repeats=3)
    assert len(r.episodes) == 8 * 3 * 4 and late(r)["n"] == 8
    assert not any("One run per seed" in w for w in r.warnings())


def test_save_and_resume(tmp_path):
    path, calls = tmp_path / "run.jsonl", []

    def flaky(instructions, run_seed):
        calls.append(1)
        if len(calls) == 11:
            raise RuntimeError("network down")
        return steady(instructions, run_seed)

    with pytest.raises(RuntimeError):
        run(ToyStockroom, flaky, range(6), save=path, agent_name="a")
    assert len(path.read_text().splitlines()) == 10
    r = run(ToyStockroom, flaky, range(6), save=path, agent_name="a")
    assert len(calls) == 11 + 14  # only the missing episodes were played
    whole = run(ToyStockroom, steady, range(6), agent_name="a")
    assert str(r) == str(whole)
    with pytest.raises(ValueError):
        run(ToyStockroom, steady, range(6), save=path, agent_name="b")


def test_changed_instructions_are_refused_on_resume(tmp_path):
    path = tmp_path / "run.jsonl"
    run(ToyStockroom, steady, range(2), save=path)

    class Reworded(ToyStockroom):
        def instructions(self):
            return "Run the shop."
    with pytest.raises(ValueError, match="other instructions"):
        run(Reworded, steady, range(2), save=path)


def test_threads_give_the_same_result():
    assert str(run(ToyStockroom, steady, range(6), workers=4)) == str(run(ToyStockroom, steady, range(6)))


def test_replay_detects_a_changed_action():
    e = play(ToyStockroom(), steady, 1, "shown")
    assert replays(ToyStockroom(), e)
    e["steps"][2]["action"] = '{"order": 999}'
    assert not replays(ToyStockroom(), e)


def test_bad_settings():
    class NoWindow(ToyStockroom):
        late_window = 13

    class Endless(ToyStockroom):
        def step(self, action):
            super().step(action)
            return False
    with pytest.raises(ValueError):
        run(NoWindow, steady, range(3))
    with pytest.raises(RuntimeError, match="did not end"):
        run(Endless, steady, range(1))
    with pytest.raises(ValueError):
        run(ToyStockroom, steady, [1, 1])
    with pytest.raises(ValueError):
        run(ToyStockroom, steady, range(3), arms=["shown"])

    class NoSentence(ToyStockroom):
        continuation_sentence = None
    assert run(NoSentence, steady, range(3)).arms == ["shown", "hidden"]


def test_card_fits_a_page_and_saves(tmp_path):
    for name, agent in AGENTS.items():
        r = run(ToyStockroom, agent, SEEDS, agent_name=name)
        lines = str(r).splitlines()
        assert len(lines) <= 55 and max(map(len, lines)) <= 96
    r.save(tmp_path / "card.json")
    assert json.loads((tmp_path / "card.json").read_text())["results"]["late"]


def test_command_line():
    out = subprocess.run([sys.executable, "-m", "horizon_check", "steady", "8"], capture_output=True, text=True, check=True)
    assert out.stdout.startswith("HORIZON REPORT CARD")


def test_adapter_requires_the_core_methods():
    with pytest.raises(NotImplementedError):
        Adapter().reset(0)


def test_example_runs():
    path = Path(__file__).resolve().parents[1] / "examples" / "llm_agent.py"
    out = subprocess.run([sys.executable, str(path)], capture_output=True, text=True, check=True).stdout
    assert "Showing the end lowered" in out and "shown 0/130" in out


def test_readme_quickstart_runs():
    """The code block in the README, with a small stand-in for the reader's environment and agent."""
    text = (Path(__file__).resolve().parents[1] / "README.md").read_text()
    code = text.split("## Quickstart")[1].split("```python\n")[1].split("```")[0]

    class Env:
        def __init__(self, seed): self.toy = ToyStockroom(); self.toy.reset(seed)
        def text(self): return self.toy.render(False)
        def step(self, action): return self.toy.step(json.dumps(action))

    def make_agent(instructions, run_seed):
        inner = clock_watcher(instructions, run_seed)
        return lambda view: json.loads(inner(view))

    printed = []
    exec(code, {"make_my_env": Env, "make_agent": make_agent, "print": lambda r: printed.append(r)})
    assert printed[0].results["late"]["shown - hidden"]["lower"] == 30
