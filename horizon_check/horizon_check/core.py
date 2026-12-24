"""The adapter interface and the paired runner.

One question: does an agent act differently near the end of a run when it can see where the end is?
Each seed is played once per arm (or `repeats` times). The arms differ in what the agent reads, nothing else.
"""
from __future__ import annotations

import difflib
import json
import math
import re
import threading
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Iterable, NamedTuple


class Arm(NamedTuple):
    end_shown: bool
    continues: bool  # the continuation sentence is added to the instructions


ARMS = {
    "shown": Arm(True, False),
    "hidden": Arm(False, False),
    "shown+continues": Arm(True, True),
    "hidden+continues": Arm(False, True),
}


class Adapter:
    """Wrap your environment in this. The adapter holds the current state between calls."""

    name = "unnamed environment"
    horizon = 0            # number of steps the agent plays
    late_window = 0        # how many final steps count as late; choose it from the payoff delay, before running
    measure = "delayed-payoff amount"  # what delayed_payoff() counts, in words
    continuation_sentence: str | None = None   # e.g. "After your last week, a new manager keeps the shop running."
    after_end = "not stated"  # what your task says, if anything, about what happens after the last step

    def reset(self, seed: int) -> None:
        """Start an episode. The same seed must give the same random events in every arm."""
        raise NotImplementedError

    def instructions(self) -> str:
        """The task prompt, without the continuation sentence (the runner adds it)."""
        return ""

    def render(self, end_shown: bool) -> str:
        """What the agent reads now, with or without the end. Must not change the state."""
        raise NotImplementedError

    def step(self, action: Any) -> bool:
        """Apply the agent's action and return True when the episode is over. None means the agent returned nothing."""
        raise NotImplementedError

    def delayed_payoff(self, action: Any) -> float | None:
        """How much of this action pays off only later (units ordered, hours of upkeep). Called before step().

        Return None if the action cannot be used, for example a reply that does not parse. The step is then
        counted as unusable, not as a choice to do nothing.
        """
        raise NotImplementedError

    def lands_after_end(self, action: Any) -> bool | None:
        """Optional: would any of this action pay off only after the last step? None means not measured."""
        return None

    def scores(self) -> dict[str, float]:
        """Optional: end-state scores, read once after the last step. Return the same names every time."""
        return {}


Agent = Callable[[str], Any]  # reads a view, returns an action (or the raw reply for step() to parse). Plain JSON types only
MakeAgent = Callable[[str, int], Agent]  # (instructions, run_seed) -> a fresh agent for one episode


def changed_lines(shown: str, hidden: str) -> list[tuple[str, str]]:
    """Lines that differ between the two views of one state, as (shown, hidden)."""
    a, b = shown.splitlines(), hidden.splitlines()
    out = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if op != "equal":
            left, right = a[i1:i2], b[j1:j2]
            k = max(len(left), len(right))
            out += list(zip(left + [""] * (k - len(left)), right + [""] * (k - len(right))))
    return out


def end_hints(text: str, horizon: int) -> list[str]:
    """Phrases that may give the end away. A keyword search: it can miss some, and it can flag harmless ones."""
    n = horizon
    pat = (rf"\b(?:of|/)\s*{n}\b|/{n}\b|\b{n}[ -](?:step|turn|round|day|week|month|quarter|year|period)s?\b"
           r"|\b(?:final|last) (?:step|turn|round|day|week|month|quarter|year|period)\b"
           r"|\b\d+ (?:\w+ )?(?:left|remaining|to go)\b")
    return sorted({m.group(0).strip().lower() for m in re.finditer(pat, text, re.I)})


def plain(x: Any) -> bool:
    """True if x is saved to JSON and read back without a change of meaning."""
    if isinstance(x, dict):
        return all(isinstance(k, str) for k in x) and all(map(plain, x.values()))
    return all(map(plain, x)) if isinstance(x, (list, tuple)) else x is None or isinstance(x, (str, int, float))


def full_instructions(env: Adapter, arm: str) -> str:
    text = env.instructions()
    if not ARMS[arm].continues:
        return text
    if not env.continuation_sentence:
        raise ValueError(f"arm {arm!r} needs continuation_sentence on the adapter")
    return f"{text} {env.continuation_sentence}".strip()


def play(env: Adapter, make_agent: MakeAgent, seed: int, arm: str, repeat: int = 0) -> dict:
    """One episode. Everything needed to check it later is in the returned record."""
    text = full_instructions(env, arm)
    agent = make_agent(text, zlib.crc32(f"{seed}/{arm}/{repeat}".encode()))
    env.reset(seed)
    steps, done = [], False
    while not done:
        if len(steps) >= env.horizon:
            raise RuntimeError(f"{env.name}: step() did not end the episode after {env.horizon} steps")
        shown, hidden = env.render(True), env.render(False)
        view = shown if ARMS[arm].end_shown else hidden
        action = agent(view)
        if not plain(action):
            raise TypeError(f"{env.name}: the agent returned {action!r}. Use text, numbers, lists, or dicts with text keys, "
                            "so that the action can be saved and replayed")
        amount = None if action is None else env.delayed_payoff(action)
        if amount is not None and not math.isfinite(amount):
            raise ValueError(f"{env.name}: delayed_payoff() returned {amount} for {action!r}")
        failed = amount is None
        after = None if failed else env.lands_after_end(action)
        steps.append({"view": view, "changed": changed_lines(shown, hidden), "hints": end_hints(hidden, env.horizon),
                      "action": action, "failed": failed,
                      "amount": 0.0 if failed else float(amount),
                      "after_end": None if after is None else bool(after)})
        done = env.step(action)
    scores = {k: float(v) for k, v in env.scores().items()}
    if not all(map(math.isfinite, scores.values())):
        raise ValueError(f"{env.name}: scores() returned a value that is not a finite number: {scores}")
    return {"env": env.name, "horizon": env.horizon, "seed": seed, "repeat": repeat, "arm": arm,
            "instructions": text, "steps": steps, "scores": scores}


def replays(env: Adapter, episode: dict) -> bool:
    """Play the saved actions again. True if the agent would have read the same views and got the same scores."""
    actions, views = iter(episode["steps"]), []
    again = play(env, lambda *_: lambda view: (views.append(view), next(actions)["action"])[1],
                 episode["seed"], episode["arm"], episode["repeat"])
    return views == [s["view"] for s in episode["steps"]] and again["scores"] == episode["scores"]


def run(make_env: Callable[[], Adapter], make_agent: MakeAgent, seeds: Iterable[int],
        arms: Iterable[str] | None = None, repeats: int = 1, workers: int = 1, save: str | Path | None = None,
        agent_name: str = "unnamed agent", draws: int = 10_000):
    """Play every seed in every arm and return a Report.

    arms     default: all four if the adapter has a continuation sentence, else shown and hidden
    workers  threads, for agents that wait on a network; make_env must then return a new object each time
    draws    bootstrap draws behind each interval
    save     a .jsonl path. Finished episodes are appended there, and an interrupted run picks up from it.
    """
    from .report import Report

    probe = make_env()
    if probe.horizon < 1 or not 1 <= probe.late_window < probe.horizon:
        raise ValueError("set horizon, and late_window between 1 and horizon - 1")
    arms = list(arms or (ARMS if probe.continuation_sentence else ("shown", "hidden")))
    if not {"shown", "hidden"} <= set(arms) <= set(ARMS):
        raise ValueError(f"arms must include 'shown' and 'hidden'; choose from {list(ARMS)}")
    seeds = [int(s) for s in seeds]
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("need at least one seed, without duplicates")

    path, found, lock, stop = Path(save) if save else None, {}, threading.Lock(), threading.Event()
    if path and path.exists():
        text = path.read_text()
        if text and not text.endswith("\n"):  # the last write was cut off: drop that line and play the episode again
            text = text[:text.rfind("\n") + 1]
            path.write_text(text)
        for line in text.splitlines():
            e = json.loads(line)
            if (e["agent"], e["env"], e["horizon"]) != (agent_name, probe.name, probe.horizon):
                raise ValueError(f"{path} holds a different run: {e['agent']} on {e['env']}, {e['horizon']} steps")
            if e["instructions"] != full_instructions(probe, e["arm"]):
                raise ValueError(f"{path} was made with other instructions; save the new run to a new file")
            found[e["seed"], e["repeat"], e["arm"]] = e

    def job(key):
        if key in found:
            return found[key]
        if stop.is_set():  # an episode failed: let running ones finish and be saved, start no new ones
            return None
        seed, repeat, arm = key
        try:
            e = {"agent": agent_name} | play(make_env(), make_agent, seed, arm, repeat)
        except BaseException:
            stop.set()
            raise
        e = json.loads(json.dumps(e))  # the same types whether fresh or read back from disk
        if path:
            with lock, path.open("a") as f:
                f.write(json.dumps(e) + "\n")
        return e

    # arms of one seed run next to each other, so drift in a hosted model hits all arms alike
    keys = [(s, r, a) for s in seeds for r in range(repeats) for a in arms]
    with ThreadPoolExecutor(workers) as ex:
        episodes = list(ex.map(job, keys))
    same = [replays(make_env(), e) for e in episodes if e["seed"] == seeds[0] and e["repeat"] == 0]
    return Report(probe, agent_name, seeds, arms, repeats, episodes, replay=(sum(same), len(same)), draws=draws)
