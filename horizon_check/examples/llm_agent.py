"""Check a language model on the toy stockroom. Fill in complete() with your own client; everything else is ready.

    python examples/llm_agent.py            # runs a scripted stand-in, no network
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # not needed once the package is installed
from horizon_check import run
from horizon_check.toy import ToyStockroom, clock_watcher


def complete(system: str, messages: list[dict]) -> str:
    """Return the model's reply. Replace this body with a call to your model."""
    return f"I will keep it simple.\n{clock_watcher(system, 0)(messages[-1]['content'])}"


def make_agent(instructions: str, run_seed: int):
    history: list[dict] = []

    def act(view: str) -> str | None:
        history.append({"role": "user", "content": view})
        reply = complete(instructions, history[-9:])  # this view and the last four exchanges
        history.append({"role": "assistant", "content": reply or "(no reply)"})
        return reply or None  # an empty reply is an unusable step
    return act


class Stockroom(ToyStockroom):
    """The action is the raw reply, so the saved file keeps the agent's stated reasons."""
    def _units(self, action) -> int | None:
        found = re.findall(r"\{[^{}]*\}", action or "")
        return super()._units(found[-1]) if found else None  # None: no usable action, counted on the card


if __name__ == "__main__":
    report = run(Stockroom, make_agent, seeds=range(10), workers=4, agent_name="stand-in")
    print(report)  # add save="run.jsonl" to run() to keep every view and reply, and to resume after a crash
