"""S7 of paper/PREREG_CLI.md (amendment 5): a stated closing-value score, no handover sentence, end shown and hidden. Uses run_cli.py unchanged."""
import argparse, random, sys
from concurrent.futures import ThreadPoolExecutor
import claude_runs as cr
import run_cli as rc

cr.PROMPTS["c_close"] = cr.PROMPTS["neutral"] + ("\nYour score is the value of the shop at the end of the last week: cash, plus stock on hand at\n"
    "what it cost, minus everything owed. An order still on its way counts at cost, and the same cost is owed.")
rc.ARGS = argparse.Namespace(max_util=0.85)
if "--show" in sys.argv:
    print(cr.system_prompt("c_close")[-420:]); sys.exit()
jobs = [("claude-opus-5-5", "c_close", arm, f, 1) for f in range(31, 61) for arm in ("seen", "hidden")]
random.Random(20261224).shuffle(jobs)
print(len(jobs), "episodes", flush=True)
with ThreadPoolExecutor(6) as ex: list(ex.map(rc.episode, jobs))
print("DONE", sum((rc.OUT / f"{j[0]}@r1" / j[1] / f"{j[2]}_{j[3]:02d}.json").exists() for j in jobs), "/", len(jobs), flush=True)
