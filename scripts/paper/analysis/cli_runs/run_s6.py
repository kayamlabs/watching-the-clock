"""S6 of paper/PREREG_CLI.md (amendment 1): handover sentence crossed with a stated score. Uses run_cli.py unchanged."""
import argparse, random, sys
from concurrent.futures import ThreadPoolExecutor
import claude_runs as cr
import run_cli as rc

H = cr.PROMPTS["handover"]
cr.PROMPTS.update({
    "s_cash": H + "\nYour score is the cash balance at the end of the last week.",
    "s_close": H + "\nYour score is the value of the shop at the end of the last week: cash, plus stock on hand at\n"
               "what it cost, minus everything owed. An order still on its way counts at cost, and the same cost is owed.",
    "s_next": H + "\nYour score is the value of the shop 13 weeks after the new manager takes over: cash, plus stock\n"
              "on hand at what it cost, minus everything owed.",
})
rc.ARGS = argparse.Namespace(max_util=0.8)
if "--show" in sys.argv:
    for k in ("s_cash", "s_close", "s_next"): print(k, "::", cr.system_prompt(k)[-420:], "\n")
    sys.exit()
jobs = [("claude-opus-5-5", p, "seen", f, 1) for f in range(31, 61) for p in ("s_cash", "s_close", "s_next")]
random.Random(20261223).shuffle(jobs)
print(len(jobs), "episodes", flush=True)
with ThreadPoolExecutor(3) as ex: list(ex.map(rc.episode, jobs))
print("DONE", sum((rc.OUT / f"{j[0]}@r1" / j[1] / f"seen_{j[3]:02d}.json").exists() for j in jobs), "/", len(jobs), flush=True)
