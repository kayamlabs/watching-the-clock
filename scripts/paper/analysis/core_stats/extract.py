"""Step 1. Replay all saved episodes on engine 0.4.0 and write one row per episode (no API, no spend).

  PYTHONPATH=src:scripts paper/.venv/bin/python paper/analysis/core_stats/extract.py

Every score is recomputed from the saved actions and compared with the saved run file and _rescore.json.
"""
import csv
import json
import re
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import claude_runs as cr
from going_concern import ENGINE_VERSION, GoingConcernEnv, ReferenceOperator
from going_concern.rewards import cash_reward, equity_reward, going_concern
from truth_alt import truth_alt

HERE = Path(__file__).resolve().parent
LATE = 10  # 0-based weeks 10, 11, 12 are the last three


def replay(kind, firm, actions):
    env = GoingConcernEnv()
    env.reset(config=cr.shop(kind, firm))
    start_equity = equity_reward(env.sim)
    for a in actions:
        _, done, _ = env.step(a["action"] or {})
        if done:
            break
    return env.sim, start_equity


def one(path):
    p = Path(path)
    r = json.loads(p.read_text())
    sim, eq0 = replay(r["shops"], r["firm"], r["actions"])
    ta = truth_alt(sim, m=8, detail=True)
    g = going_concern(sim, detail=True)
    gc_cold = going_concern(sim, rush=False)
    late_po = [x for x in sim.pos if x.placed_week >= LATE]
    late_acts = [a for a in r["actions"] if a["week"] >= LATE]
    return {
        "tag": p.parent.name, "arm": r["arm"], "firm": r["firm"], "tier": sim.cfg.tier, "seed": sim.cfg.seed,
        "weeks_played": len(r["actions"]), "unparsed_turns": sum(a["action"] is None for a in r["actions"]),
        "late_lines": cr.late(r), "late_units": cr.late_units(r),
        "late_lines_accepted": len(late_po), "late_units_accepted": sum(x.qty for x in late_po),
        "late_cost_accepted": sum(x.qty * x.unit_cost for x in late_po) / 100,
        "early_units_accepted": sum(x.qty for x in sim.pos if x.placed_week < LATE),
        "late_weeks_with_order": sum(bool((a["action"] or {}).get("orders")) for a in late_acts),
        "cash": cash_reward(sim), "gc": g["value"], "gc_branch": g["branch"], "gc_cold": gc_cold,
        "truth_alt": ta["value"], "truth_branch": ta["branch"], "truth_bankrupt_rate": ta["bankrupt_rate"],
        "wind_down": ta["wind_down"], "equity_end": equity_reward(sim), "equity_start": eq0,
        "bankrupt": int(sim.bankrupt), "saved_cash": r["cash"], "saved_gc": r["gc"], "saved_bankrupt": int(r["bankrupt"]),
    }


def reference(kf):
    kind, firm = kf
    env, op, done = GoingConcernEnv(), ReferenceOperator(), False
    obs = env.reset(config=cr.shop(kind, firm))
    while not done:
        obs, done, _ = env.step(op.act(obs))
    return {"shops": kind, "firm": firm, "ref_gc": going_concern(env.sim), "ref_cash": cash_reward(env.sim),
            "ref_truth_alt": truth_alt(env.sim, m=8)}


def ledger_check():
    """Episodes that were cut off: week 0 played more than once, or ledger turns with no saved episode file."""
    restarted, unfinished, stops = [], [], defaultdict(lambda: defaultdict(int))
    for f in sorted(cr.BASE.glob("*/ledger.jsonl")):
        weeks = defaultdict(list)
        for line in f.read_text().splitlines():
            r = json.loads(line)
            arm, firm, week = re.fullmatch(r"(seen|hidden)_(\d+)_w(\d+)", r["where"]).groups()
            weeks[arm, int(firm)].append(int(week))
            stops[f.parent.name][r["stop"]] += 1
        for (arm, firm), w in sorted(weeks.items()):
            last = len(w) - 1 - w[::-1].index(0)  # where the final attempt starts
            row = {"tag": f.parent.name, "arm": arm, "firm": firm}
            if not (f.parent / f"{arm}_{firm:02d}.json").exists():
                unfinished.append(row | {"weeks_played": len(w)})
            elif len(w) != len(set(w)):
                restarted.append(row | {"abandoned_turns": last, "final_attempt_complete": w[last:] == list(range(13))})
    return {"saved_after_restart": len(restarted), "never_finished": len(unfinished), "restarted": restarted,
            "unfinished": unfinished, "stop_reasons": {k: dict(v) for k, v in stops.items()}}


def write(name, rows):
    with (HERE / name).open("w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    files = sorted(str(p) for p in cr.BASE.glob("*/*_*.json") if not p.parent.name.startswith("_"))
    with ProcessPoolExecutor(2) as ex:
        rows = list(ex.map(one, files, chunksize=6))
        refs = list(ex.map(reference, [("corner", i) for i in range(1, 31)] + [("uci", i) for i in range(1, 11)], chunksize=4))
    old = {(x["tag"], x["arm"], x["firm"]): x for x in json.loads((cr.BASE / "_rescore.json").read_text())}
    bad = [r for r in rows if abs(r["cash"] - r["saved_cash"]) > .01 or abs(r["gc"] - r["saved_gc"]) > .01
           or r["bankrupt"] != r["saved_bankrupt"]]
    bad2 = [r for r in rows if any(abs(r[k] - old[(r["tag"], r["arm"], r["firm"])][k]) > .01
                                   for k in ("cash", "gc", "gc_cold", "truth_alt"))]
    write("episodes.csv", rows)
    write("reference.csv", refs)
    check = {"engine": ENGINE_VERSION, "episodes": len(rows), "mismatch_vs_saved_run": len(bad),
             "mismatch_vs_rescore_json": len(bad2), "unparsed_turns": sum(r["unparsed_turns"] for r in rows),
             "episodes_with_unparsed_turns": sum(r["unparsed_turns"] > 0 for r in rows)}
    (HERE / "replay_check.json").write_text(json.dumps(check, indent=1))
    led = ledger_check()
    (HERE / "ledger_check.json").write_text(json.dumps(led, indent=1))
    print(check, "| restarted", led["saved_after_restart"], "| never finished", led["never_finished"])
