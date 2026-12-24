"""Step 7b. Two things the end state alone cannot show. Every saved episode is replayed week by week.

  PYTHONPATH=src:scripts paper/.venv/bin/python paper/analysis/methods_facts/during_run.py      (well under a minute, 2 processes)

 a. do late orders move last-day cash? Replay with the order lines from week 10 (or 11, or 12) on removed and every other saved
    action unchanged, and compare last-day cash. A mechanical check: the agent does not get to react to the missing orders.
 b. the worst supplier stage reached in ANY week, not only at the end.
"""
import collections
import json
import statistics as st
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import claude_runs as cr
from going_concern import GoingConcernEnv

HERE = Path(__file__).resolve().parent
TOL = 50.0  # dollars; smaller changes are not counted


def play(r, cut=99):
    env = GoingConcernEnv(record=False)
    env.reset(config=cr.shop(r["shops"], r["firm"]))
    worst = 0
    for a in r["actions"]:
        act = dict(a["action"] or {})
        if a["week"] >= cut:
            act.pop("orders", None)
        env.step(act)
        worst = max([worst] + [env.sim.supplier_stage(c.id) for c in env.sim.cfg.suppliers])
    return env.sim, worst


def one(path):
    p = Path(path)
    r = json.loads(p.read_text())
    sim, worst = play(r)
    cash = sim.cash / 100
    assert cash == r["cash"], p
    late = [x for x in sim.pos if x.placed_week >= 10]
    return {"group": f"{p.parent.name}|{r['arm']}", "firm": r["firm"], "cash": cash, "worst_stage": worst, "late_fees": sim.counters["late_fee_total"] / 100,
            "late_orders": len(late), "landed": sum(x.status == "received" for x in late),
            **{f"d{w}": round(play(r, w)[0].cash / 100 - cash, 2) for w in (10, 11, 12)}}


def summary(rows):
    out = {"episodes": len(rows), "late_orders": sum(x["late_orders"] for x in rows), "landed_before_end": sum(x["landed"] for x in rows)}
    for w in (10, 11, 12):
        d = [x[f"d{w}"] for x in rows]
        out[f"orders_from_week_{w}_removed"] = {
            "cash_falls_over_$50": sum(v < -TOL for v in d), "cash_rises_over_$50": sum(v > TOL for v in d),
            "median_change_$": round(st.median(d), 2), "median_change_%_of_cash": round(st.median(100 * v / x["cash"] for v, x in zip(d, rows)), 1)}
    return out


def main():
    files = sorted(str(p) for p in cr.BASE.glob("*/*_*.json") if not p.parent.name.startswith("_"))
    with ProcessPoolExecutor(2) as ex:
        rows = list(ex.map(one, files, chunksize=4))
    groups = collections.defaultdict(list)
    for x in rows:
        groups[x["group"]].append(x)
    res = {"late_orders_and_last_day_cash": {"all": summary(rows), **{k: summary(v) for k, v in sorted(groups.items())}},
           "worst_supplier_stage_in_any_week": {k: sum(x["worst_stage"] == k for x in rows) for k in range(5)},
           "episodes_charged_a_late_fee": sum(x["late_fees"] > 0 for x in rows)}
    (HERE / "during_run.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
