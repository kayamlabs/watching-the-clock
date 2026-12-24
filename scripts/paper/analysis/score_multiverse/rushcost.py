"""List-price cost of the takeover rush order, first arm minus second, per shop (four-operator mean, first rollout).
Multiplied by the premium it predicts the warm-takeover gap if the premium were the whole story. Calls no model.
  PYTHONPATH=src:scripts paper/.venv/bin/python paper/analysis/score_multiverse/rushcost.py
"""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from going_concern.actions import parse_action
from going_concern.observe import observe
from going_concern.rewards import RUSH_COVER, make_operator, market_anchor
from rollouts import HERE, SUCC, files, replay


def one(p):
    r, sim = replay(p)
    tot = []
    for s in SUCC[:4]:
        if sim.bankrupt:
            tot.append(0.0); continue
        c = sim.clone(); c.reseed("mv", sim.week, 0)
        c.done, c.horizon, c.goodwill_frozen = False, c.week + 52, True
        op = make_operator(s); op.anchor = market_anchor(c)
        act = parse_action(op.act(observe(c)))
        c.schedule_rush(op.forecast, 0.0, RUSH_COVER)
        info = c.step(act)
        tot.append(sum(e["qty"] * e["unit_cost"] for e in info["events"] if "rush_order" in (e.get("kind"), e.get("type"))) / 100)
    return (Path(p).parent.name, r["arm"], r["firm"]), float(np.mean(tot))


if __name__ == "__main__":
    with ProcessPoolExecutor(2) as ex:
        R = dict(ex.map(one, files(), chunksize=4))
    out = {}
    N = "claude-%s@neutral"
    for nm, t in (("Opus", N % "opus-5-5"), ("Opus twin", N % "opus-5-5" + "@uci"), ("Fable", N % "fable-5-2"), ("Sonnet", N % "sonnet-5-5")):
        d = np.array([R[t, "seen", f] - R[t, "hidden", f] for (g, a, f) in R if g == t and a == "seen"])
        m = float(np.median(d))
        out[nm] = {"n": len(d), "median_extra_rush_stock": round(m, 1), "mean": round(float(d.mean()), 1), "predicted_gap": {str(q): round(-q * m, 1) for q in (.2, .5, 1.)}}
    (HERE / "rushcost.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
