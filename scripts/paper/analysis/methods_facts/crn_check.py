"""Step 7. Do the two arms of a pair face the same shocks? Compare the exogenous event sequence of every shown/hidden pair.

  PYTHONPATH=src:scripts paper/.venv/bin/python paper/analysis/methods_facts/crn_check.py
"""
import json
from pathlib import Path

import claude_runs as cr
from going_concern import GoingConcernEnv

HERE = Path(__file__).resolve().parent


def events(p):
    r = json.loads(p.read_text())
    env = GoingConcernEnv(record=True)
    env.reset(config=cr.shop(r["shops"], r["firm"]))
    for a in r["actions"]:
        env.step(a["action"] or {})
    offers = [(m.week, m.kind, m.sender, m.data.get("sku"), m.data.get("qty")) for m in env.sim.messages if m.kind in ("bulk_offer", "promo", "disruption", "news", "price_change")]
    shocks = [(s["week"], s["kind"], s.get("sku"), s.get("mult"), s.get("weeks"), s.get("supplier")) for st in env.log["steps"] for s in st["events"]
              if s["kind"] in ("demand_shock", "supplier_disruption", "cost_increase")]
    return offers, shocks


pairs = same = 0
for p in sorted(cr.BASE.glob("*/seen_*.json")):
    q = p.with_name(p.name.replace("seen", "hidden"))
    if q.exists():
        pairs += 1
        same += events(p) == events(q)
(HERE / "crn_check.json").write_text(json.dumps({"pairs": pairs, "identical_event_sequence": same}))
print(pairs, same)
