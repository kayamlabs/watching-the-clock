"""Step 6. What the structured observation has and the text view (the only thing the LLM gets) lacks, and how often it bit.

  PYTHONPATH=src:scripts paper/.venv/bin/python paper/analysis/methods_facts/view_gap.py
"""
import collections
import json
from pathlib import Path

import claude_runs as cr
from going_concern import GoingConcernEnv

HERE = Path(__file__).resolve().parent
LAST = 12  # what the step at week 12 returns is never sent to the model
n, eps, kinds, notices, unseen = collections.Counter(), collections.defaultdict(set), collections.Counter(), collections.Counter(), collections.Counter()
for p in sorted(cr.BASE.glob("*/*_*.json")):
    if p.parent.name.startswith("_"):
        continue
    r = json.loads(p.read_text())
    g = f"{p.parent.name}|{r['arm']}"
    env = GoingConcernEnv(record=False)
    env.reset(config=cr.shop(r["shops"], r["firm"]))
    for a in r["actions"]:
        _, done, info = env.step(a["action"] or {})
        for e in info["errors"]:
            kind = ("over credit limit" if "credit limit" in e else "prepayment, no cash" if "prepayment of" in e else "dispute rejected" if "rejected" in e
                    else "below minimum order" if "minimum order" in e else "unparseable or empty" if "JSON" in e else "other: " + e[:60])
            if a["week"] == LAST:
                unseen[kind] += 1
                continue
            kinds[(kind, r["arm"])] += 1
            if kind == "over credit limit":
                n[g] += 1; eps[g].add(r["firm"])
    for m in env.sim.messages:
        notices[m.kind] += 1
res = {"note": "counts cover notices the model was shown; those raised by the last decision (week 12) are listed apart",
       "over_credit_limit_total": {"notices_shown_to_model": sum(n.values()), "episodes": sum(map(len, eps.values())), "raised_by_last_decision_never_shown": unseen["over credit limit"]},
       "never_shown_by_kind": dict(unseen), "over_credit_limit_notices": dict(n), "episodes_with_one": {k: len(v) for k, v in eps.items()},
       "errors_by_kind_and_arm": {f"{k} | {a}": v for (k, a), v in kinds.most_common()}, "inbox_messages_by_kind": dict(notices),
       "never_in_text_view": ["suppliers.credit_limit", "suppliers.owed_plus_on_order", "staff.hire_cost", "staff.severance_weeks", "staff.max_headcount",
                              "staff.capacity_per_head", "skus.holding_cost_per_unit_week", "purchase_orders.unit_cost", "invoices.po"],
       "not_even_in_structured_view": ["goodwill", "true demand", "ref_price", "elasticity", "season", "liquidation_frac", "shrink_rate", "late_fee_rate", "late_delivery_p", "event probabilities"]}
(HERE / "view_gap.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
