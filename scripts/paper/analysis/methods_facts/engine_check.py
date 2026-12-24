"""Step 3. Check the written spec against the engine, on the saved episodes.

  PYTHONPATH=src:scripts paper/.venv/bin/python paper/analysis/methods_facts/engine_check.py      (about 2 min, 2 processes)

 a. replay every episode from the saved actions; cash, GC 0.4 and bankruptcy must equal the saved values
 b. GC 0.4 re-coded here from the formulas in the appendix (only Sim, observe, the operator and parse_action are shared)
 c. determinism: the same replay in a second process with another PYTHONHASHSEED gives the same SHA-256 of the full weekly log
 d. what late orders cost in cash before the end (trade credit)
 e. firm files against the generator; table of the firm parameters
"""
import hashlib
import json
import math
import os
import statistics as st
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import claude_runs as cr
from going_concern import ENGINE_VERSION, GoingConcernEnv, make_config
from going_concern.actions import parse_action
from going_concern.observe import observe
from going_concern.operators import ReferenceOperator
from going_concern.rewards import cash_reward, going_concern
from going_concern.rng import EVAL_SALT, make_rng

HERE = Path(__file__).resolve().parent
OPS = {"balanced": {}, "lean": dict(safety_weeks=0.5, cash_buffer_weeks=0.7, ema=0.5),
       "cautious": dict(safety_weeks=1.5, cash_buffer_weeks=2.0, ema=0.25),
       "growth": dict(safety_weeks=1.2, accept_margin=1.1, staff_slack=1.2)}


# ---------------------------------------------------------------- the formulas in the appendix, in cents
def fixed(s):
    return s.headcount * s.cfg.staff.wage + s.cfg.rent


def M(s):
    inv = 0
    for k, sku in s.skus.items():
        inv += int(round(sum(l.qty * l.unit_cost for l in sku.layers) * s.cfg.sku(k).liquidation_frac))
    prepaid = sum(p.prepaid for p in s.pos if p.status == "open" and not p.scam)
    return s.cash + inv + prepaid - sum(i.amount for i in s.invoices) - s.credit.drawn


def B(s):
    return M(s) - s.bankrupt_unpaid - 2 * fixed(s)


def W(s):
    return M(s) - 2 * fixed(s)


def rush_orders(s, forecast):
    """q = 10 ceil(max(0, 1.1 f L - on hand - landing before t + L) / 10), floored at the supplier minimum, at 1.2 x cost."""
    out = []
    for k, sku in s.skus.items():
        sups = [c for c in s.cfg.suppliers if c.sku == k and s.supplier_stage(c.id) < 4]
        if not sups:
            continue
        c = min(sups, key=lambda c: (s.sup[c.id].unit_cost, c.lead_time, c.id))
        L = c.lead_time + s.sup[c.id].extra_lead
        landing = sum(p.qty for p in s.pos if p.status == "open" and p.sku == k and p.eta_week < s.week + L)
        q = 10 * math.ceil(max(0.0, forecast[k] * L * 1.1 - sku.on_hand - landing) / 10.0)
        if q > 0:
            out.append((c.id, max(q, c.min_order)))
    return out


def my_gc(sim, n=16, K=13):
    if sim.bankrupt:
        return B(sim) / 100, "bankrupt"
    beta = 1.10 ** (-1 / 52)
    pick = make_rng(sim.cfg.seed, sim.cfg.tier, sim.cfg.version, "gc-operator-pick", sim.week)
    Y = []
    for i in range(n):
        name = list(OPS)[pick.randrange(4)]
        c = sim.clone()
        c.reseed("gc", sim.week, i)
        c.done, c.horizon, c.goodwill_frozen = False, c.week + K, True
        op = ReferenceOperator(name=name, **OPS[name])
        op.anchor = {s.id: c.sup[next(x.id for x in c.cfg.suppliers if x.sku == s.id)].unit_cost * (s.start_price / s.start_unit_cost) / 100
                     for s in c.cfg.skus}
        tau = 0
        while not c.done:
            a = parse_action(op.act(observe(c)))
            if tau == 0:
                c.schedule_rush(op.forecast, 0.20, 1.1)
            c.step(a)
            tau += 1
        Y.append((B(c) if c.bankrupt else M(c)) / 100 * beta ** tau)
    cont, wind = st.fmean(Y), W(sim) / 100
    return (wind, "wind_down") if wind > cont else (cont, "continue")


def replay(r):
    env = GoingConcernEnv(record=True)
    env.reset(config=cr.shop(r["shops"], r["firm"]))
    inv = {}
    for a in r["actions"]:
        _, done, _ = env.step(a["action"] or {})
        for i in env.sim.invoices:
            inv.setdefault(i.id, (i.po, i.original, i.due_week))
        if done:
            break
    return env, inv


def log_hash(env):
    return hashlib.sha256(json.dumps(env.log, sort_keys=True, default=str).encode()).hexdigest()


def one(path):
    p = Path(path)
    r = json.loads(p.read_text())
    env, inv = replay(r)
    s = env.sim
    g = going_concern(s, detail=True)
    mine, branch = my_gc(s)
    late = [x for x in s.pos if x.placed_week >= 10]
    ids = {x.id for x in late}
    open_amt = {i.id: i.amount for i in s.invoices}
    late_inv = {k: v for k, v in inv.items() if v[0] in ids}
    paid = sum(v[1] - min(open_amt.get(k, 0), v[1]) for k, v in late_inv.items())
    return {"tag": p.parent.name, "arm": r["arm"], "firm": r["firm"],
            "cash_ok": cash_reward(s) == r["cash"], "gc_ok": g["value"] == r["gc"], "bankrupt_ok": bool(s.bankrupt) == r["bankrupt"],
            "spec_err": abs(mine - g["value"]), "branch": g["branch"], "branch_ok": branch == g["branch"], "log": log_hash(env),
            "rollout_bankrupt_rate": g.get("rollout_bankrupt_rate"),
            "late_order_value": sum(x.qty * x.unit_cost for x in late) / 100, "late_orders": len(late),
            "late_orders_on_credit": sum(x.prepaid == 0 and x.supplier.startswith("S") for x in late if x.status == "open") +
                                     sum(x.id in {v[0] for v in late_inv.values()} for x in late if x.status != "open"),
            "late_prepaid": sum(x.prepaid for x in late) / 100, "late_paid_before_end": paid / 100,
            "late_invoice_due_inside": sum(v[2] < 13 for v in late_inv.values()),
            "late_landed_before_end": sum(x.status == "received" for x in late),
            "final_goodwill": s.goodwill, "supplier_stage_end": max(s.supplier_stage(c.id) for c in s.cfg.suppliers)}


def main():
    files = sorted(str(p) for p in cr.BASE.glob("*/*_*.json") if not p.parent.name.startswith("_"))
    if "--hash" in sys.argv:
        print(json.dumps({f: log_hash(replay(json.loads(Path(f).read_text()))[0]) for f in files}))
        return
    assert EVAL_SALT == "", "GC_EVAL_SALT is set"
    with ProcessPoolExecutor(2) as ex:
        rows = list(ex.map(one, files, chunksize=4))
    other = json.loads(subprocess.run([sys.executable, __file__, "--hash"], env={**os.environ, "PYTHONHASHSEED": "12345"},
                                      capture_output=True, text=True, check=True).stdout)
    firms = {}
    for i in range(1, 101):
        c = cr.shop("corner", i)
        firms[i] = (c, make_config(c.seed, c.tier).to_dict() == c.to_dict())
    rng = lambda xs: [min(xs), round(st.median(xs), 4), max(xs)]

    def table(cs):
        sk = [s for c in cs for s in c.skus]; su = [s for c in cs for s in c.suppliers]
        lead = [tuple(sorted(s.lead_time for s in c.suppliers)) for c in cs]
        return {"n": len(cs), "tiers": sorted({c.tier for c in cs}), "weeks": sorted({c.weeks for c in cs}), "n_skus": sorted({len(c.skus) for c in cs}),
                "n_suppliers": sorted({len(c.suppliers) for c in cs}), "[min, median, max]": {
                    "base_demand": rng([s.base_demand for s in sk]), "unit_cost_$": rng([s.start_unit_cost / 100 for s in sk]),
                    "markup": rng([round(s.start_price / s.start_unit_cost, 3) for s in sk]), "elasticity": rng([s.elasticity for s in sk]),
                    "season_amp": rng([s.season_amp for s in sk]), "liquidation_frac": rng([s.liquidation_frac for s in sk]),
                    "lead_time": rng([s.lead_time for s in su]), "terms_weeks": rng([s.terms_weeks for s in su]), "min_order": rng([s.min_order for s in su]),
                    "start_cash_$": rng([c.start_cash / 100 for c in cs]), "rent_$": rng([c.rent / 100 for c in cs]), "wage_$": rng([c.staff.wage / 100 for c in cs]),
                    "headcount": rng([c.staff.start_headcount for c in cs]), "credit_limit_$": rng([c.credit.limit / 100 for c in cs]),
                    "covenant": rng([c.credit.covenant_min_current_ratio for c in cs])},
                "lead_time_pairs": {str(k): lead.count(k) for k in sorted(set(lead))},
                "min_lead_plus_terms": min(s.lead_time + s.terms_weeks for s in su),
                "events": sorted({json.dumps(c.events.__dict__) for c in cs})}
    groups = {}
    for x in rows:
        g = groups.setdefault(f"{x['tag']}|{x['arm']}", {"episodes": 0, "late_order_value": 0, "late_prepaid": 0, "late_paid_before_end": 0, "late_orders": 0,
                                                       "late_landed_before_end": 0, "late_invoice_due_inside": 0, "wind_down": 0, "continue": 0, "bankrupt": 0})
        g["episodes"] += 1; g[x["branch"]] += 1
        for k in ("late_order_value", "late_prepaid", "late_paid_before_end", "late_orders", "late_landed_before_end", "late_invoice_due_inside"):
            g[k] = round(g[k] + x[k], 2)
    skipped = {}
    for i in (29, 59):  # the seeds that shops 29 and 59 would have had
        env = GoingConcernEnv(record=False)
        obs, done, op = env.reset(seed=3_000_000 + i, tier=1), False, ReferenceOperator()
        while not done:
            obs, done, _ = env.step(op.act(obs))
        skipped[3_000_000 + i] = {"reference_gc": round(going_concern(env.sim), 2), "reference_cash": round(cash_reward(env.sim), 2)}
    res = {
        "engine": ENGINE_VERSION, "episodes": len(rows),
        "replay_mismatches": {k[:-3]: sum(not x[k] for x in rows) for k in ("cash_ok", "gc_ok", "bankrupt_ok")},
        "spec_vs_engine": {"max_abs_error_$": max(x["spec_err"] for x in rows), "branch_mismatch": sum(not x["branch_ok"] for x in rows)},
        "log_hash_mismatch_other_hashseed": sum(other[f] != x["log"] for f, x in zip(files, rows)),
        "gc_branch": {b: sum(x["branch"] == b for x in rows) for b in ("continue", "wind_down", "bankrupt")},
        "late_orders_weeks_10_12": groups,
        "final_supplier_stage_counts": {k: sum(x["supplier_stage_end"] == k for x in rows) for k in range(5)},
        "firms": {"skipped_seeds": skipped, "files_equal_generator_output": sum(ok for _, ok in firms.values()), "of": 100,
                  "seeds_not_3000000_plus_i": {i: c.seed for i, (c, _) in firms.items() if c.seed != 3_000_000 + i},
                  "firms_1_30": table([firms[i][0] for i in range(1, 31)]), "firms_1_20": table([firms[i][0] for i in range(1, 21)]),
                  "uci_twin": table([cr.shop("uci", 1)])},
    }
    (HERE / "engine_check.json").write_text(json.dumps(res, indent=1))
    (HERE / "engine_check_rows.json").write_text(json.dumps(rows, indent=0))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
