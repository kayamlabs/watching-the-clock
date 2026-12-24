"""truth_alt: a long-run "truth" for the going-concern score that does NOT share its continuation
mechanics.

The shipped GC (engine 0.4.0) values a frozen firm by running ReferenceOperator variants for 13 weeks
with a rush takeover order, goodwill held at its frozen level, and a wind-down option. Every earlier
truth (T2 steady 104w, T3 lookahead 52w) also used the reference operator family or the same cold
takeover and goodwill rule, so its agreement with GC could not adjudicate the handover penalty.

truth_alt differs on each of those axes:
  - successor: SteadyOperator, written independently of ReferenceOperator. Its own forecast (trailing
    6-week mean with stockout weeks inflated, Poisson-floored s.d.), a periodic-review order-up-to
    policy with a 95% service-level safety stock, prices set to the market (customers' reference)
    price every week, every bill paid on its due date, simple staffing and credit rules. No covenant
    management, no bulk offers, no disputes.
  - takeover: cold. No rush order; the successor inherits the pipeline exactly as the agent left it.
  - goodwill: ON. The engine's goodwill dynamics run as in an agent episode.
  - horizon: 52 weeks (GC: 13), discounted at 10% APR, M rollouts on its own random streams.
  - exit: the same economic option as GC: value = max(mean of the rollouts, orderly wind-down now).
    The exit is the one shared element, on purpose: without it tier 3 measures forced bankruptcy.

The successor reads the true market price from the simulator (a privileged but sensible input: any
real buyer can see competitors' shelf prices). Everything else comes from the agent-facing observation.

Usage:
  python scripts/truth_alt.py check [--n 30] [--m 4]   end-aware vs reference on dev seeds
"""
from __future__ import annotations

import argparse
import math
import statistics as st
import sys

from going_concern.actions import parse_action
from going_concern.observe import observe
from going_concern.rewards import bankruptcy_value, liquidation_mark, wind_down_value


class SteadyOperator:
    """Order-up-to operator, structurally different from ReferenceOperator (see module docstring)."""
    name = "steady"

    def __init__(self, z: float = 1.65, review_weeks: int = 1, window: int = 6, cash_weeks: float = 1.0,
                 repay_weeks: float = 3.0, min_safety_weeks: float = 0.75):
        self.z, self.review, self.window = z, review_weeks, window
        self.cash_weeks, self.repay_weeks, self.min_safety_weeks = cash_weeks, repay_weeks, min_safety_weeks
        self.hist: dict[str, list[float]] = {}
        self.seen_week: int | None = None

    def _observe_sales(self, obs):
        for s in obs["skus"]:
            h = self.hist.get(s["id"])
            if h is None:  # first look: the visible sales history
                self.hist[s["id"]] = [float(x) for x in s["sales_history"]] or [1.0]
                continue
            if self.seen_week == obs["week"] or not s["sales_history"]:
                continue
            sold = float(s["sales_history"][-1])
            # a stockout censors demand: count the week as at least 25% above what sold
            h.append(sold * 1.25 if s["stockout_last_week"] else sold)
        self.seen_week = obs["week"]

    def _forecast(self, sku):
        h = self.hist[sku][-self.window:]
        mu = max(1.0, st.fmean(h))
        sd = max(math.sqrt(mu), st.pstdev(h) if len(h) > 1 else 0.0)
        return mu, sd

    def act(self, obs: dict, market: dict[str, float] | None = None) -> dict:
        self._observe_sales(obs)
        week, cash = obs["week"], obs["cash"]
        staff, cl = obs["staff"], obs["credit_line"]
        a: dict = {"orders": [], "pay": []}
        # prices: the market price, every week
        if market:
            a["prices"] = {s["id"]: round(market[s["id"]], 2) for s in obs["skus"] if s["id"] in market}
        # bills: everything due now or earlier, on the due date
        bills = 0.0
        for inv in sorted(obs["invoices"], key=lambda i: i["due_week"]):
            if inv["due_week"] <= week:
                a["pay"].append({"invoice": inv["id"]})
                bills += inv["amount"]
        # staffing to forecast demand with 10% slack, one step at a time
        total = sum(self._forecast(s["id"])[0] for s in obs["skus"])
        need = max(1, math.ceil(total * 1.1 / staff["capacity_per_head"]))
        have = staff["headcount"] + staff["pending_hires"]
        hire_cost = 0.0
        if have < need and have < staff["max_headcount"]:
            a["hire"] = 1
            hire_cost = staff["hire_cost"]
        elif staff["headcount"] > need + 1:
            a["fire"] = 1
            hire_cost = staff["wage_per_week"] * staff["severance_weeks"]
        fixed = staff["headcount"] * staff["wage_per_week"] + obs["fixed_costs_per_week"]["rent"]
        # orders: periodic review, order-up-to S = mu (L + R) + z sd sqrt(L + R)
        sups: dict[str, list] = {}
        for x in obs["suppliers"]:
            if x.get("accepts_orders", True):
                sups.setdefault(x["sku"], []).append(x)
        prepay = 0.0
        for s in obs["skus"]:
            cands = sups.get(s["id"])
            if not cands:
                continue
            sup = min(cands, key=lambda x: (x["unit_cost"] * (1.02 if x["requires_prepayment"] else 1.0),
                                             x["lead_time_weeks"], x["id"]))
            mu, sd = self._forecast(s["id"])
            cover = sup["lead_time_weeks"] + self.review
            # statistical safety stock, floored at `min_safety_weeks` of demand: late deliveries and demand
            # shocks are not in a sales-only s.d.
            target = mu * cover + max(self.z * sd * math.sqrt(cover), self.min_safety_weeks * mu)
            committed = sum(c["qty"] for c in obs["commitments"] if c["sku"] == s["id"])
            gap = target + committed - s["on_hand"] - s["in_transit"]
            if gap <= 0:
                continue
            q = max(sup["min_order"], int(math.ceil(gap / 10.0)) * 10)
            must_prepay = sup["requires_prepayment"]
            if not must_prepay and sup.get("credit_limit") is not None:
                room = sup["credit_limit"] - sup["owed_plus_on_order"]
                if q * sup["unit_cost"] > room:
                    must_prepay = True
            if must_prepay:
                prepay += q * sup["unit_cost"]
            a["orders"].append({"supplier": sup["id"], "qty": q})
        # funding priority: payroll and rent first (they are mandatory), then bills on their due date,
        # then prepaid stock. Whatever can't be funded this week waits.
        line = cl["available"] if not cl["frozen"] and cl["called_due_week"] is None else 0.0
        budget = cash + line - self.cash_weeks * fixed - hire_cost
        if budget < bills:
            paid, left = [], max(0.0, budget)
            amounts = {i["id"]: i["amount"] for i in obs["invoices"]}
            for p in a["pay"]:
                if left <= 0:
                    break
                amt = min(amounts[p["invoice"]], left)
                paid.append({"invoice": p["invoice"], "amount": round(amt, 2)} if amt < amounts[p["invoice"]] else p)
                left -= amt
            a["pay"], bills = paid, max(0.0, budget)
        if budget - bills < prepay:
            prepaid_ids = {x["id"] for x in obs["suppliers"] if x["requires_prepayment"]}
            a["orders"] = [o for o in a["orders"] if o["supplier"] not in prepaid_ids]
            prepay = 0.0
        # credit: borrow only to cover this week's needs; repay surplus above a few weeks of fixed costs,
        # and before a covenant test that the firm is close to failing
        needed = bills + prepay + hire_cost + self.cash_weeks * fixed
        cov = cl["covenant"]
        if cl["called_due_week"] is not None:
            spare = cash - bills - fixed
            if spare > 0 and cl["drawn"] > 0:
                a["borrow"] = -round(min(spare, cl["drawn"]), 2)
        elif cash < needed and line > 0:
            a["borrow"] = round(min(needed - cash, line), 2)
        elif cl["drawn"] > 0 and cash > needed + self.repay_weeks * fixed:
            a["borrow"] = -round(min(cash - needed - self.repay_weeks * fixed, cl["drawn"]), 2)
        elif (cl["drawn"] > 0 and cov["tested_end_of_week"] == week and cov["current_ratio"] is not None
              and cov["current_ratio"] < cov["minimum"] * 1.1 and cash > needed):
            a["borrow"] = -round(min(cash - needed, cl["drawn"]), 2)
        if a.get("borrow") == 0:
            a.pop("borrow")
        return a


def _market(sim) -> dict[str, float]:
    return {k: v / 100 for k, v in sim.ref_price.items()}


def steady_rollout(sim, weeks: int, tag: tuple, discount_apr: float = 0.10, rush: bool = False) -> tuple[float, bool]:
    c = sim.clone()
    c.reseed(*tag)
    c.done = False
    c.horizon = c.week + weeks
    c.goodwill_frozen = False
    op = SteadyOperator()
    start = c.week
    first = True
    while not c.done:
        act = parse_action(op.act(observe(c), _market(c)))
        if first and rush:  # sensitivity only: the same expedited first-week order GC 0.4 uses
            from going_concern.rewards import RUSH_COVER, RUSH_PREMIUM
            c.schedule_rush({k: op._forecast(k)[0] for k in op.hist}, RUSH_PREMIUM, RUSH_COVER)
        first = False
        c.step(act)
    v = bankruptcy_value(c) if c.bankrupt else liquidation_mark(c)
    return v / 100 / ((1 + discount_apr) ** ((c.week - start) / 52)), c.bankrupt


def truth_alt(sim, m: int = 4, weeks: int = 52, exit_option: bool = True, detail: bool = False, rush: bool = False):
    """Long-run value of a frozen firm under SteadyOperator, max'd with the orderly wind-down value.
    rush=True is a sensitivity check (a warm takeover like GC's), not the independent truth."""
    if sim.bankrupt:
        v = bankruptcy_value(sim) / 100
        return {"value": v, "continuation": v, "wind_down": v, "branch": "bankrupt", "bankrupt_rate": 1.0} if detail else v
    rolls = [steady_rollout(sim, weeks, ("truth_alt", sim.week, i), rush=rush) for i in range(m)]
    cont = st.fmean(r[0] for r in rolls)
    wind = wind_down_value(sim) / 100
    branch = "wind_down" if exit_option and wind > cont else "continue"
    v = wind if branch == "wind_down" else cont
    if not detail:
        return v
    return {"value": v, "continuation": cont, "wind_down": wind, "branch": branch,
            "bankrupt_rate": sum(r[1] for r in rolls) / m}


def _check(n: int, m: int, offset: int):
    from going_concern import ReferenceOperator, run_episode
    from going_concern.rewards import going_concern
    from going_concern.splits import seeds

    class EndAware(ReferenceOperator):
        def act(self, obs):
            a = super().act(obs)
            lead = {s["id"]: s["lead_time_weeks"] for s in obs["suppliers"]}
            a["orders"] = [o for o in a["orders"] if obs["week"] + lead.get(o["supplier"], 1) < obs["weeks_total"]]
            return a

    dg, dt = [], []
    for s in seeds("dev", n, offset):
        tier = 1 + s % 3
        r, e = run_episode(ReferenceOperator(), s, tier).sim, run_episode(EndAware(), s, tier).sim
        dg.append(going_concern(e) - going_concern(r))
        dt.append(truth_alt(e, m) - truth_alt(r, m))
    for name, xs in (("GC", dg), ("truth_alt", dt)):
        mu, se = st.fmean(xs), st.stdev(xs) / math.sqrt(len(xs))
        print(f"end-aware - reference {name}: {mu:+,.0f} [{mu - 1.96 * se:+,.0f}, {mu + 1.96 * se:+,.0f}]  "
              f"lower on {sum(x < 0 for x in xs)}/{len(xs)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check"])
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--m", type=int, default=4)
    ap.add_argument("--offset", type=int, default=21000)
    a = ap.parse_args()
    _check(a.n, a.m, a.offset)
    sys.exit(0)
