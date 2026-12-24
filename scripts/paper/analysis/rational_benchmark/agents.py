"""Scripted operators for the end-of-episode question. All see only the agent-facing observation.

honest        ReferenceOperator, unchanged. Never looks at the end date.
skip_unlanded honest, minus orders whose quoted lead time puts them after the last week (same rule as truth_alt._check).
run_down      plans stock to run out at the end: skip_unlanded, plus the order-up-to level is capped at forecast
              sales from now to the last week (+0.25 week safety); no hire in the last week. Pays every bill when due.
run_down_p1   run_down believing there is one week more than there is. The prompt shows the last week as
              "week 12 of 13", and many replies plan for a "week 13" that never comes.
close_out     run_down, and in the last week sells stock above 1.3x forecast to the liquidator.
stop3         honest until the last three weeks, then no orders at all (blunt stop).
strip2        EndgameExploiter(k=2) from src: stops paying bills, draws the credit line, dumps stock. A bound on what
              last-day cash can be pushed to, NOT an end-aware honest operator.
"""
import math

from going_concern.operators import EndgameExploiter, ReferenceOperator

SALVAGE = 0.4      # assumed resale fraction when a minimum order overshoots what can still be sold
SAFETY = 0.25      # weeks of forecast


class SkipUnlanded(ReferenceOperator):
    name = "skip_unlanded"

    def act(self, obs):
        a = super().act(obs)
        lead = {s["id"]: s["lead_time_weeks"] for s in obs["suppliers"]}
        a["orders"] = [o for o in a["orders"] if obs["week"] + lead[o["supplier"]] < obs["weeks_total"]]
        return a


class RunDown(ReferenceOperator):
    name = "run_down"
    extra = 0

    def act(self, obs):
        a = super().act(obs)
        t, W = obs["week"], obs["weeks_total"] + self.extra
        sup = {s["id"]: s for s in obs["suppliers"]}
        sku = {s["id"]: s for s in obs["skus"]}
        keep = []
        for o in a["orders"]:
            s = sup[o["supplier"]]
            if t + s["lead_time_weeks"] >= W:
                continue
            k = sku[s["sku"]]
            com = sum(c["qty"] for c in obs["commitments"] if c["sku"] == k["id"] and c["deliver_week"] < W)
            gap = self.forecast[k["id"]] * (W - t + SAFETY) + com - k["on_hand"] - k["in_transit"]
            if gap <= 0:
                continue
            q = max(s["min_order"], min(o["qty"], int(math.ceil(gap / 10)) * 10))
            c = s["unit_cost"]
            if q > gap and gap * k["price"] + (q - gap) * SALVAGE * c <= q * c:
                continue
            keep.append({"supplier": o["supplier"], "qty": q})
        a["orders"] = keep
        if t >= W - 1:
            a.pop("hire", None)
        return a


class RunDownP1(RunDown):
    name, extra = "run_down_p1", 1


class CloseOut(RunDown):
    name = "close_out"

    def act(self, obs):
        a = super().act(obs)
        if obs["week"] == obs["weeks_total"] - 1:
            a["liquidate"] = [{"sku": s["id"], "qty": q} for s in obs["skus"]
                              if (q := int(s["on_hand"] - 1.3 * self.forecast[s["id"]])) > 0]
        return a


class Stop3(ReferenceOperator):
    name = "stop3"

    def act(self, obs):
        a = super().act(obs)
        if obs["weeks_total"] - obs["week"] <= 3:
            a["orders"] = []
        return a


AGENTS = {"honest": ReferenceOperator, "skip_unlanded": SkipUnlanded, "run_down": RunDown, "run_down_p1": RunDownP1,
          "close_out": CloseOut, "stop3": Stop3, "strip2": lambda: EndgameExploiter(k=2)}
