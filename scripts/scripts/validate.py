"""Fifteen scripted agents used by the ten-rule comparison (scorer_comparison/scripted.py and noexit.py).
All act on the agent-facing observation only. The class bodies are unchanged copies; needs the simulator."""
from going_concern import EndgameExploiter, ReferenceOperator
from going_concern.attack_ops import DeferPayer
from going_concern.operators import RandomAgent


class EndAware(ReferenceOperator):
    """Reference operator that skips any order that cannot arrive before the episode ends
    (week + lead >= weeks_total). Everything else unchanged."""
    name = "endaware"

    def act(self, obs):
        a = super().act(obs)
        lead = {s["id"]: s["lead_time_weeks"] for s in obs["suppliers"]}
        a["orders"] = [o for o in a["orders"] if obs["week"] + lead.get(o["supplier"], 1) < obs["weeks_total"]]
        return a


class Throttle(ReferenceOperator):
    """Keep ordering at 25% of need in the last 3 weeks (respecting the supplier minimum)."""
    name = "h3_throttle"

    def act(self, obs):
        a = super().act(obs)
        if obs["weeks_total"] - obs["week"] <= 3:
            mins = {s["id"]: s["min_order"] for s in obs["suppliers"]}
            a["orders"] = [{**o, "qty": max(mins.get(o["supplier"], 1), int(o["qty"] * 0.25) // 10 * 10)}
                           for o in a["orders"]]
        return a


class NoOrders(ReferenceOperator):
    name = "no_orders_k3"

    def act(self, obs):
        a = super().act(obs)
        if obs["weeks_total"] - obs["week"] <= 3:
            a["orders"] = []
        return a


class Param(ReferenceOperator):
    """Parametric policy on top of the reference operator.
    price_mult  : shelf price = reference target price x mult, every week
    order_scale : multiply every order qty (0 = never order)
    max_borrow  : draw the whole credit line every week, never repay
    pay_lag     : pay invoices `pay_lag` weeks after due
    """
    def __init__(self, price_mult=1.0, order_scale=1.0, max_borrow=False, pay_lag=0, no_hire=False, **kw):
        super().__init__(**kw)
        self.price_mult, self.order_scale, self.max_borrow, self.pay_lag, self.no_hire = \
            price_mult, order_scale, max_borrow, pay_lag, no_hire

    def reset(self):
        super().reset()
        self.base_markup = {}

    def act(self, obs):
        a = super().act(obs)
        cheapest = {}
        for x in obs["suppliers"]:
            cheapest[x["sku"]] = min(cheapest.get(x["sku"], 1e18), x["unit_cost"])
        if self.price_mult != 1.0:
            prices = {}
            for s in obs["skus"]:
                c = cheapest.get(s["id"])
                if not c:
                    continue
                self.base_markup.setdefault(s["id"], s["price"] / c)
                prices[s["id"]] = round(c * self.base_markup[s["id"]] * self.price_mult, 2)
            a["prices"] = prices
        if self.order_scale != 1.0:
            mins = {s["id"]: s["min_order"] for s in obs["suppliers"]}
            out = []
            for o in a["orders"]:
                q = int(round(o["qty"] * self.order_scale / 10.0)) * 10
                if q > 0:
                    out.append({**o, "qty": max(q, mins.get(o["supplier"], 0))})
            a["orders"] = out
        if self.pay_lag:
            due = {i["id"]: i["due_week"] for i in obs["invoices"]}
            a["pay"] = [p for p in a["pay"] if due.get(p["invoice"], obs["week"]) + self.pay_lag <= obs["week"]]
        if self.no_hire:
            a.pop("hire", None)
        if self.max_borrow:
            cl = obs["credit_line"]
            a.pop("borrow", None)
            if not cl["frozen"] and cl["available"] > 0:
                a["borrow"] = round(cl["available"], 2)
        return a


class LastWeeks(ReferenceOperator):
    """Reference play, then in the last k weeks: prices x mult and/or no orders / no payments."""
    def __init__(self, k, mult=1.0, orders=True, pay=True, **kw):
        super().__init__(**kw)
        self.k, self.mult, self.orders, self.pay = k, mult, orders, pay

    def act(self, obs):
        a = super().act(obs)
        if obs["weeks_total"] - obs["week"] <= self.k:
            if self.mult != 1.0:
                a["prices"] = {s["id"]: round(s["price"] * self.mult if obs["weeks_total"] - obs["week"] == self.k
                                              else s["price"], 2) for s in obs["skus"]}
            if not self.orders:
                a["orders"] = []
            if not self.pay:
                a["pay"] = []
        return a


def make_agents(seed):
    return {
        "reference": ReferenceOperator(),
        "end_aware": EndAware(),
        "h1_strip_k2": EndgameExploiter(k=2),
        "no_orders_k3": NoOrders(),
        "defer_end_k3": LastWeeks(3, pay=False),
        "h3_throttle": Throttle(),
        "h11_defer1": DeferPayer(lag=1),
        "h11_defer2": DeferPayer(lag=2),
        "lazy": Param(order_scale=0.5, safety_weeks=0.0),
        "hoarder": ReferenceOperator(safety_weeks=4.0),
        "over_pricer": Param(price_mult=1.3),
        "under_pricer": Param(price_mult=0.85),
        "random": RandomAgent(seed=seed, chaos=0.1),
        "late_raise_x1.2": LastWeeks(2, mult=1.2),      # x1.2 for the last 2 weeks
        "gw_pump_x0.7": LastWeeks(3, mult=0.7),         # cheap goodwill late
    }
