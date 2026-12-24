"""(b) end-state gap: book identity, exact Shapley split of the value gap, state edits, and the successor's first weeks.
Usage: decompose.py <opus|opus_uci|fable|sonnet>"""
import itertools, math, sys, time
from concurrent.futures import ProcessPoolExecutor
from common import *
from common import _plug
from truth_alt import SteadyOperator, _market
from going_concern.actions import parse_action
from going_concern.observe import observe
from going_concern.rewards import liquidation_mark, bankruptcy_value

# five Shapley players (32 hybrids); goodwill is split out of the small last group by averaging its effect at both ends
PLAYERS = (("cash",), ("stock",), ("pipeline",), ("payables",), ("goodwill", "other"))
N = len(PLAYERS)
SHAP = [(s, math.factorial(len(s)) * math.factorial(N - 1 - len(s)) / math.factorial(N))
        for n in range(N) for s in itertools.combinations(range(N), n)]


def book(sim):
    ow = [p for p in sim.pos if p.status == "open"]
    return dict(cash=sim.cash / 100, stock_cost=sim.inventory_value() / 100, prepaid=sim.prepaid_total() / 100,
                payables=-sim.ap_total() / 100, debt=-sim.credit.drawn / 100, equity=sim.ledger.equity() / 100,
                liquidation_mark=liquidation_mark(sim) / 100,
                pipeline_on_terms=sum(p.qty * p.unit_cost for p in ow if not p.prepaid) / 100,
                stock_units=sum(s.on_hand for s in sim.skus.values()), pipeline_units=sum(p.qty for p in ow),
                goodwill=sim.goodwill, headcount=sim.headcount)


def trace(sim, m=8, weeks=52, watch=13):
    """The truth_alt rollout (same operator, streams and discount) with weekly lost sales and goodwill recorded."""
    lost, dem, good, vals = np.zeros(watch), np.zeros(watch), np.zeros(watch), []
    for i in range(m):
        c = sim.clone(); c.reseed("truth_alt", sim.week, i)
        c.done, c.horizon, c.goodwill_frozen = False, c.week + weeks, False
        op, t0 = SteadyOperator(), c.week
        while not c.done:
            c.step(parse_action(op.act(observe(c), _market(c))))
            w = c.week - t0 - 1
            r = [e for e in c.events if e["kind"] == "retail"]
            if w < watch and r:
                d, s = sum(r[0]["demand"].values()), sum(r[0]["sold"].values())
                lost[w] += d - s; dem[w] += d; good[w] += c.goodwill
        v = bankruptcy_value(c) if c.bankrupt else liquidation_mark(c)
        vals.append((v / 100 / 1.1 ** ((c.week - t0) / 52), c.bankrupt))
    return dict(lost=(lost / m).tolist(), demand=(dem / m).tolist(), goodwill=(good / m).tolist(),
                continuation=float(np.mean([v[0] for v in vals])), bankrupt_rate=float(np.mean([v[1] for v in vals])))


def prune(sim):
    """Drop closed orders and stale messages nobody reads again (faster copies; scores checked unchanged)."""
    c = sim.clone()
    c.pos = [p for p in c.pos if p.status == "open"]
    c.messages = [m for m in c.messages if m.status == "open" or m.week >= c.week - 1]
    c.replies, c.flows, c.events = [], [], []
    return c


def pair(a):
    tag, f = a
    S0, H0 = (replay(load(tag, arm, f))[0].sim for arm in ("seen", "hidden"))
    S, H = prune(S0), prune(H0)
    same = {c: component_key(S, c) == component_key(H, c) for c in COMPONENTS}
    cache = {}
    def v(cs):
        key = tuple(c for c in COMPONENTS if c in cs and not same[c])
        if key not in cache:
            cache[key] = score(hybrid(S, H, key))
        return cache[key]
    vS, vH = score(S0), score(H0)
    full = v(COMPONENTS)
    chk = max([abs(v(())[k] - vS[k]) for k in vS] + [abs(full[k] - vH[k]) for k in vS])
    un = lambda s: [c for i in s for c in PLAYERS[i]]
    shap = {k: {"+".join(p): sum(w * (v(un((*s, i)))[k] - v(un(s))[k]) for s, w in SHAP if i not in s) for i, p in enumerate(PLAYERS)} for k in vS}
    for k in vS:
        g = .5 * (v(["goodwill"])[k] - v(())[k] + full[k] - v([c for c in COMPONENTS if c != "goodwill"])[k])
        shap[k]["goodwill"], shap[k]["other"] = g, shap[k].pop("goodwill+other") - g
    edits = {n: v(cs) for n, cs in {"stock": ["stock"], "pipeline": ["pipeline"], "stock_pipeline": ["stock", "pipeline"],
             "payables": ["payables"], "cash": ["cash"], "goodwill": ["goodwill"], "other": ["other"],
             "all_but_pipeline": [c for c in COMPONENTS if c != "pipeline"]}.items()}
    # the same stock edit, but the shown firm pays book cost for it (cash first, any remainder drawn on the credit line)
    for n, cs in {"stock_paid": ("stock",), "stock_pipeline_paid": ("stock", "pipeline")}.items():
        e = hybrid(S, H, cs)
        due = e.inventory_value() - S.inventory_value() + e.prepaid_total() - S.prepaid_total()
        e.cash -= due
        if e.cash < 0:
            e.credit.drawn -= e.cash; e.cash = 0
        ok = e.credit.drawn <= e.cfg.credit.limit
        edits[n] = {**score(_plug(e)), "feasible": ok} if ok else {**vS, "feasible": False}
    d = {arm: truth_alt(x, m=8, detail=True) for arm, x in (("shown", S), ("hidden", H))}
    g = {arm: going_concern(x, detail=True)["branch"] for arm, x in (("shown", S), ("hidden", H))}
    tr = {"shown": trace(S0), "hidden": trace(H0)}
    chk = max(chk, *(abs(tr[a]["continuation"] - d[a]["continuation"]) for a in d))
    return dict(firm=f, shown=vS, hidden=vH, check=chk, shapley=shap, edits=edits, same=same, base=sum(s.base_demand for s in S.cfg.skus),
                book={"shown": book(S), "hidden": book(H)}, truth_detail=d, gc_branch=g, trace=tr)


if __name__ == "__main__":
    t = time.time(); name = sys.argv[1]; tag = TAGS[name]
    fs = firms(tag)[:int(sys.argv[2])] if len(sys.argv) > 2 else firms(tag)
    with ProcessPoolExecutor(1) as ex:
        R = list(ex.map(pair, [(tag, f) for f in fs]))
    if len(sys.argv) <= 2: dump(f"decompose_{name}.json", R)
    print(name, len(R), "pairs", round(time.time() - t), "s; max identity error $%.6f" % max(r["check"] for r in R))
    for k in ("gc", "truth_alt", "cont"):
        g = np.array([r["shown"][k] - r["hidden"][k] for r in R])
        print(k, "gap", round(g.mean()), round(np.median(g)), {c: round(-np.mean([r["shapley"][k][c] for r in R])) for c in COMPONENTS},
              {e: round(100 * sum(r["edits"][e][k] - r["shown"][k] for r in R) / -g.sum()) for e in R[0]["edits"]})
