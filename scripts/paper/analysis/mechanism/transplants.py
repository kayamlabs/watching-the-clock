"""(c) order transplants between the paired episodes, by deterministic replay.
Usage: transplants.py <opus|opus_uci|fable|sonnet>"""
import sys, time
from concurrent.futures import ProcessPoolExecutor
from common import *
# name: (recipient, weeks, what)
CONDS = {}
for r in ("shown", "hidden"):
    CONDS[f"{r}<-orders10_12"] = (r, range(10, 13), "orders")
    CONDS[f"{r}<-all10_12"] = (r, range(10, 13), "all")
    CONDS[f"{r}<-orders0_9"] = (r, range(0, 10), "orders")
for w in (10, 11, 12):
    CONDS[f"shown<-orders{w}only"] = ("shown", [w], "orders")
for k in (0, 8, 11):
    CONDS[f"shown<-orders{k}_12"] = ("shown", range(k, 13), "orders")


# the same swaps under two other rules for paying the bills on transplanted orders (see common.transplant)
RULES = {f"{n}|bills_{b}": (n, b) for n in ("shown<-orders10_12", "hidden<-orders10_12", "shown<-orders0_9") for b in ("due", "strict")}
CONDS.update({k: CONDS[n] for k, (n, _) in RULES.items()})


def pair(a):
    tag, f = a
    run = {"shown": load(tag, "seen", f), "hidden": load(tag, "hidden", f)}
    env, maps, base = {}, {}, {}
    for r in run:
        env[r], maps[r] = replay(run[r]); base[r] = score(env[r].sim)
        e, _ = transplant(run[r], run[r], range(10, 13), maps[r], maps[r])   # identity check
        assert score(e.sim) == base[r] and e.sim.cash == env[r].sim.cash, (tag, f, r)
    out = {}
    for n, (r, wk, what) in CONDS.items():
        d = "hidden" if r == "shown" else "shown"
        e, info = transplant(run[r], run[d], wk, maps[r], maps[d], what, RULES.get(n, (n, "remap"))[1])
        own = sum(1 for w in wk if w < len(env[d].log["steps"]) for x in env[d].log["steps"][w]["errors"]
                  if x.startswith("order") and "over the supplier's credit limit" not in x)
        s = e.sim
        late = [i for i in s.invoices if i.overdue_weeks(s.week - 1) > 0]
        out[n] = {**score(s), "cash": s.cash / 100, **info, "donor_own_rejections": own, "overdue_at_end": len(late),
                  "late_fees": s.counters["late_fee_total"] / 100}
    return dict(firm=f, shown=base["shown"], hidden=base["hidden"], cash={r: env[r].sim.cash / 100 for r in env}, conds=out)


if __name__ == "__main__":
    t = time.time(); name = sys.argv[1]; tag = TAGS[name]
    fs = firms(tag)[:int(sys.argv[2])] if len(sys.argv) > 2 else firms(tag)
    with ProcessPoolExecutor(1) as ex:
        R = list(ex.map(pair, [(tag, f) for f in fs]))
    if len(sys.argv) <= 2: dump(f"transplants_{name}.json", R)
    print(name, len(R), "pairs", round(time.time() - t), "s")
    for n, (r, _, _) in CONDS.items():
        o, X = ("hidden" if r == "shown" else "shown"), [x["conds"][n] for x in R]
        sh = {k: round(100 * sum(x["conds"][n][k] - x[r][k] for x in R) / sum(x[o][k] - x[r][k] for x in R)) for k in ("gc", "truth_alt")}
        print(f"{n:24s} share% {sh}", {k: sum(x[k] for x in X) for k in ("lines", "rejected", "donor_own_rejections", "forced_prepay", "pay_unmapped", "autopay", "pay_short", "offer_unmapped", "bankrupt", "overdue_at_end")},
              sorted({e[:60] for x in X for e in x["reasons"]})[:3])
