"""Second, independent check of theory.tex. Shares no code with check.py. No model calls. Writes referee_check.json.
  PYTHONPATH=src:scripts paper/.venv/bin/python paper/analysis/theory/referee_check.py
"""
import json, math
from functools import lru_cache
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
R = {}


# ---------- 1. lost-sales model by memoised recursion over (weeks to go, stock, pipeline)
def model(p, lam, L, T=8, s=.4, h=.02, rho=None, Q=9, H=30, c=1.):
    K = int(lam + 8 * math.sqrt(lam) + 6)
    pmf = [math.exp(-lam) * lam ** k / math.factorial(k) for k in range(K)]; pmf.append(max(0., 1 - sum(pmf)))
    cap = 30

    def week(x, pipe, a, nxt):
        """x on hand after arrivals, pipe = orders due next week first, a = order now (charged now)."""
        line = pipe + (a,); v = -c * a
        for d, pr in enumerate(pmf):
            sold = min(x, d); left = x - sold
            v += pr * (p * sold - h * left + nxt(min(cap, left), line))
        return v

    @lru_cache(None)
    def cont(n, x, pipe):                       # best value of n more weeks, then liquidation
        if n == 0:
            return s * x
        return max(week(x, pipe, a, lambda l, ln: cont(n - 1, min(cap, l + ln[0]), ln[1:])) for a in range(Q + 1))

    after = lambda l, ln: cont(H, min(cap, l + ln[0]), ln[1:])

    def rushed(l, ln):                          # successor may first buy units that arrive at once at (1+rho)c
        return max(after(min(cap, l + r), ln) - (1 + rho) * c * r for r in range(0, 13))
    close = lambda l, ln: s * l
    scores = dict(charged=close, never_charged=lambda l, ln: s * l + c * sum(ln), cost_net=lambda l, ln: c * l + c * sum(ln),
                  cost_gross=lambda l, ln: c * l + 2 * c * sum(ln), continuation=after)

    def optimal(phi, states):
        """for each week t: set of optimal orders in each state"""
        @lru_cache(None)
        def val(t, x, pipe):
            return max(q(t, x, pipe, a) for a in range(Q + 1))

        def q(t, x, pipe, a):
            if t == T - 1:
                return week(x, pipe, a, phi)
            return week(x, pipe, a, lambda l, ln: val(t + 1, min(cap, l + ln[0]), ln[1:]))
        out = []
        for t in range(T):
            o = {}
            for st in states:
                qs = [q(t, *st, a) for a in range(Q + 1)]; o[st] = [a for a in range(Q + 1) if qs[a] > max(qs) - 1e-9]
            out.append(o)
        return out
    pipes = [()] if L == 1 else [(0,), (2,), (4,)]
    states = [(x, pp) for x in (0, 1, 3, 6, 10) for pp in pipes]
    res = {}
    base = None
    for name, phi in scores.items():
        o = optimal(phi, states)
        res[name] = dict(zero_only=[t for t in range(T) if all(v == [0] for v in o[t].values())],
                         all_tie=[t for t in range(T) if all(len(v) == Q + 1 for v in o[t].values())],
                         largest_only=[t for t in range(T) if all(v == [Q] for v in o[t].values())])
        if name == "continuation":
            base = o; res[name]["same_policy_every_week"] = all(o[t] == o[0] for t in range(T))

    def break_even(nxt):
        z = (0,) * (L - 1); g = [week(0, z, a, nxt) - week(0, z, a, close) for a in (0, 1)]
        cl = [week(0, z, a, close) for a in (0, 1)]; k, gain = cl[0] - cl[1], g[1] - g[0] - (cl[0] - cl[1])
        return k / (k + gain)                  # (1-q)K = qG with K, G read off the exact values
    res["break_even_wait"] = [round(break_even(after), 3), round(c / p, 3)]
    if rho is not None:
        res["break_even_rush"] = [round(break_even(rushed), 3), round(c / (c + min(rho * c, p - c)), 3)]
    return res


def exact():
    out = {}
    for p, lam, L in ((2., 3., 1), (2., 3., 2), (1.5, 2., 1), (3., 2., 2)):
        out[f"p={p:g} demand={lam:g} L={L}"] = model(p, lam, L, rho=.2)
    out["thin margin, slow seller: p=1.1 demand=0.3 L=1"] = model(1.1, .3, 1, Q=4)
    out["rush dearer than the margin: p=1.1 demand=4 L=1 rho=0.2"] = model(1.1, 4., 1, rho=.2)
    out["lead time as long as the episode: T=2 L=2"] = model(2., 3., 2, T=2)
    R["exact"] = out


# ---------- 2. P2 with steady demand
def p2():
    bad = 0; n = 0
    for T in (6, 13, 40):
        for L in (1, 2, 3):
            for sig in (0, 1, 2):
                for end in {0, .25 * sig, sig}:
                    d = 100.
                    def run(kind):
                        stock, pipe, tot = d * (sig + 1), [d] * (L - 1), 0.   # after this week's arrival, before demand
                        for t in range(T):
                            up = d * (L + 1 + sig)
                            if kind == "down": up = min(up, d * (T - t + end))
                            a = max(0., up - stock - sum(pipe)); a = 0. if kind != "normal" and t + L >= T else a
                            tot += a; pipe.append(a); stock = max(0., stock - d) + pipe.pop(0)
                        return tot
                    N = run("normal"); n += 2
                    bad += abs(N - d * T) > 1e-6
                    bad += abs(N - run("skip") - d * L) > 1e-6
                    if T > L + sig: n += 1; bad += abs(N - run("down") - d * (L + sig - end)) > 1e-6
    R["p2_steady_demand"] = dict(cases=n, wrong=int(bad))


# ---------- 3. the deleted claim: credit at cost makes base stock optimal before the dead weeks under backlogging
def backlog():
    lam, L, T, c, h, b = 3., 1, 8, 1., .1, 1.
    pmf = [math.exp(-lam) * lam ** k / math.factorial(k) for k in range(16)]; pmf.append(1 - sum(pmf))
    out = {}
    for cap in (40, 4):
        lo, hi = -90, 45
        V = {x: -c * x for x in range(lo, hi + 1)}   # terminal: credit c per unit of inventory position
        lev = []
        for t in range(T - 1, -1, -1):
            def g(y):                              # cost in week t+L=t+1: only counted if that week is played
                if t + L >= T: return 0.
                return sum(p1 * p2 * (h * max(0, y - i - j) + b * max(0, i + j - y)) for i, p1 in enumerate(pmf) for j, p2 in enumerate(pmf))
            G = {y: c * y + g(y) + sum(pr * V[max(lo, y - d)] for d, pr in enumerate(pmf)) for y in range(lo + 20, hi + 1)}
            V2 = {}
            for x in range(lo, hi + 1):
                ys = [y for y in range(max(x, lo + 20), min(hi, x + cap) + 1)] or [lo + 20]
                V2[x] = min(G[y] for y in ys) - c * x
            m = min(G[y] for y in range(-10, 30)); lev.append([y for y in range(-10, 30) if G[y] < m + 1e-9][0]); V = V2
        out[f"largest order {cap}"] = lev[::-1]
    R["backlog_order_up_to_level_by_week"] = out


# ---------- 4. table numbers again, from the row files, with a separate bootstrap
def table():
    E = json.loads((HERE / "rows_engine.json").read_text()); G = np.random.default_rng(7)
    get = lambda s, w, x=0: [r for r in sorted(E, key=lambda r: r["firm"]) if (r["shops"], r["who"], r["x"]) == (s, w, x)]

    def ci(v):
        v = np.asarray(v, float); m = v[G.integers(0, len(v), (20000, len(v)))].mean(1)
        return [round(float(z)) for z in (v.mean(), *np.percentile(m, [2.5, 97.5]))]
    cold = lambda r: sum(n["margin"] * n["short"] for n in r["need"]); warm = lambda r: sum(.2 * n["cost"] * n["rush"] for n in r["need"])
    out = {}
    for s in ("corner", "uci"):
        h = get(s, "honest")
        for name, y in (("skip", get(s, "dose")), ("full wind-down", get(s, "run_down"))):
            d = lambda m: ci([a[m] - b[m] for a, b in zip(h, y)])
            out[f"{s} {name}"] = dict(gc_predicted=ci([warm(b) - warm(a) for a, b in zip(h, y)]), gc=d("gc"),
                                     cold_predicted=ci([cold(b) - cold(a) for a, b in zip(h, y)]), cold_goodwill_fixed=d("long_run_goodwill_fixed"), cold=d("long_run"),
                                     K=d("close_honoured"), cash_equity_close_max_change=[max(abs(a[m] - b[m]) for a, b in zip(h, y)) for m in ("cash", "equity", "close_value")])
    R["losses"] = out


# ---------- 5. order counts again, straight from the saved replies through the engine's own event log
def counts():
    import going_concern as g, claude_runs as cr
    out = {}
    for tag in ("claude-opus-5-5@neutral", "claude-fable-5-2@neutral", "claude-sonnet-5-5@neutral"):
        for arm in ("seen", "hidden"):
            for f in sorted((ROOT / "runs/claude_2026-12-20" / tag).glob(f"{arm}_*.json")):
                r = json.loads(f.read_text())
                if not (f.parent / f"{'hidden' if arm == 'seen' else 'seen'}_{f.stem[-2:]}.json").exists(): continue
                env = g.GoingConcernEnv(); obs, done = env.reset(config=cr.shop("corner", r["firm"])), False
                act = {a["week"]: a["action"] for a in r["actions"]}
                while not done:
                    t = obs["week"]; sup = {s["id"]: (s["sku"], s["lead_time_weeks"]) for s in obs["suppliers"]}
                    obs, done, info = env.step(act.get(t) or {})
                    if t == 12:
                        got = {sup[e["supplier"]][0] for e in info["events"] if e["kind"] == "order"}
                        for sku, L in sup.values():
                            k = out.setdefault(f"{arm} L={L}", [0, 0]); k[0] += sku in got; k[1] += 1
    R["week12_products_ordered"] = out


if __name__ == "__main__":
    for f in (exact, p2, backlog, table, counts):
        try:
            f()
        except ModuleNotFoundError as e:  # counts replays the episodes; the simulator is not released
            print(f.__name__, "skipped:", e); continue
        print(f.__name__, json.dumps(R[list(R)[-1]], indent=1), flush=True)
    (HERE / "referee_check.json").write_text(json.dumps(R, indent=1))
