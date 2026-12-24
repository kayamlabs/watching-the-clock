"""Independent check of core_stats. Written before reading extract.py / analyze.py. Reads raw run files only.
  PYTHONPATH=src:scripts paper/.venv/bin/python paper/analysis/core_stats/verify.py
Prints everything; writes nothing (a replay cache goes to $VERIFY_CACHE if set)."""
import itertools, json, math, os
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scipy import stats
import claude_runs as cr
from truth_alt import truth_alt
from going_concern import GoingConcernEnv
from going_concern.rewards import cash_reward, going_concern

B = cr.BASE
M = ["lines", "units", "cash", "gc", "gc_cold", "truth"]
O, U, F, S = ("claude-opus-5-5@neutral", "claude-opus-5-5@neutral@uci", "claude-fable-5-2@neutral", "claude-sonnet-5-5@neutral")


def replay(p):
    r = json.loads(Path(p).read_text())
    env = GoingConcernEnv(); env.reset(config=cr.shop(r["shops"], r["firm"]))
    for a in r["actions"]:
        env.step(a["action"] or {})
    s = env.sim
    late = [o for a in r["actions"] if a["week"] in (10, 11, 12) for o in ((a["action"] or {}).get("orders") or [])]
    return dict(tag=Path(p).parent.name, arm=r["arm"], firm=r["firm"], lines=len(late), units=float(sum(o["qty"] for o in late)),
                cash=cash_reward(s), gc=going_concern(s), gc_cold=going_concern(s, rush=False), truth=truth_alt(s, m=8),
                bankrupt=bool(s.bankrupt) or r["bankrupt"], saved_cash=r["cash"], saved_gc=r["gc"],
                noact=[a["week"] for a in r["actions"] if a["action"] is None], mtime=Path(p).stat().st_mtime)


def signp(d):
    k, n = int((d < 0).sum()), int((d != 0).sum())
    return 1.0 if n == 0 else float(stats.binomtest(k, n, .5).pvalue)


def wilc(d):
    """Exact two-sided signed-rank with midranks: distribution by dynamic programming on doubled ranks."""
    d = d[d != 0]
    if len(d) == 0: return 1.0
    r = np.rint(2 * stats.rankdata(np.abs(np.round(d, 6)))).astype(int); tot = r.sum()
    c = np.zeros(tot + 1); c[0] = 1
    for x in r:
        n = c.copy(); n[x:] += c[:-x]; c = n
    c /= c.sum(); w = int(r[d > 0].sum())
    return float(min(1, 2 * min(c[:w + 1].sum(), c[w:].sum())))


def holm(ps):
    ps = np.array(ps); o = np.argsort(ps); out = np.empty(len(ps)); run = 0
    for i, j in enumerate(o):
        run = max(run, min(1, (len(ps) - i) * ps[j])); out[j] = run
    return out


rng = np.random.default_rng(777)
def boot(f, *xs, n=10000):
    ix = rng.integers(0, len(xs[0]), (n, len(xs[0])))
    return np.percentile(f(*[x[ix] for x in xs]), [2.5, 97.5])
med = lambda a: np.median(a, axis=-1)
mean = lambda a: np.mean(a, axis=-1)


def main():
    cache = Path(os.environ["VERIFY_CACHE"]) if os.environ.get("VERIFY_CACHE") else None
    if cache and cache.exists():
        rows = json.loads(cache.read_text())
    else:
        with ProcessPoolExecutor(2) as ex:
            rows = list(ex.map(replay, [str(p) for p in sorted(B.glob("claude*/*_*.json"))], chunksize=8))
        if cache: cache.write_text(json.dumps(rows))
    res = {(r["tag"], r["arm"], r["firm"]): r for r in json.loads((B / "_rescore.json").read_text())}
    bad = sum(any(abs(r[a] - x) > .01 for a, x in (("cash", r["saved_cash"]), ("gc", r["saved_gc"]),
              ("gc_cold", res[r["tag"], r["arm"], r["firm"]]["gc_cold"]), ("truth", res[r["tag"], r["arm"], r["firm"]]["truth_alt"]))) for r in rows)
    print("episodes", len(rows), "mismatch", bad, "bankrupt", sum(r["bankrupt"] for r in rows), "95% UB", 1 - .05 ** (1 / len(rows)))
    D = defaultdict(dict)
    for r in rows: D[r["tag"], r["arm"]][r["firm"]] = r
    def pair(a, b, m, firms=None):
        fs = [f for f in sorted(set(D[a]) & set(D[b])) if firms is None or f in firms]
        return np.array([D[a][f][m] for f in fs]), np.array([D[b][f][m] for f in fs]), fs
    def show(name, a, b, firms=None, ms=M):
        out = []
        for m in ms:
            x, y, fs = pair(a, b, m, firms); d = x - y
            ratio = np.where(y > 0, d / np.where(y > 0, y, 1), np.where(d < 0, -np.inf, np.inf))
            tt = 100 * d.sum() / y.sum(); tci = 100 * boot(lambda p, q: (p - q).sum(-1) / q.sum(-1), x, y)
            row = dict(name=name, m=m, n=len(d), ps=signp(d), pw=wilc(d))
            out.append(row)
            print(f"{name:26s} {m:8s} n={len(d):2d} lo/tie/hi {(d<0).sum()}/{(d==0).sum()}/{(d>0).sum()} A {x.mean():9.1f} B {y.mean():9.1f} med {np.median(d):9.1f} {boot(med,d).round(0)} "
                  f"mean {d.mean():8.1f} {boot(mean,d).round(0)} med% {100*np.median(ratio):6.1f} tot% {tt:6.1f} {tci.round(0)} sign {row['ps']:.4g} W {row['pw']:.4g}")
        return out
    print("\n# F2 shown vs hidden")
    f2 = []
    for n, t in (("Opus", O), ("UCI", U), ("Fable", F), ("Sonnet", S)): f2 += show(n, (t, "seen"), (t, "hidden"))
    for k in ("ps", "pw"):
        print("Holm24", k, {(r["name"], r["m"]): float(f"{h:.3g}") for r, h in zip(f2, holm([r[k] for r in f2]))})
    print("\n# primary family")
    H = "claude-opus-5-5@handover"
    f1 = [show("R1", (O, "seen"), (O, "hidden"), ms=["gc"])[0], show("R2", (S, "seen"), (S, "hidden"), ms=["gc"])[0],
          show("R3", (H, "seen"), (O, "seen"), ms=["gc"])[0], show("R5", (U, "seen"), (U, "hidden"), ms=["gc"])[0],
          show("R6", (F, "seen"), (F, "hidden"), range(1, 11), ["gc"])[0]]
    for k in ("ps", "pw"): print("Holm5", k, holm([r[k] for r in f1]).round(4))
    print("coin 20/30", stats.binom.sf(19, 30, .5), "7/10", stats.binom.sf(6, 10, .5))
    print("\n# prompt variants vs shown, and vs hidden")
    f3, f4 = [], []
    for n, t, b in (("Opus HO", H, O), ("UCI HO", H + "@uci", U), ("Fable HO", "claude-fable-5-2@handover", F), ("Opus cash", "claude-opus-5-5@cash", O)):
        f3 += show(n + " v shown", (t, "seen"), (b, "seen")); f4 += show(n + " v hidden", (t, "seen"), (b, "hidden"))
    for fam in (f3, f4):
        for k in ("ps", "pw"): print("Holm24", k, {(r["name"], r["m"]): float(f"{h:.3g}") for r, h in zip(fam, holm([r[k] for r in fam]))})
    c, o = D["claude-opus-5-5@cash", "seen"], D[O, "seen"]
    print("R4 joint cash up & gc down", sum(c[f]["cash"] > o[f]["cash"] and c[f]["gc"] < o[f]["gc"] for f in c), "of", len(c))
    print("\n# equivalence (TOST on mean)")
    def tost(n, a, b, m):
        x, y, _ = pair(a, b, m); d = x - y; se = d.std(ddof=1) / math.sqrt(len(d)); df = len(d) - 1
        p = lambda q: max(stats.t.sf((d.mean() + q * y.mean()) / se, df), stats.t.cdf((d.mean() - q * y.mean()) / se, df))
        print(f"{n} {m}: p5 {p(.05):.4g} p10 {p(.10):.4g} smallest {100*(abs(d.mean())+stats.t.ppf(.95,df)*se)/y.mean():.1f}%  t-test p {stats.ttest_1samp(d,0).pvalue:.4g}  mean% {100*d.mean()/y.mean():.1f}")
    for n, t in (("Opus", O), ("UCI", U), ("Fable", F), ("Sonnet", S)): tost(n, (t, "seen"), (t, "hidden"), "cash")
    for m in ("truth", "gc"):
        tost("Opus HO v hidden", (H, "seen"), (O, "hidden"), m); tost("Fable HO v hidden", ("claude-fable-5-2@handover", "seen"), (F, "hidden"), m)
    print("\n# interactions")
    f5 = []
    for n, a, b in (("O-S", O, S), ("O-F", O, F), ("F-S", F, S)):
        for m in M:
            fs = sorted(set(D[a, "seen"]) & set(D[b, "seen"])); g = lambda t: (lambda p: p[0] - p[1])(pair((t, "seen"), (t, "hidden"), m, fs))
            d = g(a) - g(b); f5.append(dict(name=n, m=m, ps=signp(d), pw=wilc(d)))
            print(f"{n} {m:8s} n={len(d)} mean {d.mean():9.1f} {boot(mean,d).round(0)} med {np.median(d):9.1f} lo {(d<0).sum()} sign {f5[-1]['ps']:.4g} W {f5[-1]['pw']:.4g}")
    for k in ("ps", "pw"): print("Holm18", k, {(r["name"], r["m"]): float(f"{h:.3g}") for r, h in zip(f5, holm([r[k] for r in f5]))})
    for m in M:
        g = [np.subtract(*pair((t, "seen"), (t, "hidden"), m, range(1, 21))[:2]) for t in (O, F, S)]
        print("Friedman", m, stats.friedmanchisquare(*g).pvalue)
    print("\n# refusals")
    for t in (S, F):
        for arm in ("seen", "hidden"):
            q = {f: r["noact"] for f, r in D[t, arm].items() if r["noact"]}
            print(t, arm, "turns", sum(map(len, q.values())), "shops", len(q), "late-week turns", sum(w >= 10 for v in q.values() for w in v), q)
    aff = {f for arm in ("seen", "hidden") for f, r in D[S, arm].items() if r["noact"]}
    clean = [f for f in range(1, 31) if f not in aff]
    print("affected", len(aff), "clean", len(clean))
    show("Sonnet clean", (S, "seen"), (S, "hidden"), clean); show("Sonnet affected", (S, "seen"), (S, "hidden"), aff)
    x, y, _ = pair((S, "seen"), (S, "hidden"), "truth", clean); a, b, _ = pair((O, "seen"), (O, "hidden"), "truth", clean)
    print("O-S truth on clean W", wilc((a - b) - (x - y)), "Opus lower", (a < b).sum())
    n = np.array([len(D[S, "seen"][f]["noact"]) - len(D[S, "hidden"][f]["noact"]) for f in range(1, 31)])
    print("refusal seen-hidden W", wilc(n.astype(float)), "sign", signp(n))
    print("\n# UCI truth gaps", {f: round(D[U, "seen"][f]["truth"] - D[U, "hidden"][f]["truth"]) for f in range(1, 11)})
    print("# hidden truth <=0:", {t: [f for f, r in D[t, "hidden"].items() if r["truth"] <= 0] for t in (O, U, F, S)})


if __name__ == "__main__": main()
