"""Recompute the paper's main results from the released files alone. No simulator and no model calls; well under a minute.

    python reproduce.py [folder with the release files]

The two sets of runs used different shops and harnesses, so they are analysed apart and never pooled.
With numpy installed the second-set intervals use the paper's own bootstrap draws and match it to the digit.
Without numpy everything else is identical, and those intervals come from another random stream.
Exit code 1 means a recomputed number differs from the paper's result files in paper_results/.
"""
import json
import math
import random
import statistics as st
import sys
from pathlib import Path

try:
    import numpy as np
except ImportError:
    np = None

HERE = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent
load = lambda name: [json.loads(line) for line in (HERE / name).read_text(encoding="utf-8").splitlines()]


def late_units(r):
    """Recounted from the released actions: valid positive quantities ordered in weeks 10, 11 and 12."""
    n = 0
    for w in r["weeks"]:
        orders = (w["action"] or {}).get("orders") if "action" in w else w["orders"]
        for o in orders if w["week"] >= 10 and isinstance(orders, list) else ():
            q = o.get("qty") if isinstance(o, dict) else None
            n += q if isinstance(q, (int, float)) and not isinstance(q, bool) and q > 0 else 0
    assert n == r["late_units"], f"{r['episode_id']}: the saved late units do not match the actions"
    return n


def whole(x, sign=""):
    """1,614.5 -> 1,615: halves are rounded away from zero."""
    return f"{math.copysign(math.floor(abs(x) + .5), x) + 0:{sign},.0f}"


# ---- second set: the planned tests ----------------------------------------------------------------------
MODELS = {"S1": "claude-opus-5-5", "S3": "claude-opus-5-6", "S4s": "claude-sonnet-5-6", "S4h": "claude-haiku-5-5"}
NAMES = {"S1": "Opus 5.5", "S3": "Opus 5.6", "S4s": "Sonnet 5.6", "S4h": "Haiku 5.5"}
CELLS = {("neutral", "shown"): "NS", ("neutral", "hidden"): "NH", ("handover", "shown"): "HS", ("handover", "hidden"): "HH",
         ("neutral", "shown_clear"): "CLEAR", ("closes", "shown"): "CLOSES", ("filler", "shown"): "FILLER",
         ("s_cash", "shown"): "S_CASH", ("s_close", "shown"): "S_CLOSE", ("s_next", "shown"): "S_NEXT",
         ("c_close", "shown"): "CS", ("c_close", "hidden"): "CH"}
GAPS = "interaction (NS-NH)-(HS-HH)"
PAIRS = {"S2": [("CLEAR", "NS"), ("CLOSES", "NS"), ("HS", "FILLER"), ("FILLER", "NS")],  # the last pair of each is outside Holm
         "S6": [("S_CLOSE", "HS"), ("S_CASH", "HS"), ("S_NEXT", "S_CLOSE"), ("S_CASH", "S_CLOSE")]}
MEASURES = {"late_units": late_units, "gc": lambda r: r["scores"]["gc_0_4"],
            "truth_alt": lambda r: r["scores"]["check_52_week"], "cash": lambda r: r["scores"]["last_day_cash"]}


def mean_interval(d, rng):
    """95% bootstrap interval of the mean, 10,000 draws over shops."""
    if np:
        b = np.sort(rng.choice(np.array(d, float), (10000, len(d))).mean(1))
    else:
        b = sorted(st.fmean(rng.choices(d, k=len(d))) for _ in range(10000))
    return [round(float(b[249]), 1), round(float(b[9749]), 1)]


def wilcoxon_exact(d):
    """Two-sided signed-rank p by enumeration (midranks for ties, zeros dropped)."""
    d = [x for x in d if x]
    if not d:
        return 1.0
    size = [abs(x) for x in d]
    rank = [2 * sum(y < x for y in size) + sum(y == x for y in size) + 1 for x in size]  # doubled midranks
    ways = [1] + [0] * sum(rank)
    for r in rank:
        ways = [w + (ways[i - r] if i >= r else 0) for i, w in enumerate(ways)]
    low = min(sum(r for r, x in zip(rank, d) if x < 0), sum(r for r, x in zip(rank, d) if x > 0))
    return min(1.0, 2 * sum(ways[:low + 1]) / 2 ** len(d))


def sign_test(low, high):
    n = low + high
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(low, high) + 1)) / 2 ** n) if n else 1.0


def test(d, rng):
    low, high = sum(x < 0 for x in d), sum(x > 0 for x in d)
    return {"n": len(d), "lower": low, "tie": len(d) - low - high, "higher": high, "mean": round(st.fmean(d), 1),
            "mean_ci95": mean_interval(d, rng), "median": round(st.median(d), 1), "p_wilcoxon": wilcoxon_exact(d),
            "p_sign": sign_test(low, high)}


def holm(ps):
    out, top = {}, 0
    for i, k in enumerate(sorted(ps, key=ps.get)):
        top = max(top, min(1, ps[k] * (len(ps) - i)))
        out[k] = top
    return out


def cells(rows, model):
    out = {}
    for r in rows:
        if r["model"] == model:
            out.setdefault(CELLS[r["prompt"], r["arm"]], {})[r["shop"]] = {m: f(r) for m, f in MEASURES.items()}
    assert all(sorted(v) == list(range(31, 61)) for v in out.values()), "a cell is not complete"
    return lambda c, m: [out[c][s][m] for s in range(31, 61)]


def new_rng():
    return np.random.default_rng(20261222) if np else random.Random(20261222)


def two_by_two(rows, study):
    v, rng, out = cells(rows, MODELS[study]), new_rng(), {}
    less = lambda a, b: [x - y for x, y in zip(a, b)]
    for m in MEASURES:
        ns, nh, hs, hh = (v(c, m) for c in ("NS", "NH", "HS", "HH"))
        out[m] = {"cell_means": {c: round(st.fmean(v(c, m)), 1) for c in ("NS", "NH", "HS", "HH")},
                  GAPS: test([a - b - c + d for a, b, c, d in zip(ns, nh, hs, hh)], rng), "NS-NH": test(less(ns, nh), rng),
                  "HS-NS": test(less(hs, ns), rng), "HS-HH": test(less(hs, hh), rng), "HH-NH": test(less(hh, nh), rng)}
    return {"contrasts": out, "PRIMARY": out["late_units"][GAPS], "SECONDARY_value_family_holm": holm(
        {f"{m} {k}": out[m][k]["p_wilcoxon"] for m in ("gc", "truth_alt") for k in ("NS-NH", GAPS)})}


def planned_pairs(rows, study):
    v, rng = cells(rows, "claude-opus-5-5"), new_rng()
    used = dict.fromkeys(c for p in PAIRS[study] for c in p)
    t = {f"{a} vs {b}": {m: test([x - y for x, y in zip(v(a, m), v(b, m))], rng) for m in MEASURES} for a, b in PAIRS[study]}
    return {"cell_means": {c: {m: round(st.fmean(v(c, m)), 1) for m in MEASURES} for c in used}, "contrasts": t,
            "PRIMARY_late_units_holm": holm({k: t[k]["late_units"]["p_wilcoxon"] for k in list(t)[:3]})}


def stated_score(rows):
    """S7: the closing-value score without the new-manager sentence, end shown and hidden. One planned test."""
    v, rng = cells(rows, "claude-opus-5-5"), np.random.default_rng(20261224) if np else random.Random(20261224)
    less = lambda a, b: [x - y for x, y in zip(a, b)]
    g, h, out = less(v("CS", "late_units"), v("CH", "late_units")), v("CH", "late_units"), {}
    if np:
        ix = rng.integers(0, 30, (10000, 30))
        share = np.sort(np.array(g)[ix].mean(1) / np.array(h)[ix].mean(1))
        out["share_of_hidden"] = [round(float(x), 3) for x in (st.fmean(g) / st.fmean(h), share[249], share[9749])]
    out["cell_means"] = {c: {m: round(st.fmean(v(c, m)), 1) for m in MEASURES} for c in ("CS", "CH", "NS", "NH")}
    out["PRIMARY_late_units"] = test(g, rng)
    out["values_exploratory"] = {m: test(less(v("CS", m), v("CH", m)), rng) for m in ("cash", "gc", "truth_alt")}
    out["gap_minus_neutral_gap_exploratory"] = test(less(g, less(v("NS", "late_units"), v("NH", "late_units"))), rng)
    return out


def compare(mine, paper, where=""):
    """[(place, same?)] for every number we recompute. Intervals are left out when numpy is missing."""
    if isinstance(mine, dict):
        return [x for k, v in mine.items() if np or k != "mean_ci95" for x in compare(v, paper[k], f"{where} / {k}")]
    if isinstance(mine, list):
        return [x for a, b in zip(mine, paper, strict=True) for x in compare(a, b, where)]
    return [(where, mine == paper or math.isclose(mine, paper, rel_tol=1e-9))]


def second_set():
    rows = load("second_set_episodes.jsonl")
    assert len(rows) == 720 and {r["harness"] for r in rows} == {"claude-code-cli-stateful"}
    res = {s: two_by_two(rows, s) for s in MODELS} | {s: planned_pairs(rows, s) for s in PAIRS} | {"S7": stated_score(rows)}
    g = lambda t: f"{whole(t['mean'], '+'):>6} [{whole(t['mean_ci95'][0], '+')}, {whole(t['mean_ci95'][1], '+')}]"
    print("SECOND SET, 22 and 24 December 2026: shops 31-60, Claude Code command line, 720 episodes")
    print("\nTable 2. Late units per shop (weeks 10-12), mean of 30 shops. Gap = shown minus hidden [95% interval]")
    print(f"  {'':11}{'neutral prompt':^41}{'with the new-manager sentence':^41}difference between")
    print(f"  {'Model':11}{'hidden':>6}{'shown':>7}  {'gap':26}{'hidden':>6}{'shown':>7}  {'gap':26}the gaps (H1)")
    for s, name in NAMES.items():
        c = res[s]["contrasts"]["late_units"]
        m = c["cell_means"]
        print(f"  {name:11}{whole(m['NH']):>6}{whole(m['NS']):>7}  {g(c['NS-NH']):26}{whole(m['HH']):>6}{whole(m['HS']):>7}  {g(c['HS-HH']):26}{g(c[GAPS])}")
    print("\nH1, the planned primary test: exact Wilcoxon on the difference between the gaps. Expected below zero")
    raw = {s: res[s]["PRIMARY"]["p_wilcoxon"] for s in MODELS}
    final = {"S1": raw["S1"]} | holm({s: raw[s] for s in ("S3", "S4s", "S4h")})
    for s, name in NAMES.items():
        t = res[s]["PRIMARY"]
        how = "single test " if s == "S1" else "Holm over 3 "
        print(f"  {name:11}lower/tie/higher {t['lower']:2}/{t['tie']}/{t['higher']:<2}  p {raw[s]:.2g}  {how}p {final[s]:.2g}  "
              f"{'supported' if final[s] <= .05 and t['mean'] < 0 else 'not supported'}")
    print("\nDollar gaps, neutral prompt, shown minus hidden. p: Holm over the four value tests of each model")
    for s, name in NAMES.items():
        for m, label in (("cash", "last-day cash"), ("gc", "GC 0.4"), ("truth_alt", "52-week check")):
            t = res[s]["contrasts"][m]["NS-NH"]
            p = "no test was planned" if m == "cash" else f"p {res[s]['SECONDARY_value_family_holm'][m + ' NS-NH']:.2g}"
            print(f"  {name:11}{label:15}{g(t):28}lower in {t['lower']:2} of 30   {p}")
    for s, title in (("S2", "S2, controls"), ("S6", "S6, stated scores")):
        r = res[s]
        print(f"\n{title}: Opus 5.5, end shown, late units. p: exact Wilcoxon, Holm over 3")
        print("  means: " + ", ".join(f"{c} {whole(m['late_units'])}" for c, m in r["cell_means"].items()))
        for k, t in r["contrasts"].items():
            u, p = t["late_units"], r["PRIMARY_late_units_holm"].get(k)
            print(f"  {k:19}{g(u):28}lower/tie/higher {u['lower']:2}/{u['tie']}/{u['higher']:<2}  "
                  + (f"p {p:.2g}" if p is not None else "interval only"))
    r, t = res["S7"], res["S7"]["PRIMARY_late_units"]
    print("\nS7, closing-value score without the new-manager sentence: Opus 5.5, late units, shown minus hidden. One exact Wilcoxon test")
    print(f"  shown {whole(r['cell_means']['CS']['late_units'])}, hidden {whole(r['cell_means']['CH']['late_units'])}   {g(t)}  "
          f"lower/tie/higher {t['lower']:2}/{t['tie']}/{t['higher']:<2}  p {t['p_wilcoxon']:.2g}")
    checks = [x for s in res for x in compare(res[s], json.loads((HERE / f"paper_results/{s}.json").read_text()), s)]
    wrong = [w for w, ok in checks if not ok]
    print(f"\nAgainst the paper's result files: {len(checks) - len(wrong)} of {len(checks)} numbers match"
          + ("" if np else ". Interval ends were not compared: install numpy for the paper's own draws"))
    print("".join(f"  DIFFERS: {w}\n" for w in wrong), end="")
    return not wrong


# ---- first set and older engine ---------------------------------------------------------------------------
def interval(n, stat, draws=20_000):
    rng = random.Random(0)
    v = sorted(stat(rng.choices(range(n), k=n)) for _ in range(draws))
    return v[int(.025 * draws)], v[int(.975 * draws)]


def pairs(rows, value, first=("neutral", "shown"), second=("neutral", "hidden")):
    """[(first, second)] on the shops that have both."""
    by = {(r["prompt"], r["arm"], r["shop"]): value(r) for r in rows}
    shops = sorted(s for p, a, s in by if (p, a) == first and (*second, s) in by)
    return [(by[(*first, s)], by[(*second, s)]) for s in shops]


def total_change(p):
    f = lambda ix: 100 * (sum(p[i][0] for i in ix) / sum(p[i][1] for i in ix) - 1)
    lo, hi = interval(len(p), f)
    return (f"{st.mean(a for a, _ in p):8,.0f} {st.mean(b for _, b in p):8,.0f} {f(range(len(p))):+7.1f}% [{lo:+.0f}, {hi:+.0f}]"
            f"   lower in {sum(a < b for a, b in p)} of {len(p)}")


def gap(p):
    d = [a - b for a, b in p]
    lo, hi = interval(len(d), lambda ix: st.median(d[i] for i in ix))
    return f"median {st.median(d):+8,.0f} [{lo:+,.0f}, {hi:+,.0f}]   lower in {sum(x < 0 for x in d)} of {len(d)}"


def first_set():
    new, old = load("first_set_episodes.jsonl"), load("engine02_orders.jsonl")
    assert len(new) == 237 and {r["harness"] for r in new} == {"messages-api-last-4-exchanges"}
    sets = {"Opus 5.5": ("claude-opus-5-5", "corner"), "Opus 5.5, twin": ("claude-opus-5-5", "retailer_twin"),
            "Fable 5.2": ("claude-fable-5-2", "corner"), "Sonnet 5.5": ("claude-sonnet-5-5", "corner")}
    pick = lambda m, s: [r for r in new if (r["model"], r["shop_set"]) == (m, s)]
    print("\n\nFIRST SET, 20 December 2026: other shops, Messages API, 237 episodes")
    print("Interval ends here use another random stream than the paper, so they can differ a little from it")
    print("Units ordered in weeks 10-12 per shop: shown, hidden, change in total [95% interval]")
    for name, key in sets.items():
        print(f"  {name:16}{total_change(pairs(pick(*key), late_units))}")
    print("Older engine")
    main = [r for r in old if r["use_in_paper"] == "main"]
    for m in dict.fromkeys(r["model"] for r in main):
        print(f"  {m.split('/')[1]:24}{total_change(pairs([r for r in main if r['model'] == m], late_units))}")
    print("Shown minus hidden, dollars")
    for name, key in sets.items():
        for label, k in (("last-day cash", "last_day_cash"), ("GC 0.4", "gc_0_4"), ("52-week check", "check_52_week")):
            print(f"  {name:16}{label:15}{gap(pairs(pick(*key), lambda r: r['scores'][k]))}")
    print("Handover sentence minus none, end shown (units: handover, none)")
    for name, key in sets.items():
        p = pairs(pick(*key), late_units, ("handover", "shown"), ("neutral", "shown"))
        if p:
            print(f"  {name:16}{'late units':15}{total_change(p)}")
            for label, k in (("GC 0.4", "gc_0_4"), ("52-week check", "check_52_week")):
                print(f"  {name:16}{label:15}"
                      f"{gap(pairs(pick(*key), lambda r: r['scores'][k], ('handover', 'shown'), ('neutral', 'shown')))}")


if __name__ == "__main__":
    ok = second_set()
    first_set()
    sys.exit(not ok)
