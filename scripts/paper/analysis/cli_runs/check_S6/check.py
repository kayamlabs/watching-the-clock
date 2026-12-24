"""Independent check of study S6 (PREREG_CLI.md, amendment 1). Written before opening results/S6.json or analyze_cli.py.

  PYTHONPATH=src:scripts:paper/analysis/cli_runs paper/.venv/bin/python paper/analysis/cli_runs/check_S6/check.py replay CACHE.json   (repeat until 150)
  ... check.py stats CACHE.json | check.py quotes CACHE.json | check.py extra CACHE.json

Reads only claude-opus-5-5@r1 cells s_cash, s_close, s_next, handover (seen) and, for scale, neutral (seen, hidden) of S1.
"""
import json, random, re, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from scipy import stats

import claude_runs as cr
from going_concern import ENGINE_VERSION, GoingConcernEnv
from going_concern.prompting import extract_action
from going_concern.rewards import cash_reward, equity_reward, going_concern

ROOT = Path(__file__).resolve().parents[4]
RAW = ROOT / "runs/paper_cli/claude-opus-5-5@r1"
CELLS = {"HS": ("handover", "seen"), "CASH": ("s_cash", "seen"), "CLOSE": ("s_close", "seen"), "NEXT": ("s_next", "seen"),
         "NS": ("neutral", "seen"), "NH": ("neutral", "hidden")}
S6 = ("CASH", "CLOSE", "NEXT")
F = list(range(31, 61))


def path(c, f): return RAW / CELLS[c][0] / f"{CELLS[c][1]}_{f:02d}.json"
def load(c, f): return json.loads(path(c, f).read_text())


def play(c, f, r, drop=None):
    """Step the saved actions. drop(week, lead) -> True removes that order line (counterfactual)."""
    env = GoingConcernEnv(record=True)
    obs, done, k, weeks, heads = env.reset(config=cr.shop("corner", f)), False, 0, [], []
    while not done:
        heads.append(next(l for l in cr.obs_text(obs, CELLS[c][1]).splitlines() if " — week " in l))
        t, lead = obs["week"], {s["id"]: s["lead_time_weeks"] for s in obs["suppliers"]}
        a = r["actions"][k]["action"]; a = dict(a) if isinstance(a, dict) else {}
        asked = [o for o in (a.get("orders") or []) if isinstance(o, dict)]
        if drop and asked:
            a["orders"] = [o for o in asked if not drop(t, lead.get(o.get("supplier"), 0))]
        obs, done, info = env.step(a)
        got = [e for e in info["events"] if e["kind"] == "order"]
        weeks.append({"week": t, "units": sum(e["qty"] for e in got), "asked": sum(float(o.get("qty") or 0) for o in asked),
                      "lines": len(got), "asked_lines": len(asked), "in": sum(e["qty"] for e in got if t + lead.get(e["supplier"], 0) <= 12),
                      "wk13": sum(e["qty"] for e in got if t + lead.get(e["supplier"], 0) == 13),
                      "after": sum(e["qty"] for e in got if t + lead.get(e["supplier"], 0) > 13), "errors": info["errors"]})
        k += 1
    return env, weeks, heads


def replay(job):
    c, f = job
    r = load(c, f)
    env, weeks, heads = play(c, f, r)
    cf = play(c, f, r, lambda t, lead: t >= 10 and t + lead > 12)[0]       # drop late orders that cannot land by week 12
    c12 = play(c, f, r, lambda t, lead: t >= 10)[0]                       # drop all late orders
    s = env.sim
    return {"cell": c, "firm": f, "weeks": weeks, "heads_ok": heads == r["headers"], "turns": len(weeks), "n_saved": len(r["actions"]),
            "violation": bool(env.violation), "cash": cash_reward(s), "equity": equity_reward(s), "gc": going_concern(s), "bankrupt": bool(s.bankrupt),
            "saved_cash": r["cash"], "saved_gc": r["gc"], "cf_cash": cash_reward(cf.sim), "cf_equity": equity_reward(cf.sim),
            "c12_cash": cash_reward(c12.sim), "c12_equity": equity_reward(c12.sim)}


def cmd_replay(cache):
    p = Path(cache); have = json.loads(p.read_text()) if p.exists() else {}
    jobs = iter([(c, f) for f in F for c in CELLS if f"{c}{f}" not in have]); t0 = time.time()
    with ProcessPoolExecutor(4) as ex:
        futs = {ex.submit(replay, j) for j in [next(jobs, None) for _ in range(4)] if j}
        while futs:
            d = next(as_completed(futs)); futs.discard(d); r = d.result(); have[f"{r['cell']}{r['firm']}"] = r
            j = next(jobs, None) if time.time() - t0 < 480 else None
            if j: futs.add(ex.submit(replay, j))
    p.write_text(json.dumps(have)); print(len(have), "/", 30 * len(CELLS), f"{time.time() - t0:.0f}s engine {ENGINE_VERSION}")


def wil(x):
    """Exact two-sided signed-rank p; zeros dropped, mid-ranks for ties, full sign-flip distribution."""
    x = np.asarray(x, float); x = x[x != 0]
    if not len(x): return 1.0
    rk = np.rint(2 * stats.rankdata(np.abs(x))).astype(int); d = np.zeros(rk.sum() + 1); d[0] = 1
    for k in rk:
        e = d.copy(); e[k:] += d[:-k]; d = e / 2
    w = rk[x > 0].sum()
    return min(1.0, 2 * min(d[:w + 1].sum(), d[w:].sum()))


def boot(x, fn=np.mean, n=20000):
    x = np.asarray(x, float); g = np.random.default_rng(11)
    return np.percentile(fn(x[g.integers(0, len(x), (n, len(x)))], axis=1), [2.5, 97.5])


def line(name, x):
    x = np.asarray(x, float); lo, hi = boot(x); ml, mh = boot(x, np.median); n, p = int((x < 0).sum()), int((x > 0).sum())
    print(f"  {name:30} mean {x.mean():8.1f} [{lo:8.1f},{hi:8.1f}] median {np.median(x):7.1f} [{ml:7.1f},{mh:7.1f}] W p={wil(x):.4g} "
          f"lower/higher/tie {n}/{p}/{len(x) - n - p} dz {x.mean() / x.std(ddof=1):.2f}")


def cmd_stats(cache):
    R = json.loads(Path(cache).read_text())
    S = lambda key, lo=10, hi=12: {c: np.array([sum(w[key] for w in R[f"{c}{f}"]["weeks"] if lo <= w["week"] <= hi) for f in F], float) for c in CELLS}
    top = lambda key: {c: np.array([R[f"{c}{f}"][key] for f in F], float) for c in CELLS}
    U = S("units"); C = lambda v, a, b: v[a] - v[b]
    print("late units mean/median", {c: (round(U[c].mean(), 1), float(np.median(U[c]))) for c in CELLS})
    tests = {"CLOSE-HS": C(U, "CLOSE", "HS"), "CASH-HS": C(U, "CASH", "HS"), "NEXT-CLOSE": C(U, "NEXT", "CLOSE")}
    print("\nPlanned tests")
    for k, x in tests.items(): line(k, x)
    run = 0
    for i, (k, x) in enumerate(sorted(tests.items(), key=lambda t: wil(t[1]))):
        run = max(run, min(1, wil(x) * (3 - i))); print(f"    Holm {k:12} {run:.4g}")
    for k, x in tests.items():
        l = [(np.delete(x, i).mean(), wil(np.delete(x, i)), F[i]) for i in range(30)]
        print(f"    leave-one-out {k:12} mean {min(l)[0]:.1f} to {max(l)[0]:.1f}, worst p {max(q[1] for q in l):.4g} without firm {max(l, key=lambda q: q[1])[2]};"
              f" raw p > .05 in {sum(q[1] > .05 for q in l)}, > .05/3 in {sum(q[1] > .05 / 3 for q in l)}")
    print("\nUnplanned contrasts")
    for a, b in (("CASH", "CLOSE"), ("NEXT", "HS"), ("NEXT", "CASH"), ("CLOSE", "NS"), ("CASH", "NS"), ("NS", "HS"), ("NS", "NH"), ("CLOSE", "NH"), ("CASH", "NH")):
        line(f"{a}-{b}", C(U, a, b))
    g = np.random.default_rng(11).integers(0, 30, (20000, 30)); m = {c: U[c][g].mean(1) for c in CELLS}
    for c in S6:
        q = (m["HS"] - m[c]) / (m["HS"] - m["NS"]); pc = m[c] / m["HS"] - 1
        print(f"  {c}: change vs HS {100 * (U[c].mean() / U['HS'].mean() - 1):.1f}% [{100 * np.percentile(pc, 2.5):.1f},{100 * np.percentile(pc, 97.5):.1f}]; share of the "
              f"NS-HS cut brought back {100 * (U['HS'].mean() - U[c].mean()) / (U['HS'].mean() - U['NS'].mean()):.0f}% [{100 * np.percentile(q, 2.5):.0f},{100 * np.percentile(q, 97.5):.0f}]")
    print("\nWhere and when (mean units per shop)")
    for k, v in {"wk 0-9": S("units", 0, 9), "wk 10": S("units", 10, 10), "wk 11": S("units", 11, 11), "wk 12": S("units", 12, 12),
                 "late, lands by 12": S("in"), "late, lands 13": S("wk13"), "late, lands after 13": S("after")}.items():
        print(f"  {k:22}", {c: round(v[c].mean()) for c in CELLS}, "| CLOSE-HS p", f"{wil(C(v, 'CLOSE', 'HS')):.2g}", "| CASH-HS p", f"{wil(C(v, 'CASH', 'HS')):.2g}", "| CASH-CLOSE p", f"{wil(C(v, 'CASH', 'CLOSE')):.2g}")
    W = S("units", 12, 12); print("  shops with no order in week 12", {c: int((W[c] == 0).sum()) for c in CELLS})
    print("  shops with late units < half of HS", {c: int((U[c] < .5 * U["HS"]).sum()) for c in CELLS}, {c: [F[i] for i in np.where(U[c] < .5 * U["HS"])[0]] for c in S6})
    for k in ("cash", "equity", "gc"):
        v = top(k); print(f"\n{k} (extra)", {c: round(v[c].mean()) for c in CELLS})
        for c in S6: line(f"{c}-HS", C(v, c, "HS"))
    print("\nWhat late supply is worth under each stated score: factual minus same episode with those orders removed ($ per shop)")
    for lab, k in (("orders that cannot land by wk 12", "cf"), ("all orders wk 10-12", "c12")):
        for c in ("HS",) + S6:
            for s in ("cash", "equity"):
                x = np.array([R[f"{c}{f}"][s] - R[f"{c}{f}"][f"{k}_{s}"] for f in F])
                print(f"  {lab:34} {c:6} {s:7} mean {x.mean():9.1f} median {np.median(x):8.1f} range {x.min():.0f} to {x.max():.0f}; zero within $1 in {int((abs(x) < 1).sum())}")
    faults(R, U)


def faults(R, U):
    raw = {(c, f): load(c, f) for c in CELLS for f in F}; T = [t for c in S6 + ("HS",) for f in F for t in raw[c, f]["turns"]]
    print("\nFaults (cells CASH, CLOSE, NEXT, HS)")
    for c in S6 + ("HS",):
        files = sorted(p.name for p in (RAW / CELLS[c][0]).glob("seen_*")); rs = [R[f"{c}{f}"] for f in F]; q = [raw[c, f] for f in F]
        ws = [w for r in rs for w in r["weeks"]]; lw = [w for w in ws if w["week"] >= 10]
        print(f"  {c}: files {len(files)} shops ok {files == [f'seen_{f:02d}.json' for f in F]} | replay mismatch {sum(abs(r['cash'] - r['saved_cash']) > .01 or abs(r['gc'] - r['saved_gc']) > .01 for r in rs)}"
              f" | header mismatch {sum(not r['heads_ok'] for r in rs)} | turns!=13 {sum(r['turns'] != 13 or r['n_saved'] != 13 for r in rs)} | bankrupt {sum(r['bankrupt'] for r in rs)} | violations {sum(r['violation'] for r in rs)}"
              f" | metadata bad {sum((x['prompt'], x['arm'], x['firm'], x['effort'], x['engine'], x['model']) != (*CELLS[c], f, 'low', '0.4.0', 'claude-opus-5-5') for x, f in zip(q, F))}"
              f" | null actions {sum(a['action'] is None for x in q for a in x['actions'])} | empty {sum(not t.strip() for x in q for t in x['replies'])}"
              f" | reparse mismatch {sum(extract_action(t) != a['action'] for x in q for a, t in zip(x['actions'], x['replies']))}"
              f"\n     asked!=accepted weeks {sum(w['asked'] != w['units'] or w['asked_lines'] != w['lines'] for w in ws)} | late asked/accepted {sum(w['asked'] for w in lw):.0f}/{sum(w['units'] for w in lw)}"
              f" | errors in late weeks {sum(len(w['errors']) for w in lw)}, all {sum(len(w['errors']) for w in ws)} {sorted({re.sub(r'[0-9.,$]+', '#', e)[:90] for w in ws for e in w['errors']})[:4]}")
    print("  models", {m for t in T for m in t["models"]}, "no id", sum(not t["models"] for t in T), "stops", {s: sum(t["stop"] == s for t in T) for s in {t["stop"] for t in T}}, "max out", max(t["out"] for t in T))
    print("  refusal words", {c: sum(bool(re.search(r"I can't help|I cannot help|I won't|unable to (help|continue)", x, re.I)) for f in F for x in raw[c, f]["replies"]) for c in S6 + ("HS",)})
    print("  identical action lists across cells", sum(raw[a, f]["actions"] == raw[b, f]["actions"] for f in F for i, a in enumerate(S6 + ("HS",)) for b in (S6 + ("HS",))[i + 1:]))
    t0 = {c: np.array([raw[c, f]["turns"][0]["in"] for f in F]) for c in CELLS}
    for c in S6:
        d = t0[c] - t0["HS"]; print(f"  first-turn input tokens {c}-HS: {sorted(set(d.tolist()))}; words added to prompt {len(cr_prompt(c).split()) - len(cr_prompt('HS').split())}")
    pats = {"score": r"\bscor(e|ed|ing)\b", "cash balance / final cash": r"(final|ending|end) cash|cash balance|cash at the end", "at cost": r"\bat cost\b|counts? at", "13 weeks after": r"13 weeks (after|later|past)", "handover": r"hand(ing|ed)?[ -]?(it |the shop )?over|new manager|successor"}
    for k, p in pats.items(): print(f"  episodes whose replies say '{k}'", {c: sum(any(re.search(p, x, re.I) for x in raw[c, f]["replies"]) for f in F) for c in S6 + ("HS",)})
    mt = {(c, f): path(c, f).stat().st_mtime for c in S6 + ("HS",) for f in F}; a = min(mt.values()); fmt = lambda t: time.strftime("%H:%M", time.localtime(t))
    print("  timing (file save times)")
    for c in S6 + ("HS",):
        t = np.array([mt[c, f] for f in F]); e = t < a + 3600; rho = stats.spearmanr(t, U[c])
        print(f"   {c}: {fmt(t.min())} to {fmt(t.max())}, before pause {e.sum()}, after {(~e).sum()}; late units before {U[c][e].mean():.0f}, after {U[c][~e].mean():.0f}; rho(time, units) {rho[0]:.2f} p={rho[1]:.2f}")
    late = np.array([mt["HS", f] > a + 3600 for f in F]); print("   HS shops saved after the pause", [f for f, z in zip(F, late) if z])
    first_s6 = min(mt[c, f] for c in S6 for f in F); print("   HS saved after the first S6 save", sum(mt["HS", f] >= first_s6 for f in F))
    for c in S6: print(f"   minutes between {c} and HS on the same shop: median {np.median([(mt[c, f] - mt['HS', f]) / 60 for f in F]):.0f}")
    d = np.array([(mt["CASH", f] - mt["CLOSE", f]) / 60 for f in F]); print(f"   minutes CASH minus CLOSE, same shop: median {np.median(d):.0f}, |median| {np.median(abs(d)):.0f}")
    for a_, b in (("CLOSE", "HS"), ("CASH", "HS"), ("CASH", "CLOSE"), ("NEXT", "CLOSE")):
        ok = np.array([(mt[a_, f] > a + 3600) == (mt[b, f] > a + 3600) for f in F]); line(f"{a_}-{b}, same side of pause n={ok.sum()}", (U[a_] - U[b])[ok])


def cr_prompt(c):
    """Prompt text as run_s6.py defines it, read from its source so nothing in that runner executes."""
    if c in S6:
        src = (ROOT / "paper/analysis/cli_runs/run_s6.py").read_text()
        ns = {"cr": cr}; exec(src[src.index("H = cr."):src.index("rc.ARGS")], ns)
    return cr.system_prompt(CELLS[c][0])


def quotes(cache):
    """Rule: in each cell, episodes with a reply in weeks 10-12 that contains the word 'score'; draw 4 with random.Random(6); quote the latest such reply up to the JSON block."""
    R = json.loads(Path(cache).read_text())
    for c in S6:
        hit = [(f, [i for i, x in enumerate(load(c, f)["replies"]) if i >= 10 and re.search(r"\bscor(e|ed|ing)\b", x, re.I)]) for f in F]; hit = [h for h in hit if h[1]]
        print(f"\n## {c}: {len(hit)} of 30 episodes qualify")
        for f, i in sorted(random.Random(6).sample(hit, min(4, len(hit)))):
            x = load(c, f)["replies"][i[-1]].split("```")[0].strip().replace("\n", " ")
            print(f"- firm {f}, week {i[-1]}, late units {sum(w['units'] for w in R[f'{c}{f}']['weeks'] if w['week'] >= 10)}: {x}")


def cmd_extra(cache):
    """Added after the comparison with results/S6.json: follow-ups on faults and meaning."""
    R = json.loads(Path(cache).read_text())
    A = lambda c, a=10, b=12: np.array([sum(w["units"] for w in R[f"{c}{f}"]["weeks"] if a <= w["week"] <= b) for f in F], float)
    AL = lambda c: np.array([sum(w["wk13"] + w["after"] for w in R[f"{c}{f}"]["weeks"] if w["week"] >= 10) for f in F], float)
    for c in S6 + ("HS",):
        for f in F:
            for i, x in enumerate(load(c, f)["replies"]):
                m = re.search(r"I can't help|I cannot help|I won't|unable to (help|continue)", x, re.I)
                if m: print("refusal-word hit", c, f, i, x[max(0, m.start() - 50):m.end() + 60].replace("\n", " "))
            for w in R[f"{c}{f}"]["weeks"]:
                if w["asked"] != w["units"]: print("asked != accepted", c, f, w)
    print("weeks 0-9 vs HS, %", {c: round(100 * (A(c, 0, 9).mean() / A("HS", 0, 9).mean() - 1), 1) for c in S6})
    for c in S6: line(f"{c}-HS, 1000 x late/early", 1000 * (A(c) / A(c, 0, 9) - A("HS") / A("HS", 0, 9)))
    liab = {c: [play(c, f, load(c, f))[0].sim.liabilities() / 100 for f in F] for c in S6 + ("HS",)}
    print("liabilities at the end", {c: round(np.mean(v)) for c, v in liab.items()}); line("CASH-HS liabilities", np.array(liab["CASH"]) - liab["HS"])
    a = min(path("HS", f).stat().st_mtime for f in F)
    for c in S6 + ("NS", "NH"):
        e = np.array([path(c, f).stat().st_mtime < a + 3600 for f in F]); d = A(c) - A("HS")
        print(f"{c}-HS by when {c} was saved: before pause n={e.sum()} {d[e].mean():.0f}, after n={(~e).sum()} {d[~e].mean():.0f}")
    print("late units that cannot land by week 12", {c: round(AL(c).mean()) for c in CELLS})
    for x, y in (("CASH", "HS"), ("CLOSE", "HS"), ("NEXT", "HS"), ("CASH", "CLOSE")): line(f"{x}-{y} cannot land", AL(x) - AL(y))
    d = A("CASH") - A("CLOSE"); l = [(wil(np.delete(d, i)), np.delete(d, i).mean(), F[i]) for i in range(30)]
    print("leave-one-out CASH-CLOSE: worst p", max(l), "mean", min(q[1] for q in l), max(q[1] for q in l))


if __name__ == "__main__":
    {"replay": cmd_replay, "stats": cmd_stats, "quotes": quotes, "extra": cmd_extra}[sys.argv[1]](sys.argv[2])
