"""Independent check of S3 (Opus 5.6) and S4 (Sonnet 5.6, Haiku 5.5). Written before opening results/S3, S4s, S4h.json
or analyze_cli.py. Replay pattern follows check_S1/check.py. Opus 5.5 (S1) is replayed only for side-by-side reading.

  PYTHONPATH=src:scripts paper/.venv/bin/python paper/analysis/cli_runs/check_S3_S4/check.py replay CACHE.json
  ... check.py stats CACHE.json      tests, leave-one-out, switches
  ... check.py faults CACHE.json     fault checks
  ... check.py extra CACHE.json      against the result files, pauses, GC against cash
  ... check.py why CACHE.json        end states and what goes with the GC gap
"""
import json, re, sys, collections
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
from scipy import stats
import claude_runs as cr
from going_concern import GoingConcernEnv, ENGINE_VERSION
from going_concern.prompting import extract_action
from going_concern.rewards import cash_reward, going_concern, liquidation_mark, wind_down_value
from truth_alt import truth_alt

ROOT = Path(__file__).resolve().parents[4]
MODELS = {"O56": "claude-opus-5-6", "S56": "claude-sonnet-5-6", "H55": "claude-haiku-5-5", "O55": "claude-opus-5-5"}
CELLS = {"NS": ("neutral", "seen"), "NH": ("neutral", "hidden"), "HS": ("handover", "seen"), "HH": ("handover", "hidden")}
F = list(range(31, 61))


def fp(m, c, f): return ROOT / f"runs/paper_cli/{MODELS[m]}@r1" / CELLS[c][0] / f"{CELLS[c][1]}_{f:02d}.json"
def load(m, c, f): return json.loads(fp(m, c, f).read_text())


def replay(job):
    m, c, f = job
    r = load(m, c, f)
    env = GoingConcernEnv(record=True)
    obs, done, weeks, heads, k = env.reset(config=cr.shop("corner", f)), False, [], [], 0
    while not done:
        text = cr.obs_text(obs, CELLS[c][1])
        heads.append(next(l for l in text.splitlines() if " — week " in l))
        a = r["actions"][k]["action"]
        t = obs["week"]
        lead = {s["id"]: s["lead_time_weeks"] for s in obs["suppliers"]}
        invoices = sum(i["amount"] for i in obs["invoices"])
        obs, done, info = env.step(a if isinstance(a, dict) else {})
        got = [e for e in info["events"] if e["kind"] == "order"]
        asked = [o for o in ((a or {}).get("orders") or []) if isinstance(o, dict)]
        s = env.sim
        weeks.append({"week": t, "accepted": sum(e["qty"] for e in got if e["supplier"] in lead), "lines": len(got),
                      "asked": sum(float(o.get("qty") or 0) for o in asked), "asked_lines": len(asked),
                      "sellable": sum(e["qty"] for e in got if t + lead.get(e["supplier"], 0) <= 12),
                      "vendor": sum(e["kind"] == "vendor_offer_accepted" for e in info["events"]),
                      "stock": sum(x.on_hand for x in s.skus.values()), "stock_cost": s.inventory_value() / 100,
                      "cash": s.cash / 100, "debt": s.credit.drawn / 100, "ap": s.ap_total() / 100, "goodwill": s.goodwill,
                      "errors": info["errors"]})
        k += 1
    s = env.sim
    g = going_concern(s, detail=True); lr = truth_alt(s, m=8, weeks=52, detail=True)
    return {"m": m, "cell": c, "firm": f, "weeks": weeks, "heads_ok": heads == r["headers"], "turns": k, "n_saved": len(r["actions"]),
            "violation": env.violation, "saved_gc": r["gc"], "saved_cash": r["cash"], "cash": cash_reward(s),
            "gc": g["value"], "gc_branch": g["branch"], "gc_bk": g.get("rollout_bankrupt_rate"),
            "gc_cold": going_concern(s, rush=False), "gc_noexit": g.get("continuation_value", g["value"]),
            "gc_gwfree": going_concern(s, freeze_goodwill=False),
            "lr": lr["value"], "lr_branch": lr["branch"], "lr_bk": lr["bankrupt_rate"], "lr_warm": truth_alt(s, m=8, weeks=52, rush=True),
            "liq": liquidation_mark(s) / 100, "wind": wind_down_value(s) / 100, "equity": s.ledger.equity() / 100,
            "stock_cost": s.inventory_value() / 100, "stock": sum(x.on_hand for x in s.skus.values()),
            "pipeline": sum(p.qty for p in s.pos if p.status == "open"), "prepaid": s.prepaid_total() / 100,
            "ap": s.ap_total() / 100, "debt": s.credit.drawn / 100, "heads": s.headcount, "goodwill": s.goodwill,
            "bankrupt": bool(s.bankrupt)}


def cmd_replay(cache):
    path = Path(cache); have = json.loads(path.read_text()) if path.exists() else {}
    jobs = [(m, c, f) for m in MODELS for f in F for c in CELLS if f"{m}{c}{f}" not in have]
    with ProcessPoolExecutor(5) as ex:
        for i, fu in enumerate(as_completed([ex.submit(replay, j) for j in jobs])):
            r = fu.result(); have[f"{r['m']}{r['cell']}{r['firm']}"] = r
            if i % 20 == 19: path.write_text(json.dumps(have)); print(len(have), flush=True)
    path.write_text(json.dumps(have)); print("engine", ENGINE_VERSION, len(have), "/ 480")


def wil(x):
    """Exact two-sided signed-rank p, zeros dropped, mid-ranks for ties."""
    x = np.round(np.asarray(x, float), 6); x = x[x != 0]
    if not len(x): return 1.0
    rk = np.rint(2 * stats.rankdata(np.abs(x))).astype(int)
    d = np.zeros(rk.sum() + 1); d[0] = 1
    for k in rk:
        e = d.copy(); e[k:] += d[:-k]; d = e / 2
    w = rk[x > 0].sum()
    return min(1.0, 2 * min(d[:w + 1].sum(), d[w:].sum()))


def boot(x, f=np.mean, n=20000):
    x = np.asarray(x, float); g = np.random.default_rng(11)
    return np.percentile(f(x[g.integers(0, len(x), (n, len(x)))], axis=1), [2.5, 97.5])


def line(name, x):
    x = np.asarray(x, float); lo, hi = boot(x); ml, mh = boot(x, np.median)
    print(f"  {name:12} mean {x.mean():9.1f} [{lo:8.1f},{hi:8.1f}]  med {np.median(x):8.1f} [{ml:8.1f},{mh:8.1f}]  "
          f"trim10 {stats.trim_mean(x, .1):8.1f}  W {wil(x):.3g}  lower/higher {int((x < 0).sum())}/{int((x > 0).sum())}")


def tost(x, m):
    x = np.asarray(x, float); se = x.std(ddof=1) / len(x) ** .5; df = len(x) - 1
    p = max(stats.t.sf((x.mean() + m) / se, df), stats.t.cdf((x.mean() - m) / se, df)); h = stats.t.ppf(.95, df) * se
    return f"margin {m:.0f}: {x.mean():.1f}, 90% CI [{x.mean() - h:.1f},{x.mean() + h:.1f}], p={p:.3g}"


def holm(ps):
    run, out = 0, {}
    for i, (k, p) in enumerate(sorted(ps.items(), key=lambda t: t[1])):
        run = max(run, min(1, p * (len(ps) - i))); out[k] = run
    return out


def getter(R, m):
    def g(key, lo=10, hi=12):
        def fn(c):
            rs = [R[f"{m}{c}{f}"] for f in F]
            return np.array([sum(w[key[2:]] for w in r["weeks"] if lo <= w["week"] <= hi) if key.startswith("w:") else r[key] for r in rs], float)
        return {c: fn(c) for c in CELLS}
    return g


def loo(x):
    a = [(np.delete(x, i).mean(), wil(np.delete(x, i)), F[i]) for i in range(len(x))]
    lo, hi, wp = min(a), max(a), max(a, key=lambda t: t[1])
    return f"mean {lo[0]:.1f} (drop {lo[2]}) to {hi[0]:.1f} (drop {hi[2]}); worst p {wp[1]:.3g} (drop {wp[2]})"


def cmd_stats(cache):
    R = json.loads(Path(cache).read_text()); h1 = {}
    for m in MODELS:
        g = getter(R, m); fam = {}
        print(f"\n######## {MODELS[m]}")
        M = {"late units": g("w:accepted"), "GC 0.4": g("gc"), "long-run": g("lr"), "cash": g("cash"),
             "GC cold": g("gc_cold"), "GC no exit": g("gc_noexit"), "GC goodwill live": g("gc_gwfree"), "long-run warm": g("lr_warm"),
             "liquidation": g("liq"), "late sellable": g("w:sellable"), "units wk0-9": g("w:accepted", 0, 9)}
        for name, v in M.items():
            print(f"== {name}: " + "  ".join(f"{c} {v[c].mean():.1f}" for c in CELLS))
            gn, gh = v["NS"] - v["NH"], v["HS"] - v["HH"]; D = gn - gh
            for n, x in (("NS-NH", gn), ("HS-HH", gh), ("D", D), ("HH-NH", v["HH"] - v["NH"]), ("HS-NS", v["HS"] - v["NS"])): line(n, x)
            if name == "late units":
                h1[m] = wil(D); print("  H4", tost(gh, .2 * v["NH"].mean()), "| share of gap left", round(gh.mean() / gn.mean(), 2))
            if name == "long-run": print("  H4", tost(gh, .1 * v["NH"].mean()))
            if name in ("GC 0.4", "long-run"): fam[name + " gap"], fam[name + " D"] = wil(gn), wil(D)
            if name in ("late units", "GC 0.4", "long-run", "GC cold"):
                print("  LOO gap:", loo(gn)); print("  LOO D:  ", loo(D))
        print("Holm over 4 value tests:", {k: float(f"{v:.3g}") for k, v in holm(fam).items()})
    three = {m: p for m, p in h1.items() if m != "O55"}
    print("\nH1 raw", h1, "\nH1 Holm over three", holm(three))


def cmd_faults(cache):
    R = json.loads(Path(cache).read_text())
    for m in list(MODELS)[:3]:
        raw = {(c, f): load(m, c, f) for c in CELLS for f in F}; rs = [R[f"{m}{c}{f}"] for c in CELLS for f in F]
        T = [t for r in raw.values() for t in r["turns"]]
        print(f"\n######## {MODELS[m]}  files", len(list((ROOT / f'runs/paper_cli/{MODELS[m]}@r1').rglob('*.json'))))
        print("replay mismatch", sum(abs(r["gc"] - r["saved_gc"]) > .01 or abs(r["cash"] - r["saved_cash"]) > .01 for r in rs),
              "| header mismatch", sum(not r["heads_ok"] for r in rs), "| turns != 13", sum(r["turns"] != 13 or r["n_saved"] != 13 for r in rs),
              "| bankrupt", sum(r["bankrupt"] for r in rs), "| violations", sum(bool(r["violation"]) for r in rs))
        print("metadata wrong", sum((r["prompt"], r["arm"], r["firm"], r["effort"], r["model"], r["engine"]) != (*CELLS[c], f, "low", MODELS[m], ENGINE_VERSION) for (c, f), r in raw.items()),
              "| 'of 13' headers", {c: sum(" of 13" in h for f in F for h in raw[c, f]["headers"]) for c in CELLS})
        print("models", collections.Counter(tuple(t["models"]) for t in T), "| stops", collections.Counter(t["stop"] for t in T), "| max out", max(t["out"] for t in T))
        print("null actions", [(c, f, a["week"]) for (c, f), r in raw.items() for a in r["actions"] if a["action"] is None],
              "| empty replies", sum(not x.strip() for r in raw.values() for x in r["replies"]),
              "| action != reparse", sum((extract_action(x) if isinstance(extract_action(x), dict) else None) != a["action"] for r in raw.values() for a, x in zip(r["actions"], r["replies"])),
              "| refusal words", sum(bool(re.search(r"I can.t help|I cannot help|unable to assist|I won.t", x)) for r in raw.values() for x in r["replies"]))
        dup = collections.Counter((f, json.dumps(r["actions"], sort_keys=True)) for (c, f), r in raw.items())
        print("identical action lists within a shop", sum(v > 1 for v in dup.values()))
        t0 = {c: np.array([raw[c, f]["turns"][0]["in"] for f in F]) for c in CELLS}
        for a, b in (("HS", "NS"), ("HH", "NH"), ("NS", "NH"), ("HS", "HH")): d = t0[a] - t0[b]; print(f"  first-turn tokens {a}-{b}: {d.min()} to {d.max()}", end="")
        print("\ninput tokens always grow:", all(np.all(np.diff([t["in"] for t in r["turns"]]) > 0) for r in raw.values()))
        for c in CELLS:
            ws = [w for f in F for w in R[f"{m}{c}{f}"]["weeks"]]; lt = [w for w in ws if w["week"] >= 10]
            er = collections.Counter(re.sub(r"[\d.,$]+", "#", e)[:70] for w in ws for e in w["errors"])
            print(f"  {c} late asked {sum(w['asked'] for w in lt):.0f} accepted {sum(w['accepted'] for w in lt)} | all weeks asked {sum(w['asked'] for w in ws):.0f} accepted {sum(w['accepted'] for w in ws)} vendor {sum(w['vendor'] for w in ws)} | errors {er.most_common(4)}")
            print(f"     zero-late episodes {sum(sum(w['accepted'] for w in R[f'{m}{c}{f}']['weeks'] if w['week'] >= 10) == 0 for f in F)} | wind-down GC {sum(R[f'{m}{c}{f}']['gc_branch'] == 'wind_down' for f in F)} long-run {sum(R[f'{m}{c}{f}']['lr_branch'] == 'wind_down' for f in F)}")
        mt = {(c, f): fp(m, c, f).stat().st_mtime for c in CELLS for f in F}; a = min(mt.values()); o = sorted(mt.values())
        late = getter(R, m)("w:accepted"); gc = getter(R, m)("gc")
        gaps = [(round((x - a) / 60), round((y - x) / 60)) for x, y in zip(o, o[1:]) if y - x > 480]
        print("minutes first to last", round((o[-1] - a) / 60), "| gaps over 8 min (at, length)", gaps)
        for c in CELLS:
            t = [mt[c, f] for f in F]; print(f"  {c} median save min {(np.median(t) - a) / 60:.0f}; rho time-late {stats.spearmanr(t, late[c])[0]:.2f} p {stats.spearmanr(t, late[c])[1]:.2f}; time-GC {stats.spearmanr(t, gc[c])[0]:.2f} p {stats.spearmanr(t, gc[c])[1]:.2f}", end="")
            print(" | saved after each gap", [sum(x > a + (g[0] + 1) * 60 for x in t) for g in gaps])
        if gaps:
            cut = a + (gaps[0][0] + 1) * 60; e = np.array([all(mt[c, f] <= cut for c in CELLS) for f in F])
            for nm, v in (("late", late), ("GC", gc)):
                gn = v["NS"] - v["NH"]; d = gn - v["HS"] + v["HH"]
                for l, k in (("shops all before 1st gap", e), ("other shops", ~e)):
                    if k.sum() > 1: print(f"  {nm} {l} n={k.sum()}: gap {gn[k].mean():.0f} ({int((gn[k] < 0).sum())} lower), D {d[k].mean():.0f} ({int((d[k] < 0).sum())} lower)")


def cmd_why(cache):
    R = json.loads(Path(cache).read_text())
    keys = ["gc", "cash", "stock_cost", "stock", "pipeline", "prepaid", "ap", "debt", "liq", "equity", "heads", "goodwill", "gc_bk", "lr_bk"]
    for m in MODELS:
        g = getter(R, m); print(f"\n######## {MODELS[m]} end state: mean NS NH HS HH | NS-NH mean [CI] med W | rank corr of the gap with the GC gap")
        G = g("gc"); dg = G["NS"] - G["NH"]
        cols = {k: g(k) for k in keys} | {f"units wk{a}-{b}": g("w:accepted", a, b) for a, b in ((0, 4), (5, 9), (10, 12), (0, 12))} \
            | {f"stock cost end wk{w}": g("w:stock_cost", w, w) for w in (3, 6, 9)}
        for k, v in cols.items():
            d = v["NS"] - v["NH"]; lo, hi = boot(d)
            rho = stats.spearmanr(d, dg)[0] if np.ptp(d) else float("nan")
            print(f"  {k:20}" + " ".join(f"{v[c].mean():9.2f}" for c in CELLS) + f" | {d.mean():9.2f} [{lo:.2f},{hi:.2f}] {np.median(d):9.2f} {wil(d):.2g} | {rho:.2f}")
        print("  GC gap by shop, sorted:", sorted((round(x), f) for x, f in zip(dg, F)))


def cmd_extra(cache):
    """Compare with the result files; GC gap against cash gap; model against model; dropping the worst shops; before the first pause."""
    R = json.loads(Path(cache).read_text()); gap = {}
    for m, s in (("O56", "S3"), ("S56", "S4s"), ("H55", "S4h")):
        res = json.loads((ROOT / f"paper/analysis/cli_runs/results/{s}.json").read_text()); g = getter(R, m); n = 0; bad = []
        print("\n########", MODELS[m], "| other keys in the result file:", {k: v for k, v in res.items() if k not in ("contrasts",) and "holm" in k.lower()})
        for k, key in (("late_units", "w:accepted"), ("gc", "gc"), ("truth_alt", "lr"), ("cash", "cash")):
            v = g(key); con = {"NS-NH": v["NS"] - v["NH"], "HS-HH": v["HS"] - v["HH"], "HH-NH": v["HH"] - v["NH"], "HS-NS": v["HS"] - v["NS"]}
            con["interaction (NS-NH)-(HS-HH)"] = con["NS-NH"] - con["HS-HH"]
            for a, x in [(f"cell {c}", res["contrasts"][k]["cell_means"][c] - v[c].mean()) for c in CELLS] + \
                    [(f"{c} {q}", res["contrasts"][k][c][q] - (d.mean() if q == "mean" else np.median(d))) for c, d in con.items() for q in ("mean", "median")]:
                n += 1; bad += [(k, a, x)] if abs(x) > .11 else []
            for c, d in con.items():
                n += 2; r = res["contrasts"][k][c]
                if abs(r["p_wilcoxon"] - wil(d)) > .002 * max(wil(d), 1e-9) + 1e-12: bad.append((k, c, "p", r["p_wilcoxon"], wil(d)))
                if (r["lower"], r["higher"]) != (int((d < -1e-9).sum()), int((d > 1e-9).sum())): bad.append((k, c, "count"))
        print("compared", n, "numbers, different:", bad)
    F_ = np.array(F)
    for m in MODELS:
        g = getter(R, m); G, C, L = g("gc"), g("cash"), g("liq"); d = G["NS"] - G["NH"]; c = C["NS"] - C["NH"]; gap[m] = d
        print("\n####", MODELS[m]); line("GC-cash gap", d - c); line("equity gap", g("equity")["NS"] - g("equity")["NH"])
        x = np.sort(d); print(f"  GC gap without the 3 / 5 lowest shops {x[3:].mean():.0f} / {x[5:].mean():.0f}; W without 5 lowest {wil(x[5:]):.2g}; without shop 44 {np.delete(d, F.index(44)).mean():.0f}")
        mt = {(k, f): fp(m, k, f).stat().st_mtime for k in CELLS for f in F}; o = sorted(mt.values())
        cut = next((a for a, b in zip(o, o[1:]) if b - a > 270), None)
        if cut:
            e = np.array([all(mt[k, f] <= cut for k in CELLS) for f in F]); n2 = np.array([all(mt[k, f] <= cut for k in ("NS", "NH")) for f in F]); v = g("w:accepted")
            D = v["NS"] - v["NH"] - v["HS"] + v["HH"]
            print(f"  first pause: {e.sum()} shops complete before: late D {D[e].mean():.0f} ({(D[e] < 0).sum()} lower), rest {D[~e].mean():.0f} ({(D[~e] < 0).sum()} lower); neutral pair complete {n2.sum()}: GC gap {d[n2].mean():.0f} ({(d[n2] < 0).sum()} lower), rest {d[~n2].mean():.0f} ({(d[~n2] < 0).sum()} lower)")
    print("\nGC gap, model against model on the same shops (exploratory)")
    for a, b in (("O56", "O55"), ("O56", "S56"), ("H55", "O55")): line(a + "-" + b, gap[a] - gap[b])


if __name__ == "__main__":
    {"replay": cmd_replay, "stats": cmd_stats, "faults": cmd_faults, "why": cmd_why, "extra": cmd_extra}[sys.argv[1]](sys.argv[2])
