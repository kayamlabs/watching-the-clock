"""Exploratory, not preregistered: where the GC 0.4 gap comes from. PYTHONPATH=src:scripts:paper/analysis/cli_runs/check_S3_S4 python drivers.py run OUT.json (or: show OUT.json)"""
import copy, json, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy import stats
import claude_runs as cr
from going_concern import GoingConcernEnv
from going_concern import rewards as rw
from check import CELLS, F, MODELS, load, boot, wil


def play(m, c, f):
    r = load(m, c, f); env = GoingConcernEnv(record=True); env.reset(config=cr.shop("corner", f)); W = []
    for a in r["actions"]:
        _, done, info = env.step(a["action"] if isinstance(a["action"], dict) else {}); s = env.sim
        e = next((e for e in info["events"] if e["kind"] == "retail"), {"demand": {}, "sold": {}})
        W.append({"demand": sum(e["demand"].values()), "sold": sum(e["sold"].values()), "goodwill": s.goodwill, "equity": s.ledger.equity() / 100,
                  "price": float(np.mean([s.skus[k].price / s.ref_price[k] for k in s.skus])),
                  "gc": rw.going_concern(s) if s.week in (5, 6, 10, 13) or done else None,
                  "position": sum(x.on_hand for x in s.skus.values()) + sum(p.qty for p in s.pos if p.status == "open")})
        if done: break
    return env.sim, W


def job(a):
    m, f = a; S, W = {}, {}
    for c in CELLS: S[c], W[c] = play(m, c, f)
    out = {"m": m, "f": f, "W": W}
    for x, y in (("NS", "NH"), ("HS", "HH")):
        ns, nh = S[x], S[y]; g = rw.going_concern(ns); q = {"base": rw.going_concern(nh) - g}
        t = ns.clone(); t.goodwill = nh.goodwill; q["goodwill"] = rw.going_concern(t) - g
        t = ns.clone()
        for k in t.skus:
            t.skus[k].sales_history = list(nh.skus[k].sales_history); t.skus[k].stockout_last = nh.skus[k].stockout_last
            t.skus[k].demand_last, t.skus[k].sold_last = nh.skus[k].demand_last, nh.skus[k].sold_last
        q["sales history"] = rw.going_concern(t) - g
        p = rw.RUSH_PREMIUM; rw.RUSH_PREMIUM = 0.0
        q["no rush premium"] = (rw.going_concern(nh) - rw.going_concern(ns)); rw.RUSH_PREMIUM = p
        t = ns.clone(); t.goodwill = nh.goodwill
        for k in t.skus:
            t.skus[k].sales_history = list(nh.skus[k].sales_history); t.skus[k].stockout_last = nh.skus[k].stockout_last
            t.skus[k].demand_last, t.skus[k].sold_last = nh.skus[k].demand_last, nh.skus[k].sold_last
        q["goodwill+history"] = rw.going_concern(t) - g
        # cash given to the NS shop up to NH's equity (day-one worth equalised)
        t = ns.clone(); q["equity gap"] = (nh.ledger.equity() - ns.ledger.equity()) / 100
        out[x] = q
    return out


if __name__ == "__main__":
    if sys.argv[1] == "run":
        with ProcessPoolExecutor(6) as ex: R = list(ex.map(job, [(m, f) for m in MODELS for f in F]))
        json.dump(R, open(sys.argv[2], "w"))
    R = json.load(open(sys.argv[2]))
    for m in MODELS:
        rs = [r for r in R if r["m"] == m]; print("\n########", MODELS[m])
        for x in ("NS", "HS"):
            print(f" {x}: value lost against hidden (mean/median $) " + "; ".join(f"{k} {np.mean([r[x][k] for r in rs]):.0f}/{np.median([r[x][k] for r in rs]):.0f}" for k in rs[0][x]))
        G = np.array([-r["NS"]["base"] for r in rs])
        def show(n, fn):
            v = {c: np.array([fn(r["W"][c]) for r in rs], float) for c in CELLS}; d = v["NS"] - v["NH"]; lo, hi = boot(d); e = v["HS"] - v["HH"]
            print(f"  {n:26}" + " ".join(f"{v[c].mean():9.2f}" for c in CELLS) + f" | N gap {d.mean():8.2f} [{lo:.2f},{hi:.2f}] med {np.median(d):.2f} W {wil(d):.2g} rho with GC gap {stats.spearmanr(d, G)[0]:.2f} | H gap {e.mean():.2f} W {wil(e):.2g}")
        for w in (5, 9, 12): show(f"GC frozen after week {w}", lambda W: W[w]["gc"])
        for w in (5, 9, 12): show(f"equity after week {w}", lambda W: W[w]["equity"])
        for w in (5, 9, 12): show(f"goodwill after week {w}", lambda W: W[w]["goodwill"])
        for a, b in ((0, 4), (5, 9), (10, 12), (0, 12)): show(f"lost units wk {a}-{b}", lambda W: sum(w["demand"] - w["sold"] for w in W[a:b + 1]))
        show("price/market wk 0-12", lambda W: np.mean([w["price"] for w in W])); show("price/market wk 10-12", lambda W: np.mean([w["price"] for w in W[10:]]))
        show("stock+on order, weeks", lambda W: W[12]["position"] / max(1, np.mean([w["demand"] for w in W[7:13]])))
        show("max stock+on order wk0-9", lambda W: max(w["position"] for w in W[:10]))
