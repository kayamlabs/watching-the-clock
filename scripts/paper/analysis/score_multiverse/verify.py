"""Independent check of the score multiverse. Own replay and rollout loop, own random streams ("vfy"), no import from
the track's scripts. Uses only the engine, the shipped scripted operators and the saved episodes. No model is called.
  PYTHONPATH=src:scripts paper/.venv/bin/python paper/analysis/score_multiverse/verify.py replay OUTDIR
  ... verify.py grid OUTDIR SHARD NSHARDS M [group]      rollouts (M per successor), one pickle per episode
  ... verify.py stats OUTDIR                             tables
"""
import itertools, json, pickle, statistics as st, sys, time
from pathlib import Path
import numpy as np
from going_concern import GoingConcernEnv
from going_concern.actions import parse_action
from going_concern.observe import observe
from going_concern.operators import ReferenceOperator
from going_concern.rewards import (ENSEMBLE_SPECS, bankruptcy_value, cash_reward, going_concern, liquidation_mark,
                                   market_anchor, wind_down_value)
import claude_runs as cr
from truth_alt import SteadyOperator, truth_alt

BASE = Path("runs/claude_2026-12-20")
OPS = ["balanced", "lean", "cautious", "growth", "steady"]
TAKE = {"cold": None, "rush0": 0.0, "rush20": 0.2, "rush50": 0.5, "rush100": 1.0}
WEEKS = [4, 13, 26, 52]
GROUPS = {"opus": "claude-opus-5-5@neutral", "twin": "claude-opus-5-5@neutral@uci", "fable": "claude-fable-5-2@neutral",
          "sonnet": "claude-sonnet-5-5@neutral", "opus_fix": "claude-opus-5-5@handover",
          "twin_fix": "claude-opus-5-5@handover@uci", "fable_fix": "claude-fable-5-2@handover", "cash": "claude-opus-5-5@cash"}


def episodes(group=None):
    for g, tag in GROUPS.items():
        if group and g not in group.split(","):
            continue
        for p in sorted((BASE / tag).glob("*_*.json")):
            yield g, p


def end_state(p):
    r = json.loads(p.read_text())
    env = GoingConcernEnv()
    env.reset(config=cr.shop(r["shops"], r["firm"]))
    for a in r["actions"]:
        if env.done:
            break
        env.step(a["action"] or {})
    return r, env.sim


def roll(sim, opname, prem, frozen, seed):
    """One 52-week continuation; discount-free value and elapsed weeks at each length in WEEKS."""
    c = sim.clone(); c.reseed("vfy", sim.week, seed); c.done = False
    t0 = c.week; c.horizon = t0 + 52; c.goodwill_frozen = frozen
    op = SteadyOperator() if opname == "steady" else ReferenceOperator(name=opname, **ENSEMBLE_SPECS[opname])
    if opname != "steady":
        op.anchor = market_anchor(c)
    out, k = {}, 0
    while not c.done:
        o = observe(c)
        act = op.act(o, {s: v / 100 for s, v in c.ref_price.items()}) if opname == "steady" else op.act(o)
        if k == 0 and prem is not None:
            f = {s: op._forecast(s)[0] for s in op.hist} if opname == "steady" else dict(op.forecast)
            c.schedule_rush(f, prem, 1.1)
        c.step(parse_action(act)); k += 1
        if not c.bankrupt and (c.week - t0) in WEEKS:
            out[c.week - t0] = (liquidation_mark(c) / 100, c.week - t0)
    if c.bankrupt:
        for w in WEEKS:
            out.setdefault(w, (bankruptcy_value(c) / 100, c.week - t0))
    return [out[w] for w in WEEKS]


def grid(out, shard, n, m, group):
    todo = [x for i, x in enumerate(episodes(group)) if i % n == shard]
    for g, p in todo:
        f = out / f"{g}_{p.stem}.pkl"
        if f.exists():
            continue
        t = time.time()
        r, sim = end_state(p)
        d = {"group": g, "arm": r["arm"], "firm": r["firm"], "bankrupt": sim.bankrupt, "wind": wind_down_value(sim) / 100}
        if sim.bankrupt:
            d["bv"] = bankruptcy_value(sim) / 100
        else:
            v = np.zeros((len(OPS), len(TAKE), 2, m, 4, 2))
            for (i, o), (j, k), fz in itertools.product(enumerate(OPS), enumerate(TAKE), (0, 1)):
                for s in range(m):
                    v[i, j, fz, s] = roll(sim, o, TAKE[k], bool(fz), s)
            d["v"] = v
        f.write_bytes(pickle.dumps(d))
        print(g, p.stem, round(time.time() - t, 1), flush=True)


PAIR = {"opus": ("opus", "seen", "opus", "hidden"), "twin": ("twin", "seen", "twin", "hidden"),
        "fable": ("fable", "seen", "fable", "hidden"), "sonnet": ("sonnet", "seen", "sonnet", "hidden"),
        "opus_fix": ("opus_fix", "seen", "opus", "seen"), "twin_fix": ("twin_fix", "seen", "twin", "seen"),
        "fable_fix": ("fable_fix", "seen", "fable", "seen"), "opus_fix-hidden": ("opus_fix", "seen", "opus", "hidden")}


def spec_value(d, op, take, frozen, wk, exit_, apr):
    if d["bankrupt"]:
        return d["bv"]
    ks = [0, 1, 2, 3] if op == "ensemble" else [OPS.index(op)]
    x = np.concatenate([d["v"][k, list(TAKE).index(take), int(frozen), :, WEEKS.index(wk)] for k in ks])
    v = float(np.mean(x[:, 0] / (1 + apr) ** (x[:, 1] / 52)))
    return max(v, d["wind"]) if exit_ else v


def ci(g, rng, n=4000):
    g = np.asarray(g); m = np.median(g[rng.integers(0, len(g), (n, len(g)))], axis=1)
    return [round(float(q)) for q in np.percentile(m, [2.5, 97.5])]


def stats(out):
    D = {}
    for f in out.glob("*.pkl"):
        d = pickle.loads(f.read_bytes()); D[d["group"], d["arm"], d["firm"]] = d
    specs = list(itertools.product(OPS + ["ensemble"], TAKE, (True, False), WEEKS, (True, False), (0., .1, .25)))
    V = {k: np.array([spec_value(d, *s) for s in specs]) for k, d in D.items()}
    in_grid = np.array([s[1] != "rush0" for s in specs])
    gc = specs.index(("ensemble", "rush20", True, 13, True, .1)); lr = specs.index(("steady", "cold", False, 52, True, .1))
    g0 = specs.index(("ensemble", "rush0", True, 13, True, .1))
    cl = np.array([s[1] == "cold" and not s[2] for s in specs])
    rng = np.random.default_rng(99)
    for c, (a, aa, b, ba) in PAIR.items():
        F = sorted(k[2] for k in V if k[:2] == (a, aa) and (b, ba, k[2]) in V)
        if not F:
            continue
        A, Bv = np.array([V[a, aa, i] for i in F]), np.array([V[b, ba, i] for i in F])
        G = A - Bv; med = np.median(G, 0); pct = np.median(G / np.abs(Bv), 0) * 100
        bi = rng.integers(0, len(F), (2000, len(F)))
        bm = np.array([np.median(G[x], axis=0) for x in bi]); lo, hi = np.percentile(bm, [2.5, 97.5], axis=0)
        print(f"== {c} n={len(F)}")
        for nm, i in (("GC", gc), ("LR", lr), ("rush0", g0)):
            print(f"  {nm:6s} med {med[i]:8.0f} [{lo[i]:.0f}, {hi[i]:.0f}] lower {(G[:, i] < 0).sum()} pct {pct[i]:.1f}")
        for nm, z in (("grid1152", in_grid), ("rush0 only", ~in_grid)):
            print(f"  {nm}: n {z.sum()} med {np.median(med[z]):.0f} range [{med[z].min():.0f}, {med[z].max():.0f}] neg {np.mean(med[z] < 0):.3f} "
                  f"CI<0 {np.mean(hi[z] < 0):.3f} CI>0 {np.mean(lo[z] > 0):.3f} higher>=2/3 {np.mean((G[:, z] > 0).sum(0) >= 2 * len(F) / 3):.3f} "
                  f"bigger than LR {np.mean(np.abs(med[z]) > abs(med[lr])):.3f}")
        print(f"  loss>=20%: cold+live {np.mean(pct[cl] <= -20):.2f}, other {np.mean(pct[in_grid & ~cl] <= -20):.2f}")
        Y = med[in_grid].reshape(6, 4, 2, 4, 2, 3); tot = Y.var()
        print("  drivers main/total:", " ".join(
            f"{n}:{Y.mean(axis=tuple(j for j in range(6) if j != k)).var() / tot:.2f}/{Y.var(axis=k).mean() / tot:.2f}"
            for k, n in enumerate(["succ", "take", "gw", "wk", "exit", "disc"])))
        fl = rng.choice([-1., 1.], (2000, len(F))); Z = G[:, in_grid]
        ob = abs(np.median(np.median(Z, 0))); nl = [abs(np.median(np.median(Z * f[:, None], 0))) for f in fl]
        print(f"  joint flip p {(1 + np.sum(np.array(nl) >= ob - 1e-9)) / 2001:.4f}  (smallest two-sided p possible at this n: {2 / 2 ** len(F):.4f})")


def rushcost(group):
    """Actual cost at list price of the takeover rush order, per shop: does premium x this explain the warm gap?"""
    R = {}
    for g, p in episodes(group):
        r, sim = end_state(p)
        if sim.bankrupt:
            R[g, r["arm"], r["firm"]] = 0.0; continue
        tot = []
        for o in ENSEMBLE_SPECS:
            c = sim.clone(); c.reseed("vfy", sim.week, 0); c.done = False; c.horizon = c.week + 1
            op = ReferenceOperator(name=o, **ENSEMBLE_SPECS[o]); op.anchor = market_anchor(c)
            act = op.act(observe(c)); c.schedule_rush(dict(op.forecast), 0.0, 1.1); c.step(parse_action(act))
            tot.append(sum(e["qty"] * e["unit_cost"] for e in c.events if e.get("kind", e.get("type")) == "rush_order") / 100)
        R[g, r["arm"], r["firm"]] = float(np.mean(tot))
    for g in group.split(","):
        F = [k[2] for k in R if k[0] == g and k[1] == "seen"]
        d = np.array([R[g, "seen", i] - R[g, "hidden", i] for i in F])
        print(g, "extra rush stock at list price, shown-hidden: median", round(np.median(d)), "mean", round(d.mean()),
              "| predicted gap from premium:", {q: round(-q * float(np.median(d))) for q in (.2, .5, 1.)})


if __name__ == "__main__":
    out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
    if sys.argv[1] == "replay":
        bad = 0; rows = []
        for g, p in episodes():
            r, sim = end_state(p)
            ok = abs(cash_reward(sim) - r["cash"]) < .01 and abs(going_concern(sim) - r["gc"]) < .01
            bad += not ok
            rows.append((g, r["arm"], r["firm"], r["gc"], truth_alt(sim, m=8), going_concern(sim, n=96), truth_alt(sim, m=24)))
        (out / "replay.json").write_text(json.dumps(rows))
        print(len(rows), "episodes; mismatches", bad)
    elif sys.argv[1] == "grid":
        grid(out, int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6] if len(sys.argv) > 6 else None)
    elif sys.argv[1] == "stats":
        stats(out)
    elif sys.argv[1] == "rushcost":
        rushcost(sys.argv[3])
    elif sys.argv[1] == "cachep":
        # exact sign-flip p on the track's own cached rollouts, all 24 and disjoint sets of 8: is p stable to rollout draw?
        H = Path("paper/analysis/score_multiverse/cache"); m = json.loads((H / "meta.json").read_text())
        X = np.concatenate([np.load(f)["X"] for f in sorted(H.glob("block_*.npz"))], axis=4).astype(float)
        ix = {(a["tag"], a["arm"], a["firm"]): i for i, a in enumerate(m)}
        w = np.array([a["wind"] for a in m]).reshape(-1, 1, 1, 1, 1)
        for sub, r in (("all24", slice(None)), ("0-7", slice(0, 8)), ("8-15", slice(8, 16)), ("16-23", slice(16, 24))):
            cells = []
            for apr in (0., .1, .25):
                c = (X[:, :, :, :, r, :, 0] / (1 + apr) ** (X[:, :, :, :, r, :, 2] / 52)).mean(4)
                c = np.concatenate([c, c[:, :4].mean(1, keepdims=True)], 1)
                cells += [np.maximum(c, w).reshape(len(m), -1), c.reshape(len(m), -1)]
            Vv = np.concatenate(cells, 1)
            for c in ("twin", "fable_fix", "twin_fix", "opus_fix-hidden", "fable", "opus", "opus_fix"):
                a, aa, b, ba = PAIR[c]; a, b = GROUPS[a], GROUPS[b]
                F = [k[2] for k in ix if k[:2] == (a, aa) and (b, ba, k[2]) in ix]
                G = np.array([Vv[ix[a, aa, i]] - Vv[ix[b, ba, i]] for i in F]); n = len(F)
                fl = np.array(list(itertools.product([-1., 1.], repeat=n))) if n <= 12 else np.random.default_rng(5).choice([-1., 1.], (3000, n))
                ob = abs(np.median(np.median(G, 0)))
                p = np.mean([abs(np.median(np.median(G * f[:, None], 0))) >= ob - 1e-9 for f in fl])
                md = np.median(G, 0)
                print(f"{sub:6s} {c:16s} n={n} specs={G.shape[1]} median {np.median(md):8.0f} range [{md.min():.0f}, {md.max():.0f}] neg {np.mean(md < 0):.3f} p={p:.4f}", flush=True)
