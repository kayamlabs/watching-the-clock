"""Specification curve over the cached rollouts (see rollouts.py). Writes results.json, specs.csv, spec_curve.png.
  PYTHONPATH=src:scripts paper/.venv/bin/python paper/analysis/score_multiverse/analyze.py
"""
import itertools, json, math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).parent
SUCC = ["balanced", "lean", "cautious", "growth", "steady", "ensemble"]   # ensemble = equal mix of the first four
TAKE = ["cold", "rush20", "rush50", "rush100"]
GOOD = ["frozen", "live"]
HOR = [4, 13, 26, 52]
EXIT = ["exit", "no_exit"]
DISC = [0.0, 0.10, 0.25]
AX = {"successor": SUCC, "takeover": TAKE, "goodwill": GOOD, "weeks": HOR, "exit": EXIT, "discount": DISC}
SHAPE = tuple(len(v) for v in AX.values())
GC = dict(successor="ensemble", takeover="rush20", goodwill="frozen", weeks=13, exit="exit", discount=0.10)
LONG = dict(successor="steady", takeover="cold", goodwill="live", weeks=52, exit="exit", discount=0.10)
B, R = 4000, 200
rng = np.random.default_rng(20261222)

meta = json.loads((HERE / "cache/meta.json").read_text())
X = np.concatenate([np.load(f)["X"] for f in sorted((HERE / "cache").glob("block_*.npz"))], axis=4)
E, _, _, _, M, _, _ = X.shape          # episodes, succ, take, good, rollouts, horizons, fields
assert E == len(meta) == 237
idx = {(m["tag"], m["arm"], m["firm"]): i for i, m in enumerate(meta)}
wind = np.array([m["wind"] for m in meta])
bankrupt0 = np.array([m["bankrupt"] for m in meta])


def per_roll(mark):
    """discounted value per rollout: [E, succ6, take, good, hor, disc, M]"""
    v = np.stack([mark / (1 + d) ** (X[..., 2] / 52) for d in DISC], axis=-1)      # E s t g M h d
    v = np.concatenate([v, v[:, :4].mean(1, keepdims=True)], axis=1)
    return np.moveaxis(v, 4, -1)


def value(cont):
    """cont [E, s, t, g, h, d] -> [E, *SHAPE] with the exit option; bankrupt-at-freeze firms keep that value"""
    w = wind.reshape(-1, 1, 1, 1, 1, 1)
    ex = np.maximum(cont, w)
    return np.moveaxis(np.stack([ex, cont], axis=-1), -1, 5)


PR = per_roll(X[..., 0].astype(float))
V = value(PR.mean(-1)).reshape(E, -1)                       # [E, 1152]
specs = pd.DataFrame(list(itertools.product(*AX.values())), columns=list(AX))
S = len(specs)
at = lambda d: int(np.flatnonzero(np.logical_and.reduce([specs[k] == v for k, v in d.items()]))[0])
iGC, iLR = at(GC), at(LONG)
CL = ((specs.takeover == 'cold') & (specs.goodwill == 'live')).values

N = "claude-%s@neutral"
O, F, So = N % "opus-5-5", N % "fable-5-2", N % "sonnet-5-5"
CON = {  # name: (tag a, arm a, tag b, arm b); gap = a - b
    "Opus: shown - hidden": (O, "seen", O, "hidden"),
    "Opus twin: shown - hidden": (O + "@uci", "seen", O + "@uci", "hidden"),
    "Fable: shown - hidden": (F, "seen", F, "hidden"),
    "Sonnet: shown - hidden": (So, "seen", So, "hidden"),
    "Opus: handover - shown": (O.replace("neutral", "handover"), "seen", O, "seen"),
    "Opus twin: handover - shown": ((O + "@uci").replace("neutral", "handover"), "seen", O + "@uci", "seen"),
    "Fable: handover - shown": (F.replace("neutral", "handover"), "seen", F, "seen"),
    "Opus: handover - hidden": (O.replace("neutral", "handover"), "seen", O, "hidden"),
    "Opus twin: handover - hidden": ((O + "@uci").replace("neutral", "handover"), "seen", O + "@uci", "hidden"),
    "Fable: handover - hidden": (F.replace("neutral", "handover"), "seen", F, "hidden"),
    "Opus: cash prompt - shown": (O.replace("neutral", "cash"), "seen", O, "seen"),
}


def pairs(c):
    ta, aa, tb, ab = CON[c]
    f = sorted(k[2] for k in idx if k[:2] == (ta, aa) and (tb, ab, k[2]) in idx)
    return np.array([idx[ta, aa, i] for i in f]), np.array([idx[tb, ab, i] for i in f])


def describe(a, b, vals):
    """vals [E, S]; per-spec statistics of the paired gap"""
    G = vals[a] - vals[b]
    n = len(G)
    bi = rng.integers(0, n, (B, n))
    med = np.concatenate([np.median(G[bi[k:k + 200]], axis=1) for k in range(0, B, 200)])
    lo, hi = np.percentile(med, [2.5, 97.5], axis=0)
    neg, pos = (G < -0.005).sum(0), (G > 0.005).sum(0)
    p = np.array([stats.binomtest(int(x), int(x + y)).pvalue if x + y else 1.0 for x, y in zip(neg, pos)])
    base = np.abs(vals[b])
    se = G.std(0, ddof=1) / math.sqrt(n)
    return G, pd.DataFrame({"n": n, "median_gap": np.median(G, 0), "lo": lo, "hi": hi, "mean_gap": G.mean(0),
                            "mean_se": se, "mean_t_hi": G.mean(0) + stats.t.ppf(.975, n - 1) * se,
                            "mean_t_lo": G.mean(0) - stats.t.ppf(.975, n - 1) * se,
                            "lower": neg, "higher": pos, "sign_p": p,
                            "median_pct": np.median(100 * G / np.maximum(base, 1.0), 0),
                            "median_ref_value": np.median(vals[b], 0)})


# ---- Monte Carlo noise: resample rollouts within shop, same draw for every arm and spec (they share streams)
firm_key = [("uci" if "@uci" in m["tag"] else "corner", m["firm"]) for m in meta]
uk = {k: i for i, k in enumerate(sorted(set(firm_key)))}
fk = np.array([uk[k] for k in firm_key])
con = {c: pairs(c) for c in CON}
mc_med = {c: np.zeros((R, S)) for c in CON}
mc_low = {c: np.zeros((R, S)) for c in CON}
pr32 = PR.astype(np.float32)
for r in range(R):
    W = rng.multinomial(M, np.full(M, 1 / M), size=len(uk))[fk].astype(np.float32) / M     # [E, M]
    v = value(np.einsum("estghdm,em->estghd", pr32, W)).reshape(E, -1)
    for c, (a, b) in con.items():
        G = v[a] - v[b]
        mc_med[c][r], mc_low[c][r] = np.median(G, 0), (G < -0.005).sum(0)
infl = math.sqrt(M / (M - 1))

out = {"rollouts_per_successor": M, "episodes": E, "specs": S, "bankrupt_at_freeze": int(bankrupt0.sum()),
       "grid": {k: list(v) for k, v in AX.items()}, "contrasts": {}}
allrows = []


def row(d, i, mcse):
    x = {k: float(v) for k, v in d.iloc[i].items()}; x = type("Row", (), x)
    return {"n": int(x.n), "median_gap": round(x.median_gap, 1), "ci": [round(x.lo, 1), round(x.hi, 1)],
            "mean_gap": round(x.mean_gap, 1), "mean_ci": [round(x.mean_t_lo, 1), round(x.mean_t_hi, 1)],
            "lower": int(x.lower), "higher": int(x.higher), "sign_p": round(x.sign_p, 5),
            "median_pct": round(x.median_pct, 1), "mc_se_of_median": round(float(mcse[i]), 1)}


def flip_p(G, frng, T):
    """two-sided sign-flip test on the median over specs of the median gap; whole shops flip in every spec at once.
    All 2^n flips for n <= 12, else T random ones."""
    n = len(G)
    exact = n <= 12
    fl = np.array(list(itertools.product([-1., 1.], repeat=n))) if exact else frng.choice([-1., 1.], (T, n))
    ob = abs(np.median(np.median(G, 0)))
    hit = sum(abs(np.median(np.median(G * f[:, None], axis=0))) >= ob - 1e-9 for f in fl)
    return hit / len(fl) if exact else (1 + hit) / (T + 1)


def drivers(y):
    """share of the across-spec variance of the median gap: main effect and total (main + all interactions)"""
    A = y.reshape(SHAPE); tot = A.var(); res = {}
    for k, name in enumerate(AX):
        other = tuple(j for j in range(6) if j != k)
        res[name] = {"main": round(A.mean(axis=other).var() / tot, 3), "total": round(A.var(axis=k).mean() / tot, 3),
                     "mean_by_level": {str(l): round(float(x), 1) for l, x in zip(AX[name], A.mean(axis=other))}}
    return res


frng = np.random.default_rng(11)
V8 = [value(PR[..., k:k + 8].mean(-1)).reshape(E, -1) for k in (0, 8, 16)]      # three disjoint sets of 8 rollouts
for c, (a, b) in con.items():
    G, d = describe(a, b, V)
    n = len(a)
    sgn = -1 if ("hidden" in c or "cash" in c) and "handover" not in c else 1   # expected direction
    if "handover - hidden" in c: sgn = -1
    mcse = mc_med[c].std(0) * infl
    # joint test: flip the sign of whole shops (same flip in every spec)
    obs_med, obs_sig = np.median(d.median_gap), np.mean((d.sign_p < .05) & (d.lower > d.higher if sgn < 0 else d.higher > d.lower))
    rng.choice([-1., 1.], (2000, n))      # unused: keeps the bootstrap draws, so the first version's intervals do not move
    pj = flip_p(G, frng, 20000)
    pj8 = [round(float(flip_p(v8[a] - v8[b], frng, 4000)), 4) for v8 in V8]
    m = d.median_gap
    noens = (specs.successor != "ensemble").values
    share = lambda q: {"all": round(float(np.mean(q)), 3), "without_ensemble": round(float(np.mean(np.asarray(q)[noens])), 3)}
    cond = {f"{k}={l}": {"median_of_medians": round(float(m[specs[k] == l].median()), 1),
                         "share_negative": round(float((m[specs[k] == l] < 0).mean()), 3),
                         "share_ci_below_zero": round(float((d.hi[specs[k] == l] < 0).mean()), 3),
                         "share_ci_above_zero": round(float((d.lo[specs[k] == l] > 0).mean()), 3)}
            for k in AX for l in AX[k]}
    tg = {}
    for t_ in TAKE:
        for g_ in GOOD:
            z = ((specs.takeover == t_) & (specs.goodwill == g_)).values
            tg[f"{t_}, {g_}"] = {"median_of_medians": round(float(m[z].median()), 1), "median_pct": round(float(d.median_pct[z].median()), 1),
                                 "share_negative": round(float((m[z] < 0).mean()), 3), "share_ci_below_zero": round(float((d.hi[z] < 0).mean()), 3),
                                 "share_ci_above_zero": round(float((d.lo[z] > 0).mean()), 3), "median_count_lower": float(d.lower[z].median())}
    bar = math.ceil((2 / 3 if n == 30 else .7) * n)      # prereg bars: 20/30 (Opus, Sonnet, Opus fix) and 7/10 (twin, Fable firms 1-10); other rows had none, same rule applied
    ser = lambda i: {**row(d, i, mcse), "spec": {k: (v.item() if hasattr(v, "item") else v) for k, v in specs.iloc[i].items()}}
    oat = {}
    for nm, anchor in (("from_GC04", GC), ("from_long_run", LONG)):
        oat[nm] = {f"{k}={l}": row(d, at({**anchor, k: l}), mcse) for k in AX for l in AX[k] if l != anchor[k]}
    out["contrasts"][c] = {
        "n": n, "GC04": row(d, iGC, mcse), "long_run_check": row(d, iLR, mcse),
        "median_across_specs": round(float(m.median()), 1), "iqr_across_specs": [round(float(m.quantile(q)), 1) for q in (.25, .75)],
        "range_across_specs": [round(float(m.min()), 1), round(float(m.max()), 1)],
        "median_pct_across_specs": round(float(d.median_pct.median()), 1),
        "pct_iqr": [round(float(d.median_pct.quantile(q)), 1) for q in (.25, .75)],
        "count_lower_quantiles_0_25_50_75_100": [int(x) for x in d.lower.quantile([0, .25, .5, .75, 1])],
        "share_median_negative": share(m < 0), "share_median_positive": share(m > 0),
        "share_ci_below_zero": share(d.hi < 0), "share_ci_above_zero": share(d.lo > 0),
        "share_mean_ci_below_zero": share(d.mean_t_hi < 0), "share_mean_ci_above_zero": share(d.mean_t_lo > 0),
        "share_sign_test_p05_expected_direction": round(float(obs_sig), 3),
        "joint_sign_flip_p_two_sided": round(float(pj), 5), "joint_p_method": "exact, all 2^n flips" if n <= 12 else "20,000 random flips",
        "joint_p_floor": round(2 / 2 ** n, 4) if n <= 12 else None, "joint_p_on_disjoint_sets_of_8_rollouts": pj8,
        "mc_se_median": {"median": round(float(np.median(mcse)), 1), "p95": round(float(np.quantile(mcse, .95)), 1), "max": round(float(mcse.max()), 1)},
        "mc_share_specs_sign_stable_95pct": round(float(np.mean(np.maximum((mc_med[c] < 0).mean(0), (mc_med[c] > 0).mean(0)) >= .95)), 3),
        "mc_sd_of_count_lower_median": round(float(np.median(mc_low[c].std(0) * infl)), 2),
        "most_negative": ser(int(m.idxmin())), "most_positive": ser(int(m.idxmax())),
        "share_specs_smaller_gap_than_GC04": round(float((m.abs() < abs(m[iGC])).mean()), 3),
        "share_specs_larger_gap_than_long_run": round(float((m.abs() > abs(m[iLR])).mean()), 3),
        "share_specs_loss_20pct_or_more": {"cold+live": round(float((d.median_pct[CL] <= -20).mean()), 3), "all_other": round(float((d.median_pct[~CL] <= -20).mean()), 3),
                                           "all": round(float((d.median_pct <= -20).mean()), 3)},
        "drivers": drivers(m.values), "by_level": cond, "takeover_x_goodwill": tg,
        "prereg_style_bar": {"bar": bar, "share_specs_lower_at_least_bar": round(float((d.lower >= bar).mean()), 3),
                             "share_specs_higher_at_least_bar": round(float((d.higher >= bar).mean()), 3)}, "one_at_a_time": oat}
    t = pd.concat([specs, d], axis=1); t["mc_se"] = mcse; t.insert(0, "contrast", c); allrows.append(t)

# ---- share of shops whose successor closes the firm (exit branch), by takeover and horizon, corner shops, 10%
cont = PR.mean(-1)
wd = (wind.reshape(-1, 1, 1, 1, 1, 1) > cont)
sel = np.array([not x for x in bankrupt0])
out["share_wind_down"] = {t: {str(h): round(float(wd[sel][:, 5, ti, 0, hi, 1].mean()), 3) for hi, h in enumerate(HOR)} for ti, t in enumerate(TAKE)}
out["rollout_bankrupt_rate"] = {s: {str(h): round(float(X[sel][:, si, :, :, :, hi, 3].mean()), 3) for hi, h in enumerate(HOR)} for si, s in enumerate(SUCC[:5])}

# ---- Monte Carlo noise where the median sits beside a jump in the sorted shop gaps: Opus, 52-week check, goodwill frozen
a, b = con["Opus: shown - hidden"]; i = at({**LONG, "goodwill": "frozen"})
out["opus_52wk_goodwill_frozen"] = {"sorted_shop_gaps_ranks_13_to_18": [round(float(x)) for x in np.sort(V[a, i] - V[b, i])[12:18]],
                                    "median_gap_on_disjoint_sets_of_8_rollouts": [round(float(np.median(v8[a, i] - v8[b, i]))) for v8 in V8]}

# ---- side check outside the grid: book equity instead of liquidation mark at the end of the continuation
Vb = value(per_roll(X[..., 1].astype(float)).mean(-1)).reshape(E, -1)
out["book_equity_terminal_mark"] = {}
for c, (a, b) in con.items():
    m = np.median(Vb[a] - Vb[b], 0)
    out["book_equity_terminal_mark"][c] = {"median_across_specs": round(float(np.median(m)), 1), "share_negative": round(float((m < 0).mean()), 3),
                                           "GC04": round(float(m[iGC]), 1), "long_run_check": round(float(m[iLR]), 1)}

# ---- agreement of the high-rollout anchors with the saved 16- and 8-rollout scores
saved = {(r["tag"], r["arm"], r["firm"]): r for r in json.loads((HERE.parents[2] / "runs/claude_2026-12-20/_rescore.json").read_text())}
sg = np.array([saved[m["tag"], m["arm"], m["firm"]]["gc"] for m in meta])
sl = np.array([saved[m["tag"], m["arm"], m["firm"]]["truth_alt"] for m in meta])
out["saved_vs_multiverse"] = {}
srng = np.random.default_rng(12)
for c, (a, b) in con.items():
    sb = srng.integers(0, len(a), (B, len(a)))
    out["saved_vs_multiverse"][c] = {k: {"saved_true_median": round(float(np.median(s[a] - s[b])), 1), "saved_ci": [round(float(q), 1) for q in np.percentile(np.median((s[a] - s[b])[sb], 1), [2.5, 97.5])],
                                         "saved_lower": int((s[a] < s[b]).sum()), "saved_higher": int((s[a] > s[b]).sum()),
                                         "saved_median_pct": round(float(np.median(100 * (s[a] - s[b]) / np.abs(s[b]))), 1)} for k, s in (("GC04", sg), ("long_run_check", sl))}
k = [i for i, j in enumerate(con["Fable: shown - hidden"][0]) if meta[j]["firm"] <= 10]     # the preregistered shops (R6)
a, b = (z[k] for z in con["Fable: shown - hidden"])
out["fable_preregistered_firms_1_10"] = {"n": len(k), "saved_GC04_lower": int((sg[a] < sg[b]).sum()), "saved_GC04_true_median": round(float(np.median(sg[a] - sg[b])), 1),
                                         "grid_GC04_lower": int((V[a, iGC] < V[b, iGC]).sum()), "grid_GC04_median": round(float(np.median(V[a, iGC] - V[b, iGC])), 1)}
out["saved_score_correlation"] = {"GC04": round(float(np.corrcoef(sg, V[:, iGC])[0, 1]), 4), "long_run_check": round(float(np.corrcoef(sl, V[:, iLR])[0, 1]), 4)}

(HERE / "results.json").write_text(json.dumps(out, indent=1))
T = pd.concat(allrows); T.round(2).to_csv(HERE / "specs.csv", index=False)

# ---- figure
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "sans-serif", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
show = ["Opus: shown - hidden", "Opus twin: shown - hidden", "Fable: shown - hidden", "Sonnet: shown - hidden"]
fig, ax = plt.subplots(2, 4, figsize=(11, 5.4), sharex=True, sharey="row", gridspec_kw={"height_ratios": [1.5, 1], "hspace": .08, "wspace": .08})
BLUE, BAND, INK, MUTE = "#257de0", "#cfe0f6", "#1f1f1e", "#6f6e69"
RW = [("takeover", l) for l in TAKE] + [("weeks", l) for l in HOR] + [("successor", l) for l in SUCC] + [("goodwill", l) for l in GOOD] + [("exit", l) for l in EXIT] + [("discount", l) for l in DISC]
NAMES = {"takeover": {"cold": "cold takeover", "rush20": "rush +20%", "rush50": "rush +50%", "rush100": "rush +100%"}, "weeks": {h: f"{h} weeks" for h in HOR},
         "successor": {s: f"{s}" for s in SUCC}, "goodwill": {"frozen": "goodwill frozen", "live": "goodwill live"}, "exit": {"exit": "exit option", "no_exit": "no exit option"},
         "discount": {d: f"discount {d:.0%}" for d in DISC}}
for j, c in enumerate(show):
    t = T[T.contrast == c].reset_index(drop=True)
    o = t.median_gap.argsort(kind="stable").values; rank = np.empty(S, int); rank[o] = np.arange(S)
    x = np.arange(S); u = ax[0, j]
    u.fill_between(x, t.lo[o] / 1e3, t.hi[o] / 1e3, color=BAND, lw=0)
    u.plot(x, t.median_gap[o] / 1e3, color=BLUE, lw=2)
    u.axhline(0, color=INK, lw=.8)
    for i, mk, lab in ((iGC, "o", "GC 0.4 formula"), (iLR, "s", "52-week cold check")):
        u.plot(rank[i], t.median_gap[i] / 1e3, mk, ms=7, mfc=INK if mk == "o" else "white", mec=INK, mew=1.4, label=lab, ls="none")
    u.set_title(f"{c.split(':')[0]} (n={int(t.n[0])})", loc="left", fontsize=9, color=INK)
    u.grid(axis="y", color="#e6e5e0", lw=.6); u.set_axisbelow(True)
    v = ax[1, j]
    q = np.array_split(np.arange(S), 48)
    H = np.array([[np.mean(t[k][o[z]] == l) / np.mean(t[k] == l) for z in q] for k, l in RW])
    v.imshow(np.clip(H, 0, 2.5), aspect="auto", cmap="Greys", vmin=0, vmax=2.5, extent=[0, S, len(RW) - .5, -.5], interpolation="nearest")
    v.set_xlabel("specifications, sorted", color=MUTE); v.tick_params(length=0)
    k = 0
    for g in (4, 4, 6, 2, 2):
        k += g; v.axhline(k - .5, color="white", lw=2)
ax[0, 0].set_ylabel("Median gap in value,\nend date shown minus hidden ($k)", color=INK)
ax[1, 0].set_yticks(range(len(RW))); ax[1, 0].set_yticklabels([NAMES[k][l] for k, l in RW], fontsize=6)
ax[0, 0].legend(frameon=False, fontsize=7, loc="lower right")
fig.savefig(HERE / "spec_curve.png", dpi=200, bbox_inches="tight"); fig.savefig(HERE / "spec_curve.pdf", bbox_inches="tight")

for c, r in out["contrasts"].items():
    print(f"{c:30s} n={r['n']:2d} GC {r['GC04']['median_gap']:>7.0f} {r['GC04']['ci']} low {r['GC04']['lower']} | LR {r['long_run_check']['median_gap']:>7.0f} {r['long_run_check']['ci']} low {r['long_run_check']['lower']} "
          f"| med {r['median_across_specs']:>7.0f} iqr {r['iqr_across_specs']} rng {r['range_across_specs']} neg {r['share_median_negative']['all']} CI<0 {r['share_ci_below_zero']['all']} CI>0 {r['share_ci_above_zero']['all']} "
          f"p {r['joint_sign_flip_p_two_sided']} mc {r['mc_se_median']} | " + " ".join(f"{k}:{v['main']}/{v['total']}" for k, v in r["drivers"].items()))
