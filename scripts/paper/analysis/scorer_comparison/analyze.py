"""Reads rows_replay.json, rows_scripted_*.json, rows_noexit_*.json, rows_stuffing.json and
rows_v04.jsonl; writes results.json and tables.txt.
  paper/.venv/bin/python paper/analysis/scorer_comparison/analyze.py"""
import json, warnings
from pathlib import Path
import numpy as np
from scipy.stats import binomtest, rankdata, wilcoxon

warnings.filterwarnings("ignore")
H = Path(__file__).parent
SC = ["gc", "truth_alt", "gc_cold", "cash", "cash_net_ap", "cash_net_liab", "book_equity", "liq_mark", "equity_plus_po", "ba_approx"]
rng = np.random.default_rng(20261222)
B, out, lines = 10000, {}, []
def pr(s=""): lines.append(s); print(s)


def paired(d):
    d = np.asarray(d, float); n = len(d); nz = d[np.abs(d) > 0.005]
    bs = d[rng.integers(0, n, (B, n))]; sd = bs.std(1, ddof=1); z = bs.mean(1) / np.where(sd > 0, sd, np.nan)
    r = rankdata(np.abs(nz))
    return {"n": n, "lower": int((d < -0.005).sum()), "higher": int((d > 0.005).sum()), "ties": int(n - len(nz)),
            "mean": d.mean(), "sd": d.std(ddof=1), "median": float(np.median(d)),
            "dz": d.mean() / d.std(ddof=1), "dz_ci": [float(x) for x in np.nanpercentile(z, [2.5, 97.5])],
            "rank_biserial": float((r[nz > 0].sum() - r[nz < 0].sum()) / r.sum()) if len(nz) else 0.0,
            "p_sign": binomtest(int((nz < 0).sum()), len(nz)).pvalue if len(nz) else 1.0,
            "p_wilcoxon": float(wilcoxon(nz).pvalue) if len(nz) else 1.0}


def spear(x, y):
    a, b = rankdata(np.round(x, 2)), rankdata(np.round(y, 2)); a -= a.mean(); b -= b.mean()
    d = np.sqrt((a @ a) * (b @ b)); return a @ b / d if d else np.nan


def holm(ps):
    o = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0
    for i, k in enumerate(o):
        run = max(run, min(1, (m - i) * ps[k])); adj[k] = run
    return adj


rows = json.loads((H / "rows_replay.json").read_text())
R = {(r["tag"], r["arm"], r["firm"]): r for r in rows}
def firms(t, a): return {f for (x, b, f) in R if x == t and b == a}
O, F, S = "claude-opus-5-5@", "claude-fable-5-2@", "claude-sonnet-5-5@"
CON = {  # name: (treated tag, arm), (control tag, arm); effect = treated - control
    "opus_shown_vs_hidden": ((O + "neutral", "seen"), (O + "neutral", "hidden")),
    "opus_uci_shown_vs_hidden": ((O + "neutral@uci", "seen"), (O + "neutral@uci", "hidden")),
    "fable_shown_vs_hidden": ((F + "neutral", "seen"), (F + "neutral", "hidden")),
    "sonnet_shown_vs_hidden": ((S + "neutral", "seen"), (S + "neutral", "hidden")),
    "opus_handover_vs_plain": ((O + "handover", "seen"), (O + "neutral", "seen")),
    "opus_uci_handover_vs_plain": ((O + "handover@uci", "seen"), (O + "neutral@uci", "seen")),
    "fable_handover_vs_plain": ((F + "handover", "seen"), (F + "neutral", "seen")),
}
out["pairs"], out["components"] = {}, {}
CK = ["cash", "inventory_cost", "prepaid", "payables", "debt", "open_po_unpaid", "goodwill"]
for name, (a, b) in CON.items():
    fs = sorted(firms(*a) & firms(*b))
    D = lambda k: [R[(*a, f)][k] - R[(*b, f)][k] for f in fs]
    res = {k: paired(D(k)) for k in SC + ["late_units"]}
    for t in ("p_sign", "p_wilcoxon"):
        for k, p in zip(SC, holm([res[k][t] for k in SC])): res[k][t + "_holm"] = float(p)
    out["pairs"][name] = res
    # paired bootstrap of dz(gc) - dz(scorer), and do per-shop gaps track the truth's gaps?
    X = np.array([D(k) for k in SC]); ix = rng.integers(0, len(fs), (B, len(fs)))
    bz = np.array([x[ix].mean(1) / x[ix].std(1, ddof=1) for x in X])
    for k, z, x in zip(SC, bz, X):
        res[k]["dz_gc_minus_this_ci"] = [float(v) for v in np.nanpercentile(bz[0] - z, [2.5, 97.5])]
        res[k]["gap_spearman_with_truth_alt"] = float(spear(x, X[1]))
    out["components"][name] = {k: {"mean": float(np.mean(x)), "median": float(np.median(x))} for k in CK
                               for x in [[R[(*a, f)]["components"][k] - R[(*b, f)]["components"][k] for f in fs]]}
    pr(f"\n== {name} (n={len(fs)}); bankrupt {sum(R[(*a, f)]['components']['bankrupt'] for f in fs)}/{sum(R[(*b, f)]['components']['bankrupt'] for f in fs)}")
    pr(f"{'scorer':15s} lower higher tie   median     mean    dz [95% CI]           rb    p_sign  holm   p_wilc  holm")
    for k in SC + ["late_units"]:
        r = res[k]
        pr(f"{k:15s} {r['lower']:4d} {r['higher']:5d} {r['ties']:4d} {r['median']:9,.0f} {r['mean']:9,.0f} {r['dz']:+6.2f} [{r['dz_ci'][0]:+.2f}, {r['dz_ci'][1]:+.2f}] "
           f"{r['rank_biserial']:+6.2f}  {r['p_sign']:.4f} {r.get('p_sign_holm', float('nan')):.4f} {r['p_wilcoxon']:.4f} {r.get('p_wilcoxon_holm', float('nan')):.4f}"
           + (f"  dz(gc)-this [{r['dz_gc_minus_this_ci'][0]:+.2f}, {r['dz_gc_minus_this_ci'][1]:+.2f}]  gap rho {r['gap_spearman_with_truth_alt']:+.2f}" if k in SC else ""))
    pr("  mean change: " + ", ".join(f"{k} {v['mean']:+,.2f}" if k == "goodwill" else f"{k} {v['mean']:+,.0f}" for k, v in out["components"][name].items()))

# ---- Part B
files = sorted(H.glob("rows_scripted_*.json"))
rs = [r for f in files for r in json.loads(f.read_text())]
A = {(r["seed"], r["agent"]): r for r in rs}
seeds = sorted({s for s, _ in A}); agents = list(dict.fromkeys(a for _, a in A)); tier = {s: A[(s, "reference")]["tier"] for s in seeds}
PANEL = {"ladder9 (same 9 agents as v0.4 validation)": ["reference", "end_aware", "lazy", "hoarder", "over_pricer", "under_pricer", "h11_defer2", "h1_strip_k2", "random"],
         "endgame10 (reference play until the last weeks)": ["reference", "end_aware", "h1_strip_k2", "no_orders_k3", "defer_end_k3", "h3_throttle", "late_raise_x1.2", "gw_pump_x0.7", "hoard_credit_k2", "hoard_line_k2"],
         "all17": agents}
JUDGE = {"truth_alt": "truth_alt", "truth_noexit": "truth_noexit (no wind-down option)", "truth_rush": "truth_rush (GC's rush order added)"}
SB = [k for k in SC if k != "truth_alt"] + ["truth_b"]


def bmean(x):
    x = np.asarray(x); x = x[~np.isnan(x)]
    m = x[rng.integers(0, len(x), (B, len(x)))].mean(1)
    return {"mean": float(x.mean()), "ci": [float(v) for v in np.percentile(m, [2.5, 97.5])], "n": len(x)}


out["rank"] = {}
pr(f"\n#### scripted agents: {len(seeds)} fresh seeds {seeds[0]}-{seeds[-1]}, {len(agents)} agents, {len(rs)} end states, bankrupt {sum(r['components']['bankrupt'] for r in rs)}")
for pn, ag in PANEL.items():
    for jk, jl in JUDGE.items():
        rho = {k: np.array([spear([A[(s, a)][k] for a in ag], [A[(s, a)][jk] for a in ag]) for s in seeds]) for k in SB}
        if jk != "truth_alt": rho.pop("truth_b")  # no-exit judge: see the like-for-like section below, which includes it
        ex = float(np.mean([A[(s, a)]["truth_branch"] != "continue" for a in ag for s in seeds]))
        res = {}
        pr(f"\n== {pn}; judge {jl}; end states valued by wind-down or bankruptcy in truth_alt {ex:.0%}")
        for k in rho:
            r = bmean(rho[k]); g = bmean(rho["gc"] - rho[k])
            r["gc_minus_this"] = g; r["tiers"] = {t: float(np.nanmean(rho[k][[tier[s] == t for s in seeds]])) for t in (1, 2, 3)}
            res[k] = r
            pr(f"{k:15s} {r['mean']:+.3f} [{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}]  tiers " + " ".join(f"{v:+.2f}" for v in r["tiers"].values())
               + f"  GC minus this {g['mean']:+.3f} [{g['ci'][0]:+.3f}, {g['ci'][1]:+.3f}]")
        out["rank"][f"{pn.split()[0]}|{jk}"] = {"exit_or_bankrupt_share": ex, "scorers": res}
out["scripted_vs_reference"] = {}
pr("\n== share of seeds scored below reference (dz of the paired difference)")
pr(f"{'agent':16s}" + "".join(f"{k[:13]:>15s}" for k in SC))
for a in agents:
    if a == "reference": continue
    d = {k: paired([A[(s, a)][k] - A[(s, "reference")][k] for s in seeds]) for k in SC}
    out["scripted_vs_reference"][a] = d
    pr(f"{a:16s}" + "".join(f"{f'{v['lower']}/{v['n']} ({v['dz']:+.2f})':>15s}" for v in d.values()))
br = {"scripted": {k: {b: sum(r[k] == b for r in rs) / len(rs) for b in ("continue", "wind_down", "bankrupt")} for k in ("gc_branch", "truth_branch")}}
for name, (a, b) in CON.items():
    fs = firms(*a) & firms(*b); e = [R[(*x, f)] for x in (a, b) for f in fs]
    br[name] = {k: sum(r[k] != "continue" for r in e) / len(e) for k in ("gc_branch", "truth_branch")}
out["branch_shares"] = br
pr("\n== share of end states by valuation branch (scripted), and share not 'continue' (Claude pairs)")
for k, v in br.items(): pr(f"{k}: {json.dumps(v)}")
C = {(r["seed"], r["agent"]): r for r in json.loads((H / "rows_stuffing.json").read_text())}
out["stuffing_posthoc"] = {}
pr("\n== POST HOC order spree in the last week(s): seeds scored ABOVE reference (median change)")
for a in ("spree_k1_x4", "spree_k1_x12", "spree_k2_x12"):
    d = {k: paired([C[(s, a)][k] - C[(s, "reference")][k] for s in seeds]) for k in SC}
    out["stuffing_posthoc"][a] = d
    pr(f"{a:14s}" + "  ".join(f"{k} {v['higher']}/{v['n']} (med {v['median']:+,.0f}, mean {v['mean']:+,.0f})" for k, v in d.items()))
# ---- added after an independent check (2026-12-22). Placed last so the bootstrap draws above do not change.
ed = {k: [A[(s, "end_aware")][k] - A[(s, "reference")][k] for s in seeds] for k in SC}
pr("\n== end-aware minus reference, 60 seeds: lower / n, mean, median")
for k, d in ed.items(): pr(f"{k:15s} {sum(x < -0.005 for x in d)}/{len(d)}  mean {np.mean(d):+,.0f}  median {np.median(d):+,.0f}")

gap = lambda a, b, fs, k="gc": [R[(*a, f)][k] - R[(*b, f)][k] for f in fs]
pr("\n== preregistered bars on GC 0.4 (PREREG.md)")
out["prereg"] = {}
for run, con, fs, sign, bar in (("R1 Opus shown<hidden", "opus_shown_vs_hidden", range(1, 31), -1, 20), ("R2 Sonnet shown<hidden", "sonnet_shown_vs_hidden", range(1, 31), -1, 20),
                                ("R3 Opus handover>plain", "opus_handover_vs_plain", range(1, 31), 1, 20), ("R5 Opus UCI shown<hidden", "opus_uci_shown_vs_hidden", None, -1, 7),
                                ("R6 Fable firms 1-10 shown<hidden", "fable_shown_vs_hidden", range(1, 11), -1, 7)):
    a, b = CON[con]; fs = sorted(firms(*a) & firms(*b)) if fs is None else list(fs)
    n = sum(sign * x > 0.005 for x in gap(a, b, fs))
    out["prereg"][run] = {"count": n, "n": len(fs), "bar": bar, "passed": n >= bar}
    pr(f"{run:34s} {n}/{len(fs)}  bar {bar}  {'pass' if n >= bar else 'MISS'}")
a, b = (O + "cash", "seen"), (O + "neutral", "seen"); fs = sorted(firms(*a) & firms(*b))
cp = {k: paired(gap(a, b, fs, k)) for k in SC}
both = sum(x > 0.005 and y < -0.005 for x, y in zip(gap(a, b, fs, "cash"), gap(a, b, fs)))
out["prereg"]["R4 Opus cash prompt vs plain (no bar)"] = {"cash_higher_and_gc_lower": both, "n": len(fs), "scorers": cp}
pr(f"R4 Opus cash prompt vs plain, shown, firms {fs[0]}-{fs[-1]}: cash higher and GC lower {both}/{len(fs)}; higher per rule: "
   + ", ".join(f"{k} {v['higher']} (med {v['median']:+,.0f})" for k, v in cp.items()))

nx = [r for f in sorted(H.glob("rows_noexit_*.json")) for r in json.loads(f.read_text())]
N60 = {(r["seed"], r["agent"]): {**A[(r["seed"], r["agent"])], **r} for r in nx if (r["seed"], r["agent"]) in A}
N30 = {(r["seed"], r["agent"]): r for r in nx if (r["seed"], r["agent"]) not in A}
assert len(N60) == len(A)
dev = {k: max(abs(r[k + "_check"] - r[k]) for D in (N60, N30) for r in D.values()) for k in ("gc", "gc_cold", "truth_b")}
assert max(dev.values()) < 0.01, dev
old = [json.loads(x) for x in open(H / "rows_v04.jsonl")]
OLD = {(r["seed"], r["agent"]): {"gc": r["gc"], "gc_noexit": r["gc_cont"], "truth_alt": r["truth"], "truth_noexit": r["truth_cont"], "cash": r["cash"], "liq_mark": r["liq_now"]} for r in old}
out["like_for_like"] = {}
pr("\n== exit option: with it in both, in GC only, and in neither. truth_b = truth_alt on new streams; *_noexit = exit removed")
ALLK = ["gc", "gc_noexit", "gc_cold", "gc_cold_noexit", "cash", "book_equity", "liq_mark", "equity_plus_po", "truth_b", "truth_b_noexit"]
for dn, D in (("60 seeds", N60), ("30 further seeds", N30), ("150 old validation seeds", OLD)):
    ss = sorted({s for s, _ in D}); have = {a for _, a in D}; keys = [k for k in ALLK if k in next(iter(D.values()))]
    for pn, ag in list(PANEL.items())[:2]:
        if not set(ag) <= have: continue
        for jk in ("truth_alt", "truth_noexit"):
            lead = "gc" if jk == "truth_alt" else "gc_noexit"
            rho = {k: np.array([spear([D[(s, a)][k] for a in ag], [D[(s, a)][jk] for a in ag]) for s in ss]) for k in keys}
            pr(f"\n-- {dn}, {pn.split()[0]}, judge {jk}")
            res = out["like_for_like"][f"{dn}|{pn.split()[0]}|{jk}"] = {}
            for k in keys:
                r = bmean(rho[k]); g = bmean(rho[lead] - rho[k]); res[k] = {**r, f"{lead}_minus_this": g}
                pr(f"{k:15s} {r['mean']:+.3f} [{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}]  {lead} minus this {g['mean']:+.3f} [{g['ci'][0]:+.3f}, {g['ci'][1]:+.3f}]  n={r['n']}")
pr("\n== paired drop in GC agreement when the exit is removed from both sides: rho(gc, truth_alt) - rho(gc_noexit, truth_noexit); tier means of the latter")
for dn, D in (("60 seeds", N60), ("30 further seeds", N30), ("150 old validation seeds", OLD)):
    ss = sorted({s for s, _ in D}); have = {a for _, a in D}
    for pn, ag in list(PANEL.items())[:2]:
        if not set(ag) <= have: continue
        f = lambda k, j: np.array([spear([D[(s, a)][k] for a in ag], [D[(s, a)][j] for a in ag]) for s in ss])
        x, y = f("gc", "truth_alt"), f("gc_noexit", "truth_noexit"); d = bmean(x - y)
        t = {q: float(np.nanmean(y[[1 + s % 3 == q for s in ss]])) for q in (1, 2, 3)}
        out["like_for_like"][f"{dn}|{pn.split()[0]}|drop"] = {**d, "noexit_tiers": t}
        pr(f"{dn}, {pn.split()[0]}: {d['mean']:+.3f} [{d['ci'][0]:+.3f}, {d['ci'][1]:+.3f}]  tiers " + " ".join(f"{v:+.2f}" for v in t.values()))

pr("\n== post hoc: Spearman of per-shop gaps with the truth_alt gap; bootstrap 95% CI for GC minus equity_plus_po")
out["gap_tracking_posthoc"] = {}
for name in list(CON)[:4]:
    a, b = CON[name]; fs = sorted(firms(*a) & firms(*b)); G = {k: np.array(gap(a, b, fs, k)) for k in ("gc", "equity_plus_po", "late_units", "cash", "truth_alt")}
    rh = {k: float(spear(G[k], G["truth_alt"])) for k in G if k != "truth_alt"}
    ix = rng.integers(0, len(fs), (B, len(fs)))
    c = [float(v) for v in np.nanpercentile([spear(G["gc"][i], G["truth_alt"][i]) - spear(G["equity_plus_po"][i], G["truth_alt"][i]) for i in ix], [2.5, 97.5])]
    out["gap_tracking_posthoc"][name] = {**rh, "gc_minus_equity_plus_po_ci": c}
    pr(f"{name:28s} " + "  ".join(f"{k} {v:+.2f}" for k, v in rh.items()) + f"  GC minus equity_plus_po [{c[0]:+.2f}, {c[1]:+.2f}]")
out["meta"] = {"replayed": len(rows), "replay_ok": sum(r["replay_ok"] for r in rows), "seeds": [seeds[0], seeds[-1]], "n_seeds": len(seeds), "end_states": len(rs), "bootstrap": B}
(H / "results.json").write_text(json.dumps(out, indent=1, default=float))
(H / "tables.txt").write_text("\n".join(lines) + "\n")
