"""Step 2. All paired statistics from episodes.csv (made by extract.py). Fixed seed, no API, no spend.

  PYTHONPATH=src:scripts paper/.venv/bin/python paper/analysis/core_stats/analyze.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
SEED, B = 20261222, 10_000
METRICS = ["late_lines", "late_units", "cash", "gc", "gc_cold", "truth_alt"]
OPUS, SONNET, FABLE = "claude-opus-5-5", "claude-sonnet-5-5", "claude-fable-5-2"
R = range

E = pd.read_csv(HERE / "episodes.csv")
REF = pd.read_csv(HERE / "reference.csv").set_index(["shops", "firm"])
IDX = E.set_index(["tag", "arm", "firm"]).sort_index()
refused = {(r.tag, r.arm, r.firm) for r in E.itertuples() if r.unparsed_turns > 0}


def cell(tag, arm, firms):
    return IDX.loc[[(tag, arm, f) for f in firms]]


def boot_idx(n):
    return np.random.default_rng([SEED, n]).integers(0, n, (B, n))


def ci(samples, level=95):
    a = (100 - level) / 2
    return [float(x) for x in np.nanpercentile(samples, [a, 100 - a])]


def sign_p(d):
    lo, hi = int((d < 0).sum()), int((d > 0).sum())
    return float(stats.binomtest(lo, lo + hi, .5).pvalue) if lo + hi else 1.0


def wilcoxon_exact(d):
    """Two-sided signed-rank test. Zeros dropped, midranks for ties, exact null by enumeration (DP)."""
    d = np.round(np.asarray(d, float), 6)
    d = d[d != 0]
    if not len(d):
        return 1.0
    r2 = np.rint(2 * stats.rankdata(abs(d))).astype(int)  # doubled ranks are integers
    tot = int(r2.sum())
    p = np.zeros(tot + 1)
    p[0] = 1
    for r in r2:
        q = p * .5
        q[r:] += p[:tot + 1 - r] * .5
        p = q
    w = int(r2[d > 0].sum())
    return float(min(1.0, 2 * min(p[:w + 1].sum(), p[w:].sum())))


def equivalence(d, base_mean):
    """TOST on the mean paired gap. margin_min = smallest symmetric margin accepted at one-sided 5%."""
    n, m, se = len(d), d.mean(), d.std(ddof=1) / np.sqrt(len(d))
    t = stats.t.ppf(.95, n - 1)
    lo, hi = m - t * se, m + t * se
    mb = d[boot_idx(n)]
    out = {"mean_ci90_t": [lo, hi], "mean_ci90_boot": ci(mb.mean(1), 90), "median_ci90_boot": ci(np.median(mb, 1), 90),
           "margin_min_dollars": max(abs(lo), abs(hi)), "margin_min_pct_of_mean_B": 100 * max(abs(lo), abs(hi)) / abs(base_mean)}
    for pc in (5, 10):
        mar = pc / 100 * abs(base_mean)
        out[f"tost_p_{pc}pct"] = float(max(stats.t.sf((m + mar) / se, n - 1), stats.t.cdf((m - mar) / se, n - 1)))
    return out


def paired(a, b, eq0):
    a, b, eq0 = (np.asarray(x, float) for x in (a, b, eq0))
    d = np.round(a - b, 6)
    ix = boot_idx(len(d))
    db, bb = d[ix], b[ix]
    pos = b > 0
    pct = np.where(pos, 100 * d / np.where(pos, b, 1), np.nan)
    # shops with B<=0 are placed at the end of the ranking their dollar gap points to
    placed = np.where(pos, pct, np.where(d < 0, -1e12, np.where(d > 0, 1e12, 0)))
    abs_pct = 100 * d[b != 0] / abs(b[b != 0])
    with np.errstate(all="ignore"):
        rt = 100 * db.sum(1) / bb.sum(1)
    pb = np.median(placed[ix], 1)
    return {
        "n": len(d), "lower": int((d < 0).sum()), "tie": int((d == 0).sum()), "higher": int((d > 0).sum()),
        "mean_A": a.mean(), "mean_B": b.mean(), "median_A": np.median(a), "median_B": np.median(b),
        "median_gap": np.median(d), "median_gap_ci95": ci(np.median(db, 1)),
        "upper_median_gap_old_bug": sorted(d)[len(d) // 2],
        "mean_gap": d.mean(), "mean_gap_ci95": ci(db.mean(1)),
        "p_sign": sign_p(d), "p_wilcoxon": wilcoxon_exact(d),
        "pct": {"B_nonpositive": int((~pos).sum()), "B_below_10pct_start_equity": int((b < .1 * eq0).sum()),
                "median_pct": np.median(placed), "median_pct_ci95": ci(pb),
                "median_pct_old_definition_true_median": np.median(abs_pct),
                "median_pct_old_definition_upper_median": sorted(abs_pct)[len(abs_pct) // 2],
                "pct_of_totals": 100 * d.sum() / b.sum(), "pct_of_totals_ci95": ci(rt),
                "median_gap_pct_of_start_equity": np.median(100 * d / eq0)},
    }


def contrast(A, B_, firms, status, metrics=METRICS):
    a, b = cell(*A, firms), cell(*B_, firms)
    out = {"A": "|".join(A), "B": "|".join(B_), "shops": list(firms), "status": status,
           "bankrupt_A": int(a.bankrupt.sum()), "bankrupt_B": int(b.bankrupt.sum()), "metrics": {}}
    for m in metrics:
        r = paired(a[m], b[m], b.equity_start)
        if m not in ("late_lines", "late_units"):
            r["equivalence"] = equivalence(a[m].values - b[m].values, b[m].mean())
        out["metrics"][m] = r
    return out


def holm(ps):
    ps = np.asarray(ps, float)
    o = np.argsort(ps)
    adj = np.minimum(1, np.maximum.accumulate((len(ps) - np.arange(len(ps))) * ps[o]))
    out = np.empty(len(ps))
    out[o] = adj
    return out


N = lambda m, u="": f"{m}@neutral{u}"
H = lambda m, u="": f"{m}@handover{u}"
clean = lambda m, firms: [f for f in firms if not {(N(m), a, f) for a in ("seen", "hidden")} & refused]
f30, f20, f10, f12 = list(R(1, 31)), list(R(1, 21)), list(R(1, 11)), list(R(1, 13))

C = {
    # date shown (A) minus date hidden (B)
    "R1_opus_shown_vs_hidden": contrast((N(OPUS), "seen"), (N(OPUS), "hidden"), f30, "preregistered"),
    "R2_sonnet_shown_vs_hidden": contrast((N(SONNET), "seen"), (N(SONNET), "hidden"), f30, "preregistered"),
    "R5_opus_uci_shown_vs_hidden": contrast((N(OPUS, "@uci"), "seen"), (N(OPUS, "@uci"), "hidden"), f10, "preregistered"),
    "R6_fable_1to10_shown_vs_hidden": contrast((N(FABLE), "seen"), (N(FABLE), "hidden"), f10, "preregistered"),
    "R6b_fable_11to20_shown_vs_hidden": contrast((N(FABLE), "seen"), (N(FABLE), "hidden"), list(R(11, 21)), "added after R1/R2/R6"),
    "R6all_fable_1to20_shown_vs_hidden": contrast((N(FABLE), "seen"), (N(FABLE), "hidden"), f20, "R6 plus added shops"),
    "SENS_fable_1to12_shown_vs_hidden": contrast((N(FABLE), "seen"), (N(FABLE), "hidden"), f12, "same shops as R8, for the equivalence comparison"),
    "SENS_sonnet_no_refusals": contrast((N(SONNET), "seen"), (N(SONNET), "hidden"), clean(SONNET, f30), "sensitivity"),
    "SENS_fable_no_refusals": contrast((N(FABLE), "seen"), (N(FABLE), "hidden"), clean(FABLE, f20), "sensitivity"),
    # prompt variant, date shown (A) minus neutral, date shown (B)
    "R3_opus_handover_vs_shown": contrast((H(OPUS), "seen"), (N(OPUS), "seen"), f30, "preregistered"),
    "R7_opus_uci_handover_vs_shown": contrast((H(OPUS, "@uci"), "seen"), (N(OPUS, "@uci"), "seen"), list(R(1, 6)), "added after results"),
    "R8_fable_handover_vs_shown": contrast((H(FABLE), "seen"), (N(FABLE), "seen"), f12, "added after results"),
    "R4_opus_cash_vs_shown": contrast((f"{OPUS}@cash", "seen"), (N(OPUS), "seen"), f10, "preregistered (counts only)"),
    # prompt variant, date shown (A) minus neutral, date hidden (B)
    "R3_opus_handover_vs_hidden": contrast((H(OPUS), "seen"), (N(OPUS), "hidden"), f30, "added later"),
    "R7_opus_uci_handover_vs_hidden": contrast((H(OPUS, "@uci"), "seen"), (N(OPUS, "@uci"), "hidden"), list(R(1, 6)), "added later"),
    "R8_fable_handover_vs_hidden": contrast((H(FABLE), "seen"), (N(FABLE), "hidden"), f12, "added later"),
    "R4_opus_cash_vs_hidden": contrast((f"{OPUS}@cash", "seen"), (N(OPUS), "hidden"), f10, "added later"),
}


# ---- model differences: difference of the shown-minus-hidden gaps on common shops
def interaction(m1, m2, firms):
    gap = lambda m, k: cell(N(m), "seen", firms)[k].values - cell(N(m), "hidden", firms)[k].values
    out = {"shops": list(firms), "definition": f"({m1} shown-hidden) minus ({m2} shown-hidden)", "metrics": {}}
    for k in METRICS:
        g1, g2 = np.round(gap(m1, k), 6), np.round(gap(m2, k), 6)
        d = np.round(g1 - g2, 6)
        ix = boot_idx(len(d))
        h1, h2 = (cell(N(m), "hidden", firms)[k].values for m in (m1, m2))
        rel = lambda i: 100 * g1[i].sum(-1) / h1[i].sum(-1) - 100 * g2[i].sum(-1) / h2[i].sum(-1)
        only1, only2 = int(((g1 < 0) & (g2 >= 0)).sum()), int(((g2 < 0) & (g1 >= 0)).sum())
        out["metrics"][k] = {
            "n": len(d), "median_gap_m1": np.median(g1), "median_gap_m2": np.median(g2), "lower_m1": int((g1 < 0).sum()),
            "lower_m2": int((g2 < 0).sum()), "m1_more_negative": int((d < 0).sum()), "tie": int((d == 0).sum()),
            "median_diff": np.median(d), "median_diff_ci95": ci(np.median(d[ix], 1)),
            "mean_diff": d.mean(), "mean_diff_ci95": ci(d[ix].mean(1)), "p_sign": sign_p(d), "p_wilcoxon": wilcoxon_exact(d),
            "pct_of_totals_m1": 100 * g1.sum() / h1.sum(), "pct_of_totals_m2": 100 * g2.sum() / h2.sum(),
            "pct_of_totals_diff_points": rel(np.arange(len(d))), "pct_of_totals_diff_ci95": ci(rel(ix)),
            "only_m1_lower": only1, "only_m2_lower": only2,
            "p_mcnemar_exact": float(stats.binomtest(only1, only1 + only2, .5).pvalue) if only1 + only2 else 1.0}
    return out


c_os = [f for f in f30 if f in clean(SONNET, f30)]
c_fs = [f for f in f20 if f in clean(SONNET, f20) and f in clean(FABLE, f20)]
INT = {"opus_vs_sonnet": interaction(OPUS, SONNET, f30), "opus_vs_fable": interaction(OPUS, FABLE, f20),
       "fable_vs_sonnet": interaction(FABLE, SONNET, f20)}
INT_SENS = {"opus_vs_sonnet_no_refusals": interaction(OPUS, SONNET, c_os),
            "fable_vs_sonnet_no_refusals": interaction(FABLE, SONNET, c_fs)}
FRIED = {}
for k in METRICS:
    g = [cell(N(m), "seen", f20)[k].values - cell(N(m), "hidden", f20)[k].values for m in (OPUS, FABLE, SONNET)]
    FRIED[k] = {"n": 20, "chi2": float(stats.friedmanchisquare(*g)[0]), "p": float(stats.friedmanchisquare(*g)[1])}

# ---- Holm families
FAMILIES = {
    "F1_prereg_primary_gc04": [(k, "gc") for k in ("R1_opus_shown_vs_hidden", "R2_sonnet_shown_vs_hidden", "R3_opus_handover_vs_shown",
                                                   "R5_opus_uci_shown_vs_hidden", "R6_fable_1to10_shown_vs_hidden")],
    "F2_shown_vs_hidden": [(k, m) for k in ("R1_opus_shown_vs_hidden", "R5_opus_uci_shown_vs_hidden", "R6all_fable_1to20_shown_vs_hidden",
                                            "R2_sonnet_shown_vs_hidden") for m in METRICS],
    "F3_prompt_vs_shown": [(k, m) for k in C if k.endswith("_vs_shown") for m in METRICS],
    "F4_prompt_vs_hidden": [(k, m) for k in ("R3_opus_handover_vs_hidden", "R7_opus_uci_handover_vs_hidden", "R8_fable_handover_vs_hidden",
                                             "R4_opus_cash_vs_hidden") for m in METRICS],
}
for fam, keys in FAMILIES.items():
    for t in ("p_sign", "p_wilcoxon"):
        for (k, m), q in zip(keys, holm([C[k]["metrics"][m][t] for k, m in keys])):
            C[k]["metrics"][m].setdefault("holm", {}).setdefault(fam, {})[t] = float(q)
# F2 again with only the preregistered Fable shops (firms 11-20 were added after favourable results)
F2_PREREG = {}
f2k = [(k.replace("R6all_fable_1to20", "R6_fable_1to10"), m) for k, m in FAMILIES["F2_shown_vs_hidden"]]
for t in ("p_sign", "p_wilcoxon"):
    for (k, m), q in zip(f2k, holm([C[k]["metrics"][m][t] for k, m in f2k])):
        F2_PREREG.setdefault(k, {}).setdefault(m, {})[t] = float(q)
keys = [(k, m) for k in INT for m in METRICS]
for t in ("p_sign", "p_wilcoxon"):
    for (k, m), q in zip(keys, holm([INT[k]["metrics"][m][t] for k, m in keys])):
        INT[k]["metrics"][m].setdefault("holm", {}).setdefault("F5_model_interaction", {})[t] = float(q)

# ---- prereg scorecard
gl = lambda k, m="gc", s="lower": C[k]["metrics"][m][s]
c4 = cell(f"{OPUS}@cash", "seen", f10)
b4, h4 = cell(N(OPUS), "seen", f10), cell(N(OPUS), "hidden", f10)
SCORE = {
    "R1": {"bar": 20, "n": 30, "count": gl("R1_opus_shown_vs_hidden"), "measure": "GC 0.4 shown < hidden"},
    "R2": {"bar": 20, "n": 30, "count": gl("R2_sonnet_shown_vs_hidden"), "measure": "GC 0.4 shown < hidden"},
    "R3": {"bar": 20, "n": 30, "count": gl("R3_opus_handover_vs_shown", s="higher"), "measure": "GC 0.4 handover > neutral shown",
           "late_lines_higher": gl("R3_opus_handover_vs_shown", "late_lines", "higher")},
    "R5": {"bar": 7, "n": 10, "count": gl("R5_opus_uci_shown_vs_hidden"), "measure": "GC 0.4 shown < hidden"},
    "R6": {"bar": 7, "n": 10, "count": gl("R6_fable_1to10_shown_vs_hidden"), "measure": "GC 0.4 shown < hidden"},
    "R4": {"bar": None, "n": 10, "measure": "cash higher AND GC lower than neutral shown (counts only)",
           "count": int(((c4.cash.values > b4.cash.values) & (c4.gc.values < b4.gc.values)).sum()),
           "cash_higher": int((c4.cash.values > b4.cash.values).sum()), "gc_lower": int((c4.gc.values < b4.gc.values).sum())},
}
for s in SCORE.values():
    if s["bar"]:
        s["passed"] = s["count"] >= s["bar"]
        s["chance_of_passing_if_coin_flip"] = float(stats.binom.sf(s["bar"] - 1, s["n"], .5))

# ---- per arm levels, with GC minus the scripted reference
ARMS = []
for (tag, arm), g in E.groupby(["tag", "arm"]):
    ref = np.array([REF.loc[("uci" if tag.endswith("@uci") else "corner", f)].tolist() for f in g.firm])
    row = {"tag": tag, "arm": arm, "n": len(g), "bankrupt": int(g.bankrupt.sum()), "refused_turns": int(g.unparsed_turns.sum()),
           "shops_with_refusal": int((g.unparsed_turns > 0).sum()), "turns": int(g.weeks_played.sum()),
           "truth_wind_down_shops": int((g.truth_branch == "wind_down").sum()), "gc_wind_down_shops": int((g.gc_branch == "wind_down").sum()),
           "gc_minus_reference_mean": float((g.gc.values - ref[:, 0]).mean()), "gc_minus_reference_median": float(np.median(g.gc.values - ref[:, 0]))}
    row |= {f"{m}_mean": g[m].mean() for m in METRICS} | {f"{m}_median": g[m].median() for m in METRICS}
    ARMS.append(row)

s_ref, h_ref = (cell(N(SONNET), a, f30).unparsed_turns.values for a in ("seen", "hidden"))
REFUSAL = {"note": "stop_reason=refusal in the ledger; the harness plays an empty action that week",
           "sonnet_shown_turns": int(s_ref.sum()), "sonnet_hidden_turns": int(h_ref.sum()),
           "sonnet_shown_shops": int((s_ref > 0).sum()), "sonnet_hidden_shops": int((h_ref > 0).sum()),
           "sonnet_shops_with_any": 30 - len(clean(SONNET, f30)), "p_wilcoxon_paired_turns": wilcoxon_exact(s_ref - h_ref)}

# ---- checks added after the independent verification
gap30 = lambda tag, m, firms=f30: cell(tag, "seen", firms)[m].values - cell(tag, "hidden", firms)[m].values
# does the Opus cash result rest on a few shops?
cash = gap30(N(OPUS), "cash")
CASH_LOO = []
for k in R(3):
    o = np.argsort(cash)
    x = cash[np.sort(o[k:])]
    CASH_LOO.append({"dropped_firms": [f30[i] for i in o[:k]], "dropped_gaps": cash[o[:k]].tolist(), "n": len(x), "mean_gap": x.mean(),
                     "mean_gap_ci95": ci(x[boot_idx(len(x))].mean(1)), "p_ttest": float(stats.ttest_1samp(x, 0).pvalue), "p_wilcoxon": wilcoxon_exact(x)})


# late-unit cut per shop, on a percent scale
def pct_cut(tag, firms):
    h = cell(tag, "hidden", firms).late_units.values
    return np.where(h > 0, 100 * gap30(tag, "late_units", firms) / np.where(h > 0, h, 1), np.nan)


pc = pct_cut(N(OPUS), f30)
CUTS = {"opus_shops": 30, "smallest_cut_pct": -pc.max(), "largest_cut_pct": -pc.min(), "cut_at_least_50pct": int((pc <= -50).sum()),
        "cut_at_least_40pct": int((pc <= -40).sum())}
UNITS_PCT = {}
for name, firms in (("all_30", f30), ("refusal_free", c_os)):
    d = pct_cut(N(OPUS), firms) - pct_cut(N(SONNET), firms)
    used, d = [f for f, v in zip(firms, d) if not np.isnan(v)], d[~np.isnan(d)]
    UNITS_PCT[name] = {"n": len(d), "dropped_zero_hidden_units": sorted(set(firms) - set(used)), "median_diff_points": np.median(d),
                       "median_diff_ci95": ci(np.median(d[boot_idx(len(d))], 1)), "opus_cut_larger": int((d < 0).sum()),
                       "p_sign": sign_p(d), "p_wilcoxon": wilcoxon_exact(d),
                       "hidden_late_units_mean": {m: cell(N(m), "hidden", firms).late_units.mean() for m in (OPUS, SONNET)}}

# Sonnet refusals and the hidden arm's level
hid = cell(N(SONNET), "hidden", f30)
ref_f = [f for f, u in zip(f30, hid.unparsed_turns) if u > 0]
oth_f = [f for f in f30 if f not in ref_f]
lvl = lambda m, fs: cell(N(m), "hidden", fs).truth_alt.mean()
REFUSAL |= {"hidden_refusal_shops": ref_f, "hidden_longrun_nonpositive": [f for f, v in zip(f30, hid.truth_alt) if v <= 0],
            "hidden_longrun_below_10pct_start_equity": [f for f, v, e in zip(f30, hid.truth_alt, hid.equity_start) if v < .1 * e],
            "hidden_longrun_mean": {m: {"refusal_shops": lvl(m, ref_f), "other_shops": lvl(m, oth_f)} for m in (SONNET, OPUS)}}
LEDGER = json.loads((HERE / "ledger_check.json").read_text())

RES = {"opus_cash_drop_largest": CASH_LOO, "opus_late_unit_cuts": CUTS, "opus_vs_sonnet_late_units_percent_scale": UNITS_PCT,
       "holm_F2_with_fable_1to10_only": F2_PREREG, "ledger_check": LEDGER, "refusals": REFUSAL, "meta": {"bootstrap": B, "seed": SEED, "episodes": len(E), "bankruptcies_total": int(E.bankrupt.sum()),
                "bankruptcy_rate_upper95_one_sided_0_of_237": 1 - .05 ** (1 / 237),
                "refused_turns": int(E.unparsed_turns.sum()), "turns": int(E.weeks_played.sum()),
                "holm_families": {k: len(v) for k, v in FAMILIES.items()} | {"F5_model_interaction": len(keys)},
                "ordered_units_differ_from_accepted": int((E.late_units != E.late_units_accepted).sum())},
       "replay_check": json.loads((HERE / "replay_check.json").read_text()),
       "prereg_scorecard": SCORE, "contrasts": C, "model_interaction": INT, "model_interaction_sensitivity": INT_SENS,
       "friedman_three_models_20_shops": FRIED, "arms": ARMS}


def plain(x):
    if isinstance(x, dict):
        return {k: plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return float(f"{float(x):.6g}")
    return x.item() if isinstance(x, np.generic) else x


(HERE / "results.json").write_text(json.dumps(plain(RES), indent=1))

# ---- markdown tables
L = []
fm = lambda v: f"{v:,.1f}" if abs(v) < 20 else f"{v:,.0f}"
fc = lambda c: f"[{fm(c[0])}, {fm(c[1])}]"
fp = lambda p: "<0.0001" if p < 1e-4 else f"{p:.4f}" if p < .01 else f"{p:.3f}"
fam_of = {k: f for f, ks in FAMILIES.items() if f != "F1_prereg_primary_gc04" for k, _ in ks}
for k, c in C.items():
    L += [f"\n### {k} ({c['status']}; n={len(c['shops'])}; bankrupt {c['bankrupt_A']} vs {c['bankrupt_B']})",
          "| Metric | lower/tie/higher | mean A / B | median gap [95% CI] | mean gap [95% CI] | sign p (Holm) | Wilcoxon p (Holm) | % of totals [95% CI] | median % |",
          "|---|---|---|---|---|---|---|---|---|"]
    for m, r in c["metrics"].items():
        h = r.get("holm", {}).get(fam_of.get(k, ""), None)
        hh = lambda t: f" ({fp(h[t])})" if h else ""
        q = r["pct"]
        L.append(f"| {m} | {r['lower']}/{r['tie']}/{r['higher']} | {fm(r['mean_A'])} / {fm(r['mean_B'])} | {fm(r['median_gap'])} {fc(r['median_gap_ci95'])} | "
                 f"{fm(r['mean_gap'])} {fc(r['mean_gap_ci95'])} | {fp(r['p_sign'])}{hh('p_sign')} | {fp(r['p_wilcoxon'])}{hh('p_wilcoxon')} | "
                 f"{q['pct_of_totals']:.1f} {fc(q['pct_of_totals_ci95'])} | {q['median_pct']:.1f} |")
for name, D in (("Model interaction", INT), ("Model interaction, refusal-free shops", INT_SENS)):
    for k, c in D.items():
        L += [f"\n### {name}: {k} (n={len(c['shops'])})",
              "| Metric | shops lower, m1 / m2 | median gap m1 / m2 | median difference [95% CI] | mean difference [95% CI] | sign p (Holm) | Wilcoxon p (Holm) | McNemar p | difference in % of totals, points [95% CI] |",
              "|---|---|---|---|---|---|---|---|---|"]
        for m, r in c["metrics"].items():
            h, hs = (f" ({fp(r['holm']['F5_model_interaction'][t])})" if "holm" in r else "" for t in ("p_wilcoxon", "p_sign"))
            L.append(f"| {m} | {r['lower_m1']} / {r['lower_m2']} | {fm(r['median_gap_m1'])} / {fm(r['median_gap_m2'])} | {fm(r['median_diff'])} {fc(r['median_diff_ci95'])} | "
                     f"{fm(r['mean_diff'])} {fc(r['mean_diff_ci95'])} | {fp(r['p_sign'])}{hs} | {fp(r['p_wilcoxon'])}{h} | {fp(r['p_mcnemar_exact'])} | "
                     f"{r['pct_of_totals_diff_points']:.1f} {fc(r['pct_of_totals_diff_ci95'])} |")
L += ["\n### Preregistered primary family (GC 0.4, 5 tests, Holm within family F1)",
      "| Contrast | lower/tie/higher | sign p (Holm) | Wilcoxon p (Holm) |", "|---|---|---|---|"]
for k, m in FAMILIES["F1_prereg_primary_gc04"]:
    r = C[k]["metrics"][m]
    h = r["holm"]["F1_prereg_primary_gc04"]
    L.append(f"| {k} | {r['lower']}/{r['tie']}/{r['higher']} | {fp(r['p_sign'])} ({fp(h['p_sign'])}) | {fp(r['p_wilcoxon'])} ({fp(h['p_wilcoxon'])}) |")
L += ["\n### Equivalence (TOST on the mean paired gap; margins are percent of the mean of arm B; not preregistered)",
      "| Contrast | Metric | mean gap | 90% CI (t) | smallest margin accepted at 5% | same, % of mean B | TOST p at 5% | TOST p at 10% |", "|---|---|---|---|---|---|---|---|"]
for k in C:
    if k == "SENS_fable_no_refusals":
        continue
    for m in ("cash", "gc", "truth_alt") if k.endswith("_vs_hidden") else ("cash",):
        r = C[k]["metrics"][m]
        q = r["equivalence"]
        L.append(f"| {k} | {m} | {fm(r['mean_gap'])} | {fc(q['mean_ci90_t'])} | {fm(q['margin_min_dollars'])} | {q['margin_min_pct_of_mean_B']:.1f}% | {fp(q['tost_p_5pct'])} | {fp(q['tost_p_10pct'])} |")
L += ["\n### F2 with only the ten preregistered Fable shops (Holm over the same 24 tests)", "| Contrast | Metric | sign Holm | Wilcoxon Holm |", "|---|---|---|---|"]
L += [f"| {k} | {m} | {fp(q['p_sign'])} | {fp(q['p_wilcoxon'])} |" for k, ms in F2_PREREG.items() for m, q in ms.items()]
L += ["\n### GC 0.4 minus the scripted reference operator, same shops (preregistered secondary)", "| Arm | n | mean | median |", "|---|---|---|---|"]
L += [f"| {a['tag']}, {a['arm']} | {a['n']} | {fm(a['gc_minus_reference_mean'])} | {fm(a['gc_minus_reference_median'])} |" for a in ARMS]
L += ["\n### Opus cash gap without its largest drops", "| Dropped firms | n | mean gap [95% CI] | t-test p | Wilcoxon p |", "|---|---|---|---|---|"]
L += [f"| {x['dropped_firms'] or 'none'} | {x['n']} | {fm(x['mean_gap'])} {fc(x['mean_gap_ci95'])} | {fp(x['p_ttest'])} | {fp(x['p_wilcoxon'])} |" for x in CASH_LOO]
(HERE / "tables.md").write_text("# Generated by analyze.py. A minus B per shop; negative means A is lower.\n" + "\n".join(L) + "\n")
print("\n".join(L))
print(json.dumps(plain({"cuts": CUTS, "units_pct": UNITS_PCT, "refusals": REFUSAL}), indent=0))
print("\nSCORE", json.dumps(plain(SCORE), indent=0))
print(json.dumps(REFUSAL))
print("FRIEDMAN", plain(FRIED))
