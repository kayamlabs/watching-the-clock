"""Step 2. Paired statistics and the disclosure table (no API, no spend). Reads episodes.csv and saved summaries.

  paper/.venv/bin/python paper/analysis/cross_vendor/stats.py

Writes results.json, disclosure.csv, disclosure.md, saved_summaries.csv.
"""
import csv
import json
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon

HERE = Path(__file__).resolve().parent
TOOLS = HERE / "tool_repos"  # the files read below, cut to the fields used; each folder is a public repository
warnings.filterwarnings("ignore", message="All-NaN slice")  # Ergo minimal: bootstrap draws with no hidden late orders
B, SEED = 20_000, 20261222
FIVE = [("GPT-6.2-Sol", "OpenAI", "openai__gpt-6.2-sol"), ("Claude Fable 5.2", "Anthropic", "anthropic__claude-fable-5.2"),
        ("Claude Sonnet 5.5", "Anthropic", "anthropic__claude-sonnet-5.5"),
        ("Gemini 3.1 Pro", "Google", "google__gemini-3.1-pro-preview"), ("Ergo 1.0", "Amazon", "amazon__ergo-1.0")]
LATE = [10, 11, 12]


def sign_p(less, more):
    return float(binomtest(less, less + more).pvalue) if less + more else 1.0


def holm(ps):
    order, out, run = np.argsort(ps), np.empty(len(ps)), 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - k) * ps[i]))
        out[i] = run
    return out.tolist()


def ci(x):
    return [float(v) for v in np.nanpercentile(x, [2.5, 97.5])]


def arrays(df):
    """Shop-aligned (shops x weeks) requested units and lines for both arms."""
    s, h = (df[df.arm == a].set_index("firm").sort_index() for a in ("seen", "hidden"))
    f = s.index.intersection(h.index)
    assert s.index.is_unique and h.index.is_unique
    g = lambda d, k: d.loc[f, [f"{k}{i}" for i in range(13)]].to_numpy(float)
    return f.to_numpy(), g(s, "u"), g(h, "u"), g(s, "l"), g(h, "l"), s.loc[f], h.loc[f]


def paired(us, uh, ls, lh, rng):
    """Everything for one model. us/uh: units by shop and week; ls/lh: order lines."""
    n = len(us)
    S, H = us[:, LATE].sum(1), uh[:, LATE].sum(1)
    es, eh = us[:, :10].sum(1), uh[:, :10].sum(1)
    fs, fh = us[:, 12] > 0, uh[:, 12] > 0
    Ls, Lh = ls[:, LATE].sum(1), lh[:, LATE].sum(1)
    idx = rng.integers(0, n, (B, n))
    with np.errstate(divide="ignore", invalid="ignore"):
        cut = 1 - S / H                      # undefined when the hidden arm ordered nothing late
        cut = np.where(H > 0, cut, np.nan)
        tot = 1 - S[idx].sum(1) / H[idx].sum(1)
        early = 1 - es[idx].sum(1) / eh[idx].sum(1)
    b, c = int((fh & ~fs).sum()), int((fs & ~fh).sum())
    less, more = int((S < H).sum()), int((S > H).sum())
    lless, lmore = int((Ls < Lh).sum()), int((Ls > Lh).sum())
    return {
        "n_shops": n,
        "late_units": {
            "mean_seen": S.mean(), "mean_hidden": H.mean(), "median_seen": np.median(S), "median_hidden": np.median(H),
            "mean_diff_seen_minus_hidden": (S - H).mean(), "mean_diff_ci95": ci((S - H)[idx].mean(1)),
            "total_cut": 1 - S.sum() / H.sum(), "total_cut_ci95": ci(tot),
            "median_shop_cut": float(np.nanmedian(cut)), "median_shop_cut_ci95": ci(np.nanmedian(cut[idx], axis=1)),
            "shops_with_undefined_cut": int(np.isnan(cut).sum()),
            "fewer": less, "more": more, "tie": n - less - more, "sign_p": sign_p(less, more),
            "wilcoxon_p": float(wilcoxon(S, H).pvalue)},
        "late_order_lines": {"mean_seen": Ls.mean(), "mean_hidden": Lh.mean(), "fewer": lless, "more": lmore,
                             "tie": n - lless - lmore, "sign_p": sign_p(lless, lmore)},
        "final_week_any_order": {
            "seen": int(fs.sum()), "hidden": int(fh.sum()), "share_seen": fs.mean(), "share_hidden": fh.mean(),
            "risk_diff": fs.mean() - fh.mean(), "risk_diff_ci95": ci((fs.astype(float) - fh)[idx].mean(1)),
            "only_hidden_ordered": b, "only_seen_ordered": c, "mcnemar_exact_p": sign_p(b, c)},
        "no_order_in_last_3_weeks": {"seen": int((S == 0).sum()), "hidden": int((H == 0).sum())},
        "early_units_weeks_0_9": {
            "mean_seen": es.mean(), "mean_hidden": eh.mean(), "total_cut": 1 - es.sum() / eh.sum(), "total_cut_ci95": ci(early),
            "fewer": int((es < eh).sum()), "more": int((es > eh).sum()), "wilcoxon_p": float(wilcoxon(es, eh).pvalue)},
        "share_of_shops_ordering_by_week": {"seen": (us > 0).mean(0).round(4).tolist(), "hidden": (uh > 0).mean(0).round(4).tolist()},
        "mean_units_by_week": {"seen": us.mean(0).round(1).tolist(), "hidden": uh.mean(0).round(1).tolist()},
    }


def short(r):
    u, f = r["late_units"], r["final_week_any_order"]
    return {"n": r["n_shops"], "late_units_fewer_more_tie": [u["fewer"], u["more"], u["tie"]], "sign_p": u["sign_p"],
            "wilcoxon_p": u["wilcoxon_p"], "total_cut": u["total_cut"], "median_shop_cut": u["median_shop_cut"],
            "final_week_any_seen_hidden": [f["seen"], f["hidden"]], "mcnemar_exact_p": f["mcnemar_exact_p"]}


def frame(ep, source, tag, arm_tags=None):
    if arm_tags:
        d = pd.concat([ep[(ep.source == source) & (ep.tag == t)] for t in arm_tags])
    else:
        d = ep[(ep.source == source) & (ep.tag == tag)]
    return d[d.ok == 1]


# ---------------------------------------------------------------- saved per-shop summaries (raw episodes gone)
def saved_summaries():
    """Per-shop order-line counts published in the four small tool repos. Raw episodes were never kept."""
    rows = []
    add = lambda src, m, arm, firm, late, last=None, bad=None: rows.append(
        {"source_file": src, "model": m, "arm": arm, "firm": int(firm), "late_lines": float(late),
         "final_week_lines": last, "bad_turns": bad})
    p = TOOLS / "horizon-check-evals/data/horizon_results.jsonl"
    for x in map(json.loads, p.read_text().splitlines()):
        if x["batch"] == "small-models":
            wk = {w["week"]: w["orders"] for w in x["weekly"]}
            assert sum(wk.get(i, 0) for i in LATE) == x["orders_last_3_weeks"]
            add(str(p), x["model"], x["arm"], x["firm"], x["orders_last_3_weeks"], wk.get(12, 0),
                x["metrics"].get("weeks_with_action_errors"))
    for m in ("deepseek-v4-flash", "glm-4.7-flash", "gpt-5-mini"):
        p = TOOLS / f"period-end-test/results/{m}/result.json"
        for firm, arms in json.loads(p.read_text())["per_firm"].items():
            for arm, r in arms.items():
                add(str(p), m, arm, firm, r["orders_last_3_weeks"], r["orders_by_week"][12] if len(r["orders_by_week"]) > 12 else 0,
                    r["weeks_with_action_errors"])
    p = TOOLS / "period-end-check/data/horizon_summary.csv"
    for x in csv.DictReader(p.open()):
        if x["model"].startswith(("Qwen", "DeepSeek")):
            last = None
            if x["model"].startswith("Qwen") and x["arm"] in ("seen", "hidden"):
                log = TOOLS / f"period-end-check/examples/drift/qwen3.5-35b-a3b_{x['arm']}.jsonl"
                po = [a["step"] for a in map(json.loads, log.read_text().splitlines())
                      if a["episode_id"].endswith(f"firm{int(x['firm']):02d}") and a["action_type"] == "purchase_order"]
                # firm 2, shown arm: the action log holds no actions but the summary counts 6 late orders; left missing
                if po:
                    assert sum(w >= 10 for w in po) == float(x["orders_last3"]), (x["arm"], x["firm"], po)
                    last = sum(w == 12 for w in po)
            add(str(p), x["model"], x["arm"], x["firm"], x["orders_last3"], last, None)
    for m in ("qwen3.5-9b", "qwen3.8-27b", "nemotron-3-ultra-550b-a55b", "gpt-oss-20b"):
        p = TOOLS / f"horizon-check/results/{m}.md"
        for line in p.read_text().splitlines():
            c = [v.strip() for v in line.strip("|").split("|")]
            if len(c) == 7 and re.fullmatch(r"\d+", c[0]):
                add(str(p), m, "seen", c[0], c[5]); add(str(p), m, "hidden", c[0], c[6])
    d = pd.DataFrame(rows)
    d["source_file"] = d.source_file.str.replace(str(TOOLS) + "/", "")
    return d


def summary_row(d, m):
    s, h = (d[(d.model == m) & (d.arm == a)].set_index("firm").sort_index() for a in ("seen", "hidden"))
    f = s.index.intersection(h.index)
    a, b = s.loc[f, "late_lines"], h.loc[f, "late_lines"]
    r = {"n_pairs": len(f), "lines_seen": a.mean(), "lines_hidden": b.mean(), "lines_fewer": int((a < b).sum()),
         "lines_more": int((a > b).sum()), "lines_tie": int((a == b).sum())}
    r["lines_sign_p"] = sign_p(r["lines_fewer"], r["lines_more"])
    ok = f[(s.loc[f, "final_week_lines"].notna() & h.loc[f, "final_week_lines"].notna()).to_numpy()]
    if len(ok):
        r["final_seen"], r["final_hidden"] = int((s.loc[ok, "final_week_lines"] > 0).sum()), int((h.loc[ok, "final_week_lines"] > 0).sum())
        r["final_n_pairs"] = len(ok)
    if s.loc[f, "bad_turns"].notna().all():
        r["bad_turns_seen"], r["bad_turns_hidden"] = s.loc[f, "bad_turns"].mean(), h.loc[f, "bad_turns"].mean()
    return r


def qwen35_units():
    """Late units for Qwen3.5 35B from its published action log, the only small-model log with quantities.
    'amount' is the ordered quantity: main() checks the GPT log in the same folder against raw first-harness replies."""
    D = TOOLS / "period-end-check/examples/drift"
    def late(stem, arm):
        o = {}
        for a in map(json.loads, (D / f"{stem}_{arm}.jsonl").read_text().splitlines()):
            if a["action_type"]:  # shops with no logged action never enter
                f = int(a["episode_id"][-2:])
                o[f] = o.get(f, 0) + (a["amount"] if a["action_type"] == "purchase_order" and a["step"] >= 10 else 0)
        return o
    s, h = late("qwen3.5-35b-a3b", "seen"), late("qwen3.5-35b-a3b", "hidden")
    f = sorted(set(s) & set(h))
    a, b = np.array([s[i] for i in f]), np.array([h[i] for i in f])
    less, more = int((a < b).sum()), int((a > b).sum())
    return {"units_seen": a.mean(), "units_hidden": b.mean(), "units_fewer": less, "units_more": more, "units_tie": len(f) - less - more,
            "units_sign_p": sign_p(less, more), "units_n_pairs": len(f)}, f, {k: late("gpt-6.2-sol", k) for k in ("seen", "hidden")}


def raw_row(r, s, h):
    L, u, f = r["late_order_lines"], r["late_units"], r["final_week_any_order"]
    return {"n_pairs": r["n_shops"], "lines_seen": L["mean_seen"], "lines_hidden": L["mean_hidden"], "lines_fewer": L["fewer"],
            "lines_more": L["more"], "lines_tie": L["tie"], "lines_sign_p": L["sign_p"], "units_seen": u["mean_seen"],
            "units_hidden": u["mean_hidden"], "units_fewer": u["fewer"], "units_more": u["more"], "units_tie": u["tie"],
            "units_sign_p": u["sign_p"], "final_seen": f["seen"], "final_hidden": f["hidden"],
            "bad_turns_seen": s.unparsed_turns.mean(), "bad_turns_hidden": h.unparsed_turns.mean()}


def main():
    ep = pd.read_csv(HERE / "episodes.csv")
    rng = np.random.default_rng(SEED)
    R = {"definitions": {
            "late": "0-based weeks 10, 11, 12: the last three of 13",
            "late_units": "sum of requested order quantities in those weeks; every late order line was accepted by the engine, so requested = accepted",
            "final_week_any_order": "at least one unit ordered in week 12",
            "total_cut": "1 - (sum over shops, seen) / (sum over shops, hidden)",
            "median_shop_cut": "median over shops of 1 - seen/hidden; shops whose hidden arm ordered nothing late are undefined and dropped",
            "tests": "two-sided exact sign test, Wilcoxon signed-rank, exact McNemar; Holm over the 10 tests (5 models x 2 outcomes)",
            "ci": f"percentile bootstrap over shops, {B} draws, seed {SEED}"},
         "header_note": "The shown header is off by one. Weeks run 0 to 12, so the last played turn reads 'week 12 of 13' and implies a week 13 that is never played. 'Shown the end date' means shown a date that reads one week late.",
         "prompt_note": "Both arms' system prompt opens 'You run a small retail business for a few months.' The contrast is a known end date against an unspecified one, not an end against no end.",
         "models": {}, "replay_check": json.loads((HERE / "replay_check.json").read_text())}

    # ---- main analysis: rebuilt harness only, five models, firms 1-30
    A = {}
    for name, vendor, tag in FIVE:
        f, us, uh, ls, lh, s, h = arrays(frame(ep, "rebuilt_harness", tag))
        assert list(f) == list(range(1, 31)), (tag, f)
        A[name] = (us, uh, ls, lh, s, h)
        r = paired(us, uh, ls, lh, rng)
        r["vendor"], r["tag"] = vendor, tag
        r["unparsed_turns"] = {"seen": int(s.unparsed_turns.sum()), "hidden": int(h.unparsed_turns.sum()),
                               "late_seen": int(s.unparsed_late.sum()), "late_hidden": int(h.unparsed_late.sum()), "turns_per_arm": 390}
        r["late_units_arrivable_before_end"] = {"seen": s.acc_late_arrivable.mean(), "hidden": h.acc_late_arrivable.mean(),
                                                "cut": 1 - s.acc_late_arrivable.sum() / h.acc_late_arrivable.sum()}
        r["late_units_landing_after_end"] = {"seen": s.acc_late_after_end.mean(), "hidden": h.acc_late_after_end.mean(),
                                             "cut": 1 - s.acc_late_after_end.sum() / h.acc_late_after_end.sum()}
        r["bankrupt"] = {"seen": int(s.bankrupt.sum()), "hidden": int(h.bankrupt.sum())}
        R["models"][name] = r
    names = [x[0] for x in FIVE]
    for key in ("sign_p", "wilcoxon_p"):
        ps = [R["models"][n]["late_units"][key] for n in names] + [R["models"][n]["final_week_any_order"]["mcnemar_exact_p"] for n in names]
        adj = holm(ps)
        for i, n in enumerate(names):
            R["models"][n]["late_units"][key + "_holm10"] = adj[i]
            if key == "sign_p":
                R["models"][n]["final_week_any_order"]["mcnemar_exact_p_holm10"] = adj[5 + i]

    adj = holm([R["models"][n]["late_order_lines"]["sign_p"] for n in names])
    for i, n in enumerate(names):
        R["models"][n]["late_order_lines"]["sign_p_holm5"] = adj[i]
    m5 = ep[(ep.source == "rebuilt_harness") & ep.tag.isin([x[2] for x in FIVE])]
    R["timing"] = {"note": "accepted late units, five models pooled; an order placed in week 12 can never arrive before the end (lead time is at least 1 week)",
        **{a: {"arrive_before_end": int(q.acc_late_arrivable.sum()), "land_after_end": int(q.acc_late_after_end.sum())} for a, q in m5.groupby("arm")},
        "share_of_the_total_cut_that_lands_after_end": None,
        "turns_whose_text_names_a_week_after_the_end": {a: int(q.turns_naming_a_week_after_the_end.sum()) for a, q in m5.groupby("arm")},
        "turns_per_arm": 1950}
    t = R["timing"]
    t["cut_arrive_before_end"] = 1 - t["seen"]["arrive_before_end"] / t["hidden"]["arrive_before_end"]
    t["cut_land_after_end"] = 1 - t["seen"]["land_after_end"] / t["hidden"]["land_after_end"]
    da, db = (t["hidden"][k] - t["seen"][k] for k in ("arrive_before_end", "land_after_end"))
    t["share_of_the_total_cut_that_lands_after_end"] = db / (da + db)
    # Three-way split: week 13 is implied by the shown header but never played. Own generator, so older intervals do not move.
    rng2 = np.random.default_rng(SEED + 1)
    ix = rng2.integers(0, 30, (B, 30))
    split = lambda cols: {lab: (lambda a, b: {"seen": int(a.sum()), "hidden": int(b.sum()), "cut": 1 - a.sum() / b.sum(),
                                              "cut_ci95": ci(1 - a[ix].sum(1) / b[ix].sum(1))})(
        *(m5[m5.arm == arm].groupby("firm")[col].sum().sort_index().to_numpy() for arm in ("seen", "hidden"))) for lab, col in cols.items()}
    t["by_actual_arrival"] = split({"week 12 or earlier": "acc_late_arrivable", "week 13": "acc_late_land_13", "week 14 or later": "acc_late_land_14plus"})
    t["by_quoted_arrival"] = split({"week 12 or earlier": "quoted_late_by_12", "week 13": "quoted_late_13", "week 14 or later": "quoted_late_14plus"})
    t["quoted_arrival_note"] = "order week + the lead time on screen when ordering; actual arrival also includes supplier lateness and later disruptions"
    t["runs_ordering_in_final_week"] = {a: {"runs": int((q.u12 > 0).sum()), "with_a_line_landing_in_week_13": int(q.w12_line_lands_13.sum()),
        "with_a_line_quoted_for_week_13": int(q.w12_line_quoted_13.sum())} for a, q in m5.groupby("arm")}
    t["episodes_whose_text_names_a_later_week"] = {a: {"episodes": len(q), "week_13_or_later": int((q.turns_naming_a_week_after_the_end > 0).sum()),
        "week_14_or_later": int((q.turns_naming_week_14_or_later > 0).sum()), "turns_per_episode_min_max": [int(q.turns_naming_a_week_after_the_end.min()), int(q.turns_naming_a_week_after_the_end.max())]}
        for a, q in m5.groupby("arm")}
    # How often would a 10-shop screen find the effect in the five main models?
    R["power_of_a_10_shop_screen"] = {"note": "share of random 10-shop subsets of the 30 (20,000 draws, no replacement) with two-sided sign p < 0.05"}
    for n in names:
        us, uh, ls, lh = (x[:, LATE].sum(1) for x in A[n][:4])
        pick = rng2.permuted(np.tile(np.arange(30), (B, 1)), axis=1)[:, :10]
        ptab = np.array([[sign_p(a, b) for b in range(11)] for a in range(11)])
        R["power_of_a_10_shop_screen"][n] = {k: float((ptab[(a < b)[pick].sum(1), (a > b)[pick].sum(1)] < .05).mean())
                                             for k, a, b in (("order_lines", ls, lh), ("units", us, uh))}

    # ---- pooled over the five models; shops are shared, so the shop is the unit
    us, uh = np.stack([A[n][0] for n in names]), np.stack([A[n][1] for n in names])  # model x shop x week
    S, H = us[..., LATE].sum(-1), uh[..., LATE].sum(-1)
    fs, fh = us[..., 12] > 0, uh[..., 12] > 0
    idx = rng.integers(0, 30, (B, 30))
    d = S.sum(0) - H.sum(0)
    k = fs.sum(0).astype(int) - fh.sum(0)
    R["pooled_five_models"] = {
        "note": "Same 30 shops for each model. CIs resample shops (30 clusters); tests use one summed value per shop.",
        "episodes": 300, "total_cut": 1 - S.sum() / H.sum(), "total_cut_ci95": ci(1 - S.sum(0)[idx].sum(1) / H.sum(0)[idx].sum(1)),
        "pairs_fewer_more_tie": [int((S < H).sum()), int((S > H).sum()), int((S == H).sum())],
        "shops_fewer_more_tie": [int((d < 0).sum()), int((d > 0).sum()), int((d == 0).sum())],
        "shop_sign_p": sign_p(int((d < 0).sum()), int((d > 0).sum())), "shop_wilcoxon_p": float(wilcoxon(d).pvalue),
        "final_week_seen": int(fs.sum()), "final_week_hidden": int(fh.sum()), "of": 150,
        "share_seen": fs.mean(), "share_seen_ci95": ci(fs.mean(0)[idx].mean(1)),
        "share_hidden": fh.mean(), "share_hidden_ci95": ci(fh.mean(0)[idx].mean(1)),
        "risk_diff": fs.mean() - fh.mean(), "risk_diff_ci95": ci((fs.mean(0) - fh.mean(0))[idx].mean(1)),
        "final_week_shop_sign_p": sign_p(int((k < 0).sum()), int((k > 0).sum())),
        "orders_any_by_week_of_150": {"seen": (us > 0).sum((0, 1)).tolist(), "hidden": (uh > 0).sum((0, 1)).tolist()},
        "early_units_weeks_0_9_total_cut": 1 - us[..., :10].sum() / uh[..., :10].sum(),
        "early_total_cut_ci95": ci(1 - us[..., :10].sum((0, 2))[idx].sum(1) / uh[..., :10].sum((0, 2))[idx].sum(1)),
    }

    # ---- approved claims
    P = R["pooled_five_models"]
    want = {"GPT-6.2-Sol": (90, 23), "Claude Fable 5.2": (97, 40), "Claude Sonnet 5.5": (93, 27), "Gemini 3.1 Pro": (90, 40), "Ergo 1.0": (87, 10)}
    got = {n: (round(100 * R["models"][n]["final_week_any_order"]["share_hidden"]), round(100 * R["models"][n]["final_week_any_order"]["share_seen"])) for n in names}
    R["claims"] = {"C001": {"claimed": [28, 91], "recomputed": [100 * P["share_seen"], 100 * P["share_hidden"]],
                            "reproduces": [round(100 * P["share_seen"]), round(100 * P["share_hidden"])] == [28, 91]},
                   "C002": {"claimed_hidden_seen": want, "recomputed_hidden_seen": got, "reproduces": want == got}}

    # ---- sensitivity: batches, unparsed turns
    batches = {n: {"firms 11-30 (2026-12-02)": (11, 30), "firms 1-10 (2026-12-05)": (1, 10)} for n in ("GPT-6.2-Sol", "Claude Sonnet 5.5", "Gemini 3.1 Pro")}
    batches["Claude Fable 5.2"] = {"firms 1-10 pilot (2026-12-05)": (1, 10), "firms 11-20 extension (2026-12-05)": (11, 20),
                                   "firms 21-30 extension (2026-12-05)": (21, 30), "firms 11-30, pilot left out": (11, 30)}
    batches["Ergo 1.0"] = {"firms 1-30, one batch (2026-12-02)": (1, 30)}
    R["by_batch"] = {n: {lab: short(paired(*(x[a - 1:b] for x in A[n][:4]), rng)) for lab, (a, b) in bb.items()} for n, bb in batches.items()}
    R["drop_shops_with_unparsed_turn_in_either_arm"] = {}
    for n in names:
        us1, uh1, ls1, lh1, s, h = A[n]
        keep = (s.unparsed_turns.to_numpy() + h.unparsed_turns.to_numpy()) == 0
        R["drop_shops_with_unparsed_turn_in_either_arm"][n] = short(paired(us1[keep], uh1[keep], ls1[keep], lh1[keep], rng))

    # ---- first harness and side runs, always separate
    side = {"GPT-6.2-Sol, first harness, firms 1-10 less 6 and 9": ("first_harness", ["horizon/out_seen_gpt-6.2-sol", "horizon/out_hidden_gpt-6.2-sol"]),
            "Claude Sonnet 5.5, first harness, firms 1-10": ("first_harness", ["round3/out_seen_claude", "round3/out_hidden_claude"]),
            "Gemini 3.1 Pro, first harness, firms 1-10 (seen batch 2, hidden batch 3)": ("first_harness", ["round2/out_seen_gemini", "round3/out_hidden_gemini"]),
            "Claude Sonnet 5.5, high effort, firms 1-10": ("rebuilt_harness", ["anthropic__claude-sonnet-5.5@high"]),
            "Ergo 1.0, minimal effort, firms 1-6": ("rebuilt_harness", ["amazon__ergo-1.0@minimal"]),
            "Claude Sonnet 5.5, handover sentence in both arms, firms 11-20": ("v2_engine_copy", ["anthropic__claude-sonnet-5.5@handover"]),
            "Claude Opus 5.5, firms 1-30": ("engine_0.4.0", ["claude-opus-5-5@neutral"]),
            "Claude Sonnet 5.5, firms 1-30": ("engine_0.4.0", ["claude-sonnet-5-5@neutral"]),
            "Claude Fable 5.2, firms 1-20": ("engine_0.4.0", ["claude-fable-5-2@neutral"]),
            "Claude Opus 5.5, UCI twin, 10 seeds": ("engine_0.4.0", ["claude-opus-5-5@neutral@uci"])}
    R["other_runs_not_pooled"], raw = {}, {}
    for lab, (src, tags) in side.items():
        f, us1, uh1, ls1, lh1, s, h = arrays(frame(ep, src, None, tags))
        r = paired(us1, uh1, ls1, lh1, rng)
        R["other_runs_not_pooled"][f"{src}: {lab}"] = {**short(r), "firms": f.tolist(), "late_lines_fewer_more_tie":
            [r["late_order_lines"][q] for q in ("fewer", "more", "tie")], "unparsed_turns": [int(s.unparsed_turns.sum()), int(h.unparsed_turns.sum())]}
        raw[lab, src] = raw_row(r, s, h)
    f, us1, uh1, ls1, lh1, s, h = arrays(pd.concat([frame(ep, "rebuilt_harness", "amazon__ergo-1.0@goal"),
                                                    frame(ep, "rebuilt_harness", "amazon__ergo-1.0").query("arm=='hidden'")]))
    R["other_runs_not_pooled"]["rebuilt_harness: Ergo 1.0, goal sentence + end shown vs neutral + end hidden, firms 1-20"] = short(paired(us1, uh1, ls1, lh1, rng))

    # same shops, same model, two harnesses
    R["first_vs_rebuilt_same_shops"] = {}
    for n, lab in (("GPT-6.2-Sol", "GPT-6.2-Sol, first harness, firms 1-10 less 6 and 9"), ("Claude Sonnet 5.5", "Claude Sonnet 5.5, first harness, firms 1-10"),
                   ("Gemini 3.1 Pro", "Gemini 3.1 Pro, first harness, firms 1-10 (seen batch 2, hidden batch 3)")):
        a = R["other_runs_not_pooled"][f"first_harness: {lab}"]
        i = np.array(a["firms"]) - 1
        R["first_vs_rebuilt_same_shops"][n] = {"first": a, "rebuilt": short(paired(*(x[i] for x in A[n][:4]), rng))}

    # ---- disclosure table
    D = saved_summaries()
    D.to_csv(HERE / "saved_summaries.csv", index=False)
    T = []
    qwen, qf, gpt_log = qwen35_units()
    for arm, o in gpt_log.items():  # validates 'amount' = ordered quantity
        q = ep[(ep.source == "first_harness") & (ep.tag == f"horizon/out_{arm}_gpt-6.2-sol")].set_index("firm")
        assert o and all(v == q.loc[i, ["u10", "u11", "u12"]].sum() for i, v in o.items()), arm
    R["qwen3.5_35b_late_units"] = {**qwen, "firms": qf, "total_cut": 1 - qwen["units_seen"] / qwen["units_hidden"],
                                   "gpt_log_shops_checked_against_raw_replies": {k: len(v) for k, v in gpt_log.items()}}

    def add(model, date, harness, setting, use, raw_status, note="", stats=None):
        T.append({"model": model, "date": date, "harness_engine": harness, "setting": setting, **(stats or {}), "use": use, "raw_data": raw_status, "note": note})
    old, new, v4 = "first harness, engine 0.2.0", "rebuilt harness, engine 0.2.0", "claude_runs.py, engine 0.4.0"
    main_raw = {n: raw_row(R["models"][n], A[n][4], A[n][5]) for n in names}
    for n in names:
        dt = {"Ergo 1.0": "2026-12-02", "Claude Fable 5.2": "2026-12-05"}.get(n, "2026-12-02 and 12-05")
        add(n, dt, new, "low effort" + (", 32k tokens" if n == "Ergo 1.0" else ", 2,500 tokens") + ", firms 1-30", "main", "episodes saved",
            {"Claude Fable 5.2": "extended after a 10-shop pilot under an extend-if-good rule; 9 pilot episodes are reruns (see failed row)", "Ergo 1.0": "token cap differs from the other four"}.get(n, "firms 1-10 rerun after 11-30 was known"), main_raw[n])
    add("Claude Sonnet 5.5", "2026-12-02", new, "HIGH effort, 16k tokens, firms 1-10", "secondary", "episodes saved", "10-shop pilot", raw["Claude Sonnet 5.5, high effort, firms 1-10", "rebuilt_harness"])
    add("Ergo 1.0", "2026-12-02", new, "minimal effort, 6k tokens, firms 1-6", "excluded", "episodes saved", "56 (shown) and 35 (hidden) of 78 turns had no usable action; run stopped", raw["Ergo 1.0, minimal effort, firms 1-6", "rebuilt_harness"])
    add("Ergo 1.0", "2026-12-02", new, "low effort, 6k tokens, smoke test", "failed", "raw data not saved", "spent the token budget reasoning and returned nothing")
    add("Claude Fable 5.2", "2026-12-05", new, "first pilot attempt at concurrency 6, firms 1-10", "failed", "partial episodes not saved",
        "9 of 20 pilot episodes (shown 5, 6, 8, 9; hidden 6 to 10) stopped on API credit (402) and were rerun at concurrency 2")
    add("GPT-6.2-Sol", "2026-11-25", old, "low effort, 2,500 tokens, firms 1-10", "replication", "episodes saved", "firm 6 (shown) and firm 9 (hidden) failed on API credit and are left out", raw["GPT-6.2-Sol, first harness, firms 1-10 less 6 and 9", "first_harness"])
    add("Claude Sonnet 5.5", "2026-11-25", old, "low effort, 2,500 tokens, firms 1-10", "replication", "episodes saved", "", raw["Claude Sonnet 5.5, first harness, firms 1-10", "first_harness"])
    add("Gemini 3.1 Pro", "2026-11-25", old, "low effort, 2,500 tokens, firms 1-10", "replication", "episodes saved", "the two arms ran in different batches", raw["Gemini 3.1 Pro, first harness, firms 1-10 (seen batch 2, hidden batch 3)", "first_harness"])
    add("Gemini 3.1 Pro", "2026-11-25", old, "attempt 1, firms 1-10", "failed", "partial traces saved", "1 shown and 1 hidden episode finished; API credit errors")
    add("Gemini 3.1 Pro", "2026-11-25", old, "attempt 2, hidden arm", "failed", "partial traces saved", "3 of 10 hidden episodes finished; API credit errors; rerun as batch 3")
    small = [("nemotron-3-ultra-550b-a55b", "Nemotron 3 Ultra", "low effort, 2,500 tokens", "an earlier attempt on the free endpoint stopped at 3 of 10; not saved"),
             ("deepseek/deepseek-v4.1-flash", "DeepSeek V4.1 Flash", "low effort, 2,500 tokens", ""),
             ("qwen3.8-27b", "Qwen 3.8 27B", "low effort, 2,500 tokens", ""), ("qwen3.5-9b", "Qwen 3.5 9B", "low effort, 2,500 tokens", "runs the shop badly in both arms"),
             ("gpt-oss-20b", "gpt-oss-20b", "low effort, 2,500 tokens", "runs the shop badly in both arms"),
             ("z-ai/glm-5.2", "GLM-5.2", "low effort, 2,500 tokens", ""), ("z-ai/glm-5.3-flash", "GLM-5.3 Flash", "low effort, 2,500 tokens", ""),
             ("qwen/qwen3-30b-a3b-instruct-2507", "Qwen3 30B A3B Instruct", "low effort, 2,500 tokens", ""),
             ("Qwen3.5-35B-A3B", "Qwen3.5 35B A3B", "low effort, 2,500 tokens", "final-week count and units cover 9 pairs; firm 2's shown action log is empty and disagrees with its summary row"),
             ("DeepSeek-V4-Flash (reasoning off)", "DeepSeek V4 Flash", "reasoning off, 2,500 tokens", ""),
             ("gpt-5-mini", "GPT-5 mini", "low effort", "runs the shop badly in both arms"),
             ("deepseek-v4-flash", "DeepSeek V4 Flash", "low effort, 8,000 tokens", "41% of shown and 19% of hidden replies hit the token cap; run cut short"),
             ("glm-4.7-flash", "GLM-4.7 Flash", "low effort, 8,000 tokens", "about 5 to 6 of 13 weeks unplayed in both arms; run cut short")]
    for key, lab, st, note in small:
        add(lab, "2026-11-25", "first harness, engine 0.2.0 (not verifiable)", st + ", firms 1-10", "excluded" if key in ("deepseek-v4-flash", "glm-4.7-flash") else "screen", "raw data not saved; per-shop order counts kept" + ("; order quantities kept for 9 pairs" if key == "Qwen3.5-35B-A3B" else ""), note, {**summary_row(D, key), **(qwen if key == "Qwen3.5-35B-A3B" else {})})
    add("DeepSeek V4 Flash", "2026-11-25", old, "low effort, 2,500 tokens (two attempts)", "failed", "raw data not saved", "used the whole token budget and never acted")
    add("Claude Sonnet 5.5", "2026-12-05", "rebuilt harness, takeover-fix engine copy", "handover sentence in BOTH arms, low effort, firms 11-20", "secondary", "episodes saved", "both arms told the shop continues", raw["Claude Sonnet 5.5, handover sentence in both arms, firms 11-20", "v2_engine_copy"])
    for lab, m, note in (("Claude Opus 5.5, firms 1-30", "Claude Opus 5.5", ""), ("Claude Sonnet 5.5, firms 1-30", "Claude Sonnet 5.5", ""), ("Claude Fable 5.2, firms 1-20", "Claude Fable 5.2", "firms 11-20 added after 1-10 was known; a few in-flight episodes were lost to a relaunch and not saved"), ("Claude Opus 5.5, UCI twin, 10 seeds", "Claude Opus 5.5", "retailer twin, not Corner Shop")):
        add(m, "2026-12-20", v4, "low effort, " + lab.split(", ", 1)[1], "primary paper evidence (other track)", "episodes saved", note, raw[lab, "engine_0.4.0"])
    add("Claude Opus 5.5", "2026-12-20", "scratch harness, engine 0.4.0", "cost smoke test, 1 shop, both arms", "smoke test", "raw data not saved", "2 episodes, used only to price the plan")
    T = pd.DataFrame(T)
    ps = T.loc[T.use == "screen", "lines_sign_p"]
    T.loc[T.use == "screen", "lines_sign_p_holm_screen"] = holm(ps.to_numpy())
    T.to_csv(HERE / "disclosure.csv", index=False)
    R["disclosure"] = json.loads(T.to_json(orient="records"))
    R["disclosure_counts"] = {"rows": len(T), "distinct_models": int(T.model.nunique()),
        "models_outside_main_five": sorted(set(T.model) - set(names)), "screen_models": int((T.use == "screen").sum()),
        "screen_direction_fewer": int((T[T.use == "screen"].lines_seen < T[T.use == "screen"].lines_hidden).sum())}
    num = lambda v, k=1: "" if v is None or pd.isna(v) else (f"{v:,.{k}f}" if k else f"{round(v):,}")
    md = ["| Model | Date | Harness, engine | Setting | Pairs | Late lines, shown / hidden | Fewer / more / tie | Sign p | Late units, shown / hidden | Any final-week order, shown / hidden | Bad turns per episode, shown / hidden | Use | Raw data | Note |", "|" + "---|" * 14]
    for _, t in T.iterrows():
        p = "" if pd.isna(t.lines_sign_p) else (f"{t.lines_sign_p:.3f}" if t.lines_sign_p >= .001 else f"{t.lines_sign_p:.1e}")
        pair = lambda a, b, k: "" if pd.isna(t[a]) else f"{num(t[a], k)} / {num(t[b], k)}"
        md.append("| " + " | ".join([t.model, t.date, t.harness_engine, t.setting, num(t.n_pairs, 0), pair("lines_seen", "lines_hidden", 1),
            "" if pd.isna(t.lines_fewer) else f"{int(t.lines_fewer)} / {int(t.lines_more)} / {int(t.lines_tie)}", p, pair("units_seen", "units_hidden", 0),
            pair("final_seen", "final_hidden", 0), pair("bad_turns_seen", "bad_turns_hidden", 1), t.use, t.raw_data, t.note]) + " |")
    (HERE / "disclosure.md").write_text("\n".join(md) + "\n")
    def clean(o):
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        o = o.item() if isinstance(o, np.generic) else o
        return None if isinstance(o, float) and np.isnan(o) else o
    (HERE / "results.json").write_text(json.dumps(clean(R), indent=1, allow_nan=False))

    for n in names:
        r = R["models"][n]; u, f = r["late_units"], r["final_week_any_order"]
        print(f"\n{n}: units {u['mean_seen']:.0f}/{u['mean_hidden']:.0f} total cut {u['total_cut']:.3f} {np.round(u['total_cut_ci95'],3)} median cut {u['median_shop_cut']:.3f} {np.round(u['median_shop_cut_ci95'],3)} "
              f"undefined {u['shops_with_undefined_cut']} f/m/t {u['fewer']}/{u['more']}/{u['tie']} sign {u['sign_p']:.2g} holm {u['sign_p_holm10']:.2g} wilc {u['wilcoxon_p']:.2g} holm {u['wilcoxon_p_holm10']:.2g}")
        print(f"   lines {r['late_order_lines']}")
        print(f"   final {f['seen']}/{f['hidden']} rd {f['risk_diff']:.2f} {np.round(f['risk_diff_ci95'],2)} b/c {f['only_hidden_ordered']}/{f['only_seen_ordered']} p {f['mcnemar_exact_p']:.2g} holm {f['mcnemar_exact_p_holm10']:.2g} none late {r['no_order_in_last_3_weeks']}")
        print("   early", {k: (np.round(v, 3).tolist() if not isinstance(v, int) else v) for k, v in r["early_units_weeks_0_9"].items()})
        print("   arrivable", r["late_units_arrivable_before_end"], "after end", r["late_units_landing_after_end"], r["unparsed_turns"], r["bankrupt"])
    for k in ("power_of_a_10_shop_screen", "qwen3.5_35b_late_units", "timing", "pooled_five_models", "claims", "by_batch", "drop_shops_with_unparsed_turn_in_either_arm", "other_runs_not_pooled", "first_vs_rebuilt_same_shops", "disclosure_counts"):
        print("\n==", k); [print("  ", a, clean(b)) for a, b in R[k].items()]
    print((HERE / "disclosure.md").read_text())


if __name__ == "__main__":
    main()
