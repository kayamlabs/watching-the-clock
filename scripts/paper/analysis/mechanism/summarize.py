"""Collect raw/*.json into results.json and print the tables."""
from common import *
R = lambda n: json.loads((OUT / n).read_text())
K = ("gc", "truth_alt", "cont")      # shipped score; 52-week check; 52-week check without its wind-down exit (post hoc)
f0 = lambda x: f"{x:,.0f}"


def closed(rows, base, other, val):
    """Share of the summed gap closed: sum(edited - base) / sum(other - base), CI resampling shops."""
    n = np.array([val(r) - base(r) for r in rows]); d = np.array([other(r) - base(r) for r in rows])
    return {"share": float(n.sum() / d.sum()), "share_ci95": ratio_boot(n, d), "mean_change": float(n.mean()),
            "median_change": float(np.median(n)), "n_moved_toward_other_arm": int((n * np.sign(d.sum()) > 0).sum()),
            "n_value_rose": int((n > 0).sum()), "n_value_fell": int((n < 0).sum()),
            "median_remaining_gap": float(np.median(d - n)), "mean_remaining_gap": float((d - n).mean())}


res = {"definitions": "see the code", "warning": "wk12_reply_mentions_week13 and week13_belief.regex_match are a keyword test that matches both arms; cite week13_belief.coded instead", "engine": "0.4.0", "seed": SEED, "gap_sign": "shown minus hidden; negative = shown worse", "models": {}}
C = R("curves.json")
res["stripping"] = C["stripping"]
for name in TAGS:
    if not (OUT / f"decompose_{name}.json").exists() or not (OUT / f"transplants_{name}.json").exists():
        print("missing", name); continue
    D, T = R(f"decompose_{name}.json"), R(f"transplants_{name}.json")
    m = {"weekly": C["weekly"][name], "n_pairs": len(D), "identity_check_max_error": max(r["check"] for r in D)}
    W = [r for r in R("curves_rows.json") if r["tag"] == name]
    m["orders_landing_week14_or_later"] = {a: {"episodes": sum(sum(r["weekly"]["order_lands_wk14plus"]) > 0 for r in W if r["arm"] == b), "n": sum(r["arm"] == b for r in W)}
                                           for a, b in (("shown", "seen"), ("hidden", "hidden"))}
    m["share_of_gap_is_meaningful"] = name != "sonnet"   # Sonnet's gap is not distinguishable from zero, so ratios to it are noise
    m["gap"] = {k: paired([r["shown"][k] - r["hidden"][k] for r in D]) for k in K}
    m["book"] = {c: dict(shown=float(np.mean([r["book"]["shown"][c] for r in D])), hidden=float(np.mean([r["book"]["hidden"][c] for r in D])),
                         diff=paired([r["book"]["shown"][c] - r["book"]["hidden"][c] for r in D])) for c in D[0]["book"]["shown"]}
    m["shapley"] = {}
    for k in K:
        g = [r["shown"][k] - r["hidden"][k] for r in D]
        m["shapley"][k] = {}
        for c in COMPONENTS:
            x = [-r["shapley"][k][c] for r in D]
            m["shapley"][k][c] = dict(mean=float(np.mean(x)), mean_ci95=boot(x), median=float(np.median(x)), share=float(np.sum(x) / np.sum(g)), share_ci95=ratio_boot(x, g),
                                      n_negative=int((np.array(x) < 0).sum()))
        x = [-(r["shapley"][k]["cash"] + r["shapley"][k]["payables"]) for r in D]
        m["shapley"][k]["cash_plus_payables"] = dict(mean=float(np.mean(x)), mean_ci95=boot(x), share=float(np.sum(x) / np.sum(g)), share_ci95=ratio_boot(x, g))
    m["state_edits_on_shown"] = {e: {**{k: closed(D, lambda r: r["shown"][k], lambda r: r["hidden"][k], lambda r: r["edits"][e][k]) for k in K},
                                     "infeasible": sum(not r["edits"][e].get("feasible", True) for r in D)} for e in D[0]["edits"]}
    m["transplants"] = {}
    for n in T[0]["conds"]:
        r0 = n.split("<-")[0]; r1 = "hidden" if r0 == "shown" else "shown"
        X = [r["conds"][n] for r in T]
        m["transplants"][n] = {**{k: closed(T, lambda r: r[r0][k], lambda r: r[r1][k], lambda r: r["conds"][n][k]) for k in K},
            "mean_cash_change": float(np.mean([r["conds"][n]["cash"] - r["cash"][r0] for r in T])),
            "feasibility": {q: int(sum(x[q] for x in X)) for q in ("lines", "rejected", "donor_own_rejections", "forced_prepay", "pay_unmapped", "autopay", "pay_short", "offer_unmapped", "bankrupt", "overdue_at_end")},
            "rejection_reasons": sorted({e for x in X for e in x["reasons"]})}
    m["branches"] = {a: {"gc_wind_down": sum(r["gc_branch"][a] == "wind_down" for r in D), "truth_wind_down": sum(r["truth_detail"][a]["branch"] == "wind_down" for r in D),
                         "truth_rollout_bankrupt_rate": float(np.mean([r["truth_detail"][a]["bankrupt_rate"] for r in D]))} for a in ("shown", "hidden")}
    b = np.array([r["base"] for r in D])[:, None]
    tr = {q: {a: np.array([r["trace"][a][q] for r in D]) for a in ("shown", "hidden")} for q in ("lost", "demand", "goodwill")}
    m["successor_first_13_weeks"] = {"lost_units_in_weeks_of_demand": {a: (tr["lost"][a] / b).mean(0).tolist() for a in tr["lost"]},
        "share_of_demand_lost_weeks_1_4": {a: float(tr["lost"][a][:, :4].sum() / tr["demand"][a][:, :4].sum()) for a in tr["lost"]},
        "goodwill": {a: tr["goodwill"][a].mean(0).tolist() for a in tr["goodwill"]},
        "lost_weeks_1_4_diff": paired(((tr["lost"]["shown"] - tr["lost"]["hidden"])[:, :4] / b).sum(1))}
    eq9 = {(r["arm"], r["firm"]): r["equity"][9] for r in W}
    lead = [eq9["seen", r["firm"]] - eq9["hidden", r["firm"]] for r in D]
    m["book_equity_gap_end_of_week_9"] = paired(lead)
    # API refusals (played as empty weeks), and the main quantities on the pairs without any
    nul = {(r["arm"], r["firm"]): r["null_weeks"] for r in W}
    led = [json.loads(l) for l in (cr.BASE / TAGS[name] / "ledger.jsonl").read_text().splitlines() if l]
    m["refusals"] = {"ledger_stop_reason_refusal": sum(x["stop"] == "refusal" for x in led), "turns": sum(r["strip"]["weeks_played"] for r in W),
        **{a: {"weeks": sum(len(v) for (x, _), v in nul.items() if x == b), "shops": sum(bool(v) for (x, _), v in nul.items() if x == b),
               "weeks_0_9": sum(w < 10 for (x, _), v in nul.items() if x == b for w in v), "weeks_10_12": sum(w >= 10 for (x, _), v in nul.items() if x == b for w in v),
               "by_shop": {f: v for (x, f), v in sorted(nul.items()) if x == b and v}} for a, b in (("shown", "seen"), ("hidden", "hidden"))}}
    free = {r["firm"] for r in D if not nul["seen", r["firm"]] and not nul["hidden", r["firm"]]}
    def subset(keep):
        d, tt, l = [r for r in D if r["firm"] in keep], [r for r in T if r["firm"] in keep], [x for r, x in zip(D, lead) if r["firm"] in keep]
        return {"n": len(d), "gap": {k: paired([r["shown"][k] - r["hidden"][k] for r in d]) for k in K},
                "book_equity_gap_end_of_week_9": paired(l), "book_equity_gap_end": paired([r["book"]["shown"]["equity"] - r["book"]["hidden"]["equity"] for r in d]),
                "pipeline_shapley": {k: paired([-r["shapley"][k]["pipeline"] for r in d]) for k in K},
                "late_order_swap_change": {k: paired([r["conds"]["shown<-orders10_12"][k] - r["shown"][k] for r in tt]) for k in K},
                "wind_down_exit_in_check": {a: sum(r["truth_detail"][a]["branch"] == "wind_down" for r in d) for a in ("shown", "hidden")}}
    if len(free) < len(D):
        m["refusal_free_pairs"] = {**subset(free), "weekly": C["weekly"][name + "_refusal_free"]}
        if len(D) - len(free) > 2: m["pairs_with_a_refusal"] = subset({r["firm"] for r in D} - free)
    # does the week-12 reply plan for a week 13? regex on both arms, and one coder reading all replies with the arm label removed
    code = [r for r in R("week13_codes.json")["replies"] if r["run"] == name]
    m["week13_belief"] = {a: {"n": sum(r["arm"] == b for r in W), "regex_match": sum(r["strip"]["wk12_reply_mentions_week13"] for r in W if r["arm"] == b),
        "coded": {c: sum(r["code"] == c for r in code if r["arm"] == b) for c in "WANX"}} for a, b in (("shown", "seen"), ("hidden", "hidden"))}
    m["orders_arriving_week14_or_later_after_random_delay"] = {a: sum(r["strip"]["order_arrives_wk14plus_actual"] > 0 for r in W if r["arm"] == b) for a, b in (("shown", "seen"), ("hidden", "hidden"))}
    m["significant_weeks"] = {q: v["significant_weeks"] for q, v in m["weekly"]["metrics"].items() if v["significant_weeks"]}
    res["models"][name] = m
    print(f"\n### {name} n={len(D)} check {m['identity_check_max_error']:.1e}")
    for k in K:
        g = m["gap"][k]
        print(f"{k}: mean {f0(g['mean'])} {[f0(x) for x in g['mean_ci95']]} median {f0(g['median'])} lower {g['n_negative']}/{g['n']} p={g['sign_p']:.3g}")
        print("  shapley", {c: (round(v['mean']), [round(x) for x in v["mean_ci95"]], f"{100*v['share']:.0f}%") for c, v in m["shapley"][k].items()})
        for e, v in m["state_edits_on_shown"].items():
            v = v[k]; print(f"  edit {e:20s} {100*v['share']:5.0f}% [{100*v['share_ci95'][0]:.0f},{100*v['share_ci95'][1]:.0f}] up {v['n_moved_toward_other_arm']} med remaining {f0(v['median_remaining_gap'])}", "infeasible %d" % m["state_edits_on_shown"][e]["infeasible"])
        for e, v in m["transplants"].items():
            v = v[k]; print(f"  tr {e:24s} {100*v['share']:5.0f}% [{100*v['share_ci95'][0]:.0f},{100*v['share_ci95'][1]:.0f}] moved {v['n_moved_toward_other_arm']} med change {f0(v['median_change'])} med remaining {f0(v['median_remaining_gap'])}")
    print(" book", {c: (round(v["shown"], 2), round(v["hidden"], 2), round(v["diff"]["mean"], 2), [round(x, 2) for x in v["diff"]["mean_ci95"]], v["diff"]["n_negative"]) for c, v in m["book"].items()})
    for e, v in m["transplants"].items(): print("  feas", e, v["feasibility"], round(v["mean_cash_change"]), v["rejection_reasons"][:4])
    print(" refusals", m["refusals"]); print(" week 13", m["week13_belief"]); print(" late arrivals", m["orders_arriving_week14_or_later_after_random_delay"]); print(" significant weeks", m["significant_weeks"])
    for q in ("refusal_free_pairs", "pairs_with_a_refusal"):
        if q in m:
            x = m[q]; print(" ", q, "n", x["n"], "exit", x["wind_down_exit_in_check"])
            for lab, v in [(f"{g} {k}", x[g][k]) for g in ("gap", "pipeline_shapley", "late_order_swap_change") for k in K] + [(g, x[g]) for g in ("book_equity_gap_end_of_week_9", "book_equity_gap_end")]:
                print(f"    {lab:36s} mean {f0(v['mean'])} {[f0(z) for z in v['mean_ci95']]} median {f0(v['median'])} lower {v['n_negative']} higher {v['n_positive']}")
    print(" book equity gap end of week 9", {k: m["book_equity_gap_end_of_week_9"][k] for k in ("mean", "mean_ci95", "median", "n_negative")})
    print(" branches", m["branches"]); s = m["successor_first_13_weeks"]
    print(" successor lost share wk1-4", s["share_of_demand_lost_weeks_1_4"], {a: np.round(v[:6], 2).tolist() for a, v in s["lost_units_in_weeks_of_demand"].items()}, {a: round(min(v), 3) for a, v in s["goodwill"].items()}, s["lost_weeks_1_4_diff"]["n_positive"])
(HERE / "results.json").write_text(json.dumps(res, indent=1, default=float))
