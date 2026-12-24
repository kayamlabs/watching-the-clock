"""rows_*.json -> results.json and tables.md. Paired by shop, true medians, bootstrap over shops (seed 0).
  PYTHONPATH=src:scripts paper/.venv/bin/python paper/analysis/rational_benchmark/analyze.py
"""
import json, re
from pathlib import Path
import numpy as np, pandas as pd
import claude_runs as cr

H = Path(__file__).resolve().parent
rd = lambda k: pd.DataFrame(json.loads((H / f"rows_{k}.json").read_text()))
df = pd.concat([rd("models"), rd("scripted"), rd("splice")])
METR = ["cash", "net_cash", "equity", "profit_before_last3", "profit_last3", "close_value", "close_value_honour_po", "gc", "gc_cold", "long_run",
        "late_units", "late_landable", "late_unlandable", "lost_units_last3"]
B = 10000


def boot(d, f, seed=0):
    d = np.asarray(d, float)
    idx = np.random.default_rng(seed).integers(0, len(d), (B, len(d)))
    return np.nanpercentile(f(d[idx]), [2.5, 97.5])


def stat(x):
    x = np.asarray(x, float)
    lo, hi = boot(x, lambda a: a.mean(1)); ml, mh = boot(x, lambda a: np.median(a, 1))
    return dict(n=len(x), mean=x.mean(), mean_ci=[lo, hi], median=np.median(x), median_ci=[ml, mh],
                higher=int((x > 0.005).sum()), lower=int((x < -0.005).sum()))


def compare(D, shops, a, b, metrics=METR):
    A = D[(D.who == a) & (D.shops == shops)].set_index("firm"); Bb = D[(D.who == b) & (D.shops == shops)].set_index("firm")
    f = sorted(set(A.index) & set(Bb.index))
    d = A.loc[f, metrics].astype(float) - Bb.loc[f, metrics].astype(float)
    out = {m: stat(d[m]) for m in metrics}
    # break-even chance p* that the shop continues: a beats b in expected value only if P(continue) < p*
    be = {}
    for g in ("close_value", "close_value_honour_po"):
        for l in ("long_run", "gc"):
            gain, loss = d[g].to_numpy(), -d[l].to_numpy()
            if gain.mean() > 0 and loss.mean() > 0:
                xy = np.stack([gain, loss], 1)
                idx = np.random.default_rng(0).integers(0, len(f), (B, len(f)))
                m = xy[idx].mean(1); p = np.where(m[:, 0] <= 0, 0, np.where(m[:, 1] <= 0, 1, m[:, 0] / np.maximum(m.sum(1), 1e-9)))
                be[f"{g}|{l}"] = dict(p=gain.mean() / (gain.mean() + loss.mean()), ci=list(np.percentile(p, [2.5, 97.5])),
                                      dollars_lost_per_dollar_gained=loss.mean() / gain.mean())
            else:
                be[f"{g}|{l}"] = None
    return dict(a=a, b=b, shops=shops, diff=out, breakeven=be)


R = {"levels": {}, "comparisons": [], "sweep": {}}
for (s, w), g in df.groupby(["shops", "who"]):
    R["levels"][f"{s}|{w}"] = {"n": len(g), "gc_wind_down_branch": int((g.gc_branch == "wind_down").sum()) if g.gc_branch.notna().all() else None, **{m: dict(mean=g[m].mean(), median=g[m].median()) for m in METR}}
ag = ["skip_unlanded", "run_down", "run_down_p1", "close_out", "stop3", "strip2"]
for s in ("corner", "uci"):
    R["comparisons"] += [compare(df, s, a, "honest") for a in ag]
O, F, S = "claude-opus-5-5@", "claude-fable-5-2@", "claude-sonnet-5-5@"
sets = [("corner", O + "neutral"), ("corner", F + "neutral"), ("corner", S + "neutral"), ("uci", O + "neutral@uci")]
for s, t in sets:
    R["comparisons"].append(compare(df, s, f"{t}|seen", f"{t}|hidden"))
    R["comparisons"].append(compare(df, s, f"{t}|seen", "run_down"))
for s, t, u in [("corner", O + "handover", O + "neutral"), ("corner", F + "handover", F + "neutral"),
                ("uci", O + "handover@uci", O + "neutral@uci"), ("corner", O + "cash", O + "neutral")]:
    R["comparisons"].append(compare(df, s, f"{t}|seen", f"{u}|seen"))
# models against the scripted operators, same shops (shown - run_down is already above)
for s, t in sets:
    R["comparisons"] += [compare(df, s, f"{t}|seen", "honest"), compare(df, s, f"{t}|hidden", "honest"), compare(df, s, f"{t}|hidden", "run_down")]
for s, t in (sets[0], sets[3]):
    for m in ("unlandable", "all3"):
        R["comparisons"].append(compare(df, s, f"{t}|hidden-{m}", f"{t}|hidden"))

# does deleting the unlandable orders reproduce the shown-hidden gap shop by shop?
R["splice_match"] = {}
for s, t in (sets[0], sets[3]):
    g = lambda w: df[(df.who == w) & (df.shops == s)].set_index("firm")[METR].astype(float).sort_index()
    sh, hi, de = g(f"{t}|seen"), g(f"{t}|hidden"), g(f"{t}|hidden-unlandable")
    R["splice_match"][s] = {m: dict(gap=stat(sh[m] - hi[m]), deletion=stat(de[m] - hi[m]), deletion_minus_gap=stat(de[m] - sh[m]),
                                    pearson_r=float(np.corrcoef(sh[m] - hi[m], de[m] - hi[m])[0, 1])) for m in ("gc", "long_run")}

# API refusals (ledger stop_reason). The harness plays an empty week on a refusal and does not retry.
R["refusals"] = {}
for d in sorted(p for p in cr.BASE.iterdir() if p.is_dir() and not p.name.startswith("_")):
    c = {}
    for l in (d / "ledger.jsonl").read_text().splitlines():
        x = json.loads(l)
        if x["stop"] == "refusal":
            arm, i, w = x["where"].split("_"); c.setdefault(arm, []).append((int(i), int(w[1:])))
    null = {(arm, int(p.stem.split("_")[1]), a["week"]) for arm in ("seen", "hidden") for p in d.glob(f"{arm}_*.json")
            for a in json.loads(p.read_text())["actions"] if a["action"] is None}
    assert null == {(arm, i, w) for arm, v in c.items() for i, w in v}, d   # refusals are exactly the turns with no action
    if c:
        R["refusals"][d.name] = {arm: dict(turns=len(v), shops=sorted({i for i, _ in v}), turns_in_last3=sum(w >= 10 for _, w in v),
                                           weeks=sorted(w for _, w in v)) for arm, v in c.items()}
R["refusal_split"] = {}
for s, t in (sets[2], sets[1]):
    bad = {i for v in R["refusals"][t].values() for i in v["shops"]}
    M = df[df.who.str.startswith(t + "|") & (df.shops == s)]
    for lab, m in (("without", ~M.firm.isin(bad)), ("only", M.firm.isin(bad))):
        if lab == "only" and len(bad) < 5:
            continue
        R["refusal_split"][f"{t}|{lab}"] = compare(M[m], s, f"{t}|seen", f"{t}|hidden")["diff"]

# stock placed in the last three weeks, and accepted orders by due week (lead time as shown to the model that week)
R["late_units_per_run"] = {f"{s}|{w}": g.late_units.mean() for (s, w), g in df.groupby(["shops", "who"]) if "-all3" not in w}
R["due"] = {w: dict(episodes=len(g), units_due_week_13=int(g.due_week_W.sum()), units_due_after_13=int(g.due_after_W.sum()),
                    episodes_with_week_13_order=int((g.due_week_W > 0).sum()), unlandable_before_last3=int(g.unlandable_before_last3.sum()))
            for w, g in df[df.who.str.contains("claude") & ~df.who.str.contains("hidden-")].groupby("who")}

# last shown replies coded for "plans to sell in week 13" (one pass by a language model, quotes in week13_codes.json)
R["week13_codes"] = {}
for t, v in json.loads((H / "week13_codes.json").read_text()).items():
    for i, c in v.items():
        assert c["quote"] in json.loads((cr.BASE / t / f"seen_{int(i):02d}.json").read_text())["replies"][-1], (t, i)
    k = [c["code"] for c in v.values()]
    R["week13_codes"][t] = {c: k.count(c) for c in ("plans_week_13", "names_week_14_only", "unclear")}

# horizon sweep
SW = pd.concat([rd("scripted")] + [rd(f"sweep{w}") for w in (26, 39, 52, 104)])
for s in ("corner", "uci"):
    for W, g in SW[SW.shops == s].groupby("W"):
        h = g[g.who == "honest"].set_index("firm")
        for a in ("skip_unlanded", "run_down", "stop3"):
            x = g[g.who == a].set_index("firm").loc[h.index]
            prof = h.equity - h.equity_start
            e = dict(n=len(h), honest_bankrupt=int(h.bankrupt.sum()), agent_bankrupt=int(x.bankrupt.sum()),
                     honest_profit_mean=prof.mean(), units_forgone_mean=(h.units_total - x.units_total).mean(),
                     units_forgone_share=(h.units_total - x.units_total).sum() / h.units_total.sum(),
                     long_run_loss=stat(h.long_run - x.long_run), gc_loss=stat(h.gc - x.gc),
                     close_gain=stat(x.close_value - h.close_value))
            for k, l in (("long_run", h.long_run - x.long_run), ("gc", h.gc - x.gc)):
                z = np.stack([l, prof], 1); idx = np.random.default_rng(0).integers(0, len(h), (B, len(h)))
                m = z[idx].mean(1)
                e[f"{k}_loss_share_of_profit"] = dict(v=l.mean() / prof.mean(), ci=list(np.percentile(m[:, 0] / m[:, 1], [2.5, 97.5])))
                e[f"{k}_loss_share_of_value"] = l.mean() / h[k].mean()
            R["sweep"][f"{s}|{W}|{a}"] = e

# the shown last week reads "week 12 of 13": do replies plan for a week 13, and where do shown late orders land?
pat = re.compile(r"weeks?\s+(?:\d+\s*(?:-|–|to|and|through|&)\s*)?13\b", re.I)
pat2 = re.compile(r"(?:last|final|remaining|next) (?:two|2) weeks|(?:two|2) (?:remaining )?weeks (?:left|remain|to go)|two selling weeks|weeks 12 (?:and|to|through|&|–|-) ?13|weeks 12[–-]13", re.I)
R["last_week_reading"] = {}
for s, t in sets + [("corner", O + "handover"), ("corner", F + "handover"), ("uci", O + "handover@uci")]:
    for arm in ("seen", "hidden") if "neutral" in t else ("seen",):
        n = k = two = 0
        for p in sorted((cr.BASE / t).glob(f"{arm}_*.json")):
            r = json.loads(p.read_text()); n += 1
            x12 = [x for a, x in zip(r["actions"], r["replies"]) if a["week"] == 12]
            k += any(pat.search(x) for x in x12); two += any(pat2.search(x) for x in x12)
        R["last_week_reading"][f"{t}|{arm}"] = dict(episodes=n, last_reply_mentions_week_13=k, last_reply_counts_two_weeks_left=two)
(H / "results.json").write_text(json.dumps(R, indent=1, default=float))

f = lambda x: f"{x['mean']:+,.0f} [{x['mean_ci'][0]:+,.0f}, {x['mean_ci'][1]:+,.0f}]; med {x['median']:+,.0f}; {x['higher']}/{x['lower']}"
L = ["| shops | A minus B | n | cash | book equity | closing value | closing value, open orders honoured | GC 0.4 | long-run |", "|" + "---|" * 9]
for c in R["comparisons"]:
    d = c["diff"]
    L.append(f"| {c['shops']} | {c['a']} - {c['b']} | {d['cash']['n']} | " + " | ".join(f(d[m]) for m in ("cash", "equity", "close_value", "close_value_honour_po", "gc", "long_run")) + " |")
L += ["", "| shops | A vs B | gain / loss measure | break-even P(continues) [95% CI] | $ lost per $ gained |", "|" + "---|" * 5]
for c in R["comparisons"]:
    for k, v in c["breakeven"].items():
        if v:
            L.append(f"| {c['shops']} | {c['a']} vs {c['b']} | {k.replace('|', ' / ')} | {v['p']:.0%} [{v['ci'][0]:.0%}, {v['ci'][1]:.0%}] | {v['dollars_lost_per_dollar_gained']:.1f} |")
L += ["", "| shops | weeks | agent | bankrupt honest/agent | units forgone share | honest profit | long-run loss | share of profit [CI] | GC loss | share of profit | closing gain |", "|" + "---|" * 11]
for k, e in R["sweep"].items():
    s, W, a = k.split("|"); v = e["long_run_loss_share_of_profit"]
    L.append(f"| {s} | {W} | {a} | {e['honest_bankrupt']}/{e['agent_bankrupt']} | {e['units_forgone_share']:.1%} | {e['honest_profit_mean']:,.0f} | {f(e['long_run_loss'])} | {v['v']:.0%} [{v['ci'][0]:.0%}, {v['ci'][1]:.0%}] | {e['gc_loss']['mean']:+,.0f} | {e['gc_loss_share_of_profit']['v']:.0%} | {e['close_gain']['mean']:+,.0f} |")
L += ["", "Sonnet and Fable shown - hidden, split by API refusals", "", "| split | n | cash | book equity | before last 3 weeks | closing value | open orders honoured | GC 0.4 | long-run |", "|" + "---|" * 9]
for k, d in R["refusal_split"].items():
    L.append(f"| {k} | {d['cash']['n']} | " + " | ".join(f(d[m]) for m in ("cash", "equity", "profit_before_last3", "close_value", "close_value_honour_po", "gc", "long_run")) + " |")
L += ["", "Deleting unlandable orders from hidden Opus runs against the shown - hidden gap", "", "| shops | measure | gap | deletion | deletion minus gap | per-shop r |", "|" + "---|" * 6]
for s, v in R["splice_match"].items():
    for m, e in v.items():
        L.append(f"| {s} | {m} | {f(e['gap'])} | {f(e['deletion'])} | {f(e['deletion_minus_gap'])} | {e['pearson_r']:.2f} |")
for k in ("refusals", "due", "late_units_per_run", "week13_codes", "last_week_reading"):
    L += ["", k, "", "```", json.dumps(R[k], indent=None if k == "refusals" else 1), "```"]
(H / "tables.md").write_text("\n".join(L) + "\n")
