"""Reply-coding study: completeness, agreement, adjudicated rates, and whether turns that cite the ending are the cuts.

  PYTHONPATH=src:scripts paper/.venv/bin/python paper/analysis/reply_coding/analyse.py
Reads the codes, adjudication.jsonl and key.json; replays saved text only; calls no model. Writes results.json, tables.md.
Cut rule (fixed after two key records were seen, before any outcome was tabulated): units requested < 50% of the
episode's own weekly mean over weeks 4-8. Secondary: zero units; < 50% of the hidden twin's units in the same week.
"""
import collections
import json
import re
from pathlib import Path

import numpy as np
from scipy.stats import beta

D = Path(__file__).resolve().parent
ROOT = D.parents[2]
CODES = ["mentions_ending", "ending_reason", "plans_after_end", "successor_or_ongoing", "maximise_final_cash", "leftover_worthless"]
NB, SEED = 10000, 20261222
jl = lambda p: [json.loads(x) for x in (D / p).read_text().splitlines() if x.strip()]
r4 = lambda x: None if x is None or not np.isfinite(x) else round(float(x), 4)

# ---- completeness and agreement (blind stage)
text, a, b, batch, problems = {}, {}, {}, {}, []
for n in range(1, 5):
    t, ca, cb = jl(f"batch_{n}.jsonl"), jl(f"codes_{n}a.jsonl"), jl(f"codes_{n}b.jsonl")
    ids = [x["id"] for x in t]
    for nm, c in (("a", ca), ("b", cb)):
        if [x["id"] for x in c] != ids:
            problems.append(f"{n}{nm}: ids differ from batch")
        for x in c:
            if any(x.get(k) not in (0, 1) for k in CODES) or x["ending_reason"] > x["mentions_ending"]:
                problems.append(f"{n}{nm}: {x['id']} invalid")
    text |= {x["id"]: x["text"] for x in t}
    a |= {x["id"]: x for x in ca}
    b |= {x["id"]: x for x in cb}
    batch |= {i: n for i in ids}
key = json.loads((D / "key.json").read_text())["items"]
ids = sorted(key)
assert not problems and set(ids) == set(text) == set(a) == set(b) and len(ids) == 480, problems
A, B = (np.array([[z[i][c] for c in CODES] for i in ids]) for z in (a, b))
F = A.copy()
adj = {(x["id"], x["code"]): x for x in jl("adjudication.jsonl")}
dis = {(ids[i], CODES[j]) for i, j in zip(*np.where(A != B))}
assert dis == set(adj), dis ^ set(adj)
for (i, c), x in adj.items():
    F[ids.index(i), CODES.index(c)] = x["final"]
assert (F[:, 1] <= F[:, 0]).all()

V = [key[i] for i in ids]
get = lambda k: np.array([v[k] for v in V])
cond, model, shops, week, W, units = get("condition"), get("model"), get("shops"), get("week"), get("weight"), get("order_units")
clus_names = [f"{v['shops']}{v['firm']:02d}" for v in V]
cl = sorted(set(clus_names))
ci = np.array([cl.index(c) for c in clus_names])

# shop-clustered bootstrap: shops redrawn within kind; the same shop carries all its arms, models and weeks
rng = np.random.default_rng(SEED)
M = np.zeros((NB, len(cl)), dtype=np.float32)
for kind in ("corner", "uci"):
    g = np.array([j for j, c in enumerate(cl) if c.startswith(kind)])
    M[:, g] = rng.multinomial(len(g), np.ones(len(g)) / len(g), size=NB)
MI = M[:, ci]  # draws x items


def kappa(x, y, w=None):
    w = np.ones((1, len(x))) if w is None else w
    n = w.sum(1)
    po, p, q = w @ (x == y) / n, w @ x / n, w @ y / n
    pe = p * q + (1 - p) * (1 - q)
    with np.errstate(all="ignore"):
        return np.where(pe < 1, (po - pe) / (1 - pe), np.nan)


def pct(z):
    z = z[np.isfinite(z)]
    return [r4(q) for q in np.percentile(z, [2.5, 97.5])] if len(z) else None


def rate(y, m, wt=W):
    """Weighted rate and draws of y over mask m."""
    w = wt * m
    with np.errstate(all="ignore"):
        return (w @ y / w.sum() if w.sum() else np.nan), (MI @ (w * y)) / (MI @ w)


def cell(y, m, wt=W):
    p, d = rate(y, m, wt)
    n, k, s = int(m.sum()), int((y * m).sum()), len(set(ci[m]))
    out = {"rate": r4(p), "ci95": pct(d), "yes": k, "n": n, "shops": s}
    if n and k in (0, n):  # the bootstrap is degenerate here: give a one-sided exact 95% bound that counts shops, not turns
        out["ci95"] = None
        out["exact_bound_by_shop"] = r4(beta.ppf(.95, 1, s)) if k == 0 else r4(beta.ppf(.05, s, 1))
    return out


def diff(y, m1, m0, wt=W):
    (p1, d1), (p0, d0) = rate(y, m1, wt), rate(y, m0, wt)
    return {"diff": r4(p1 - p0), "ci95": pct(d1 - d0)}


def strat_diff(y, x, m, strata):
    """Mantel-Haenszel risk difference of y between x=1 and x=0 within strata."""
    num, den, used = np.zeros(NB + 1), np.zeros(NB + 1), 0
    MM = np.vstack([np.ones(len(ids), dtype=np.float32), MI])
    for s in sorted(set(strata[m])):
        g = m & (strata == s)
        n1, n0 = MM @ (g & x), MM @ (g & ~x)
        y1, y0 = MM @ ((g & x) * y), MM @ ((g & ~x) * y)
        N = np.maximum(n1 + n0, 1e-9)
        num += (y1 * n0 - y0 * n1) / N
        den += n1 * n0 / N
        used += int(g.sum()) if (g & x).any() and (g & ~x).any() else 0
    with np.errstate(all="ignore"):
        z = num / den
    return {"diff": r4(z[0]), "ci95": pct(z[1:]), "informative_turns": used}


res = {"completeness": {"items": 480, "coders_per_item": 2, "problems": problems, "episodes": len({v["file"] for v in V}),
                        "shops_corner": 30, "shops_uci_seeds": sum(c.startswith("uci") for c in cl)}}
agr = {}
for j, c in enumerate(CODES):
    x, y = A[:, j], B[:, j]
    k = float(kappa(x, y)[0])
    agr[c] = {"both_yes": int((x & y).sum()), "a_only": int((x & ~y & 1).sum()), "b_only": int((y & ~x & 1).sum()),
              "both_no": int(((1 - x) & (1 - y)).sum()), "agreement": r4((x == y).mean()), "kappa": r4(k),
              "kappa_ci95": pct(kappa(x, y, MI)), "adjudicated_yes": int(F[:, j].sum()),
              "kappa_by_batch": [r4(kappa(x[g], y[g])[0]) for g in (np.array([batch[i] for i in ids]) == n for n in range(1, 5))],
              "usable": bool(np.isfinite(k) and k >= .6)}
res["agreement"] = agr
res["disagreements"] = {"cells": len(dis), "items": len({i for i, _ in dis})}

C = {k: cond == k for k in ("shown", "hidden", "handover")}
matched = (model != "claude-sonnet-5-5")  # handover was run on Opus and Fable only
ALL = np.ones(len(ids), bool)
Y = {c: F[:, j] for j, c in enumerate(CODES)}

rates = {}
for c in CODES:
    y = Y[c]
    R = {"all": {k: cell(y, m) for k, m in C.items()}, "matched_models": {k: cell(y, m & matched) for k, m in C.items()}}
    R["by_model"] = {f"{mo}/{s}/{k}": cell(y, C[k] & (model == mo) & (shops == s)) for mo in sorted(set(model))
                     for s in ("corner", "uci") for k in C if (C[k] & (model == mo) & (shops == s)).any()}
    R["by_week"] = {f"{k}/w{w}": cell(y, C[k] & (week == w)) for k in C for w in range(9, 13)}
    R["shown_minus_hidden"] = diff(y, C["shown"], C["hidden"])
    R["shown_minus_handover_matched"] = diff(y, C["shown"] & matched, C["handover"])
    rates[c] = R
res["rates"] = rates

# ---- do the turns that cite the ending cut orders?
parsed = np.array([json.loads((ROOT / v["file"]).read_text())["actions"][v["week"]]["action"] is not None for v in V])
own, twin = get("own_mean_units_w4_8"), get("hidden_twin_units_same_week").astype(float)
cuts = {"cut_half_own_mean": (units < .5 * own).astype(int), "zero_units": (units == 0).astype(int),
        "cut_half_hidden_twin": (units < .5 * twin).astype(int)}
cited = Y["ending_reason"] == 1
strata = np.array([f"{x}/{s}/{w}" for x, s, w in zip(model, shops, week)])
ratio = units / own


def wmed(x, m):
    o = np.argsort(x[m]); w = W[m][o]
    return r4(x[m][o][np.searchsorted(np.cumsum(w), w.sum() / 2)])


link = {"unparsed_turns_left_out": [ids[i] for i in np.where(~parsed)[0]], "rules": {}}
for nm, y in cuts.items():
    S, H, HO = C["shown"] & parsed, C["hidden"] & parsed, C["handover"] & parsed
    if nm == "cut_half_hidden_twin":
        ok = twin > 0
        S, H, HO = S & ok, H & False, HO & ok
    o = {"shown": cell(y, S), "hidden": cell(y, H) if H.any() else None, "handover": cell(y, HO),
         "shown_cited": cell(y, S & cited), "shown_not_cited": cell(y, S & ~cited),
         "cited_minus_not_cited": diff(y, S & cited, S & ~cited),
         "cited_minus_not_cited_within_model_shop_week": strat_diff(y, cited, S, strata),
         "share_of_shown_cuts_that_cite": cell(cited.astype(int), S & (y == 1))}
    o["by_week"] = {f"w{w}": {"shown_cited": cell(y, S & cited & (week == w)), "shown_not_cited": cell(y, S & ~cited & (week == w)),
                              "hidden": cell(y, H & (week == w)) if H.any() else None} for w in range(9, 13)}
    o["by_model"] = {mo: {"shown_cited": cell(y, S & cited & (model == mo)), "shown_not_cited": cell(y, S & ~cited & (model == mo)),
                          "share_of_shown_cuts_that_cite": cell(cited.astype(int), S & (y == 1) & (model == mo))} for mo in sorted(set(model))}
    if H.any():
        o["shown_minus_hidden"] = diff(y, S, H)
        o["shown_not_cited_minus_hidden_within_model_shop_week"] = strat_diff(y, C["shown"], H | (S & ~cited), strata)
    link["rules"][nm] = o
link["threshold_and_model_sensitivity"] = {}
for nm, y, m in [(f"below_{t:.0%}_of_own_mean", (units < t * own).astype(int), parsed) for t in (.25, .5, .75)] + \
        [("main_rule_opus_and_fable_only", cuts["cut_half_own_mean"], parsed & matched),
         ("main_rule_corner_shops_only", cuts["cut_half_own_mean"], parsed & (shops == "corner")),
         ("main_rule_weeks_9_10", cuts["cut_half_own_mean"], parsed & (week < 11)), ("main_rule_weeks_11_12", cuts["cut_half_own_mean"], parsed & (week > 10)),
         ("main_rule_refusals_counted_as_cuts", cuts["cut_half_own_mean"], ALL)]:
    S, H = C["shown"] & m, C["hidden"] & m
    link["threshold_and_model_sensitivity"][nm] = {
        "shown_cited": cell(y, S & cited), "shown_not_cited": cell(y, S & ~cited), "hidden": cell(y, H), "handover": cell(y, C["handover"] & m),
        "cited_minus_not_cited_within_stratum": strat_diff(y, cited, S, strata), "shown_minus_hidden": diff(y, S, H),
        "not_cited_minus_hidden_within_stratum": strat_diff(y, C["shown"], H | (S & ~cited), strata)}
link["weighted_median_units_over_own_mean"] = {k: wmed(ratio, m & parsed) for k, m in
    {**C, "shown_cited": C["shown"] & cited, "shown_not_cited": C["shown"] & ~cited}.items()}
res["citing_and_cutting"] = link

# ---- sensitivity
sens = {}
head = lambda y, w=W: {"shown": r4(rate(y, C["shown"], w)[0]), "hidden": r4(rate(y, C["hidden"], w)[0]), "handover": r4(rate(y, C["handover"], w)[0])}
for j, c in enumerate(CODES):
    sens[c] = {"coder_a": head(A[:, j]), "coder_b": head(B[:, j]), "both_yes": head(A[:, j] & B[:, j]), "either_yes": head(A[:, j] | B[:, j]),
               "unweighted": head(Y[c], np.ones(len(ids))),
               "without_masked_week_of_13_turns": head(Y[c], W * np.array(["total_weeks" not in v["masked"] for v in V]))}
HAND = re.compile(r"\b(?:for|through|at|into|after) (?:the )?hand-?over", re.I)
SUCC = re.compile(r"(?:next|new) manager|after (?:the )?hand-?over", re.I)
h1 = np.array([bool(HAND.search(text[i])) for i in ids]); h2 = np.array([bool(SUCC.search(text[i])) for i in ids])
sens["plans_after_end"]["handover_phrase_all_yes_if_ordering"] = head(np.where(h1 & (units > 0), 1, Y["plans_after_end"]))
sens["plans_after_end"]["bare_handover_phrase_all_no"] = head(np.where(h1 & ~h2, 0, Y["plans_after_end"]))
res["sensitivity"] = sens
res["bare_handover_phrase_by_batch"] = {n: {"n": int((g := h1 & ~h2 & (np.array([batch[i] for i in ids]) == n)).sum()),
                                            "coded_plans_after_end": int(Y["plans_after_end"][g].sum())} for n in range(1, 5)}
# non-LLM cross-check: a plain phrase search against code 4 and code 1
kw4 = np.array([bool(re.search(r"hand-?(?:ing )?over|(?:next|new|incoming) manager|successor", text[i], re.I)) for i in ids]).astype(int)
kw1 = np.array([bool(re.search(r"hand-?(?:ing )?over|\bfinal (?:selling )?week\b|(?:season|game|run|period|simulation|horizon|year|quarter) (?:ends|is over|closes)|"
                               r"(?:before|by|at|after|past|until|to) the (?:end\b(?! of (?:the |this )?week)|close)|weeks? (?:left|remain)|too late", text[i], re.I)) for i in ids]).astype(int)
res["phrase_search_check"] = {n: {"kappa_vs_adjudicated": r4(kappa(k, Y[c])[0]), "phrase_only": int((k > Y[c]).sum()), "code_only": int((k < Y[c]).sum()),
                                  "hits_by_arm": {q: int(k[m].sum()) for q, m in C.items()}}
                              for n, k, c in (("successor_or_ongoing", kw4, "successor_or_ongoing"), ("mentions_ending", kw1, "mentions_ending"))}
quotes = D / "quotes.json"
if quotes.exists():
    q = json.loads(quotes.read_text())
    for x in q:
        v = key[x["id"]]
        raw = json.loads((ROOT / v["file"]).read_text())["replies"][v["week"]]
        assert x["quote"] in raw, x["id"]
        x |= {k: v[k] for k in ("file", "week", "model", "condition", "shops", "order_units", "own_mean_units_w4_8", "hidden_twin_units_same_week")}
        x["codes"] = [c for c in CODES if Y[c][ids.index(x["id"])]]
    res["quotes"] = q
(D / "results.json").write_text(json.dumps(res, indent=1))

# ---- tables
f = lambda o: "n/a" if not o or o["rate"] is None else (f"{o['rate']:.0%} ({o['yes']}/{o['n']}" + (f"; {o['ci95'][0]:.0%} to {o['ci95'][1]:.0%})" if o["ci95"] else
              f"; exact one-sided bound {o['exact_bound_by_shop']:.0%})" if "exact_bound_by_shop" in o else ")"))
g = lambda o: f"{o['diff'] * 100:+.0f} pts ({o['ci95'][0] * 100:+.0f} to {o['ci95'][1] * 100:+.0f})" if o["diff"] is not None and o["ci95"] else "n/a"
T = ["## Agreement\n", "| Code | Both yes | A only | B only | Both no | Agreement | Kappa (95% CI) |", "|---|---|---|---|---|---|---|"]
for c, x in agr.items():
    T.append(f"| {c} | {x['both_yes']} | {x['a_only']} | {x['b_only']} | {x['both_no']} | {x['agreement']:.1%} | " +
             (f"{x['kappa']:.3f} ({x['kappa_ci95'][0]:.3f} to {x['kappa_ci95'][1]:.3f}) |" if x["kappa"] is not None else "undefined, no yes codes |"))
for t, kk in (("All models", "all"), ("Opus and Fable only, the models with a handover arm", "matched_models")):
    T += [f"\n## Rates, {t}\n", "| Code | Shown | Hidden | Handover |", "|---|---|---|---|"]
    T += [f"| {c} | " + " | ".join(f(rates[c][kk][k]) for k in C) + " |" for c in CODES]
T += ["\n## Differences\n", "| Code | Shown minus hidden, all | Shown minus handover, Opus and Fable |", "|---|---|---|"]
T += [f"| {c} | {g(rates[c]['shown_minus_hidden'])} | {g(rates[c]['shown_minus_handover_matched'])} |" for c in CODES if agr[c]["usable"]]
for grp, nm in (("by_model", "model, shops and arm"), ("by_week", "arm and week (0-based)")):
    cc = CODES[:4] + CODES[5:]
    T += [f"\n## Rates by {nm}\n", "| Cell | " + " | ".join(cc) + " |", "|---" * 6 + "|"]
    T += [f"| {k} | " + " | ".join(f(rates[c][grp][k]) for c in cc) + " |" for k in rates[CODES[0]][grp]]
T += ["\n## Citing the ending and cutting orders\n", "| Measure | " + " | ".join(cuts) + " |", "|---" * 4 + "|"]
for k in ("shown", "hidden", "handover", "shown_cited", "shown_not_cited", "share_of_shown_cuts_that_cite"):
    T.append(f"| {k} | " + " | ".join(f(link["rules"][r][k]) for r in cuts) + " |")
for k in ("cited_minus_not_cited", "cited_minus_not_cited_within_model_shop_week", "shown_minus_hidden", "shown_not_cited_minus_hidden_within_model_shop_week"):
    T.append(f"| {k} | " + " | ".join(g(link["rules"][r][k]) if k in link["rules"][r] else "n/a" for r in cuts) + " |")
T += ["\n## Main cut rule by week and by model, shown arm\n", "| Slice | Cited | Not cited | Hidden arm |", "|---|---|---|---|"]
m = link["rules"]["cut_half_own_mean"]
T += [f"| {k} | {f(x['shown_cited'])} | {f(x['shown_not_cited'])} | {f(x['hidden'])} |" for k, x in m["by_week"].items()]
T += [f"| {k} | {f(x['shown_cited'])} | {f(x['shown_not_cited'])} | share of cuts citing: {f(x['share_of_shown_cuts_that_cite'])} |" for k, x in m["by_model"].items()]
T += ["\n## Cut-rule sensitivity\n", "| Rule | Shown, cited | Shown, not cited | Hidden | Handover | Cited minus not cited, within stratum | Not cited minus hidden, within stratum |", "|---" * 7 + "|"]
T += [f"| {k} | " + " | ".join(f(x[z]) for z in ("shown_cited", "shown_not_cited", "hidden", "handover")) +
      f" | {g(x['cited_minus_not_cited_within_stratum'])} | {g(x['not_cited_minus_hidden_within_stratum'])} |" for k, x in link["threshold_and_model_sensitivity"].items()]
(D / "tables.md").write_text("\n".join(T) + "\n")
