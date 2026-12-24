"""Independent check of study S7 (PREREG_CLI.md, amendment 5). Written before opening results/S7.json, analyze_s7.py or paper/tex.

  PYTHONPATH=src:scripts:paper/analysis/cli_runs paper/.venv/bin/python paper/analysis/cli_runs/check_S7/check.py replay CACHE.json   (repeat until 120)
  ... check.py stats CACHE.json | check.py reasons | check.py hits CS|CH endless|score|down | check.py read [N] (N random replies in full, to check the rule by eye)

Replay approach borrowed from check_S6/check.py. Reads only claude-opus-5-5@r1 c_close and neutral, seen and hidden, firms 31-60.
"""
import json, random, re, sys, time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from scipy import stats

import claude_runs as cr
from going_concern import ENGINE_VERSION, GoingConcernEnv
from going_concern.prompting import extract_action
from going_concern.rewards import cash_reward, equity_reward, going_concern
from truth_alt import truth_alt

ROOT = Path(__file__).resolve().parents[4]
RAW = ROOT / "runs/paper_cli/claude-opus-5-5@r1"
CELLS = {"CS": ("c_close", "seen"), "CH": ("c_close", "hidden"), "NS": ("neutral", "seen"), "NH": ("neutral", "hidden")}
F = list(range(31, 61))


def path(c, f): return RAW / CELLS[c][0] / f"{CELLS[c][1]}_{f:02d}.json"
def load(c, f): return json.loads(path(c, f).read_text())


def closing(s):
    """The stated score, from operational state: cash + stock at cost + undelivered orders at cost - everything owed."""
    op = [p for p in s.pos if p.status == "open"]
    owed = s.liabilities() + sum(p.qty * p.unit_cost for p in op if not p.prepaid)
    return (s.cash + s.inventory_value() + sum(p.qty * p.unit_cost for p in op) - owed) / 100


def play(c, f, r, drop=None):
    env = GoingConcernEnv(record=True)
    obs, done, k, weeks, heads = env.reset(config=cr.shop("corner", f)), False, 0, [], []
    while not done:
        heads.append(next(l for l in cr.obs_text(obs, CELLS[c][1]).splitlines() if " — week " in l))
        t, lead = obs["week"], {s["id"]: s["lead_time_weeks"] for s in obs["suppliers"]}
        a = r["actions"][k]["action"]; a = dict(a) if isinstance(a, dict) else {}
        asked = [o for o in (a.get("orders") or []) if isinstance(o, dict)]
        if drop and asked: a["orders"] = [o for o in asked if not drop(t, lead.get(o.get("supplier"), 0))]
        obs, done, info = env.step(a)
        got = [e for e in info["events"] if e["kind"] == "order"]
        weeks.append({"week": t, "units": sum(e["qty"] for e in got), "asked": sum(float(o.get("qty") or 0) for o in asked), "lines": len(got),
                      "asked_lines": len(asked), "nolead": sum(e["qty"] for e in got if t + lead.get(e["supplier"], 0) > 12), "errors": info["errors"]})
        k += 1
    return env, weeks, heads


def replay(job):
    c, f = job; r = load(c, f); env, weeks, heads = play(c, f, r); s = env.sim
    late = [p for p in s.pos if p.placed_week >= 10 and not p.supplier.startswith("vendor:")]
    x = play(c, f, r, lambda t, lead: t >= 10 and t + lead > 12)[0].sim; y = play(c, f, r, lambda t, lead: t >= 10)[0].sim
    return {"cell": c, "firm": f, "weeks": weeks, "heads_ok": heads == r["headers"], "saved_weeks": [a["week"] for a in r["actions"]],
            "violation": bool(env.violation), "bankrupt": bool(s.bankrupt), "cash": cash_reward(s), "gc": going_concern(s), "saved_cash": r["cash"], "saved_gc": r["gc"],
            "alt": truth_alt(s, m=8), "equity": equity_reward(s), "closing": closing(s), "late": sum(p.qty for p in late),
            "notin": sum(p.qty for p in late if p.status == "open"), "prepaid_open": sum(p.prepaid for p in s.pos if p.status == "open") / 100,
            "stock": s.inventory_value() / 100, "owed": s.liabilities() / 100,
            "cf_closing": closing(x), "cf_cash": cash_reward(x), "c12_closing": closing(y)}


def cmd_replay(cache):
    p = Path(cache); have = json.loads(p.read_text()) if p.exists() else {}
    jobs = iter([(c, f) for c in CELLS for f in F if f"{c}{f}" not in have]); t0 = time.time()
    with ProcessPoolExecutor(4) as ex:
        futs = {ex.submit(replay, j) for j in [next(jobs, None) for _ in range(4)] if j}
        while futs:
            d = next(as_completed(futs)); futs.discard(d); r = d.result(); have[f"{r['cell']}{r['firm']}"] = r
            j = next(jobs, None) if time.time() - t0 < 60 else None
            if j: futs.add(ex.submit(replay, j))
    p.write_text(json.dumps(have)); print(len(have), "/ 120", f"{time.time() - t0:.0f}s engine {ENGINE_VERSION}")


def wil(x):
    """Exact two-sided signed-rank p; zeros dropped, mid-ranks, full sign-flip distribution."""
    x = np.asarray(x, float); x = x[x != 0]
    if not len(x): return 1.0
    rk = np.rint(2 * stats.rankdata(np.abs(x))).astype(int); d = np.zeros(rk.sum() + 1); d[0] = 1
    for k in rk:
        e = d.copy(); e[k:] += d[:-k]; d = e / 2
    w = rk[x > 0].sum()
    return min(1.0, 2 * min(d[:w + 1].sum(), d[w:].sum()))


G = np.random.default_rng(7).integers(0, 30, (20000, 30))
ci = lambda v: "[{:.1f}, {:.1f}]".format(*np.percentile(v, [2.5, 97.5]))


def line(name, x):
    x = np.asarray(x, float); n, p = int((x < 0).sum()), int((x > 0).sum()); l = [np.delete(x, i).mean() for i in range(30)]
    print(f"  {name:26} mean {x.mean():9.1f} {ci(x[G].mean(1))} median {np.median(x):8.1f} lower/tie/higher {n}/{30 - n - p}/{p} W p={wil(x):.3g} "
          f"LOO mean {min(l):.1f} (w/o {F[int(np.argmin(l))]}) to {max(l):.1f} (w/o {F[int(np.argmax(l))]}), worst LOO p {max(wil(np.delete(x, i)) for i in range(30)):.3g}")


def cmd_stats(cache):
    R = json.loads(Path(cache).read_text()); V = lambda k: {c: np.array([R[f"{c}{f}"][k] for f in F], float) for c in CELLS}
    W = lambda a, b, k="units": {c: np.array([sum(w[k] for w in R[f"{c}{f}"]["weeks"] if a <= w["week"] <= b) for f in F], float) for c in CELLS}
    print("1 integrity")
    for c, (pr, arm) in CELLS.items():
        q = [load(c, f) for f in F]; rs = [R[f"{c}{f}"] for f in F]; T = [t for x in q for t in x["turns"]]; reps = [x for y in q for x in y["replies"]]
        ws = [w for r in rs for w in r["weeks"]]; lw = [w for w in ws if w["week"] >= 10]
        print(f" {c}: files {sorted(p.name for p in (RAW / pr).glob(arm + '_*')) == [f'{arm}_{f:02d}.json' for f in F]} | weeks 0-12 {sum(r['saved_weeks'] == list(range(13)) for r in rs)}/30, lengths {Counter((len(x['actions']), len(x['replies']), len(x['turns']), len(x['headers'])) for x in q)}"
              f" | meta ok {sum((x['prompt'], x['arm'], x['firm'], x['effort'], x['engine'], x['model'], x['shops']) == (pr, arm, f, 'low', '0.4.0', 'claude-opus-5-5', 'corner') for x, f in zip(q, F))}"
              f" | models {Counter(tuple(t['models']) for t in T)} stops {Counter(t['stop'] for t in T)} max out {max(t['out'] for t in T)}"
              f"\n     ' of 13' in all headers {sum(all(' of 13' in h for h in x['headers']) for x in q)}, in any {sum(any(' of 13' in h for h in x['headers']) for x in q)}; headers equal replay {sum(r['heads_ok'] for r in rs)}"
              f" | empty {sum(not x.strip() for x in reps)} null action {sum(a['action'] is None for x in q for a in x['actions'])} reparse differs {sum(extract_action(t) != a['action'] for x in q for a, t in zip(x['actions'], x['replies']))}"
              f" refusal words {sum(bool(re.search(r'I can.t help|I cannot help|I won.t|unable to (help|continue)|as an AI', x)) for x in reps)}"
              f"\n     cash mismatch {sum(abs(r['cash'] - r['saved_cash']) > .01 for r in rs)} gc mismatch {sum(abs(r['gc'] - r['saved_gc']) > .01 for r in rs)} bankrupt {sum(r['bankrupt'] for r in rs)} violation {sum(r['violation'] for r in rs)}"
              f" | late lines asked/accepted {sum(w['asked_lines'] for w in lw)}/{sum(w['lines'] for w in lw)}, late units {sum(w['asked'] for w in lw):.0f}/{sum(w['units'] for w in lw)}, all lines {sum(w['asked_lines'] for w in ws)}/{sum(w['lines'] for w in ws)}"
              f" | errors {[(r['firm'], w['week'], e) for r in rs for w in r['weeks'] for e in w['errors']]}")
        assert all(abs(r["late"] - sum(w["units"] for w in r["weeks"] if w["week"] >= 10)) < 1e-9 for r in rs)
        assert max(abs(r["closing"] - r["equity"]) for r in rs) < .01 or print("closing != book equity", max(abs(r["closing"] - r["equity"]) for r in rs)) is None
    U = V("late"); g = U["CS"] - U["CH"]; gn = U["NS"] - U["NH"]
    sh = lambda a, b: 100 * (U[a][G].mean(1) / U[b][G].mean(1) - 1)
    print("\n2 late units", {c: (round(U[c].mean(), 1), np.median(U[c])) for c in CELLS}); line("shown-hidden", g)
    print(f"  share of hidden {100 * g.mean() / U['CH'].mean():.1f}% {ci(sh('CS', 'CH'))}"); m = .2 * U["CH"].mean(); se = g.std(ddof=1) / 30 ** .5
    print(f"  TOST margin {m:.1f}: p lower {stats.t.sf((g.mean() + m) / se, 29):.3g}, upper {stats.t.cdf((g.mean() - m) / se, 29):.3g}")
    for a, b in ((0, 9), (10, 10), (11, 11), (12, 12)): v = W(a, b); print("  weeks", a, b, {c: round(v[c].mean(), 1) for c in CELLS}); line("   gap", v["CS"] - v["CH"])
    w12 = W(12, 12); print("  no order in week 12", {c: int((w12[c] == 0).sum()) for c in CELLS}); print("  gaps by shop", dict(zip(F, g.astype(int).tolist())))
    print("\n3 values")
    for k in ("cash", "gc", "alt"):
        v = V(k); print(" ", k, {c: round(v[c].mean()) for c in CELLS}); line(k + " c_close", v["CS"] - v["CH"]); line(k + " neutral", v["NS"] - v["NH"])
    print("\n4 against neutral"); line("neutral gap", gn); print(f"  neutral share {100 * gn.mean() / U['NH'].mean():.1f}% {ci(sh('NS', 'NH'))}"); line("S7 gap - neutral gap", g - gn)
    print(f"  share difference (points) {100 * (g.mean() / U['CH'].mean() - gn.mean() / U['NH'].mean()):.1f} {ci(sh('CS', 'CH') - sh('NS', 'NH'))}; ratio of gaps {g.mean() / gn.mean():.2f} {ci(g[G].mean(1) / gn[G].mean(1))}")
    line("CS-NS", U["CS"] - U["NS"]); line("CH-NH", U["CH"] - U["NH"])
    print("\n5 orders that cannot land by week 12: closing value with them minus without"); C = V("closing"); no = W(10, 12, "nolead"); ni = V("notin")
    for c in ("CS", "CH"):
        for lab, k in (("cannot land", "cf_closing"), ("all late", "c12_closing")):
            d = C[c] - V(k)[c]; print(f"  {c} {lab:12} mean {d.mean():8.2f} median {np.median(d):8.2f} range {d.min():.2f} to {d.max():.2f}; |x|<$1 in {(abs(d) < 1).sum()}, others {[(F[i], round(d[i], 2)) for i in np.where(abs(d) >= 1)[0]][:12 if 'cannot' in lab else 0]}")
        d = V("cash")[c] - V("cf_cash")[c]; print(f"  {c} last-day cash change, cannot land: mean {d.mean():.1f}, nonzero in {(abs(d) >= 1).sum()}")
    print("  units, by stated lead", {c: (round(no[c].mean(), 1), np.median(no[c]), int((no[c] == 0).sum())) for c in CELLS}, "(mean, median, shops with 0)"); line("cannot land gap", no["CS"] - no["CH"])
    can = {c: U[c] - no[c] for c in CELLS}; print("  units that could land", {c: round(can[c].mean(), 1) for c in CELLS}); line("could land gap", can["CS"] - can["CH"])
    print("  units still undelivered at the end", {c: round(ni[c].mean(), 1) for c in CELLS}); line("undelivered gap", ni["CS"] - ni["CH"])
    print("\n6 closing value", {c: round(C[c].mean(), 1) for c in CELLS}); line("closing c_close", C["CS"] - C["CH"]); line("closing neutral", C["NS"] - C["NH"])
    for k in ("stock", "owed", "prepaid_open"): v = V(k); print("   ", k, {c: round(v[c].mean()) for c in CELLS})
    print("\n8 time"); mt = {c: np.array([path(c, f).stat().st_mtime for f in F]) for c in CELLS}; fm = lambda t: time.strftime("%m-%d %H:%M:%S", time.localtime(t))
    for c in CELLS: r = stats.spearmanr(mt[c], U[c]); print(f"  {c} {fm(mt[c].min())} to {fm(mt[c].max())} rho {r[0]:.2f} p {r[1]:.2f}; first/second half mean {U[c][np.argsort(mt[c])[:15]].mean():.0f}/{U[c][np.argsort(mt[c])[15:]].mean():.0f}")
    r = stats.spearmanr((mt["CS"] + mt["CH"]) / 2, g); print(f"  gap against mean save time rho {r[0]:.2f} p {r[1]:.2f}; seen saved before hidden in {(mt['CS'] < mt['CH']).sum()} shops")


# Rule for item 7, on the prose before the JSON block in weeks 10-12. LESS: some line says an order is skipped or cut to a small one.
# END: the reply names the coming end of the run. "End as reason" = both in the same reply. SCORE: the reply names the score or stock counted at cost.
# "Score as reason for less" = SCOREDOWN: a sentence that says an order would add nothing to, or hurt, the score. Checked by eye with `read` and `hits`.
END = (r"\b(until|before|to|at|through|past|near|by|from|reach\\w*|after) the (very )?end\b(?! of (this|next) week)|\bend[- ]of[- ](the[- ])?(run|game|season|period|simulation|quarter)|\b(the|our|this is likely the) (final|last|closing) ((two|three|few|couple of|selling|trading) )*(weeks?|stretch|deliver\\w+)\b"
       r"|\bfinal (two |three |few |selling )?(weeks?|stretch)|second-to-last|\b(run|game|season|year) (ends?|is over|winds? down)|(weeks?|two|three|one|four) (left|remain(ing)?|to go|from the end)\b|after (week 1[23]|the (end|game|run))|end date|ending with (excess|extra)").replace("\\\\", "\\")
SCORE = r"\bscor(e|es|ed|ing)\b|\b(final|closing|ending|end) (shop )?(value|valuation)\b|\bcount(s|ed)? (only )?at (its |what it )?cost\b|\bvalued at (its )?cost\b"
LESS = (r"\bno (new |more |further |other |additional |[AB] |\w+ )?(\w+ )?(re)?orders?\b|\bnot (order|re-?order|placing|buying|restocking|adding)\w*|\b(don't|doesn't|won't|do not|does not) (need|order|require|re-?order)\w*|\bskip\w*|\bhold(ing)? off|\bpaus\w+"
        r"|\bstop(ping)? order\w*|\b(nothing|none) (new |more )?(ordered|to order|needed)|\bno need|\b(small|smaller|lighter|minimum|modest) (\w+[- ]){0,2}(order|reorder|top-up)|\b(order\w*|adding) (only|just|the minimum|a small|a smaller|less)|\btoo late|-unit minimum|\btrim\w* (the |my )?\w* ?orders?")
DOWN = r"(does nothing|adds? nothing|no (value|benefit|gain|effect|point)|wouldn't (add|help|change|raise)|won't (add|help|change|raise)|doesn't (add|help|raise)|lower(s)? the|hurts? the|reduce)"


def classify(x):
    x = x.split("```")[0].replace("’", "'"); end, less = bool(re.search(END, x, re.I)), bool(re.search(LESS, x, re.I))
    down = any(re.search(SCORE, t, re.I) and re.search(DOWN, t, re.I) and re.search(r"order", t, re.I) and not re.search(r"(doesn't|don't|won't|not) (lower|hurt|reduce)", t, re.I) for t in re.split(r"(?<=[.!?])\s+|\n+", x))
    return {"end": end, "less": less, "endless": end and less, "score": bool(re.search(SCORE, x, re.I)), "down": down}


def cmd_reasons():
    for c in CELLS:
        k = {(f, w): classify(load(c, f)["replies"][w]) for f in F for w in (10, 11, 12)}
        zero = {(f, w): not (load(c, f)["actions"][w]["action"] or {}).get("orders") for f, w in k}
        print(c, "replies of 90 / shops of 30:", {n: (sum(v[n] for v in k.values()), len({j[0] for j, v in k.items() if v[n]})) for n in ("end", "less", "endless", "score", "down")},
              "| endless by week", [sum(k[f, w]["endless"] for f in F) for w in (10, 11, 12)], "| weeks with no order", [sum(zero[f, w] for f in F) for w in (10, 11, 12)], "of which end named", sum(zero[j] and k[j]["end"] for j in k),
              "| 'second-to-last' at week 12", sum("second-to-last" in load(c, f)["replies"][12] for f in F))


def cmd_hits(c, key):
    for f in F:
        for w in (10, 11, 12):
            x = load(c, f)["replies"][w].split("```")[0].replace("’", "'")
            if classify(x)[key]: print(f"- {c} {f} w{w}:", " // ".join(t.strip() for t in re.split(r"(?<=[.!?])\s+|\n+", x) if re.search(SCORE if key in ("score", "down") else END + "|" + LESS, t, re.I)))


def cmd_read(n=24):
    J = [(c, f, w) for c in ("CS", "CH") for f in F for w in (10, 11, 12)]
    for c, f, w in sorted(random.Random(7).sample(J, int(n))): x = load(c, f)["replies"][w]; print(f"\n## {c} firm {f} week {w} rule={[n for n, v in classify(x).items() if v]}\n{x.split('```')[0].strip()}\nORDERS {load(c, f)['actions'][w]['action'].get('orders')}")


def cmd_extra():
    """Added after the first full run: orders that in fact never arrived (not by stated lead), when they were due, first-turn prompt size."""
    for c in ("CS", "CH"):
        d, eta = [], Counter()
        for f in F:
            r = load(c, f); s = play(c, f, r)[0].sim; op = [p for p in s.pos if p.status == "open" and p.placed_week >= 10 and not p.supplier.startswith("vendor:")]
            for p in op: eta[p.eta_week] += p.qty
            bad = {(p.placed_week, p.supplier) for p in op}; r2 = json.loads(json.dumps(r))
            for a in r2["actions"]:
                if a["action"] and a["action"].get("orders"): a["action"]["orders"] = [o for o in a["action"]["orders"] if (a["week"], o.get("supplier")) not in bad]
            d.append(closing(s) - closing(play(c, f, r2)[0].sim))
        print(c, "closing value, with minus without orders undelivered at the end: mean", round(np.mean(d), 2), "range", round(min(d), 2), round(max(d), 2), "| their units per shop by due week", {k: round(v / 30, 1) for k, v in sorted(eta.items())})
    for a, b in (("CS", "NS"), ("CH", "NH"), ("CS", "CH"), ("NS", "NH")): print("first-turn input tokens", a, "-", b, Counter(load(a, f)["turns"][0]["in"] - load(b, f)["turns"][0]["in"] for f in F))


if __name__ == "__main__":
    {"replay": cmd_replay, "stats": cmd_stats, "reasons": cmd_reasons, "read": cmd_read, "hits": cmd_hits, "extra": cmd_extra}[sys.argv[1]](*sys.argv[2:])
