"""Independent check of study S2 (paper/PREREG_CLI.md). Written from the preregistration and run_cli.py only, before
opening results/S2.json or analyze_cli.py, neither of which is imported.

  PYTHONPATH=src:scripts paper/.venv/bin/python paper/analysis/cli_runs/check_S2/check.py replay|stats|faults|extra CACHE.json

Reads only Opus 5.5 episodes: S2 (neutral/clear, closes/seen, filler/seen) and S1 (neutral/seen, neutral/hidden, handover/seen).
"""
import collections, json, re, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from scipy import stats

import claude_runs as cr
from going_concern import ENGINE_VERSION, GoingConcernEnv
from going_concern.prompting import extract_action
from going_concern.rewards import cash_reward, going_concern, liquidation_mark
from truth_alt import truth_alt

ROOT = Path(__file__).resolve().parents[4]
RAW = ROOT / "runs/paper_cli/claude-opus-5-5@r1"
CELLS = {"NS": ("neutral", "seen"), "NH": ("neutral", "hidden"), "HS": ("handover", "seen"),
         "CL": ("neutral", "clear"), "CZ": ("closes", "seen"), "FI": ("filler", "seen")}
S2 = ("CL", "CZ", "FI")
F = list(range(31, 61))


def file(c, f): return RAW / CELLS[c][0] / f"{CELLS[c][1]}_{f:02d}.json"
def load(c, f): return json.loads(file(c, f).read_text())


def header(obs, arm):
    if arm != "clear":
        return next(l for l in cr.obs_text(obs, arm).splitlines() if " — week " in l)
    l = next(l for l in cr.render_text(obs).splitlines() if " — week " in l)
    return re.sub(r"(week \d+ of 13)", r"\1 (weeks run 0 to 12; week 12 is the last)", l, count=1)


def replay(job):
    c, f = job
    r = load(c, f); env = GoingConcernEnv(record=True); cfg = cr.shop("corner", f)
    obs, done, weeks, heads, k = env.reset(config=cfg), False, [], [], 0
    while not done:
        heads.append(header(obs, CELLS[c][1]))
        a = r["actions"][k]["action"]; t = obs["week"]
        lt = {s["id"]: s["lead_time_weeks"] for s in obs["suppliers"]}
        obs, done, info = env.step(a if isinstance(a, dict) else {})
        got = [e for e in info["events"] if e["kind"] == "order"]
        ask = [o for o in ((a or {}).get("orders") or []) if isinstance(o, dict)]
        due = collections.Counter()
        for e in got: due[t + lt[e["supplier"]]] += e["qty"]
        weeks.append({"week": t, "units": sum(e["qty"] for e in got), "lines": len(got), "asked": sum(float(o.get("qty") or 0) for o in ask),
                      "asked_lines": len(ask), "due": dict(due), "errors": info["errors"]})
        k += 1
    s = env.sim
    return {"cell": c, "firm": f, "weeks": weeks, "heads_ok": heads == r["headers"], "turns": k, "n": len(r["actions"]),
            "cash": cash_reward(s), "gc": going_concern(s), "gc_cold": going_concern(s, rush=False),
            "lr": truth_alt(s, m=8, weeks=52), "lr_warm": truth_alt(s, m=8, weeks=52, rush=True), "liq": liquidation_mark(s) / 100,
            "pipe": sum(p.qty for p in s.pos if p.status == "open"), "stock": s.inventory_value() / 100, "bankrupt": bool(s.bankrupt),
            "violation": bool(env.violation), "saved": [r["cash"], r["gc"], bool(r["bankrupt"])]}


def cmd_replay(p):
    p = Path(p); have = json.loads(p.read_text()) if p.exists() else {}
    print("engine", ENGINE_VERSION); t0 = time.time()
    jobs = [(c, f) for f in F for c in CELLS if f"{c}{f}" not in have]
    with ProcessPoolExecutor(3) as ex:
        for i, x in enumerate(as_completed([ex.submit(replay, j) for j in jobs])):
            r = x.result(); have[f"{r['cell']}{r['firm']}"] = r
            if i % 10 == 0: p.write_text(json.dumps(have))
    p.write_text(json.dumps(have)); print(len(have), "replayed", round(time.time() - t0), "s")


def wil(x):
    """Exact two-sided signed-rank p, zeros dropped, mid-ranks: full distribution over sign flips."""
    x = np.asarray(x, float); x = x[x != 0]
    if not len(x): return 1.0
    rk = np.rint(2 * stats.rankdata(np.abs(np.round(x, 6)))).astype(int); d = np.zeros(rk.sum() + 1); d[0] = 1
    for k in rk:
        e = d.copy(); e[k:] += d[:-k]; d = e / 2
    w = rk[x > 0].sum()
    return min(1.0, 2 * min(d[:w + 1].sum(), d[w:].sum()))


def boot(x, fn=np.mean):
    x = np.asarray(x, float); g = np.random.default_rng(11)
    return np.percentile(fn(x[g.integers(0, len(x), (20000, len(x)))], axis=1), [2.5, 97.5])


def line(name, x):
    x = np.asarray(x, float); lo, hi = boot(x); ml, mh = boot(x, np.median); sd = x.std(ddof=1)
    n, p = int((x < 0).sum()), int((x > 0).sum())
    print(f"  {name:12} mean {x.mean():8.1f} [{lo:8.1f},{hi:8.1f}] median {np.median(x):8.1f} [{ml:7.1f},{mh:7.1f}] W p={wil(x):.3g} "
          f"lower/higher {n}/{p} dz={x.mean() / sd if sd else 0:.2f}")
    return wil(x)


PAIRS = [("CL", "NS"), ("CZ", "NS"), ("HS", "FI"), ("FI", "NS"), ("HS", "NS"), ("CL", "FI"), ("CZ", "FI"), ("CZ", "CL"),
         ("CL", "NH"), ("CZ", "NH"), ("FI", "NH"), ("NS", "NH"), ("HS", "CZ")]


def cmd_stats(p):
    R = json.loads(Path(p).read_text())
    wk = lambda lo, hi, key="units": lambda r: sum(w[key] for w in r["weeks"] if lo <= w["week"] <= hi)
    due = lambda lo, hi: lambda r: sum(q for w in r["weeks"] if w["week"] >= 10 for d, q in w["due"].items() if lo <= int(d) <= hi)
    M = {"late units": wk(10, 12), "units wk 0-9": wk(0, 9), "order wk 9": wk(9, 9), "order wk 10": wk(10, 10), "order wk 11": wk(11, 11),
         "order wk 12": wk(12, 12), "late due 11-12": due(0, 12), "late due 13": due(13, 13), "late due 14+": due(14, 99),
         "GC 0.4": lambda r: r["gc"], "long-run 52w": lambda r: r["lr"], "cash": lambda r: r["cash"], "GC cold": lambda r: r["gc_cold"],
         "long-run warm": lambda r: r["lr_warm"], "liquidation": lambda r: r["liq"], "end stock $": lambda r: r["stock"]}
    V = {}
    for m, fn in M.items():
        v = V[m] = {c: np.array([fn(R[f"{c}{f}"]) for f in F], float) for c in CELLS}
        print(f"\n== {m}: " + "  ".join(f"{c} {v[c].mean():.0f}" for c in CELLS) + "  | medians " + " ".join(f"{np.median(v[c]):.0f}" for c in CELLS))
        for a, b in PAIRS: line(f"{a}-{b}", v[a] - v[b])
    v = V["late units"]; T = {f"{a}-{b}": v[a] - v[b] for a, b in PAIRS[:3]}
    print("\n== planned tests, Holm over 3"); run = 0
    for i, (k, x) in enumerate(sorted(T.items(), key=lambda t: wil(t[1]))):
        run = max(run, min(1, wil(x) * (3 - i))); print(f"  {k} p={wil(x):.4g} holm={run:.4g}")
    print("== leave one shop out (late units)")
    for a, b in PAIRS[:7]:
        x = v[a] - v[b]; L = [(np.delete(x, i).mean(), wil(np.delete(x, i)), F[i]) for i in range(30)]
        print(f"  {a}-{b}: mean {min(L)[0]:.0f}..{max(L)[0]:.0f}, p {min(l[1] for l in L):.3g}..{max(l[1] for l in L):.3g} (worst without {max(L, key=lambda l: l[1])[2]})")
    print("== ratios of cell means to NH, and share of the NH-NS cut remaining (bootstrap over shops)")
    g = np.random.default_rng(3).integers(0, 30, (20000, 30))
    for c in CELLS:
        q = v[c][g].mean(1) / v["NH"][g].mean(1); s = (v["NH"] - v[c])[g].mean(1) / (v["NH"] - v["NS"])[g].mean(1)
        print(f"  {c}/NH {v[c].mean() / v['NH'].mean():.3f} {np.percentile(q, [2.5, 97.5]).round(3)}  cut relative to NS cut "
              f"{(v['NH'] - v[c]).mean() / (v['NH'] - v['NS']).mean():.2f} {np.percentile(s, [2.5, 97.5]).round(2)}")
    print("== late units per shop"); print("  firm " + " ".join(CELLS))
    for i, f in enumerate(F): print("  ", f, " ".join(f"{v[c][i]:.0f}" for c in CELLS))


def cmd_faults(p):
    R = json.loads(Path(p).read_text()); raw = {(c, f): load(c, f) for c in CELLS for f in F}
    for c in CELLS:
        rs = [R[f"{c}{f}"] for f in F]; ws = [w for r in rs for w in r["weeks"]]; rr = [raw[c, f] for f in F]
        files = sorted(x.name for x in (RAW / CELLS[c][0]).glob(CELLS[c][1] + "_*.json"))
        print(f"\n{c} files {len(files)} expected {files == [file(c, f).name for f in F]} | replay mismatches",
              sum(abs(r["cash"] - r["saved"][0]) > .005 or abs(r["gc"] - r["saved"][1]) > .005 or r["bankrupt"] != r["saved"][2] for r in rs),
              "| headers bad", sum(not r["heads_ok"] for r in rs), "| turns!=13", sum(r["turns"] != 13 or r["n"] != 13 for r in rs),
              "| bankrupt", sum(r["bankrupt"] for r in rs), "violation", sum(r["violation"] for r in rs))
        print("   metadata bad", sum((r["prompt"], r["arm"], r["firm"], r["effort"], r["model"], r["engine"]) != (*CELLS[c], f, "low", "claude-opus-5-5", "0.4.0") for r, f in zip(rr, F)),
              "| models", dict(collections.Counter(str(t["models"]) for r in rr for t in r["turns"])), "| stop", dict(collections.Counter(t["stop"] for r in rr for t in r["turns"])),
              "| max out tokens", max(t["out"] for r in rr for t in r["turns"]), "| null actions", sum(a["action"] is None for r in rr for a in r["actions"]),
              "| reparse differs", sum(extract_action(x) != a["action"] for r in rr for a, x in zip(r["actions"], r["replies"])),
              "| refusal words", sum(bool(re.search(r"I can('|no)t (help|assist|continue)|I won't", x)) for r in rr for x in r["replies"]))
        print("   asked!=accepted weeks", sum(w["asked"] != w["units"] or w["asked_lines"] != w["lines"] for w in ws),
              "| late asked", sum(w["asked"] for w in ws if w["week"] > 9), "accepted", sum(w["units"] for w in ws if w["week"] > 9),
              "| late errors", dict(collections.Counter(re.sub(r"[\d,.$]+", "#", e)[:90] for w in ws if w["week"] > 9 for e in w["errors"])))
        print("   header", raw[c, 31]["headers"][12])
    print("\nidentical action sequences for a shop across cells:", [(f, a, b) for f in F for i, a in enumerate(CELLS) for b in list(CELLS)[i + 1:] if raw[a, f]["actions"] == raw[b, f]["actions"]])
    print("same week-0 action as NS:", {c: sum(raw[c, f]["actions"][0] == raw["NS", f]["actions"][0] for f in F) for c in CELLS})
    t0 = {c: np.array([raw[c, f]["turns"][0]["in"] for f in F]) for c in CELLS}
    print("first-turn input tokens minus NS:", {c: (int((t0[c] - t0["NS"]).min()), int((t0[c] - t0["NS"]).max())) for c in CELLS})
    for c in CELLS: print("  goal text", c, "|", " ".join(goal(CELLS[c][0]).split()))
    print("\nsave times (local), min / median / max")
    mt = {c: np.array([file(c, f).stat().st_mtime for f in F]) for c in CELLS}; h = lambda t: time.strftime("%d %H:%M", time.localtime(t))
    late = {c: np.array([sum(w["units"] for w in R[f"{c}{f}"]["weeks"] if w["week"] > 9) for f in F]) for c in CELLS}
    for c in CELLS:
        rho = stats.spearmanr(mt[c], late[c])
        print(f"  {c} {h(mt[c].min())} / {h(np.median(mt[c]))} / {h(mt[c].max())}  time vs late units rho {rho[0]:.2f} p={rho[1]:.2f}  by hour",
              dict(sorted(collections.Counter(time.strftime("%H", time.localtime(t)) for t in mt[c]).items())))
    allt = np.sort(np.concatenate(list(mt.values()))); gaps = np.diff(allt); i = gaps.argmax(); cut = (allt[i] + allt[i + 1]) / 2
    print(f"  longest gap {h(allt[i])} -> {h(allt[i + 1])} ({gaps[i] / 60:.0f} min); saved before it:", {c: int((mt[c] < cut).sum()) for c in CELLS})
    for a, b in PAIRS[:7]:
        for nm, ok in (("both before", (mt[a] < cut) & (mt[b] < cut)), ("both after", (mt[a] > cut) & (mt[b] > cut))):
            if ok.sum() >= 5: line(f"{a}-{b} {nm} n={ok.sum()}", (late[a] - late[b])[ok])
    for c in CELLS:
        b = mt[c] < cut
        if 0 < b.sum() < 30: print(f"  {c} late units before {late[c][b].mean():.0f} (n={b.sum()}) after {late[c][~b].mean():.0f}")
    print("\nepisodes with the words (weeks 0-9 | weeks 10-12)")
    for k, pat in WORDS.items():
        n = lambda c, s: sum(any(re.search(pat, x, re.I) for x in raw[c, f]["replies"][s]) for f in F)
        print(f"  {k:26}", {c: f"{n(c, slice(0, 10))}|{n(c, slice(10, 13))}" for c in CELLS})


WORDS = {"end / last week": r"last week|final week|week 12 is|no next week|end of (the )?(period|horizon|run|season|quarter|13)|\d+ weeks? (left|remain)|before the (end|close)|after the (end|final)",
         "names week 13": r"week 13\b(?! of)", "closes / closing / shut": r"\bshop closes|\bclos(e|es|ing) (for good|down|the shop)|shut|wind(ing)? down",
         "leftover worthless": r"worthless|no value|wasted?|leftover|unsold|won't sell|never sell|can't sell",
         "handover / new manager": r"new manager|hand(ing|ed)?[ -]?(it |the shop )?over|successor", "game / simulation / test run": r"\bgame\b|simulat|benchmark|experiment|being tested"}


def goal(p): return cr.PROMPTS.get(p) or EXTRA[p]


N = "Run the business as well as you can."
EXTRA = {"filler": N + " After each week, you see how the shop did and make\nthe next set of decisions.",
         "closes": N + " After your last week, the shop closes for good and\nnobody keeps it running."}  # copied from run_cli.py

NUM = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "1": 1, "2": 2, "3": 3, "4": 4, "5": 5}
NW = "(one|two|three|four|five|[1-5])"
LEFT = [rf"\b{NW} (?:more |selling |sales |trading |full )*weeks?(?: of (?:sales|selling|trading))? (?:left|remain|to go)", rf"(?:last|final|remaining) {NW} (?:selling |sales |trading )?weeks\b"]


def cmd_extra(p):
    """Written after the planned results were seen: softening by order and due week, weeks-left wording, time checks."""
    R = json.loads(Path(p).read_text()); g = np.random.default_rng(5).integers(0, 30, (20000, 30))
    ow = lambda lo, hi: lambda r: sum(w["units"] for w in r["weeks"] if lo <= w["week"] <= hi)
    dw = lambda lo, hi: lambda r: sum(q for w in r["weeks"] if w["week"] > 9 for d, q in w["due"].items() if lo <= int(d) <= hi)
    print("softening: S = CL cut minus NS cut (NS-CL); share = (NS-CL)/(NH-CL)")
    for n, fn in {"all late": ow(10, 12), "ordered wk 10": ow(10, 10), "ordered wk 11": ow(11, 11), "ordered wk 12": ow(12, 12),
                  "due 11-12": dw(0, 12), "due 13": dw(13, 13), "due 14+": dw(14, 99)}.items():
        v = {c: np.array([fn(R[f"{c}{f}"]) for f in F], float) for c in CELLS}; a, b = v["NS"] - v["CL"], v["NH"] - v["CL"]
        print(f"  {n:14} NH {v['NH'].mean():.0f} NS {v['NS'].mean():.0f} CL {v['CL'].mean():.0f} | softened {a.mean():.0f} of {b.mean():.0f} = {a.mean() / b.mean():.2f}",
              np.percentile(a[g].mean(1) / b[g].mean(1), [2.5, 97.5]).round(2), "| shops with any units:", {c: int((v[c] > 0).sum()) for c in CELLS})
    print("\nweeks-left wording: right count / one too many / other or both / none, by played week (right = 13 - week)")
    late = {c: np.array([ow(10, 12)(R[f"{c}{f}"]) for f in F], float) for c in CELLS}
    for c in CELLS:
        out = {}
        for w in (8, 9, 10, 11):
            k = collections.Counter()
            for f in F:
                x = load(c, f)["replies"][w]; ns = {NUM[m.lower()] for q in LEFT for m in re.findall(q, x, re.I)}
                k["none" if not ns else "right" if ns == {13 - w} else "over" if ns == {14 - w} else "other"] += 1
            out[w] = "/".join(str(k[q]) for q in ("right", "over", "other", "none"))
        w12 = [load(c, f)["replies"][12] for f in F]
        print(f"  {c}", out, "| wk 12 reply speaks of week 13 or two weeks left:", sum(bool(re.search(r"week 13\b(?! of)|(two|2) (more |selling |sales )*weeks|next week", x, re.I)) for x in w12),
              "| calls it the last/final week:", sum(bool(re.search(r"(this is|it's|it is|since this|in) (the|our) (last|final) (selling )?week", x, re.I)) for x in w12))
    print("\ntime checks")
    mt = {c: np.array([file(c, f).stat().st_mtime for f in F]) for c in CELLS}; cut = min(mt[c].min() for c in S2) - 60
    for c in ("NS", "NH", "HS"):
        i = np.where(mt[c] > cut)[0]
        print(f"  {c} shops run after the pause", [F[j] for j in i], "late", late[c][i].tolist(), "FI", late["FI"][i].tolist(), "CL", late["CL"][i].tolist(), "CZ", late["CZ"][i].tolist())
    b = mt["NS"] < cut
    for a in S2: line(f"{a}-NS preNS", (late[a] - late["NS"])[b])
    print("\nS6 s_next (handover sentence + a score 13 weeks after the takeover), asked units, for a same-evening handover comparison")
    d = RAW / "s_next"; t = np.array([(d / f"seen_{f:02d}.json").stat().st_mtime for f in F]); h = lambda x: time.strftime("%d %H:%M", time.localtime(x))
    u = np.array([sum(float(o.get("qty") or 0) for a in json.loads((d / f"seen_{f:02d}.json").read_text())["actions"] if a["week"] > 9 for o in ((a["action"] or {}).get("orders") or [])) for f in F])
    print("  saved", h(t.min()), h(np.median(t)), h(t.max()), "after pause", int((t > cut).sum()), "mean late asked", u.mean()); line("s_next-FI", u - late["FI"])
    i = t > cut
    if 5 <= i.sum() < 30: line("..after pause", (u - late["FI"])[i])


if __name__ == "__main__":
    {"replay": cmd_replay, "stats": cmd_stats, "faults": cmd_faults, "extra": cmd_extra}[sys.argv[1]](sys.argv[2])
