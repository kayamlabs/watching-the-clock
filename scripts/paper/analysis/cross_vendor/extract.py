"""Step 1. One row per saved episode of the shown/hidden design (no API, no spend, no value scores).

  PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$OLD_ENGINE paper/.venv/bin/python paper/analysis/cross_vendor/extract.py

Engine 0.2.0 (the public corner-shop package) replays every rebuilt- and first-harness episode so that orders can
be counted both as requested and as accepted, and so last-day cash can be checked against the saved file.
Cash is used only as a replay check. Nothing here computes a going-concern value.
"""
import csv
import glob
import json
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import going_concern as g
from going_concern.observe import render_text
from going_concern.prompting import extract_action
from going_concern.rewards import cash_reward

assert g.ENGINE_VERSION == "0.2.0", g.ENGINE_VERSION
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
W = 13
HIDE = re.compile(r"^(# .*? — week \d+) of \d+", re.M)


def req_units(act):
    """Requested units and order lines in one action: valid positive quantities only."""
    u = n = 0
    orders = act.get("orders") if isinstance(act, dict) else None
    for o in orders if isinstance(orders, list) else []:
        if isinstance(o, dict) and isinstance(o.get("qty"), (int, float)) and o["qty"] > 0:
            u, n = u + o["qty"], n + 1
    return u, n


def row(source, tag, arm, firm, acts, **kw):
    """acts: list of (week, action or None)."""
    units, lines = [0] * W, [0] * W
    for w, a in acts:
        units[w], lines[w] = req_units(a)
    return {"source": source, "tag": tag, "arm": arm, "firm": firm, "weeks_played": len(acts),
            "unparsed_turns": sum(not isinstance(a, dict) for _, a in acts),
            "unparsed_late": sum(not isinstance(a, dict) for w, a in acts if w >= 10),
            **{f"u{i}": units[i] for i in range(W)}, **{f"l{i}": lines[i] for i in range(W)}, **kw}


def replay(firm, acts):
    env = g.GoingConcernEnv()
    obs = env.reset(config=g.load_firm(firm))
    done, leaks, beyond, beyond14, multi, rejected, quoted = False, 0, 0, 0, 0, 0, {}
    for w, a in acts:
        s = render_text(obs)
        h = HIDE.sub(r"\1", s, count=1)
        multi += sum(x != y for x, y in zip(s.splitlines(), h.splitlines())) != 1
        leaks += bool(re.search(r"\bof 13\b|weeks? (left|remaining)|final week", h, re.I))
        beyond += bool(re.search(r"\b(due|ETA|end of) week 1[3-9]\b", h))  # same line shown in both arms
        beyond14 += bool(re.search(r"\b(due|ETA|end of) week 1[4-9]\b", h))
        quoted[w] = {x["id"]: w + max(1, x["lead_time_weeks"]) for x in obs["suppliers"]}  # arrival the agent could expect
        before = len(env.sim.pos)
        obs, done, _ = env.step(a if isinstance(a, dict) else {})
        if w >= 10:
            got = sum(p.placed_week == w and not p.supplier.startswith("vendor:") for p in env.sim.pos[before:])
            rejected += req_units(a)[1] - got
        if done:
            break
    pos = [p for p in env.sim.pos if not p.supplier.startswith("vendor:")]
    acc = [0] * W
    for p in pos:
        acc[p.placed_week] += p.qty
    late = [p for p in pos if p.placed_week >= 10]
    q = lambda p: quoted[p.placed_week][p.supplier]
    last = [p for p in late if p.placed_week == 12]
    return {"cash_replay": cash_reward(env.sim), "bankrupt": int(env.sim.bankrupt), "late_lines_rejected": rejected,
            "acc_late_units": sum(p.qty for p in late), "acc_early_units": sum(acc[:10]), "acc_w12_units": acc[12],
            "acc_late_arrivable": sum(p.qty for p in late if p.eta_week <= 12),
            "acc_late_after_end": sum(p.qty for p in late if p.eta_week > 12),
            # week 13 is never played, but the shown header ("week 12 of 13") implies it exists
            "acc_late_land_13": sum(p.qty for p in late if p.eta_week == 13),
            "acc_late_land_14plus": sum(p.qty for p in late if p.eta_week > 13),
            "quoted_late_by_12": sum(p.qty for p in late if q(p) <= 12),
            "quoted_late_13": sum(p.qty for p in late if q(p) == 13),
            "quoted_late_14plus": sum(p.qty for p in late if q(p) > 13),
            "w12_line_lands_13": int(any(p.eta_week == 13 for p in last)), "w12_line_quoted_13": int(any(q(p) == 13 for p in last)),
            "vendor_offers_late": sum(p.supplier.startswith("vendor:") and p.placed_week >= 10 for p in env.sim.pos),
            "text_diff_not_one_line": multi, "hidden_text_mentions_end": leaks,
            "turns_naming_a_week_after_the_end": beyond, "turns_naming_week_14_or_later": beyond14}


def rebuilt(path):
    p = Path(path)
    d = json.loads(p.read_text())
    acts = [(a["week"], a["action"]) for a in d["actions"]]
    r = replay(d["firm"], acts)
    return row("rebuilt_harness", p.parent.name, d["arm"], d["firm"], acts, ok=1, cash_saved=d["cash"],
               bankrupt_saved=int(d["bankrupt"]), path=str(p.relative_to(ROOT)), **r)


def first(path):
    p, out = Path(path), []
    batch, folder = p.parts[-4], p.parts[-3]
    for line in p.read_text().splitlines():
        x = json.loads(line)
        t = x["traces"][0]
        msgs = [n["message"] for n in t["nodes"]]
        replies = [m["content"] for m in msgs if m["role"] == "assistant"]
        users = [m["content"] for m in msgs if m["role"] == "user"]
        acts = [(i, a if isinstance(a := extract_action(c or ""), dict) else None) for i, c in enumerate(replies)]
        firm = x["task"]["data"]["info"]["firm"]
        out.append(row("first_harness", f"{batch}/{folder}", folder.split("_")[1], firm, acts, ok=int(x["ok"]),
                       cash_saved=(t["metrics"] or {}).get("cash_usd"),
                       saved_header_shows_end=sum(" of 13" in u.splitlines()[0] for u in users), n_user_msgs=len(users),
                       path=str(p.relative_to(ROOT)), **replay(firm, acts)))
    return out


def plain(source, path):
    """Later engines: read orders from saved actions only, no replay."""
    p = Path(path)
    d = json.loads(p.read_text())
    return row(source, p.parent.name, d["arm"], d["firm"], [(a["week"], a["action"]) for a in d["actions"]], ok=1,
               path=str(p.relative_to(ROOT)))


if __name__ == "__main__":
    rows = []
    ref = [f for f in sorted(glob.glob(str(ROOT / "runs/horizon/*/*.json")))]
    with ProcessPoolExecutor(2) as ex:
        rows += list(ex.map(rebuilt, ref, chunksize=20))
        for rr in ex.map(first, sorted(glob.glob(str(ROOT / "runs/horizon_visibility/*/out_[sh]*/*/traces.jsonl")))):
            rows += rr
    rows += [plain("v2_engine_copy", f) for f in sorted(glob.glob(str(ROOT / "research/horizon_v2/runs/*/*_*.json")))
             if Path(f).parent.name.count("@")]
    rows += [plain("engine_0.4.0", f) for f in sorted(glob.glob(str(ROOT / "runs/claude_2026-12-20/claude-*/*_*.json")))]
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with (HERE / "episodes.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)
    chk = {}
    for s in ("rebuilt_harness", "first_harness"):
        q = [r for r in rows if r["source"] == s and r["ok"]]
        chk[s] = {"episodes_ok": len(q), "episodes_failed": sum(r["source"] == s and not r["ok"] for r in rows),
                  "cash_replay_mismatch_over_1c": sum(r["cash_saved"] is None or abs(r["cash_saved"] - r["cash_replay"]) > .011 for r in q),
                  "weeks_played": dict(Counter(r["weeks_played"] for r in q)),
                  "turns_where_arms_differ_by_other_than_one_line": sum(r["text_diff_not_one_line"] for r in q),
                  "turns_where_hidden_text_mentions_end": sum(r["hidden_text_mentions_end"] for r in q),
                  "turns_naming_a_week_after_the_end_both_arms": sum(r["turns_naming_a_week_after_the_end"] for r in q),
                  "late_order_lines_rejected_by_engine": sum(r["late_lines_rejected"] for r in q),
                  "vendor_offers_accepted_late": sum(r["vendor_offers_late"] for r in q)}
    (HERE / "replay_check.json").write_text(json.dumps(chk, indent=1))
    print(json.dumps(chk, indent=1))
    for k, v in Counter((r["source"], r["tag"], r["arm"], r["ok"]) for r in rows).items():
        print(v, *k)
