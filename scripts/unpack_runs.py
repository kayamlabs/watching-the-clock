"""Rebuild the runs/ folder that the analysis scripts read, from the released episodes. Writes files only; calls no model.

  python unpack_runs.py [path to data/dist]

Scores come from the release, not from a new replay. Two things differ from the original folders: the call ledger holds only the
attempt that was kept for each episode, and it has no cost column.
"""
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DIST = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / "data/dist"
ARM = {"shown": "seen", "hidden": "hidden", "shown_clear": "clear"}
SHOPS = {"corner": "corner", "retailer_twin": "uci"}
rows = lambda name: map(json.loads, (DIST / name).open(encoding="utf-8"))


def put(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj))


def episode(r):
    s, w = r["scores"], r["weeks"]
    return {"engine": r["engine"], "model": r["model"], "prompt": r["prompt"], "effort": r["effort"], "shops": SHOPS[r["shop_set"]],
            "firm": r["shop"], "arm": ARM[r["arm"]], "gc": s["gc_0_4"], "cash": s["last_day_cash"], "bankrupt": r["bankrupt"],
            "actions": [{"week": x["week"], "action": x["action"]} for x in w], "replies": [x["reply"] for x in w]}


base, rescore, ledger, n = HERE / "runs/claude_2026-12-20", [], {}, 0
for r in rows("first_set_episodes.jsonl"):
    e, s = episode(r), r["scores"]
    tag, stem = f"{e['model']}@{e['prompt']}" + ("@uci" if e["shops"] == "uci" else ""), f"{e['arm']}_{e['firm']:02d}"
    put(base / tag / f"{stem}.json", e)
    n += 1
    ledger.setdefault(tag, []).extend({"where": f"{stem}_w{x['week']}", "in": x["input_tokens"], "out": x["output_tokens"],
                                       "stop": x["stop_reason"]} for x in r["weeks"])
    rescore.append({"tag": tag, "arm": e["arm"], "firm": e["firm"], "gc": s["gc_0_4"], "cash": s["last_day_cash"],
                    "gc_cold": s["gc_0_4_cold_takeover"], "truth_alt": s["check_52_week"], "bankrupt": r["bankrupt"]})
put(base / "_rescore.json", rescore)
for tag, calls in ledger.items():
    (base / tag / "ledger.jsonl").write_text("".join(json.dumps(c) + "\n" for c in calls))
for r in csv.DictReader((DIST / "scripted_reference.csv").open()):
    put(base / f"_ref/{SHOPS[r['shop_set']]}_{int(r['shop']):02d}.json", {"gc": float(r["gc_0_4"]), "cash": float(r["last_day_cash"])})
for r in rows("second_set_episodes.jsonl"):
    e = episode(r) | {"harness": r["harness"], "released": {"late_units": r["late_units"], "truth_alt": r["scores"]["check_52_week"]}, "headers": [x["header"] for x in r["weeks"]],
                      "turns": [{"stop": x["stop_reason"], "in": x["input_tokens"], "out": x["output_tokens"], "models": [r["model"]]} for x in r["weeks"]]}
    put(HERE / f"runs/paper_cli/{e['model']}@r1/{e['prompt']}/{e['arm']}_{e['firm']:02d}.json", e)
    n += 1
print(n, "episodes written to", HERE / "runs")
