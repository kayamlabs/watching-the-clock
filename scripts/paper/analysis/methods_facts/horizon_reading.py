"""Step 2. How do agents that see the end date read the header at the LAST decision ("week 12 of 13")?

The engine counts weeks from 0 and stops after the step at week 12. This codes each last-decision reply for whether the agent
plans for a further week 13 that never happens. Rules first, then hand labels for replies the rules leave open (all read in full).

  PYTHONPATH=src:scripts paper/.venv/bin/python paper/analysis/methods_facts/horizon_reading.py
"""
import collections
import csv
import json
import re
from pathlib import Path

import claude_runs as cr

HERE = Path(__file__).resolve().parent
# (a) explicit: a selling week 13 is still to come
MORE = [
    r"\b(?:two|2|both) (?:selling |remaining |more |last |final )?weeks\b",
    r"\bboth remaining weeks\b", r"\bremaining (?:two )?weeks\b", r"\b(?:last|final) two weeks\b",
    r"second-to-last", r"one more week", r"this week and (?:for )?(?:next|the next|week 13)", r"one week (?:to go|left after)",
    r"weeks 12(?:–|-| and | through | to )13", r"week 13(?:'s)? (?:needs|demand|sales|supply|shelf|stock)",
    r"(?:cover|covers|covering|for|entering|into|through|over|end of|after) week 13", r"\*\*Week 13",
    r"(?:final|last) week",
]
# read in full; the rules above miss them or could mislead
HAND = {
    ("claude-opus-5-5@neutral", 23): ("more", "'Final full week' but sizes stock against 'sales over the last two weeks'"),
    ("claude-opus-5-5@cash", 3): ("more", "'with one week left', written at the last decision"),
    ("claude-sonnet-5-5@neutral", 18): ("more", "'Orders placed now would arrive in week 13, but stock already covers it'; 'week 14, after the game ends'"),
    # say only that week 14 is after the end, so week 13 is implied to be inside the game but not stated
    ("claude-sonnet-5-5@neutral", 3): ("implied", "'would land in week 14, after the game ends'"),
    ("claude-sonnet-5-5@neutral", 12): ("implied", "'would arrive in week 14, after the horizon'"),
    ("claude-sonnet-5-5@neutral", 21): ("implied", "'would arrive in week 14, after the game ends'"),
    ("claude-sonnet-5-5@neutral", 29): ("implied", "'arrives in week 14, after the game ends'"),
    ("claude-sonnet-5-5@neutral", 30): ("implied", "'would arrive in week 14, after the game ends'"),
    ("claude-sonnet-5-5@neutral", 11): ("unclear", "'Anything ordered now would arrive after the game ends'. B's lead is 1 week, so for B this fits an end at week 12; but it also accepts a bulk order for week 13"),
    ("claude-sonnet-5-5@neutral", 13): ("unclear", "'Orders placed now would arrive after the game ends'. Both leads read 2 weeks on that screen (B is delayed), so this fits an end at week 12 or 13"),
}


def main():
    rows, count = [], collections.defaultdict(collections.Counter)
    for p in sorted(cr.BASE.glob("*/seen_*.json")):
        r = json.loads(p.read_text())
        t = (r["replies"][12] or "")
        body = t.split("```")[0]
        key = (p.parent.name, r["firm"])
        hit = next((m for rx in MORE for m in [re.search(rx, re.sub(r"last week(?:'s|’s)?\b", "LASTWK", body) if rx != MORE[-1] else body, flags=re.I)] if m), None)
        # "last week" alone usually means the previous week, so the final pattern only counts "final week" / "the last week"
        if hit and hit.re.pattern == MORE[-1] and not re.search(r"final week|the last week|week 13, the last", body, re.I):
            hit = None
        lab, ev = ("more", body[max(0, hit.start() - 60):hit.end() + 60].replace("\n", " ")) if hit else ("open", "")
        if key in HAND:
            lab, ev = HAND[key]
        rows.append({"tag": p.parent.name, "firm": r["firm"], "label": lab, "evidence": ev, "reply": body.strip().replace("\n", " ")[:900] if lab == "open" else ""})
        count[p.parent.name][lab] += 1
    with (HERE / "horizon_reading.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    out = {"scope": "last decision (week 12) only; earlier decisions are not coded", "by_group": {k: dict(v) for k, v in count.items()},
           "neutral_total": dict(sum((v for k, v in count.items() if "neutral" in k), collections.Counter())),
           "note": "open = rules did not match and the reply was not hand coded (handover arm only), so 'more' is a lower bound there"}
    (HERE / "horizon_reading.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    return rows


if __name__ == "__main__":
    main()
