"""Step 1b. Every phrase in the 1,170 hidden-arm replies that could name an end or a horizon, with context, for reading.

  paper/.venv/bin/python paper/analysis/methods_facts/hidden_reply_scan.py
"""
import collections
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
RX = re.compile(r"\bfinal\b|\bhorizon\b|few months|\bmonths\b|\b(?:13|thirteen|12|twelve)[- ]weeks?\b|\bweeks? (?:left|remain\w*|to go)\b|remaining weeks?"
                r"|\bend of (?:the |this |my )?(?:run|game|simulation|period|season|episode|term|stint|tenure|month|quarter|engagement)\b"
                r"|\b(?:end|ends|ending) (?:in|at|on|after) week\b|hand(?:ing|ed)? over|handover|successor|wind(?:ing)? down|simulation"
                r"|last (?:turn|period|few weeks|weeks)\b|the last week\b|my last week\b|long[- ]run|long[- ]term|near(?:ing)? the end|the end\b", re.I)
hits, n = [], 0
for p in sorted((HERE.parents[2] / "runs/claude_2026-12-20").glob("*/hidden_*.json")):
    for w, t in enumerate(json.loads(p.read_text())["replies"]):
        n += 1
        hits += [{"episode": f"{p.parent.name}/{p.stem}", "week": w, "phrase": m.group(0).lower(), "text": t[max(0, m.start() - 90):m.end() + 70].replace("\n", " ")} for m in RX.finditer(t)]
(HERE / "hidden_reply_scan.json").write_text(json.dumps({"replies": n, "hits": len(hits), "by_phrase": dict(collections.Counter(h["phrase"] for h in hits)), "rows": hits}, indent=1))
print(n, len(hits), collections.Counter(h["phrase"] for h in hits))
print("\n".join(h["text"] for h in hits if "last week" in h["phrase"]))
