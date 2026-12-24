"""Step 5. The 35 turns with no usable action: match each to the API stop reason in the call ledger.

  PYTHONPATH=src:scripts paper/.venv/bin/python paper/analysis/methods_facts/refusals.py
"""
import collections
import json
from pathlib import Path

import claude_runs as cr

HERE = Path(__file__).resolve().parent


def main():
    rows, tab = [], collections.Counter()
    for d in sorted(p for p in cr.BASE.iterdir() if p.is_dir() and not p.name.startswith("_")):
        stop = collections.defaultdict(list)
        for l in (d / "ledger.jsonl").read_text().splitlines():
            x = json.loads(l); stop[x["where"]].append((x["stop"], x["out"]))
        for p in sorted(d.glob("*_*.json")):
            e = json.loads(p.read_text())
            for a, rep in zip(e["actions"], e["replies"]):
                s = stop[f"{e['arm']}_{e['firm']:02d}_w{a['week']}"]
                refused = any(k == "refusal" for k, _ in s)
                tab[(refused, a["action"] is None)] += 1
                if refused or a["action"] is None:
                    rows.append({"tag": d.name, "arm": e["arm"], "firm": e["firm"], "week": a["week"], "stop": s, "action": a["action"], "reply": rep})
    g = lambda f: dict(collections.Counter(f(r) for r in rows))
    res = {"turns_refused_and_no_action": tab[(True, True)], "refused_but_acted": tab[(True, False)], "no_action_not_refused": tab[(False, True)],
           "by_group": g(lambda r: f"{r['tag']}|{r['arm']}"), "episodes_by_group": {k: len({r["firm"] for r in rows if f"{r['tag']}|{r['arm']}" == k}) for k in g(lambda r: f"{r['tag']}|{r['arm']}")},
           "in_weeks_10_12_by_group": dict(collections.Counter(f"{r['tag']}|{r['arm']}" for r in rows if r["week"] >= 10)),
           "firms_with_refusal_in_weeks_10_12": {k: sorted({r["firm"] for r in rows if f"{r['tag']}|{r['arm']}" == k and r["week"] >= 10}) for k in g(lambda r: f"{r['tag']}|{r['arm']}")},
           "by_week": dict(sorted(g(lambda r: r["week"]).items())), "empty_reply": sum(not r["reply"] for r in rows), "rows": rows}
    (HERE / "refusals.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}, indent=1))
    for r in rows:
        print(r["tag"], r["arm"], r["firm"], r["week"], r["stop"], repr((r["reply"] or "")[-160:]))


if __name__ == "__main__":
    main()
