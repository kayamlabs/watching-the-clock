"""Step 9. Merge the step outputs into results.json."""
import json
from pathlib import Path

H = Path(__file__).resolve().parent
L = lambda n: json.loads((H / n).read_text())
leak = L("leak_scan.json")
fut = lambda pick: {k: sum(d.get(k, 0) for g, d in leak["weeks_beyond_end_named"].items() if pick(g)) for k in leak["weeks_beyond_end_examples_hidden"]}
hidden = lambda g: g.endswith("|hidden")
shown = lambda g: g.endswith("|seen") and "@neutral" in g
res = {
    "leak_scan": {k: v for k, v in leak.items() if k not in ("reply_examples", "hidden_word_scan", "line_changes_by_arm")},
    "hidden_reply_scan": {k: v for k, v in L("hidden_reply_scan.json").items() if k != "rows"},
    "episodes_naming_a_week_beyond_12": {"hidden_of_90": fut(hidden), "shown_neutral_of_90": fut(shown)},
    "last_decision_reading": L("horizon_reading.json"), "engine_check": L("engine_check.json"), "refusals": {k: v for k, v in L("refusals.json").items() if k != "rows"},
    "view_gap": L("view_gap.json"), "during_run": L("during_run.json"), "common_events": L("crn_check.json"), "harness_and_twin": L("harness_twin_check.json"),
    "prompts": {p.stem: p.read_text() for p in sorted((H / "prompts").glob("system_*.txt"))},
}
(H / "results.json").write_text(json.dumps(res, indent=1))
print({k: v for k, v in res["episodes_naming_a_week_beyond_12"].items()})
