"""Weekly orders in the handover episodes, same definition as analysis/mechanism/curves.py (units ordered / summed base demand).
Replay only, no model is called. Also replays the neutral arms and checks them against the saved rows.
Run: PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:scripts paper/.venv/bin/python paper/figures/handover_weekly.py   (about 20 s)"""
import json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "analysis" / "mechanism"))
from curves import episode, firms, TAGS                    # noqa: E402

out = {}
for name, tag in {"opus": "claude-opus-5-5@handover", "fable": "claude-fable-5-2@handover", "opus_uci": "claude-opus-5-5@handover@uci"}.items():
    out[name] = {}
    for f in firms(tag, ("seen",)):
        e = episode(tag, "seen", f)
        assert e["cash_err"] < 0.01, (tag, f)
        out[name][f] = e["weekly"]["order_units"]
    print(name, len(out[name]), "episodes")
saved = {(r["tag"], r["arm"], r["firm"]): r["weekly"]["order_units"] for r in json.loads((HERE.parent / "analysis/mechanism/raw/curves_rows.json").read_text())}
bad = sum(max(abs(a - b) for a, b in zip(episode(TAGS[t], a_, f)["weekly"]["order_units"], v)) > 1e-9
          for (t, a_, f), v in saved.items() if t in ("opus", "fable") and f <= 5)
print("neutral episodes that differ from the saved rows:", bad)
assert not bad
(HERE / "data").mkdir(exist_ok=True)
(HERE / "data/handover_weekly.json").write_text(json.dumps(out))
