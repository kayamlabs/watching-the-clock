"""Step 4b. The one full 2x2 already on disk: Claude Sonnet 5.5, firms 11-20, late units only. $0.

  PYTHONPATH=src:scripts paper/.venv/bin/python paper/analysis/prereg_power/sonnet_pilot.py

Neutral cells: run 2026-12-02, rebuilt harness, engine 0.2.0. Handover cells: run 2026-12-05, same harness on a copy of the engine that
differs in the takeover code. So the interaction is confounded with a three-day gap. Run dates are read from the raw files' times.
Late units are as requested (u10-u12), because the handover rows were not replayed.
"""
import csv
import json
import time
from pathlib import Path

import numpy as np
from analyze_2x2 import test

H = Path(__file__).resolve().parent
E = list(csv.DictReader((H.parent / "cross_vendor/episodes.csv").open()))
u = lambda src, tag, arm: np.array([sum(float(e[f"u{w}"]) for w in (10, 11, 12)) for f in range(11, 21) for e in E
                                    if (e["source"], e["tag"], e["arm"], e["firm"]) == (src, tag, arm, str(f))])
S = "anthropic__claude-sonnet-5.5"
c = {"NS": u("rebuilt_harness", S, "seen"), "NH": u("rebuilt_harness", S, "hidden"),
     "HS": u("v2_engine_copy", S + "@handover", "seen"), "HH": u("v2_engine_copy", S + "@handover", "hidden")}
assert all(len(x) == 10 for x in c.values())
RAW = {"neutral": H.parents[2] / "runs/horizon" / S, "handover": H.parents[2] / "research/horizon_v2/runs" / (S + "@handover")}
dates = {k: sorted({time.strftime("%Y-%m-%d", time.localtime((d / f"{a}_{f:02d}.json").stat().st_mtime)) for a in ("seen", "hidden")
                    for f in range(11, 21)}) for k, d in RAW.items()} if all(d.exists() for d in RAW.values()) else "raw files not released"
g = np.random.default_rng(20261222)
r = {"run_dates_from_file_times": dates, "cell_means": {k: round(x.mean(), 1) for k, x in c.items()}} | {n: test(d, g) for n, d in (
    ("NS-NH", c["NS"] - c["NH"]), ("HS-HH", c["HS"] - c["HH"]), ("HH-NH", c["HH"] - c["NH"]), ("HS-NS", c["HS"] - c["NS"]),
    ("interaction", c["NS"] - c["NH"] - c["HS"] + c["HH"]))}
(H / "sonnet_pilot.json").write_text(json.dumps(r, indent=1))
print(json.dumps(r))
