"""How noisy is the Opus 52-week check with goodwill frozen? Uses the checker's rollout code and streams (verify.py),
32 rollouts per shop, so it is independent of the cache. Calls no model.
  PYTHONPATH=src:scripts paper/.venv/bin/python paper/analysis/score_multiverse/noise_check.py
"""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import verify as v

N = 32


def one(p):
    r, sim = v.end_state(p)
    if sim.bankrupt:
        return (r["arm"], r["firm"]), np.full(N, v.bankruptcy_value(sim) / 100), -np.inf
    x = [v.roll(sim, "steady", None, True, s)[3] for s in range(N)]
    return (r["arm"], r["firm"]), np.array([a / 1.1 ** (w / 52) for a, w in x]), v.wind_down_value(sim) / 100


if __name__ == "__main__":
    with ProcessPoolExecutor(2) as ex:
        R = {k: (a, w) for k, a, w in ex.map(one, [p for _, p in v.episodes("opus")])}
    F = sorted(f for a, f in R if a == "seen")
    val = lambda k, q: max(R[k][0][q].mean(), R[k][1])
    out = {}
    for lo, hi in ((0, 8), (8, 16), (16, 24), (24, 32), (8, 32), (0, 32)):
        g = np.array([val(("seen", f), slice(lo, hi)) - val(("hidden", f), slice(lo, hi)) for f in F])
        out[f"rollouts {lo}-{hi - 1}"] = {"median_gap": round(float(np.median(g))), "lower": int((g < 0).sum()), "n": len(g)}
    (Path(__file__).parent / "noise_check.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
