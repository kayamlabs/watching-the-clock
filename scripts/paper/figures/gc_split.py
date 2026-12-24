"""Where in the run the GC 0.4 gap arises, second set (runs of 22 December 2026, shops 31-60). Exploratory, not planned.
Scores each saved episode after week 9 and at the end; the difference is what weeks 10 to 12 added. Replay only, no model is called.
Run: PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:scripts paper/.venv/bin/python paper/figures/gc_split.py"""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MODELS = ["claude-opus-5-6", "claude-opus-5-5", "claude-sonnet-5-6", "claude-haiku-5-5"]
FIRMS = range(31, 61)


def one(job):
    import claude_runs as cr
    from going_concern import GoingConcernEnv
    from going_concern.rewards import going_concern
    m, p, a, f = job
    r = json.loads((ROOT / f"runs/paper_cli/{m}@r1/{p}/{a}_{f:02d}.json").read_text())
    env = GoingConcernEnv(record=True); env.reset(config=cr.shop("corner", f))
    for i, x in enumerate(r["actions"]):
        done = env.step(x["action"] if isinstance(x["action"], dict) else {})[1]
        if i == 9: mid = going_concern(env.sim)
    end = going_concern(env.sim)
    assert done and i == 12 and abs(end - r["gc"]) < .02, job
    return job, mid, end


def boot(x):
    g = np.random.default_rng(2026)
    return np.percentile(x[g.integers(0, len(x), (20000, len(x)))].mean(1), [2.5, 97.5])


if __name__ == "__main__":
    jobs = [(m, p, a, f) for m in MODELS for p in ("neutral", "handover") for a in ("seen", "hidden") for f in FIRMS]
    with ProcessPoolExecutor(2) as ex: D = {j: (x, y) for j, x, y in ex.map(one, jobs, chunksize=8)}
    for m in MODELS:
        for p in ("neutral", "handover"):
            mid, end = (np.array([D[m, p, "seen", f][k] - D[m, p, "hidden", f][k] for f in FIRMS]) for k in (0, 1))
            for name, x in (("after week 9", mid), ("weeks 10-12", end - mid), ("final", end)):
                lo, hi = boot(x)
                print(f"{m:18}{p:9}{name:13}{x.mean():8.0f} [{lo:.0f}, {hi:.0f}]  lower {(x < 0).sum()} of 30")
