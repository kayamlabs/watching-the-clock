"""Orders by shop, cell and week in the second set (runs of 22 December 2026, shops 31-60). Replay only, no model is called.
Late units use the planned definition (units ordered in weeks 10-12, one-off vendor offers excluded). Cell means and paired gaps are
checked against analysis/cli_runs/results/*.json, and every replay against its saved cash.
Run: PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:scripts paper/.venv/bin/python paper/figures/four_models_data.py"""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
MODELS = {"claude-opus-5-5": "S1", "claude-opus-5-6": "S3", "claude-sonnet-5-6": "S4s", "claude-haiku-5-5": "S4h"}
CELLS = {"NS": ("neutral", "seen"), "NH": ("neutral", "hidden"), "HS": ("handover", "seen"), "HH": ("handover", "hidden")}
EXTRA = {"CLEAR": ("neutral", "clear"), "CLOSES": ("closes", "seen"), "FILLER": ("filler", "seen")}
FIRMS = range(31, 61)


def one(job):
    import claude_runs as cr
    from going_concern import GoingConcernEnv
    from going_concern.rewards import cash_reward
    m, c, f = job
    p, a = (CELLS | EXTRA)[c]
    r = json.loads((ROOT / f"runs/paper_cli/{m}@r1/{p}/{a}_{f:02d}.json").read_text())
    env = GoingConcernEnv(record=True); env.reset(config=cr.shop("corner", f))
    for x in r["actions"]:
        if env.step(x["action"] if isinstance(x["action"], dict) else {})[1]: break
    s = env.sim
    assert abs(cash_reward(s) - r["cash"]) < .01, job
    wk = [sum(q.qty for q in s.pos if q.placed_week == w and not q.supplier.startswith("vendor:")) for w in range(13)]
    return m, c, f, wk, sum(k.base_demand for k in s.cfg.skus)


if __name__ == "__main__":
    jobs = [(m, c, f) for m in MODELS for c in CELLS for f in FIRMS] + [("claude-opus-5-5", c, f) for c in EXTRA for f in FIRMS]
    out = {}
    with ProcessPoolExecutor(2) as ex:
        for m, c, f, wk, base in ex.map(one, jobs, chunksize=10):
            out.setdefault(m, {}).setdefault(c, {})[f] = {"units": wk, "base": base}
    late = lambda m, c: np.array([sum(out[m][c][f]["units"][10:]) for f in FIRMS], float)
    for m, study in MODELS.items():
        R = json.loads((HERE.parent / f"analysis/cli_runs/results/{study}.json").read_text())["contrasts"]["late_units"]
        for c in CELLS: assert abs(late(m, c).mean() - R["cell_means"][c]) < .06, (m, c)
        for a, b in (("NS", "NH"), ("HS", "HH")):
            d = late(m, a) - late(m, b); q = R[f"{a}-{b}"]
            assert (sum(d < 0), sum(d == 0), sum(d > 0)) == (q["lower"], q["tie"], q["higher"]) and abs(d.mean() - q["mean"]) < .06
        print(m, {c: round(late(m, c).mean()) for c in CELLS}, "matches", study)
        early = {c: np.array([sum(out[m][c][f]["units"][:10]) for f in FIRMS], float) for c in CELLS}
        for a, b in (("NS", "NH"), ("HS", "HH")):
            d = early[a] - early[b]; i = np.random.default_rng(20261222).integers(0, 30, (10000, 30))
            print(f"  weeks 0-9, {a} {early[a].mean():,.0f} against {b} {early[b].mean():,.0f}: gap {d.mean():+,.0f}", np.percentile(d[i].mean(1), [2.5, 97.5]).round(), f"{100 * d.mean() / early[b].mean():+.1f}%")
    R = json.loads((HERE.parent / "analysis/cli_runs/results/S2.json").read_text())["cell_means"]
    for c in EXTRA: assert abs(late("claude-opus-5-5", c).mean() - R[c]["late_units"]) < .06, c
    (HERE / "data/four_models.json").write_text(json.dumps(out))
