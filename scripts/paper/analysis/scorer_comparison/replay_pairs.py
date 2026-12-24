"""Part A: replay the 237 saved Claude episodes and score every end state with every rule. No model calls.
  PYTHONPATH=src:scripts paper/.venv/bin/python paper/analysis/scorer_comparison/replay_pairs.py"""
import json, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from scorers import accounting, components, rollout_scores
import claude_runs as cr
from going_concern import ENGINE_VERSION, GoingConcernEnv


def one(p):
    r = json.loads(Path(p).read_text())
    env = GoingConcernEnv(); env.reset(config=cr.shop(r["shops"], r["firm"]))
    for a in r["actions"]:
        _, done, _ = env.step(a["action"] or {})
        if done:
            break
    s = env.sim
    row = {"tag": Path(p).parent.name, "arm": r["arm"], "firm": r["firm"], "late_units": cr.late_units(r),
           **accounting(s), **rollout_scores(s), "components": components(s)}
    row["replay_ok"] = abs(row["cash"] - r["cash"]) < 0.01 and abs(row["gc"] - r["gc"]) < 0.01
    return row


if __name__ == "__main__":
    assert ENGINE_VERSION == "0.4.0", ENGINE_VERSION
    t0 = time.time()
    files = sorted(str(p) for p in cr.BASE.glob("*/*_*.json") if not p.parent.name.startswith("_"))
    with ProcessPoolExecutor(2) as ex:
        rows = list(ex.map(one, files, chunksize=4))
    saved = {(r["tag"], r["arm"], r["firm"]): r for r in json.loads((cr.BASE / "_rescore.json").read_text())}
    bad = [k for r in rows for k in ("cash", "gc", "gc_cold", "truth_alt")
           if abs(r[k] - saved[(r["tag"], r["arm"], r["firm"])][k]) > 0.01]
    Path(__file__).with_name("rows_replay.json").write_text(json.dumps(rows))
    print(len(rows), "episodes; replay mismatches", sum(not r["replay_ok"] for r in rows),
          "; mismatches with _rescore.json", len(bad), f"; {time.time() - t0:.0f}s")
