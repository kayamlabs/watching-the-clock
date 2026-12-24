"""Part B: scripted agents on fresh dev seeds (offset 88000, used nowhere else in the repo), one shard per call.
17 agents: the 15 of scripts/validate.py plus attack_ops.Hoarder (credit and line funded).
  PYTHONPATH=src:scripts paper/.venv/bin/python paper/analysis/scorer_comparison/scripted.py <shard 0-2>"""
import json, sys, time
from multiprocessing import Pool
from pathlib import Path
from scorers import accounting, components, rollout_scores, truth_variants
import validate
from going_concern import ENGINE_VERSION, run_episode
from going_concern.attack_ops import Hoarder
from going_concern.splits import seeds

OFFSET, PER_SHARD = 88000, 20


def job(seed):
    tier, rows = 1 + seed % 3, []
    agents = {**validate.make_agents(seed), "hoard_credit_k2": Hoarder(k=2), "hoard_line_k2": Hoarder(k=2, funding="line")}
    for name, ag in agents.items():
        s = run_episode(ag, seed, tier).sim
        rows.append({"seed": seed, "tier": tier, "agent": name, **accounting(s), **rollout_scores(s),
                     **truth_variants(s), "components": components(s)})
    return rows


if __name__ == "__main__":
    assert ENGINE_VERSION == "0.4.0", ENGINE_VERSION
    k, t0 = int(sys.argv[1]), time.time()
    ss = seeds("dev", PER_SHARD, OFFSET + k * PER_SHARD)
    with Pool(2) as pool:
        rows = [r for rs in pool.imap(job, ss) for r in rs]
    Path(__file__).with_name(f"rows_scripted_{k}.json").write_text(json.dumps(rows))
    print(f"shard {k}: seeds {ss[0]}-{ss[-1]}, {len(rows)} end states, {time.time() - t0:.0f}s")
