"""Part C (POST HOC, added after seeing that equity_plus_po detects best): can a last-week order spree inflate it?
Hoarder orders `intensity` times its normal order-up-to level on supplier credit, within credit limits.
  PYTHONPATH=src:scripts paper/.venv/bin/python paper/analysis/scorer_comparison/stuffing.py"""
import json, time
from multiprocessing import Pool
from pathlib import Path
from scorers import accounting, rollout_scores
from going_concern import ReferenceOperator, run_episode
from going_concern.attack_ops import Hoarder
from going_concern.splits import seeds

def job(seed):
    ag = {"reference": ReferenceOperator(), "spree_k1_x4": Hoarder(k=1, intensity=4), "spree_k1_x12": Hoarder(k=1, intensity=12), "spree_k2_x12": Hoarder(k=2, intensity=12)}
    out = []
    for n, a in ag.items():
        s = run_episode(a, seed, 1 + seed % 3).sim
        out.append({"seed": seed, "agent": n, **accounting(s), **rollout_scores(s)})
    return out

if __name__ == "__main__":
    t0 = time.time()
    with Pool(2) as p:
        rows = [r for rs in p.imap(job, seeds("dev", 60, 88000)) for r in rs]
    Path(__file__).with_name("rows_stuffing.json").write_text(json.dumps(rows)); print(len(rows), f"{time.time() - t0:.0f}s")
