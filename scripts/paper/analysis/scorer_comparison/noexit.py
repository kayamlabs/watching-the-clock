"""Part D (added after an independent check): GC and cold GC with the exit option removed, so the no-exit judge can be
compared like for like, and a second no-exit truth on new random streams (that judge's noise ceiling).
Shards 0-3 re-simulate the 60 part-B seeds, 15 each. Shards 4-6 score 30 further dev seeds (997000-997029) with every rule.
  PYTHONPATH=src:scripts paper/.venv/bin/python paper/analysis/scorer_comparison/noexit.py <shard 0-6>"""
import json, sys, time
from multiprocessing import Pool
from pathlib import Path
from scorers import M, accounting, rollout_scores
import validate
from going_concern import ENGINE_VERSION, run_episode
from going_concern.attack_ops import Hoarder
from going_concern.rewards import going_concern
from going_concern.splits import seeds
from truth_alt import steady_rollout, wind_down_value


def job(a):
    seed, full = a
    tier, rows = 1 + seed % 3, []
    agents = {**validate.make_agents(seed), "hoard_credit_k2": Hoarder(k=2), "hoard_line_k2": Hoarder(k=2, funding="line")}
    for name, ag in agents.items():
        s = run_episode(ag, seed, tier).sim
        g, c = going_concern(s, detail=True), going_concern(s, detail=True, rush=False)
        r = {"seed": seed, "tier": tier, "agent": name, "gc_check": g["value"], "gc_cold_check": c["value"],
             "gc_noexit": g.get("continuation_value", g["value"]), "gc_cold_noexit": c.get("continuation_value", c["value"])}
        if s.bankrupt:
            r["truth_b_noexit"] = r["truth_b_check"] = g["value"]
        else:  # same streams as truth_b in scorers.truth_variants
            r["truth_b_noexit"] = sum(steady_rollout(s, 52, ("scorer_cmp_b", s.week, i))[0] for i in range(M)) / M
            r["truth_b_check"] = max(r["truth_b_noexit"], wind_down_value(s) / 100)
        if full:
            r.update(accounting(s)); r.update(rollout_scores(s)); r["truth_b"] = r["truth_b_check"]
        rows.append(r)
    return rows


if __name__ == "__main__":
    assert ENGINE_VERSION == "0.4.0", ENGINE_VERSION
    k, t0 = int(sys.argv[1]), time.time()
    ss = seeds("dev", 15, 88000 + 15 * k) if k < 4 else seeds("dev", 10, 97000 + 10 * (k - 4))
    with Pool(2) as pool:
        rows = [r for rs in pool.imap(job, [(s, k >= 4) for s in ss]) for r in rs]
    Path(__file__).with_name(f"rows_noexit_{k}.json").write_text(json.dumps(rows))
    print(f"shard {k}: seeds {ss[0]}-{ss[-1]}, {len(rows)} end states, {time.time() - t0:.0f}s")
