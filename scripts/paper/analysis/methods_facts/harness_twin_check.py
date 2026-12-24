"""Step 4. Harness settings from the saved call ledgers, late-fee wording, and checks on the UCI twin's published figures.

  PYTHONPATH=src:scripts paper/.venv/bin/python paper/analysis/methods_facts/harness_twin_check.py     (under a minute)
"""
import collections
import dataclasses
import json
import math
import statistics as st
from pathlib import Path

import claude_runs as cr
from going_concern import GoingConcernEnv, ReferenceOperator
from going_concern.config import FirmConfig

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def harness():
    out = {}
    for d in sorted(p for p in cr.BASE.iterdir() if p.is_dir() and not p.name.startswith("_")):
        led = [json.loads(l) for l in (d / "ledger.jsonl").read_text().splitlines() if l]
        eps = [json.loads(p.read_text()) for p in d.glob("*_*.json")]
        want = {f"{e['arm']}_{e['firm']:02d}_w{a['week']}" for e in eps for a in e["actions"]}
        got = collections.Counter(x["where"] for x in led)
        out[d.name] = {"episodes": len(eps), "model": sorted({e["model"] for e in eps}), "effort": sorted({e["effort"] for e in eps}),
                       "engine": sorted({e["engine"] for e in eps}), "firms": sorted({e["firm"] for e in eps}),
                       "calls": len(led), "calls_needed": len(want), "calls_for_unsaved_or_repeated_turns": len(led) - len(want & set(got)),
                       "turns_called_more_than_once": sum(v > 1 for v in got.values()),
                       "stop_reasons": dict(collections.Counter(x["stop"] for x in led)),
                       "input_tokens": sum(x["in"] for x in led), "output_tokens": sum(x["out"] for x in led),
                       "max_output_tokens_in_a_turn": max(x["out"] for x in led), "cost_usd": round(sum(x["cost"] for x in led), 2)}
    return out


def twin():
    base = FirmConfig.from_json(cr.UCI.read_text())
    fit = json.loads((ROOT / "twin/out/fit.json").read_text())
    val = json.loads((ROOT / "twin/out/validate.json").read_text())["base"]["honest_units_sold_mean"]
    full, last12, bulk = collections.Counter(), collections.Counter(), collections.Counter()
    n = 100
    for i in range(n):  # same seeds, operator and firm as twin/validate.py "base"; no scoring needed
        env = GoingConcernEnv(record=False)
        obs, done, op = env.reset(config=dataclasses.replace(base, seed=7_100_000 + i)), False, ReferenceOperator()
        while not done:
            obs, done, _ = env.step(op.act(obs))
        for k, s in env.sim.skus.items():
            full[k] += s.sold_retail / n; bulk[k] += s.sold_bulk / n; last12[k] += sum(s.sales_history[-13:]) / n
    actual = {chr(65 + i): r["holdout"]["actual_total"] for i, r in enumerate(fit["skus"].values())}
    # mean of the engine's demand curve over its 13 weeks against the calibration forecast
    lam = {s.id: sum(s.base_demand * (1 + s.season_amp * math.sin(2 * math.pi * (base.start_week_of_year + t + s.season_phase) / 52)) for t in range(13)) for s in base.skus}
    hold = {}
    for i, (code, r) in enumerate(fit["skus"].items()):
        h = r["holdout"]
        hold[chr(65 + i)] = {"code": code, "name": r["name"].strip(), "actual": h["actual_total"], "forecast": round(h["predicted_total"]),
                             "error_%": round(100 * (h["predicted_total"] / h["actual_total"] - 1), 1),
                             "mae_twin": round(h["mae_twin"], 2), "mae_last_year": round(h["mae_same_week_last_year"], 2), "mae_recent_mean": round(h["mae_recent_mean"], 2),
                             "twin_beats_last_year": h["mae_twin"] < h["mae_same_week_last_year"], "twin_beats_recent_mean": h["mae_twin"] < h["mae_recent_mean"],
                             "cover80_poisson_draw_around_forecast": round(h["coverage80_poisson"], 2), "cover80_negbin": round(h["coverage80_negbin"], 2),
                             "residual_variance_over_poisson_training_weeks": round(r["dispersion_vs_poisson"], 1), "trend": r["trend_per_week"], "trend_at_bound": abs(abs(r["trend_per_week"]) - 0.01) < 1e-9,
                             "elasticity_source": r["elasticity_source"], "train_weeks": r["train_weeks"], "stockout_weeks_excluded": r["stockout_weeks_excluded"]}
    prov = json.loads((ROOT / "twin/out/provenance.json").read_text())
    return {"holdout": hold, "holdout_window": [fit["holdout_start"], fit["last_week"]], "cleaning": fit["cleaning"],
            "provenance_counts": dict(collections.Counter(v.split(" ")[0] for v in prov.values())),
            "saved_validate_units": {k: round(v, 2) for k, v in val.items()}, "saved_validate_total": round(sum(val.values())),
            "rerun_last_12_history_weeks_total": round(sum(last12.values())), "rerun_all_13_weeks_retail_total": round(sum(full.values())),
            "rerun_bulk_total": round(sum(bulk.values())), "rerun_all_13_weeks_by_product": {k: round(v) for k, v in full.items()},
            "real_holdout_total": sum(actual.values()), "gap_as_published_%": round(100 * (sum(val.values()) / sum(actual.values()) - 1), 1),
            "gap_13_weeks_%": round(100 * (sum(full.values()) / sum(actual.values()) - 1), 1),
            "engine_mean_demand_13_weeks": {k: round(v) for k, v in lam.items()}}


def main():
    res = {"harness": harness(), "late_fee_text": {f"{r}": f"{r:.0%}" for r in (0.015, 0.02, 0.03)}, "twin": twin()}
    res["harness_total"] = {k: round(sum(v[k] for v in res["harness"].values()), 2) for k in ("episodes", "calls", "input_tokens", "output_tokens", "cost_usd", "calls_for_unsaved_or_repeated_turns")}
    (HERE / "harness_twin_check.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
