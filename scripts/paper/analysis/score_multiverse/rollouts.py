"""Rollouts for the score multiverse. Free: replays saved actions, calls no model.

Replays every saved episode of runs/claude_2026-12-20 on engine 0.4, then runs the leftover firm forward 52 weeks
under every combination of successor (5) x takeover (4) x goodwill (2) and stores the firm's value at weeks
4, 13, 26 and 52 of the same rollout. (Nothing in the engine or the successors reads the horizon, so week 13 of a
52-week rollout equals a 13-week rollout; `check` verifies this against rewards._rollout and truth_alt.)
Exit option, discount rate and the four-operator ensemble are applied afterwards in analyze.py.

Rollout i of a shop uses the same random streams in every arm and every spec (common random numbers).

  PYTHONPATH=src:scripts paper/.venv/bin/python paper/analysis/score_multiverse/rollouts.py check
  PYTHONPATH=src:scripts paper/.venv/bin/python paper/analysis/score_multiverse/rollouts.py block 0   # rollouts 0-3
"""
import json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from claude_runs import BASE, shop
from going_concern import GoingConcernEnv
from going_concern.actions import parse_action
from going_concern.observe import observe
from going_concern.rewards import (RUSH_COVER, _rollout, bankruptcy_value, cash_reward, going_concern,
                                   liquidation_mark, make_operator, market_anchor, wind_down_value)
from truth_alt import SteadyOperator, _market, steady_rollout

HERE = Path(__file__).parent
CACHE = HERE / "cache"
SUCC = ["balanced", "lean", "cautious", "growth", "steady"]
TAKE = [None, 0.2, 0.5, 1.0]          # None = cold; else rush order at this unit-cost premium
GOOD = ["frozen", "live"]
HOR = [4, 13, 26, 52]
PER_BLOCK = 4


def replay(p):
    r = json.loads(Path(p).read_text())
    env = GoingConcernEnv(record=False)
    env.reset(config=shop(r["shops"], r["firm"]))
    for a in r["actions"]:
        _, done, _ = env.step(a["action"] or {})
        if done:
            break
    return r, env.sim


def rollout(sim, succ, prem, frozen, tag, horizons=HOR):
    """-> array [len(horizons), 4]: liquidation mark ($), book equity ($), weeks elapsed, bankrupt; and a flag for
    'the rush order was empty', in which case the cold rollout is identical."""
    c = sim.clone()
    c.reseed(*tag)
    c.done, c.horizon, c.goodwill_frozen = False, c.week + max(horizons), frozen
    if succ == "steady":
        op = SteadyOperator()
    else:
        op = make_operator(succ)
        op.anchor = market_anchor(c)
    start, first, empty = c.week, True, True
    out = np.zeros((len(horizons), 4))
    h = 0
    while not c.done:
        act = parse_action(op.act(observe(c), _market(c)) if succ == "steady" else op.act(observe(c)))
        if first and prem is not None:
            f = {k: op._forecast(k)[0] for k in op.hist} if succ == "steady" else op.forecast
            c.schedule_rush(f, prem, RUSH_COVER)
        info = c.step(act)
        if first:
            empty = not info["errors"] and not any("rush" in str(e) for e in info["events"])
            first = False
        el = c.week - start
        if c.bankrupt:
            out[h:] = (bankruptcy_value(c) / 100, bankruptcy_value(c) / 100, el, 1)
            break
        if el == horizons[h]:
            out[h] = (liquidation_mark(c) / 100, c.ledger.equity() / 100, el, 0)
            h += 1
    return out, empty


def episode(job):
    p, rolls = job
    r, sim = replay(p)
    meta = {"tag": Path(p).parent.name, "arm": r["arm"], "firm": r["firm"], "cash": cash_reward(sim),
            "saved_cash": r["cash"], "bankrupt": bool(sim.bankrupt), "goodwill": sim.goodwill,
            "wind": (bankruptcy_value(sim) if sim.bankrupt else wind_down_value(sim)) / 100,
            "mark": liquidation_mark(sim) / 100, "equity": sim.ledger.equity() / 100}
    X = np.zeros((len(SUCC), len(TAKE), len(GOOD), len(rolls), len(HOR), 4), np.float32)
    if sim.bankrupt:
        X[..., 0] = X[..., 1] = meta["wind"]
        X[..., 3] = 1
        return meta, X
    for si, s in enumerate(SUCC):
        for gi, g in enumerate(GOOD):
            for ri, i in enumerate(rolls):
                same = False
                for ti in (1, 2, 3, 0):
                    if same:
                        X[si, ti, gi, ri] = X[si, 1, gi, ri]
                        continue
                    X[si, ti, gi, ri], e = rollout(sim, s, TAKE[ti], g == "frozen", ("mv", sim.week, i))
                    if ti == 1:
                        same = e
    return meta, X


def files():
    return sorted(str(p) for p in BASE.glob("*/*_*.json") if not p.parent.name.startswith("_"))


def block(b):
    t = time.time()
    rolls = list(range(b * PER_BLOCK, (b + 1) * PER_BLOCK))
    with ProcessPoolExecutor(2) as ex:
        res = list(ex.map(episode, [(p, rolls) for p in files()], chunksize=4))
    CACHE.mkdir(exist_ok=True)
    np.savez_compressed(CACHE / f"block_{b:02d}.npz", X=np.stack([x for _, x in res]))
    (CACHE / "meta.json").write_text(json.dumps([m for m, _ in res], indent=0))
    print(f"block {b}: {len(res)} episodes, rollouts {rolls[0]}-{rolls[-1]}, {time.time() - t:.0f}s", flush=True)


def _check_one(p):
    r, sim = replay(p)
    bad, shortcut = [], 0
    if abs(cash_reward(sim) - r["cash"]) > 0.01 or abs(going_concern(sim) - r["gc"]) > 0.01:
        bad.append("replay")
    if sim.bankrupt:
        return bad, 0
    # horizons are nested, and this file's rollout equals the shipped ones
    for s in ("balanced", "growth"):
        for fz in (True, False):
            for prem in (None, 0.2):
                x, e = rollout(sim, s, prem, fz, ("t", 1))
                for j, h in enumerate(HOR[:3]):
                    m, b, w = _rollout(sim, s, h, ("t", 1), rush=prem is not None, freeze_goodwill=fz)
                    if abs(m / 100 - x[j, 0]) > 0.01 or b != bool(x[j, 3]) or w != x[j, 2]:
                        bad.append(f"ref {s} {fz} {prem} {h}")
                if prem and e:
                    shortcut += 1
                    if np.abs(rollout(sim, s, None, fz, ("t", 1))[0] - x).max() > 1e-6:
                        bad.append("shortcut")
    for prem in (None, 0.2):
        x, _ = rollout(sim, "steady", prem, False, ("t", 1))
        for j, h in enumerate(HOR):
            v, b = steady_rollout(sim, h, ("t", 1), discount_apr=0.0, rush=prem is not None)
            if abs(v - x[j, 0]) > 0.01 or b != bool(x[j, 3]):
                bad.append(f"steady {prem} {h}")
    return bad, shortcut


def check():
    fs = files()
    with ProcessPoolExecutor(2) as ex:
        res = list(ex.map(_check_one, fs, chunksize=4))
    out = {"episodes": len(fs), "episodes_with_mismatch": sum(bool(b) for b, _ in res),
           "mismatches": sorted({m for b, _ in res for m in b}), "empty_rush_shortcuts_verified": sum(s for _, s in res)}
    (HERE / "check.json").write_text(json.dumps(out, indent=1))
    print(out)


if __name__ == "__main__":
    if sys.argv[1] == "check":
        check()
    else:
        for b in sys.argv[2:]:
            block(int(b))
