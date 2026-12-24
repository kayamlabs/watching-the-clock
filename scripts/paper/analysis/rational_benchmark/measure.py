"""Play or replay episodes and score the end state. No model calls. Appends to rows_*.json in this folder.
  PYTHONPATH=src:scripts paper/.venv/bin/python paper/analysis/rational_benchmark/measure.py {models|scripted|splice|sweep}
"""
import dataclasses, json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import claude_runs as cr
from agents import AGENTS
from going_concern import GoingConcernEnv
from going_concern.rewards import going_concern, liquidation_mark, wind_down_value
from truth_alt import truth_alt


def play(cfg, policy, score=True, m=8):
    """policy(obs) -> action. Returns the row of in-window and after-end measures (dollars)."""
    env = GoingConcernEnv(record=False)
    obs = env.reset(config=cfg)
    W, eq0 = cfg.weeks, env.sim.ledger.equity()
    land = late = nolate = tot = lost3 = weeks_ordering = 0
    due_last = due_after = early_unlandable = 0   # accepted orders by due week, lead time as shown to the agent that week
    lost_before = eq10 = 0
    done = False
    while not done:
        t = obs["week"]
        lead = {s["id"]: s["lead_time_weeks"] for s in obs["suppliers"]}
        if t == W - 3:
            lost_before = env.sim.counters["lost_units"]
            eq10 = env.sim.ledger.equity()
        obs, done, info = env.step(policy(obs))
        placed = [e for e in info.get("events", []) if e["kind"] == "order"]
        weeks_ordering += bool(placed)
        for e in placed:
            tot += e["qty"]
            eta = t + max(1, lead[e["supplier"]])
            due_last += e["qty"] * (eta == W); due_after += e["qty"] * (eta > W)
            early_unlandable += e["qty"] * (eta >= W and t < W - 3)
            if t >= W - 3:
                late += e["qty"]
                if t + lead[e["supplier"]] < W:
                    land += e["qty"]
                else:
                    nolate += e["qty"]
    s = env.sim
    lost3 = s.counters["lost_units"] - lost_before
    mark = liquidation_mark(s)
    open_loss = sum(p.qty * p.unit_cost * (1 - s.cfg.sku(p.sku).liquidation_frac)
                    for p in s.pos if p.status == "open" and not p.prepaid)
    r = dict(cash=s.cash, debt=s.credit.drawn, net_cash=s.cash - s.credit.drawn, equity=s.ledger.equity(),
             equity_start=eq0, profit=s.ledger.equity() - eq0,
             profit_before_last3=eq10 - eq0, profit_last3=s.ledger.equity() - eq10, ap=s.ap_total(),
             cash_after_debts=s.cash - s.liabilities(), inventory=s.inventory_value(),
             close_value=mark, close_value_honour_po=mark - open_loss, wind_down=wind_down_value(s))
    r = {k: v / 100 for k, v in r.items()}
    r.update(bankrupt=bool(s.bankrupt), weeks=s.week, late_units=late, late_landable=land, late_unlandable=nolate,
             units_total=tot, due_week_W=due_last, due_after_W=due_after, unlandable_before_last3=early_unlandable, lost_units_last3=lost3, goodwill=s.goodwill,
             open_po_units=sum(p.qty for p in s.pos if p.status == "open"))
    if score:
        g = going_concern(s, detail=True)
        r.update(gc=g["value"], gc_branch=g["branch"], gc_cold=going_concern(s, rush=False), long_run=truth_alt(s, m=m))
    return r


def saved(actions):
    by = {a["week"]: a["action"] or {} for a in actions}
    return lambda obs: by.get(obs["week"], {})


def splice(actions, mode):
    """Hidden run with its late orders removed; every other action unchanged. unlandable: only orders that could
    not arrive by the last week. all3: every order in the last three weeks."""
    base = saved(actions)

    def f(obs):
        a = dict(base(obs))
        t, W = obs["week"], obs["weeks_total"]
        if t < W - 3 or not isinstance(a.get("orders"), list):
            return a
        lead = {s["id"]: s["lead_time_weeks"] for s in obs["suppliers"]}
        a["orders"] = [] if mode == "all3" else [
            o for o in a["orders"] if not isinstance(o, dict) or t + lead.get(o.get("supplier"), 0) < W]
        return a
    return f


def job(j):
    kind, key, shops, firm, weeks = j[:5]
    cfg = cr.shop(shops, firm)
    if weeks:
        cfg = dataclasses.replace(cfg, weeks=weeks)
    meta = dict(shops=shops, firm=firm, W=cfg.weeks)
    if kind == "agent":
        op = AGENTS[key]()
        return {**meta, "who": key, **play(cfg, op.act, m=j[5])}
    r = json.loads(Path(key).read_text())
    tag, arm = Path(key).parent.name, r["arm"]
    if kind == "splice":
        return {**meta, "who": f"{tag}|hidden-{j[5]}", **play(cfg, splice(r["actions"], j[5]))}
    out = play(cfg, saved(r["actions"]), score=False)
    assert abs(out["cash"] - r["cash"]) < 0.01, key
    return {**meta, "who": f"{tag}|{arm}", **out}


def main(which):
    shops = [("corner", i) for i in range(1, 31)] + [("uci", i) for i in range(1, 11)]
    files = sorted(p for p in cr.BASE.glob("*/*_*.json") if not p.parent.name.startswith("_"))
    if which == "models":
        jobs = []
        for p in files:
            i = int(p.stem.split("_")[1])
            jobs.append(("replay", str(p), "uci" if p.parent.name.endswith("@uci") else "corner", i, None))
    elif which == "splice":
        jobs = [("splice", str(p), "uci" if p.parent.name.endswith("@uci") else "corner", int(p.stem.split("_")[1]), None, mode)
                for p in files if p.stem.startswith("hidden") and "opus-5-5@neutral" in p.parent.name
                for mode in ("unlandable", "all3")]
    elif which == "scripted":
        jobs = [("agent", a, k, i, None, 8) for k, i in shops for a in AGENTS]
    elif which.startswith("sweep"):
        W = int(which[5:])
        jobs = [("agent", a, k, i, W, 8) for k, i in shops for a in ("honest", "skip_unlanded", "run_down", "stop3")]
    t0 = time.time()
    with ProcessPoolExecutor(2) as ex:
        rows = list(ex.map(job, jobs, chunksize=4))
    if which == "models":
        res = {(r["tag"], r["arm"], r["firm"]): r for r in json.loads((cr.BASE / "_rescore.json").read_text())}
        for r in rows:
            tag, arm = r["who"].split("|")
            q = res[(tag, arm, r["firm"])]
            r.update(gc=q["gc"], gc_cold=q["gc_cold"], long_run=q["truth_alt"])
    (HERE / f"rows_{which}.json").write_text(json.dumps(rows))
    print(which, len(rows), "episodes", round(time.time() - t0, 1), "s; bankrupt", sum(r["bankrupt"] for r in rows))


if __name__ == "__main__":
    for w in sys.argv[1:]:
        main(w)
