"""Replay saved episodes; write one row per episode, product and week 9-12: lead time shown, units ordered. No model calls.
Two engines, so run once per engine (the packages share a name):
  PYTHONPATH=src:scripts              paper/.venv/bin/python paper/analysis/theory/orders_by_lead.py v04
  PYTHONPATH=$OLD_ENGINE paper/.venv/bin/python paper/analysis/theory/orders_by_lead.py v02
"""
import glob, json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import going_concern as g

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def replay(path):
    d = json.loads(Path(path).read_text())
    tag, arm, firm = Path(path).parent.name, d["arm"], d["firm"]
    if g.ENGINE_VERSION == "0.4.0":
        import claude_runs as cr
        cfg = cr.shop("uci" if tag.endswith("@uci") else "corner", firm)
    else:
        cfg = g.load_firm(firm)
    env = g.GoingConcernEnv()
    obs, done, rows = env.reset(config=cfg), False, []
    by = {a["week"]: a["action"] for a in d["actions"]}
    base = {s.id: s.lead_time for s in cfg.suppliers}
    while not done:
        t, act = obs["week"], by.get(obs["week"])
        lead = {s["id"]: max(1, s["lead_time_weeks"]) for s in obs["suppliers"]}
        sup = {s["sku"]: s["id"] for s in obs["suppliers"]}          # one supplier per product in these shops
        sku = {s["id"]: s for s in obs["skus"]}
        n = len(env.sim.pos)
        obs, done, _ = env.step(act if isinstance(act, dict) else {})
        new = [p for p in env.sim.pos[n:] if not p.supplier.startswith("vendor:")]
        for k, s in sku.items():
            got = [p for p in new if p.sku == k]
            if t < 10:                       # weeks 0-9 pooled below through the early total
                rows.append([t, k, base[sup[k]], lead[sup[k]], sum(p.qty for p in got), 0, 0, 0, 0])
                continue
            h = s["sales_history"][-8:]
            rows.append([t, k, base[sup[k]], lead[sup[k]], sum(p.qty for p in got), sum(p.prepaid for p in got) / 100,
                         sum(h) / len(h), s["on_hand"], s["in_transit"]])
    assert abs(env.sim.cash / 100 - d["cash"]) < 0.01, path
    return [dict(zip(("week", "sku", "lead_cfg", "lead", "units", "prepaid", "d", "on_hand", "in_transit"), r),
                 engine=g.ENGINE_VERSION, tag=tag, arm=arm, firm=firm) for r in rows]


if __name__ == "__main__":
    if sys.argv[1] == "v04":
        assert g.ENGINE_VERSION == "0.4.0"
        files = [p for p in glob.glob(str(ROOT / "runs/claude_2026-12-20/claude-*/*_*.json"))]
    else:
        assert g.ENGINE_VERSION == "0.2.0"
        files = [p for p in glob.glob(str(ROOT / "runs/horizon/*/*_*.json")) if "@" not in Path(p).parent.name]
    with ProcessPoolExecutor(2) as ex:
        out = [r for rs in ex.map(replay, sorted(files), chunksize=8) for r in rs]
    (HERE / f"orders_{sys.argv[1]}.json").write_text(json.dumps(out))
    print(sys.argv[1], len(files), "episodes,", len(out), "rows")
