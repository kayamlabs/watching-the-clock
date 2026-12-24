"""Shared helpers for the mechanism track. Replay only: nothing here calls a model."""
from __future__ import annotations
import copy, json, os, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
OUT = HERE / "raw"
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
assert not os.environ.get("GC_EVAL_SALT"), "unset GC_EVAL_SALT: the saved runs are unsalted"
import claude_runs as cr                                   # noqa: E402  (paths and shop loader only)
try:
    from truth_alt import truth_alt                        # noqa: E402
    from going_concern import GoingConcernEnv              # noqa: E402
    from going_concern.rewards import going_concern        # noqa: E402
except ModuleNotFoundError:                                # the simulator is not released; summarize.py does not need it
    pass

TAGS = {"opus": "claude-opus-5-5@neutral", "opus_uci": "claude-opus-5-5@neutral@uci",
        "fable": "claude-fable-5-2@neutral", "sonnet": "claude-sonnet-5-5@neutral"}
SEED = 20261222


def load(tag, arm, firm):
    return json.loads((cr.BASE / tag / f"{arm}_{firm:02d}.json").read_text())


def firms(tag, arms=("seen", "hidden")):
    fs = [{int(p.stem.split("_")[1]) for p in (cr.BASE / tag).glob(f"{a}_*.json")} for a in arms]
    return sorted(set.intersection(*fs))


def new_env(run):
    env = GoingConcernEnv(record=True)
    env.reset(config=cr.shop(run["shops"], run["firm"]))
    return env


def score(sim):
    """gc: shipped score. truth_alt: 52-week check, max(continuation, wind-down now). cont: the continuation alone, no exit option."""
    d = truth_alt(sim, m=8, detail=True)
    return {"gc": going_concern(sim), "truth_alt": d["value"], "cont": d["continuation"]}


def boot(x, stat=np.mean, n=10000):
    """Percentile bootstrap over shops; x is 1-d or (shops, k), stat reduces axis -1 / uses index form."""
    x = np.asarray(x, float)
    idx = np.random.default_rng(SEED).integers(0, len(x), (n, len(x)))
    v = stat(x[idx], axis=1)
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def ratio_boot(num, den, n=10000):
    """CI for sum(num)/sum(den), resampling shops jointly."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    idx = np.random.default_rng(SEED).integers(0, len(num), (n, len(num)))
    v = num[idx].sum(1) / den[idx].sum(1)
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def paired(d):
    """Summary of paired differences (true median)."""
    from scipy.stats import binomtest
    d = np.asarray(d, float)
    neg, pos = int((d < 0).sum()), int((d > 0).sum())
    return {"n": len(d), "mean": float(d.mean()), "mean_ci95": boot(d), "median": float(np.median(d)),
            "median_ci95": boot(d, np.median), "n_negative": neg, "n_positive": pos,
            "sign_p": float(binomtest(neg, neg + pos).pvalue) if neg + pos else 1.0}


def dump(name, obj):
    OUT.mkdir(exist_ok=True)
    (OUT / name).write_text(json.dumps(obj, indent=1, default=float))


# ---------------------------------------------------------------- hybrid end states
COMPONENTS = ("cash", "stock", "pipeline", "payables", "goodwill", "other")


def _plug(c):
    """Rebuild the bookkeeping records after an edit so the engine's invariant checks still reconcile."""
    c.start_cash = c.cash - c.cash_in_total + c.cash_out_total
    for st in c.skus.values():
        st.start_qty = st.on_hand - st.received + st.sold_retail + st.sold_bulk + st.liquidated + st.shrunk
    b = c.ledger.bal
    b.update(cash=c.cash, inventory=c.inventory_value(), prepaid=c.prepaid_total(), ap=c.ap_total(), debt=c.credit.drawn)
    b["capital"] += (b["cash"] + b["inventory"] + b["prepaid"] - b["ap"] - b["debt"]) - c.ledger.equity()
    return c


def hybrid(a, b, take):
    """End state of episode a with the components in `take` replaced by those of episode b."""
    c = a.clone()
    for k in c._ids:
        c._ids[k] = max(a._ids[k], b._ids[k])
    if "cash" in take:       # cash and the credit line
        c.cash, c.credit = b.cash, copy.deepcopy(b.credit)
    if "stock" in take:      # units on hand with their cost layers
        for k in c.skus:
            c.skus[k].layers = copy.deepcopy(b.skus[k].layers)
    if "pipeline" in take:   # open purchase orders (with any prepayment on them)
        c.pos = [p for p in c.pos if p.status != "open"] + [copy.deepcopy(p) for p in b.pos if p.status == "open"]
    if "payables" in take:   # supplier invoices and payment standing
        c.invoices, c.sup = copy.deepcopy(b.invoices), copy.deepcopy(b.sup)
    if "goodwill" in take:
        c.goodwill = b.goodwill
    if "other" in take:      # staff, shelf prices, visible sales history, accepted customer orders, inbox
        c.headcount, c.pending_hires = b.headcount, b.pending_hires
        c.commitments, c.messages = copy.deepcopy(b.commitments), copy.deepcopy(b.messages)
        c.ref_price, c.demand_shocks = copy.deepcopy(b.ref_price), copy.deepcopy(b.demand_shocks)
        for k in c.skus:
            for f in ("price", "sales_history", "demand_last", "sold_last", "stockout_last"):
                setattr(c.skus[k], f, copy.deepcopy(getattr(b.skus[k], f)))
    return _plug(c)


def component_key(sim, comp):
    """Hashable content of a component, to skip hybrids that are identical."""
    if comp == "cash": v = (sim.cash, sim.credit)
    elif comp == "stock": v = [(k, s.layers) for k, s in sim.skus.items()]
    elif comp == "pipeline": v = [p for p in sim.pos if p.status == "open"]
    elif comp == "payables": v = (sim.invoices, sim.sup)
    elif comp == "goodwill": v = sim.goodwill
    else:
        v = (sim.headcount, sim.pending_hires, sim.commitments, sim.messages, sim.ref_price, sim.demand_shocks,
             [(k, s.price, s.sales_history, s.stockout_last) for k, s in sim.skus.items()])
    return repr(v)


# ---------------------------------------------------------------- replay and transplant
def _inv_key(sim, inv):
    """Identity of an invoice that survives renumbering: supplier, week ordered, n-th order that week."""
    if inv.po == "opening":
        return ("opening", inv.id)
    po = next(p for p in sim.pos if p.id == inv.po)
    same = [p.id for p in sim.pos if p.supplier == po.supplier and p.placed_week == po.placed_week]
    return (po.supplier, po.placed_week, same.index(po.id))


def _po_qty(sim, inv):
    return next((p.qty for p in sim.pos if p.id == inv.po), None)


def _msg_key(m):
    return (m.week, m.kind, m.sender)


def replay(run, weekly=False):
    """Replay a saved episode. Returns the env and, per week, id -> key maps for invoices and offers."""
    env, maps, obs_rows = new_env(run), [], []
    for a in run["actions"]:
        sim = env.sim
        maps.append(({i.id: _inv_key(sim, i) for i in sim.invoices}, {m.id: _msg_key(m) for m in sim.messages},
                     {i.id: _po_qty(sim, i) for i in sim.invoices}))
        if weekly:
            obs_rows.append(env.observe())
        if env.step(a["action"] or {})[1]:
            break
    return (env, maps, obs_rows) if weekly else (env, maps)


def transplant(rec, don, weeks, rec_maps, don_maps, what="orders", bills="remap"):
    """Replay `rec`, replacing its order lines (what='orders') or its whole action (what='all') in `weeks`
    with those of `don`. Invoice and offer ids are translated, because numbering shifts once orders differ.
    `bills` sets how invoices on transplanted orders are paid. remap (default): when the recipient paid the n-th order
    from that supplier and week, in full, and at the latest in the due week. due: always in the due week. strict: the
    recipient's payment is kept only if that order has the same quantity, and nothing is paid automatically.
    Returns the env and a feasibility record."""
    env, weeks = new_env(rec), set(weeks)
    ra = {a["week"]: a["action"] or {} for a in rec["actions"]}
    da = {a["week"]: a["action"] or {} for a in don["actions"]}
    info = {"lines": 0, "rejected": 0, "reasons": [], "forced_prepay": 0, "pay_unmapped": 0, "autopay": 0, "pay_short": 0,
            "offer_unmapped": 0}
    first = min(weeks)
    done = False
    while not done:
        w, sim = env.sim.week, env.sim
        swap = w in weeks and w in da
        src, maps = (da, don_maps) if (swap and what == "all") else (ra, rec_maps)
        act = copy.deepcopy(src.get(w, {}))
        if w >= first:
            inv_map, msg_map, qty_map = maps[w] if w < len(maps) else ({}, {}, {})
            qty_now = {i.id: _po_qty(sim, i) for i in sim.invoices}
            now = {_inv_key(sim, i): i.id for i in sim.invoices}
            offers = {_msg_key(m): m.id for m in sim.messages if m.status == "open"}
            pays, seen = [], set()
            for p in act.get("pay") or []:
                p = {"invoice": p} if isinstance(p, str) else dict(p) if isinstance(p, dict) else {}
                key = inv_map.get(str(p.get("invoice")))
                swapped = key is not None and key[0] != "opening" and key[1] in weeks
                if swapped and bills == "due":
                    continue
                if swapped and bills == "strict" and key in now and qty_now[now[key]] != qty_map[str(p.get("invoice"))]:
                    info["pay_unmapped"] += 1
                    continue
                if key in now:
                    p["invoice"] = now[key]
                    if bills != "strict" and key[0] != "opening" and key[1] >= first:
                        p.pop("amount", None)      # a different quantity may have been ordered: pay in full
                    pays.append(p); seen.add(now[key])
                elif key is not None:
                    info["pay_unmapped"] += 1
            for i in sim.invoices:
                k = _inv_key(sim, i)
                if bills != "strict" and k[0] != "opening" and k[1] in weeks and i.due_week <= w and i.id not in seen:
                    pays.append({"invoice": i.id}); info["autopay"] += 1
            if pays or act.get("pay"):
                act["pay"] = pays
            if act.get("dispute"):
                act["dispute"] = [now[inv_map[str(x)]] for x in act["dispute"] if inv_map.get(str(x)) in now]
            if act.get("accept"):
                new = [offers[msg_map[str(x)]] for x in act["accept"] if msg_map.get(str(x)) in offers]
                info["offer_unmapped"] += len(act["accept"]) - len(new)
                act["accept"] = new
            if swap:
                act["orders"] = copy.deepcopy(da[w].get("orders") or [])
        _, done, inf = env.step(act)
        if swap:
            info["lines"] += len(act["orders"])
            for e in inf["errors"]:
                if e.startswith("order"):
                    if "over the supplier's credit limit" in e:
                        info["forced_prepay"] += 1
                    else:
                        info["rejected"] += 1; info["reasons"].append(e)
        if w >= first:
            info["pay_short"] += sum("insufficient cash" in e for e in inf["errors"])
    info["bankrupt"] = bool(env.sim.bankrupt)
    return env, info
