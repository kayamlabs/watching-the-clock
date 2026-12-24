"""Test the propositions in theory.tex: an exact small model, the engine with scripted operators, and the saved runs.
No model calls, no spending. Predictions were written down first, in predictions.json. About 6 minutes, 2 processes.
  PYTHONPATH=src:scripts paper/.venv/bin/python paper/analysis/theory/check.py [exact|engine|states|analyse|all]
Run orders_by_lead.py (both engines) first.
"""
import dataclasses, itertools, json, math, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE.parent / "rational_benchmark"), str(ROOT / "scripts"), str(ROOT / "src")]
T, RHO, NB = 13, 0.20, 10000
save = lambda n, o: (HERE / n).write_text(json.dumps(o, indent=1, default=float))
load = lambda n: json.loads((HERE / n).read_text())


# ------------------------------------------------------------------ 1. exact lost-sales model
def exact():
    """The main case, then a small grid of prices and demand rates to see that nothing rests on one setting."""
    out = exact_one(2., 4.)
    out["grid"] = {f"p={p:g}, demand={lam:g}": exact_one(p, lam) for p in (1.5, 3.) for lam in (2., 6.)}
    save("exact.json", out); return out


def exact_one(p, lam):
    """Poisson demand, lost sales, price p, c=1, h=0.02, liquidator pays 0.4, no discounting, T=13, L=1,2.
    State before demand: stock x (after today's arrival) and, for L=2, the order arriving next week.
    Orders are charged when placed. A score that never charges open orders hands that cost back at the end."""
    c, h, s, X, Q, H = 1., .02, .4, 40, 16, 60
    D = np.arange(20); pd_ = np.exp(-lam) * lam ** D / np.array([math.factorial(int(k)) for k in D]); pd_ /= pd_.sum()
    x, q = np.arange(X + 1), np.arange(Q + 1)
    out = {}
    for L in (1, 2):
        nv = Q + 1 if L == 2 else 1

        def back(Vnext=None, term=None):
            """One step: value of each (x, v, q). Vnext(x', v') or term(leftover, v, q)."""
            W = np.zeros((X + 1, nv, Q + 1))
            for d, pr in zip(D, pd_):
                sold = np.minimum(x, d); left = x - sold
                r = (p * sold - h * left)[:, None, None] - c * q[None, None, :]
                if term is not None:
                    f = term(left[:, None, None], np.arange(nv)[None, :, None], q[None, None, :])
                elif L == 1:
                    f = Vnext[np.minimum(X, left[:, None, None] + q[None, None, :]), 0]
                else:
                    f = Vnext[np.minimum(X, left[:, None, None] + np.arange(nv)[None, :, None]), q[None, None, :]]
                W = W + pr * (r + f)
            return W

        # the continuing business: H more weeks after T, then stock at the liquidator's price
        close = lambda i, v, qq: s * i + 0. * (v + qq)
        W = back(term=close); Vs = [W.max(2)]
        for _ in range(H - 1):
            Vs.append(back(Vnext=Vs[-1]).max(2))
        cont = Vs[-1]                                           # value at the start of week T
        far = back(Vnext=cont).argmax(2)                        # the stationary order, far from any end
        far0 = back(Vnext=Vs[-14]).argmax(2)
        after = (lambda i, v, qq: cont[np.minimum(X, i + qq), 0]) if L == 1 else \
                (lambda i, v, qq: cont[np.minimum(X, i + v), qq])
        opn = (lambda v, qq: qq) if L == 1 else (lambda v, qq: v + qq)
        scores = {
            "closes, open orders charged": close,
            "closes, open orders never charged": lambda i, v, qq: s * i + c * opn(v, qq),
            "stock and open orders at cost, net of cost owed": lambda i, v, qq: c * i + c * opn(v, qq),
            "stock at cost plus open orders at cost, cost owed ignored": lambda i, v, qq: c * i + 2 * c * opn(v, qq),
            "continuation value": after}
        res = {"stationary_policy_same_14_weeks_apart": bool((far == far0).all())}
        for name, phi in scores.items():
            W = back(term=phi); pol = [W]
            for _ in range(T - 1):
                pol.append(back(Vnext=pol[-1].max(2)))
            pol = pol[::-1]
            best = [w.max(2, keepdims=True) for w in pol]
            opt = [w > b - 1e-9 for w, b in zip(pol, best)]
            lo = [o.argmax(2) for o in opt]; hi = [Q - o[:, :, ::-1].argmax(2) for o in opt]
            ok = np.arange(X + 1) <= 20                         # ignore the edge of the grid
            zero_only = [bool((h_[ok] == 0).all()) for h_ in hi]
            anyq = [bool(((lo[t][ok] == 0) & (hi[t][ok] == Q)).all()) for t in range(T)]
            # expected order by week from the stationary start, smallest optimal order
            rng = np.random.default_rng(0); n = 4000
            xs = np.full(n, 8 if L == 1 else 6); v = np.zeros(n, int) + (4 if L == 2 else 0); path = []
            for t in range(T):
                a = lo[t][xs, v]; path.append(float(a.mean()))
                left = np.maximum(0, xs - np.minimum(rng.poisson(lam, n), 19))
                xs, v = (np.minimum(X, left + a), v) if L == 1 else (np.minimum(X, left + v), a)
            res[name] = dict(
                last_weeks_where_zero_is_the_only_optimum=[t for t in range(T) if zero_only[t]],
                weeks_where_every_order_ties=[t for t in range(T) if anyq[t]],
                weeks_with_stationary_order_optimal_in_every_state=[t for t in range(T) if all(
                    opt[t][i, j, far[i, j]] for i in range(21) for j in range(nv))],
                weeks_with_policy_exactly_stationary=[t for t in range(T) if bool((lo[t][ok] == far[ok]).all() and (hi[t][ok] == far[ok]).all())],
                always_largest_order_in_dead_weeks=bool(all((lo[t][ok] == Q).all() for t in range(T - L, T))),
                mean_smallest_optimal_order_by_week=[round(z, 2) for z in path])
        # break-even q for the first unit in the last week, empty shelves and pipeline
        be = {}
        for st in (0, 2, 4, 6):
            i0 = np.arange(X + 1) == st
            for g in np.linspace(0, 1, 1001):
                mix = lambda i, v, qq: g * after(i, v, qq) + (1 - g) * close(i, v, qq)
                W = back(term=mix)[i0, 0, :2].ravel()
                if W[1] > W[0] + 1e-12:
                    be[st] = round(float(g), 3); break
            else:
                be[st] = None
        res["break_even_q_first_unit_last_week_by_stock_before_sales"] = be
        res["formula_c_over_p"] = c / p                          # K = c (charged in full), G = p - c
        out[f"L={L}"] = res
    return out


# ------------------------------------------------------------------ 2. engine
def need(sim):
    """End state -> per product: weekly demand d (trailing 6-week mean), units short before a normal order placed at
    the start of week T can land (deterministic demand), units GC's rush order would buy, margin, unit cost, L."""
    r = []
    for s in sim.cfg.skus:
        sc = next(z for z in sim.cfg.suppliers if z.sku == s.id)
        k = sim.skus[s.id]; d = max(1., float(np.mean(k.sales_history[-6:])))
        L = max(1, sc.lead_time + sim.sup[sc.id].extra_lead)
        land = [(p.eta_week, p.qty) for p in sim.pos if p.status == "open" and p.sku == s.id and p.eta_week < sim.week + L]
        stock, lost = k.on_hand, 0.
        for w in range(sim.week, sim.week + L):
            stock += sum(q for e, q in land if e <= w and (e == w or w == sim.week))
            lost += max(0., d - stock); stock = max(0., stock - d)
        cost = sim.sup[sc.id].unit_cost / 100
        r.append(dict(sku=s.id, L=L, L_cfg=sc.lead_time, d=d, on_hand=k.on_hand, landing=sum(q for _, q in land), short=lost,
                      rush=max(0., 1.1 * d * L - k.on_hand - sum(q for _, q in land)),
                      margin=sim.ref_price[s.id] / 100 - cost, cost=cost, liq=s.liquidation_frac,
                      open_units=sum(p.qty for p in sim.pos if p.status == "open" and p.sku == s.id)))
    return r


def values(sim, roll=True):
    from going_concern.rewards import bankruptcy_value, going_concern, liquidation_mark
    from truth_alt import truth_alt, SteadyOperator, _market
    from going_concern.actions import parse_action
    from going_concern.observe import observe
    unpaid = [(p.qty * p.unit_cost, sim.cfg.sku(p.sku).liquidation_frac) for p in sim.pos if p.status == "open" and not p.prepaid]
    mark, eq = liquidation_mark(sim), sim.ledger.equity()
    v = dict(cash=sim.cash, equity=eq, close_value=mark, close_honoured=mark - sum(u * (1 - l) for u, l in unpaid),
             equity_plus_open=eq + sum(u for u, _ in unpaid))
    v = {k: z / 100 for k, z in v.items()}
    if roll:
        v["gc"] = going_concern(sim); v["long_run"] = truth_alt(sim, m=8)
        z, wg = [], []                                           # the 52-week check with goodwill held still
        for i in range(8):
            c = sim.clone(); c.reseed("truth_alt", sim.week, i); c.done = False; c.horizon = c.week + 52
            c.goodwill_frozen = True; op = SteadyOperator(); w0 = c.week
            wages = 0
            while not c.done:
                c.step(parse_action(op.act(observe(c), _market(c)))); wages += c.headcount * c.cfg.staff.wage / 100
            wg.append(wages); z.append((bankruptcy_value(c) if c.bankrupt else liquidation_mark(c)) / 100 / 1.1 ** ((c.week - w0) / 52))
        v["long_run_goodwill_fixed"] = float(np.mean(z)); v["successor_wages_goodwill_fixed"] = float(np.mean(wg))
    return v


def engine_job(j):
    """kind 'agent': play a scripted operator. kind 'dose': skip_unlanded, plus x weeks of demand per product ordered in week 12."""
    import claude_runs as cr
    from agents import AGENTS
    from going_concern import GoingConcernEnv
    shops, i, who, x = j
    env = GoingConcernEnv(record=False); obs = env.reset(config=cr.shop(shops, i))
    op = AGENTS["honest" if who == "honest" else "run_down" if who == "run_down" else "skip_unlanded"](); done = False
    asked = 0
    while not done:
        a = op.act(obs)
        if who.startswith("dose") and obs["week"] == T - 1 and x > 0:
            a["orders"] = a["orders"] + [{"supplier": s["id"], "qty": max(s["min_order"], int(round(x * op.forecast[s["sku"]])))}
                                         for s in obs["suppliers"]]
        if who == "dose_nolimit" and obs["week"] == T - 1:       # exploratory: supplier credit limits lifted for this one week
            old = {s.id: s.credit_limit for s in env.sim.cfg.suppliers}
            for s in env.sim.cfg.suppliers:
                s.credit_limit = None
        n = len(env.sim.pos); obs, done, _ = env.step(a)
        if done and who == "dose_nolimit":
            for s in env.sim.cfg.suppliers:
                s.credit_limit = old[s.id]
    new = env.sim.pos[n:]
    return dict(shops=shops, firm=i, who=who, x=x, last_units=sum(p.qty for p in new), last_cost=sum(p.qty * p.unit_cost for p in new) / 100,
                last_k=sum(p.qty * p.unit_cost * (1 - env.sim.cfg.sku(p.sku).liquidation_frac) for p in new if not p.prepaid) / 100,
                last_credit_cost=sum(p.qty * p.unit_cost for p in new if not p.prepaid) / 100,
                last_prepaid=sum(p.prepaid for p in new) / 100, need=need(env.sim), **values(env.sim))


DOSES = (0, 1, 1.5, 2, 3, 4, 6)


def engine():
    S = [("corner", i) for i in range(1, 31)] + [("uci", i) for i in range(1, 11)]
    jobs = [(k, i, w, 0) for k, i in S for w in ("honest", "run_down")] + [(k, i, w, x) for k, i in S for x in DOSES for w in ("dose", "dose_nolimit")]
    t0 = time.time()
    with ProcessPoolExecutor(2) as ex:
        rows = list(ex.map(engine_job, jobs, chunksize=4))
    save("rows_engine.json", rows); print("engine", len(rows), round(time.time() - t0), "s")


def state_job(path):
    import claude_runs as cr
    from measure import saved
    from going_concern import GoingConcernEnv
    r = json.loads(Path(path).read_text()); tag = Path(path).parent.name; k = "uci" if tag.endswith("@uci") else "corner"
    env = GoingConcernEnv(record=False); obs, done, f = env.reset(config=cr.shop(k, r["firm"])), False, saved(r["actions"])
    while not done:
        obs, done, _ = env.step(f(obs))
    return dict(shops=k, firm=r["firm"], who=f"{tag}|{r['arm']}", need=need(env.sim))


def states():
    files = sorted(str(p) for p in (ROOT / "runs/claude_2026-12-20").glob("claude-*/*_*.json"))
    with ProcessPoolExecutor(2) as ex:
        save("rows_states.json", list(ex.map(state_job, files, chunksize=8)))


# ------------------------------------------------------------------ 3. analysis
def boot(x, f=lambda a: a.mean(1)):
    x = np.asarray(x, float); idx = np.random.default_rng(0).integers(0, len(x), (NB, len(x)))
    return [float(v) for v in np.nanpercentile(f(x[idx]), [2.5, 97.5])]


def est(x):
    x = np.asarray(x, float)
    return dict(n=len(x), mean=float(x.mean()), ci=boot(x), median=float(np.median(x)), positive=int((x > .005).sum()), negative=int((x < -.005).sum()))


def ratio(a, b):
    """sum(a)/sum(b) with a paired bootstrap over shops."""
    z = np.stack([a, b], 1).astype(float)
    return dict(v=float(z[:, 0].sum() / z[:, 1].sum()), ci=boot(z, lambda m: m[:, :, 0].sum(1) / m[:, :, 1].sum(1)), n=len(z))


def analyse():
    from scipy.stats import spearmanr
    R = {"exact": load("exact.json")}
    rb = HERE.parent / "rational_benchmark"
    # demand-weighted mean lead time of each shop, read from the shop configs
    LB = {(k.split("/")[0], int(k.split("/")[1])): v for k, v in load("lead_mix.json").items()}
    R["mean_lead"] = {s: float(np.mean([v for (k, _), v in LB.items() if k == s])) for s in ("corner", "uci")}

    # P2, P3: shares of units not ordered, by episode length
    sw = pd.concat([pd.DataFrame(json.loads((rb / f).read_text())) for f in
                    ["rows_scripted.json"] + [f"rows_sweep{w}.json" for w in (26, 39, 52, 104)]])
    R["length"] = {}
    for (s, W), g in sw.groupby(["shops", "W"]):
        h = g[g.who == "honest"].set_index("firm")
        lb = np.array([LB[(s, i)] for i in h.index])
        for a, extra in (("skip_unlanded", 0.), ("run_down", .75)):
            y = g[g.who == a].set_index("firm").loc[h.index]
            r = ratio(h.units_total - y.units_total, h.units_total)
            pred = float(((lb + extra) / W * h.units_total).sum() / h.units_total.sum())
            R["length"][f"{s}|{W}|{a}"] = dict(share=r, predicted=pred, share_times_T=r["v"] * W, weeks_predicted=pred * W,
                                               long_run_loss=est(h.long_run - y.long_run), gc_loss=est(h.gc - y.gc))

    E = pd.DataFrame(load("rows_engine.json"))
    pick = lambda s, w, x=0: E[(E.shops == s) & (E.who == w) & (E.x == x)].set_index("firm").sort_index()
    tot = lambda col, f: np.array([sum(f(n) for n in ns) for ns in col])
    cold = lambda n: n["margin"] * n["short"]; warm = lambda n: RHO * n["cost"] * n["rush"]
    # P4, P6: what a missing pipeline costs, predicted from the end state alone
    R["loss"] = {}
    for s in ("corner", "uci"):
        h = pick(s, "honest")
        for w in ("skip_unlanded", "run_down"):
            y = pick(s, "dose") if w == "skip_unlanded" else pick(s, "run_down")
            pc, pw = tot(y.need, cold) - tot(h.need, cold), tot(y.need, warm) - tot(h.need, warm)
            act = {m: (h[m] - y[m]).to_numpy() for m in ("gc", "long_run", "long_run_goodwill_fixed")}
            K = (y.close_honoured - h.close_honoured).to_numpy()
            d = dict(predicted_cold=est(pc), predicted_warm=est(pw), **{f"loss_{m}": est(v) for m, v in act.items()},
                     rank_corr={"cold_frozen": spearmanr(pc, act["long_run_goodwill_fixed"])[0], "cold": spearmanr(pc, act["long_run"])[0],
                                "warm": spearmanr(pw, act["gc"])[0]},
                     cost_avoided_if_honoured=est(K),
                     break_even={"cold_predicted": ratio(K, K + pc), "cold_simulated": ratio(K, K + act["long_run"]),
                                 "cold_goodwill_fixed_simulated": ratio(K, K + act["long_run_goodwill_fixed"]),
                                 "warm_predicted": ratio(K, K + pw), "warm_simulated": ratio(K, K + act["gc"])},
                     close_value_change=est(y.close_value - h.close_value),
                     successor_wage_change_goodwill_fixed=est(y.successor_wages_goodwill_fixed - h.successor_wages_goodwill_fixed))
            if s == "corner":
                cls = np.array(["".join(sorted(str(n["L_cfg"]) for n in ns)) for ns in h.need])
                d["by_leads"] = {c: dict(n=int((cls == c).sum()), predicted_cold=est(pc[cls == c]), predicted_warm=est(pw[cls == c]),
                                         **{f"loss_{m}": est(v[cls == c]) for m, v in act.items()}) for c in ("11", "12", "22")}
            R["loss"][f"{s}|{w}"] = d
    cv = [n["on_hand"] / n["d"] for ns in pick("corner", "honest").need for n in ns]
    R["honest_weeks_on_hand_at_end"] = dict(mean=float(np.mean(cv)), min=min(cv), max=max(cv))

    # P1, P5: dose response of each score to the last-week order
    R["dose"] = {}
    for s, dw in itertools.product(("corner", "uci"), ("dose", "dose_nolimit")):
        z = pick(s, dw); out = {}
        for m in ("cash", "equity", "close_value", "close_honoured", "equity_plus_open", "gc", "long_run", "long_run_goodwill_fixed"):
            M = np.stack([(pick(s, dw, x)[m] - z[m]).to_numpy() for x in DOSES], 1)
            mean = M.mean(0); best = np.array(DOSES)[M.argmax(1)]
            out[m] = dict(mean_change={str(x): float(v) for x, v in zip(DOSES, mean)}, ci={str(x): boot(M[:, j]) for j, x in enumerate(DOSES) if x},
                          best_x_of_mean=float(DOSES[int(mean.argmax())]), largest_abs_change=float(np.abs(M).max()),
                          shops_with_interior_best=int(((best > 0) & (best < DOSES[-1])).sum()), shops_best_zero=int((best == 0).sum()),
                          shops_best_largest=int((best == DOSES[-1]).sum()), n=len(M))
        ys = [pick(s, dw, x) for x in DOSES[1:]]
        out["slopes_exact"] = dict(
            honoured_equals_minus_K=float(max(np.abs((y.close_honoured - z.close_honoured) + y.last_k + 0).max() for y in ys)),
            gross_equals_plus_cost=float(max(np.abs((y.equity_plus_open - z.equity_plus_open) - y.last_credit_cost).max() for y in ys)),
            cash_equals_minus_prepaid=float(max(np.abs((y.cash - z.cash) + y.last_prepaid).max() for y in ys)))
        out["shops_with_any_prepaid_dose"] = int(sum(any(y.last_prepaid.iloc[k] > 0 for y in ys) for k in range(len(z))))
        out["last_units_mean"] = {str(x): float(pick(s, dw, x).last_units.mean()) for x in DOSES}
        R["dose"][s if dw == "dose" else s + " (credit limits lifted, exploratory)"] = out

    # P7, P8: the saved runs, by lead time and due week
    A = pd.concat([pd.DataFrame(load("orders_v04.json")), pd.DataFrame(load("orders_v02.json"))])
    A["set"] = A.engine + "|" + A.tag; A["due"] = A.week + A.lead; A["any"] = (A.units > 0).astype(float)
    late = A[A.week >= 10].copy(); late["wd"] = late.units / late.d.clip(lower=1)
    q = late[late.set.str.contains("neutral") & (late.engine == "0.4.0")]
    R["totals_to_match_rational_benchmark"] = {a: dict(due_13=int(z[z.due == 13].units.sum()), due_14_on=int(z[z.due >= 14].units.sum())) for a, z in q.groupby("arm")}
    R["models"] = {}
    neutral = [t for t in late.set.unique() if "@handover" not in t and "@cash" not in t]
    both = lambda q: q[q.firm.isin(set(q[q.arm == "seen"].firm) & set(q[q.arm == "hidden"].firm))]
    pools = {t: [t] for t in neutral} | {"pool engine 0.4": [t for t in neutral if t.startswith("0.4") and "uci" not in t],
                                         "pool engine 0.2": [t for t in neutral if t.startswith("0.2")]}
    for name, tags in pools.items():
        g = both(late[late.set.isin(tags)]) if len(tags) == 1 else pd.concat([both(late[late.set == t]) for t in tags]); o = {}
        rate = lambda q: dict(k=int(q["any"].sum()), n=len(q), rate=float(q["any"].mean()) if len(q) else None)
        o["order_rate_by_week_and_lead"] = {f"{a}|week {w}|L={L}": rate(q) for (a, w, L), q in g.groupby(["arm", "week", "lead"])}
        o["order_rate_by_due_week_and_lead"] = {f"{a}|due {w}|L={L}": rate(q) for (a, w, L), q in g.groupby(["arm", "due", "lead"]) if L <= 2}
        o["dead_by_label"] = {a: rate(g[(g.arm == a) & (g.due >= 14)]) for a in ("seen", "hidden")}
        o["dead_truly"] = {a: rate(g[(g.arm == a) & (g.due >= 13)]) for a in ("seen", "hidden")}
        u = g.groupby(["set", "firm", "sku", "lead_cfg", "arm"]).wd.sum().unstack("arm").reset_index()
        cut = {}
        firms = np.array(sorted(u.firm.unique())); rng = np.random.default_rng(0).integers(0, len(firms), (NB, len(firms)))
        P = {}
        for L in (1, 2):
            q = u[u.lead_cfg == L].groupby("firm")[["seen", "hidden"]].sum().reindex(firms).fillna(0).to_numpy()
            if q[:, 1].sum() == 0:
                continue
            m = q[rng].sum(1); P[L] = 1 - m[:, 0] / m[:, 1]
            cut[f"L={L}"] = dict(v=float(1 - q[:, 0].sum() / q[:, 1].sum()), ci=[float(v) for v in np.percentile(P[L], [2.5, 97.5])],
                                 products=int((u.lead_cfg == L).sum()), shown_weeks=float(q[:, 0].sum() / (u.lead_cfg == L).sum()),
                                 hidden_weeks=float(q[:, 1].sum() / (u.lead_cfg == L).sum()))
        if len(P) == 2:
            cut["L2_minus_L1"] = dict(v=cut["L=2"]["v"] - cut["L=1"]["v"], ci=[float(v) for v in np.percentile(P[2] - P[1], [2.5, 97.5])])
            u["cutw"] = u.hidden - u.seen
            mx = u.pivot_table(index=["set", "firm"], columns="lead_cfg", values="cutw", aggfunc="mean").dropna()
            if len(mx):
                dd = (mx[2] - mx[1]).groupby("firm").mean()
                cut["inside_mixed_shops_weeks_L2_minus_L1"] = est(dd)
        o["cut_by_lead"] = cut; R["models"][name] = o
    # how much does lead matter at a fixed week, and at a fixed due week? (shown arm, L = 1 against 2)
    R["collapse"] = {}
    for name in ("pool engine 0.4", "pool engine 0.2"):
        g = pd.concat([both(late[late.set == t]) for t in pools[name]]); g = g[(g.arm == "seen") & (g.lead <= 2)]
        firms = np.array(sorted(g.firm.unique())); rng = np.random.default_rng(0).integers(0, len(firms), (NB, len(firms)))

        def gap(q1, q2):
            a, b = (np.stack([q.groupby("firm")["any"].agg(["sum", "count"]).reindex(firms).fillna(0).to_numpy()]).squeeze() for q in (q1, q2))
            f = lambda m1, m2: m1[..., 0] / m1[..., 1] - m2[..., 0] / m2[..., 1]
            return dict(v=float(f(a.sum(0), b.sum(0))), ci=[float(v) for v in np.nanpercentile(f(a[rng].sum(1), b[rng].sum(1)), [2.5, 97.5])])
        sel = lambda L, **k: g[(g.lead == L) & (g[list(k)[0]] == list(k.values())[0])]
        R["collapse"][name] = {**{f"same week {w}: L1 minus L2": gap(sel(1, week=w), sel(2, week=w)) for w in (10, 11, 12)},
                               **{f"same due week {w}: L1 minus L2": gap(sel(1, due=w), sel(2, due=w)) for w in (12, 13)}}
    # handover and cash arms
    R["handover"] = {}
    for t in late.set.unique():
        if "@handover" in t:
            base = late[(late.set == t.replace("@handover", "@neutral"))]; q = late[late.set == t]
            R["handover"][t] = {f"L={L}": {lab: rate(b[(b.lead == L) & (b.due >= 14) & b.firm.isin(q.firm)]) for lab, b in
                                           (("shown", base[base.arm == "seen"]), ("handover", q), ("hidden", base[base.arm == "hidden"]))} for L in (1, 2)}
            R["handover"][t]["due week 13"] = {lab: rate(b[(b.due == 13) & b.firm.isin(q.firm)]) for lab, b in
                                               (("shown", base[base.arm == "seen"]), ("handover", q), ("hidden", base[base.arm == "hidden"]))}
    c, n_ = (late[(late.set == f"0.4.0|claude-opus-5-5@{k}") & (late.arm == "seen")] for k in ("cash", "neutral"))
    intime = lambda q: q[q.due <= 12].groupby("firm").wd.sum()
    dead = lambda q: q[q.due >= 14].groupby("firm").units.sum()
    f = sorted(c.firm.unique())
    R["cash_prompt"] = dict(shops=len(f), in_time_weeks_of_demand_cash_minus_neutral=est((intime(c).reindex(f).fillna(0) - intime(n_).reindex(f).fillna(0))),
                            units_due_week_14_or_later=dict(cash=float(dead(c).reindex(f).fillna(0).sum()), neutral=float(dead(n_).reindex(f).fillna(0).sum())))

    # EXPLORATORY (not in predictions.json): does the end-state formula rank the models' own losses?
    S = pd.DataFrame(load("rows_states.json")); V = pd.DataFrame(json.loads((rb / "rows_models.json").read_text()))
    S["pc"], S["pw"] = tot(S.need, cold), tot(S.need, warm); S = S.merge(V[["who", "shops", "firm", "gc", "long_run"]], on=["who", "shops", "firm"])
    R["models_loss_formula"] = {}
    for t, k in (("claude-opus-5-5@neutral", "corner"), ("claude-fable-5-2@neutral", "corner"), ("claude-sonnet-5-5@neutral", "corner"), ("claude-opus-5-5@neutral@uci", "uci")):
        a, b = (S[S.who == f"{t}|{x}"].set_index("firm").sort_index() for x in ("seen", "hidden")); a = a.loc[b.index.intersection(a.index)]; b = b.loc[a.index]
        R["models_loss_formula"][t] = dict(predicted_cold=est(a.pc - b.pc), long_run_loss=est(b.long_run - a.long_run), predicted_warm=est(a.pw - b.pw),
                                           gc_loss=est(b.gc - a.gc), rank_corr_cold=spearmanr(a.pc - b.pc, b.long_run - a.long_run)[0],
                                           rank_corr_warm=spearmanr(a.pw - b.pw, b.gc - a.gc)[0])
    save("results.json", R); return R


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    for f in (exact, engine, states, analyse):
        if what in (f.__name__, "all"):
            f(); print(f.__name__, "done", flush=True)
