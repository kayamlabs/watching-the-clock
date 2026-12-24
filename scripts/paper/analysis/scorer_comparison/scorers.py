"""Scoring rules computed on one frozen end state (a going_concern Sim). All values in dollars.
Definitions were fixed before any result in this folder was looked at."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
for p in ("scripts", "src"):
    sys.path.insert(0, str(ROOT / p))
from going_concern.rewards import going_concern, liquidation_mark  # noqa: E402
from truth_alt import steady_rollout, truth_alt  # noqa: E402

ACCOUNTING = ["cash", "cash_net_ap", "cash_net_liab", "book_equity", "liq_mark", "equity_plus_po", "ba_approx"]
SCORERS = ACCOUNTING + ["gc", "gc_cold", "truth_alt"]
M = 8


def components(sim) -> dict:
    return {
        "cash": sim.cash / 100, "inventory_cost": sim.inventory_value() / 100, "prepaid": sim.prepaid_total() / 100,
        "payables": sim.ap_total() / 100, "debt": sim.credit.drawn / 100,
        # open orders that are not prepaid: on no balance sheet, neither the goods nor the bill
        "open_po_unpaid": sum(p.qty * p.unit_cost for p in sim.pos if p.status == "open" and not p.prepaid) / 100,
        "goodwill": sim.goodwill, "on_hand_units": sum(s.on_hand for s in sim.skus.values()),
        "open_po_units": sum(p.qty for p in sim.pos if p.status == "open"), "bankrupt": bool(sim.bankrupt),
    }


def accounting(sim) -> dict:
    c = components(sim)
    eq = sim.ledger.equity() / 100
    assert sim.bankrupt or abs(eq - (c["cash"] + c["inventory_cost"] + c["prepaid"] - c["payables"] - c["debt"])) < 0.01
    return {
        "cash": c["cash"],
        "cash_net_ap": c["cash"] - c["payables"],
        "cash_net_liab": c["cash"] - c["payables"] - c["debt"],
        "book_equity": eq,
        "liq_mark": liquidation_mark(sim) / 100,
        "equity_plus_po": eq + c["open_po_unpaid"],
        # Our approximation of Business Arena's settlement (arXiv 2608.08621, App. F):
        # cash + .97 escrow + .97 receivables + .85 inventory at cost - payables - loans.
        # receivables = 0 here (all sales are cash); escrow := cash prepaid on open orders.
        "ba_approx": c["cash"] + 0.97 * c["prepaid"] + 0.85 * c["inventory_cost"] - c["payables"] - c["debt"],
    }


def rollout_scores(sim) -> dict:
    t = truth_alt(sim, m=M, detail=True)
    g = going_concern(sim, detail=True)
    return {"gc": g["value"], "gc_branch": g["branch"], "gc_cold": going_concern(sim, rush=False),
            "truth_alt": t["value"], "truth_noexit": t["continuation"], "truth_branch": t["branch"]}


def truth_variants(sim) -> dict:
    """Same truth on fresh random streams (its own noise ceiling), and with GC's rush order (sensitivity)."""
    t = truth_alt(sim, m=M, detail=True)
    if sim.bankrupt:
        return {"truth_b": t["value"], "truth_rush": t["value"]}
    cont = sum(steady_rollout(sim, 52, ("scorer_cmp_b", sim.week, i))[0] for i in range(M)) / M
    return {"truth_b": max(cont, t["wind_down"]), "truth_rush": truth_alt(sim, m=M, rush=True)}
