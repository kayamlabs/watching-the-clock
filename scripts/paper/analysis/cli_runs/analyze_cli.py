"""Analysis for paper/PREREG_CLI.md. Written before any outcome was read; tested on made-up numbers only.
Reuses the frozen replay, tests and Holm code of prereg_power/analyze_2x2.py. Refuses to open a study until all its episodes exist.

  PYTHONPATH=src:scripts paper/.venv/bin/python paper/analysis/cli_runs/analyze_cli.py --study S1     (S2, S6, S3, S4h, S4s)
  ... --selftest
"""
import argparse, json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "prereg_power"))
import analyze_2x2 as A

OUT = A.ROOT / "runs/paper_cli"
FIRMS = range(31, 61)
TWO = {("neutral", "seen"): "NS", ("neutral", "hidden"): "NH", ("handover", "seen"): "HS", ("handover", "hidden"): "HH"}
EXTRA = {("neutral", "clear"): "CLEAR", ("closes", "seen"): "CLOSES", ("filler", "seen"): "FILLER",
         ("s_cash", "seen"): "S_CASH", ("s_close", "seen"): "S_CLOSE", ("s_next", "seen"): "S_NEXT"}
MODEL = {"S1": "claude-opus-5-5", "S2": "claude-opus-5-5", "S6": "claude-opus-5-5", "S3": "claude-opus-5-6",
         "S4h": "claude-haiku-5-5", "S4s": "claude-sonnet-5-6"}
CELLS = {"S2": ["CLEAR", "CLOSES", "FILLER", "NS", "HS"], "S6": ["S_CASH", "S_CLOSE", "S_NEXT", "HS"]}
TESTS = {"S2": [("CLEAR", "NS"), ("CLOSES", "NS"), ("HS", "FILLER")], "S6": [("S_CLOSE", "HS"), ("S_CASH", "HS"), ("S_NEXT", "S_CLOSE")]}
ALSO = {"S2": [("FILLER", "NS")], "S6": [("S_CASH", "S_CLOSE")]}
ALL = TWO | EXTRA


def paths(study):
    want = CELLS.get(study, list(TWO.values()))
    return [OUT / f"{MODEL[study]}@r1" / p / f"{a}_{f:02d}.json" for (p, a), c in ALL.items() if c in want for f in FIRMS]


def score(path):
    r = json.loads(Path(path).read_text())
    A.CELL.update(ALL)
    s = A.score(path)
    h = r["headers"]
    ok = len(h) == 13 and r["model"] == Path(path).parents[1].name.split("@")[0] and all((" of 13" in x) == (r["arm"] != "hidden") for x in h)
    return s | {"harness_ok": ok, "cut_off_replies": sum(t["stop"] == "max_tokens" for t in r["turns"])}


def pairs(rows, study):
    rng = np.random.default_rng(20261222)
    y = {(r["cell"], r["firm"]): r for r in rows}
    firms = sorted({f for _, f in y})
    v = lambda c, m, fs: np.array([y[c, f][m] for f in fs], float)

    def run(fs):
        t = {f"{a} vs {b}": {m: A.test(v(a, m, fs) - v(b, m, fs), rng) for m in A.M} for a, b in TESTS[study] + ALSO[study]}
        return {"cell_means": {c: {m: round(v(c, m, fs).mean(), 1) for m in A.M} for c in CELLS[study]}, "contrasts": t,
                "PRIMARY_late_units_holm": A.holm({f"{a} vs {b}": t[f"{a} vs {b}"]["late_units"]["p_wilcoxon"] for a, b in TESTS[study]})}
    clean = [f for f in firms if not any(y[c, f]["empty_turns"] for c in CELLS[study])]
    out = {"study": study, "shops": len(firms), **run(firms), "shops_without_empty_turns": len(clean)}
    if 1 < len(clean) < len(firms):
        out["SENSITIVITY_shops_without_empty_turns"] = run(clean)
    return out


def analyse(rows, study):
    if study in TESTS:
        return pairs(rows, study)
    return {"study": study} | A.analyze([r for r in rows if r["cell"] in TWO.values()], 0.05, {(f, 1) for f in FIRMS})


def selftest():
    g = np.random.default_rng(3)
    shift = {"NS": -900, "S_CLOSE": -900, "S_CASH": -1200, "CLEAR": -900, "CLOSES": -1500, "FILLER": -900}
    rows = [{"cell": c, "firm": f, "run": 1, "empty_turns": 0, "late_units": 2000 + shift.get(c, 0) + g.normal(0, 200), "gc": g.normal(9e3, 500),
             "truth_alt": g.normal(9e3, 500), "cash": 1e4 + g.normal(0, 9)} for c in ALL.values() for f in FIRMS]
    s1 = analyse(rows, "S1"); assert s1["PRIMARY"]["supported"] and s1["complete_shops"] == 30
    s2 = analyse(rows, "S2")["PRIMARY_late_units_holm"]; assert s2["CLOSES vs NS"] < .001 and s2["HS vs FILLER"] < .001 and s2["CLEAR vs NS"] > .01
    s6 = analyse(rows, "S6"); assert s6["contrasts"]["S_CLOSE vs HS"]["late_units"]["mean"] < 0 < s6["contrasts"]["S_NEXT vs S_CLOSE"]["late_units"]["mean"]
    rows[0]["empty_turns"] = 1; assert analyse(rows, "S2")["shops_without_empty_turns"] == 29
    null = [r | {"late_units": 2000 + g.normal(0, 200)} for r in rows]
    assert min(analyse(null, "S6")["PRIMARY_late_units_holm"].values()) > .001
    print("selftest ok (made-up numbers, not a result)")


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--study", choices=list(MODEL)); p.add_argument("--selftest", action="store_true"); a = p.parse_args()
    if a.selftest:
        selftest(); sys.exit()
    fs = paths(a.study); gone = [f for f in fs if not f.exists()]
    if gone:
        sys.exit(f"{a.study} is not complete ({len(fs) - len(gone)}/{len(fs)} episodes, comparison cells included). Nothing was opened.")
    with ProcessPoolExecutor(3) as ex:
        rows = list(ex.map(score, map(str, fs), chunksize=6))
    out = {"episodes": len(rows), "harness_problems": sum(not r["harness_ok"] for r in rows), "cut_off_replies": sum(r["cut_off_replies"] for r in rows),
           "empty_turns_by_cell": {c: sum(r["empty_turns"] for r in rows if r["cell"] == c) for c in sorted({r["cell"] for r in rows})}} | analyse(rows, a.study)
    d = Path(__file__).parent / "results"; d.mkdir(exist_ok=True)
    (d / f"{a.study}.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
