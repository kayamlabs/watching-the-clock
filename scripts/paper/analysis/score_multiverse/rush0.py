"""Check outside the preset grid, added after seeing the grid: a rush order at a 0% premium. If the warm-takeover gap is
only the premium paid on the stock the agent did not leave, it should vanish here. 16 rollouts per successor.
Reports 48 specs (exit option on, 10% discount) and all 288 specs at this premium (both exits, three discounts).
  PYTHONPATH=src:scripts paper/.venv/bin/python paper/analysis/score_multiverse/rush0.py
"""
import json, sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import rollouts as ro
from rollouts import CACHE, GOOD, HERE, HOR, SUCC, files, replay, rollout

ROLLS = range(16)


def one(p):
    _, sim = replay(p)
    return np.array([[[rollout(sim, s, 0.0, g == "frozen", ("mv", sim.week, i))[0] for i in ROLLS] for g in GOOD] for s in SUCC], np.float32)


if __name__ == "__main__":
    f = CACHE / "rush0.npz"
    if not f.exists():
        with ProcessPoolExecutor(2) as ex:
            X = np.stack(list(ex.map(one, files(), chunksize=4)))            # E s g M h f
        np.savez_compressed(f, X=X)
    X = np.load(f)["X"].astype(float)
    sys.argv = sys.argv[:1]
    import analyze as A
    # all 288 specs at a 0% premium: discount x exit option on top of successor x goodwill x weeks
    Q = np.stack([X[..., 0] / (1 + d) ** (X[..., 2] / 52) for d in A.DISC], -1).mean(3)       # E s g h d
    Q = np.concatenate([Q, Q[:, :4].mean(1, keepdims=True)], 1)
    V288 = np.stack([np.maximum(Q, A.wind.reshape(-1, 1, 1, 1, 1)), Q], -1).reshape(len(Q), -1)
    v = X[..., 0] / 1.10 ** (X[..., 2] / 52)                                 # 10% a year
    v = np.concatenate([v, v[:, :4].mean(1, keepdims=True)], 1)              # add the ensemble
    PR = np.moveaxis(v, 3, -1)                                               # E s g h M
    ref = np.moveaxis(A.PR[:, :, 1:, :, :, 1, :16], 2, 0)                    # rush20/50/100 on the same 16 rollouts
    w = A.wind.reshape(-1, 1, 1, 1)
    rng = np.random.default_rng(7)
    out = {}
    for c, (a, b) in A.con.items():
        bi = rng.integers(0, len(a), (4000, len(a)))
        out[c] = {}
        for nm, P in zip(("rush0", "rush20", "rush50", "rush100"), (PR, *ref)):
            V = np.maximum(P.mean(-1), w)
            G = V[a] - V[b]                                                  # n s g h
            m = np.median(G, 0)
            g = G[:, 5, 0, 1]                                                # GC 0.4 except the premium
            lo, hi = np.percentile(np.median(g[bi], 1), [2.5, 97.5])
            def shares(Z):                                                   # Z [n, specs]
                mz = np.median(Z, 0); q = np.percentile(np.median(Z[bi], 1), [2.5, 97.5], axis=0)
                return {"specs": Z.shape[1], "median": round(float(np.median(mz)), 1), "range": [round(float(mz.min()), 1), round(float(mz.max()), 1)],
                        "share_negative": round(float((mz < 0).mean()), 3), "share_positive": round(float((mz > 0).mean()), 3),
                        "share_ci_below_zero": round(float((q[1] < 0).mean()), 3), "share_ci_above_zero": round(float((q[0] > 0).mean()), 3)}
            out[c][nm] = {"GC04_with_this_premium": round(float(np.median(g)), 1), "ci": [round(float(lo), 1), round(float(hi), 1)],
                          "lower": int((g < -.005).sum()), "higher": int((g > .005).sum()),
                          "median_across_48_exit_on_10pct_specs": round(float(np.median(m)), 1),
                          "share_negative": round(float((m < 0).mean()), 3), "specs_48": shares(G.reshape(len(G), -1))}
            if nm == "rush0":
                out[c][nm]["specs_288"] = shares(V288[a] - V288[b])
    (HERE / "rush0.json").write_text(json.dumps(out, indent=1))
    for c, r in out.items():
        print(c, {k: list(v.values()) for k, v in r.items()})
