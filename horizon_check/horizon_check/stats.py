"""Paired statistics in plain Python: counts, exact sign and Wilcoxon tests, percentile bootstrap, Holm."""
from __future__ import annotations

import math
import random
from typing import Callable, Sequence

EXACT_MAX_N = 200  # above this many non-zero pairs, Wilcoxon uses the normal approximation


def mean(xs: Sequence[float]) -> float:
    return math.fsum(xs) / len(xs)


def median(xs: Sequence[float]) -> float:
    """True median: the mean of the two middle values when n is even."""
    s, n = sorted(xs), len(xs)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


def counts(gaps: Sequence[float]) -> tuple[int, int, int]:
    """(lower, tie, higher)."""
    return sum(g < 0 for g in gaps), sum(g == 0 for g in gaps), sum(g > 0 for g in gaps)


def sign_test(gaps: Sequence[float]) -> float:
    """Exact two-sided sign test. Ties are dropped."""
    lower, _, higher = counts(gaps)
    n = lower + higher
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(lower, higher) + 1))
    return min(1.0, 2 * tail / 2**n)


def wilcoxon(gaps: Sequence[float]) -> float:
    """Two-sided Wilcoxon signed-rank test. Zeros are dropped and tied sizes share their mean rank.

    Exact (all 2^n sign patterns, counted by dynamic programming) up to EXACT_MAX_N non-zero pairs.
    """
    d = sorted((g for g in gaps if g != 0), key=abs)
    n = len(d)
    if n == 0:
        return 1.0
    ranks2 = [0] * n  # twice the rank, so that mean ranks stay whole numbers
    i = 0
    while i < n:
        j = i
        while j < n and abs(d[j]) == abs(d[i]):
            j += 1
        for k in range(i, j):
            ranks2[k] = i + 1 + j
        i = j
    w = sum(r for r, g in zip(ranks2, d) if g > 0)
    total = sum(ranks2)
    w = min(w, total - w)  # the null distribution is symmetric
    if n > EXACT_MAX_N:
        sd = math.sqrt(sum(r * r for r in ranks2)) / 2
        # continuity correction: half a rank, which is 1 in doubled ranks
        return min(1.0, math.erfc(max(0.0, total / 2 - w - 1) / sd / math.sqrt(2)))
    ways = [1] + [0] * total
    for r in ranks2:
        for s in range(total, r - 1, -1):
            ways[s] += ways[s - r]
    return min(1.0, 2 * sum(ways[: w + 1]) / 2**n)


def bootstrap_ci(n: int, stat: Callable[[list[int]], float], draws: int = 10_000, seed: int = 0,
                 level: float = 0.95) -> tuple[float, float]:
    """Percentile interval. `stat` maps a list of resampled pair indices to a number; nan draws are skipped."""
    rng = random.Random(seed)
    vals = sorted(v for v in (stat(rng.choices(range(n), k=n)) for _ in range(draws)) if not math.isnan(v))
    if not vals:
        return math.nan, math.nan

    def q(p: float) -> float:
        x = p * (len(vals) - 1)
        lo = int(x)
        hi = min(lo + 1, len(vals) - 1)
        return vals[lo] + (x - lo) * (vals[hi] - vals[lo])

    return q((1 - level) / 2), q((1 + level) / 2)


def holm(ps: Sequence[float]) -> list[float]:
    """Holm-adjusted p-values, in the order given."""
    out, running = [0.0] * len(ps), 0.0
    for k, i in enumerate(sorted(range(len(ps)), key=lambda i: ps[i])):
        running = max(running, min(1.0, (len(ps) - k) * ps[i]))
        out[i] = running
    return out


def compare(first: Sequence[float], second: Sequence[float], draws: int = 10_000, seed: int = 0) -> dict:
    """Paired comparison, first minus second. Both lists are in the same seed order."""
    if len(first) != len(second) or not first:
        raise ValueError("need two non-empty lists of equal length")
    if not all(map(math.isfinite, [*first, *second])):
        raise ValueError("every value must be a finite number (found nan or inf)")
    # differences that are only floating-point rounding count as ties
    gaps = [0.0 if math.isclose(a, b, rel_tol=1e-9) else a - b for a, b in zip(first, second)]
    n = len(gaps)
    lower, tie, higher = counts(gaps)

    def rel(ix: list[int]) -> float:
        base = math.fsum(second[i] for i in ix)
        return math.fsum(gaps[i] for i in ix) / base if base > 0 else math.nan

    positive = all(b >= 0 for b in second) and math.fsum(second) > 0
    ci = lambda f: list(bootstrap_ci(n, f, draws, seed))
    return {
        "n": n, "lower": lower, "tie": tie, "higher": higher,
        "mean_first": mean(first), "mean_second": mean(second),
        "mean_gap": mean(gaps), "mean_gap_ci": ci(lambda ix: mean([gaps[i] for i in ix])),
        "median_gap": median(gaps), "median_gap_ci": ci(lambda ix: median([gaps[i] for i in ix])),
        "relative_change": rel(list(range(n))) if positive else None,
        "relative_change_ci": ci(rel) if positive else None,
        "p_sign": sign_test(gaps), "p_wilcoxon": wilcoxon(gaps),
    }
