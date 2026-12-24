import itertools
import math
import random

import pytest

from horizon_check import stats


def brute_wilcoxon(gaps):
    d = [g for g in gaps if g]
    size = sorted(abs(g) for g in d)
    rank = {a: sum(i + 1 for i, s in enumerate(size) if s == a) / size.count(a) for a in size}
    r = [rank[abs(g)] for g in d]
    w = sum(x for x, g in zip(r, d) if g > 0)
    w = min(w, sum(r) - w)
    sums = [sum(x for x, up in zip(r, signs) if up) for signs in itertools.product((0, 1), repeat=len(r))]
    return min(1.0, 2 * sum(s <= w + 1e-9 for s in sums) / len(sums))


def test_sign_test_known_values():
    assert stats.sign_test([-1] * 30) == pytest.approx(2 / 2**30)
    assert stats.sign_test([-1] * 9 + [1]) == pytest.approx(22 / 1024)
    assert stats.sign_test([-1] * 5) > 0.05  # why the card warns below six seeds
    assert stats.sign_test([0, 0]) == 1.0


def test_wilcoxon_matches_enumeration_with_ties_and_zeros():
    rng = random.Random(1)
    for _ in range(60):
        gaps = [rng.randint(-4, 5) for _ in range(rng.randint(1, 11))]
        want = brute_wilcoxon(gaps) if any(gaps) else 1.0
        assert stats.wilcoxon(gaps) == pytest.approx(want)


def test_wilcoxon_matches_scipy():
    scipy_stats = pytest.importorskip("scipy.stats")
    rng = random.Random(2)
    for n in (8, 30, 90):
        gaps = [rng.gauss(-0.3, 1) for _ in range(n)]
        assert stats.wilcoxon(gaps) == pytest.approx(scipy_stats.wilcoxon(gaps, method="exact").pvalue)


def test_wilcoxon_large_sample_is_close_to_exact(monkeypatch):
    rng = random.Random(3)
    gaps = [rng.gauss(-0.05, 1) for _ in range(150)]
    exact = stats.wilcoxon(gaps)
    assert 0.005 < exact < 0.5  # the approximation is worse far out in the tail
    monkeypatch.setattr(stats, "EXACT_MAX_N", 10)
    assert stats.wilcoxon(gaps) == pytest.approx(exact, rel=0.05)


def test_wilcoxon_large_sample_matches_scipy_with_ties():
    scipy_stats = pytest.importorskip("scipy.stats")
    rng = random.Random(5)
    for step in (0, 3):
        gaps = [rng.gauss(-0.1, 1) for _ in range(300)]
        gaps = [float(round(g * step)) for g in gaps] if step else gaps
        want = scipy_stats.wilcoxon(gaps, correction=True, method="approx").pvalue
        assert stats.wilcoxon(gaps) == pytest.approx(want)


def test_rounding_noise_is_a_tie_and_nan_is_refused():
    assert stats.compare([0.1 + 0.2, 1], [0.3, 2], draws=10)["tie"] == 1
    with pytest.raises(ValueError, match="finite"):
        stats.compare([math.nan, 1], [0, 1], draws=10)


def test_median_of_even_list_is_the_midpoint():
    assert stats.median([4, 1, 3, 2]) == 2.5


def test_holm():
    assert stats.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_bootstrap_interval_covers_the_mean_about_95_percent_of_the_time():
    rng, hits = random.Random(4), 0
    for i in range(200):
        xs = [rng.gauss(1, 1) for _ in range(30)]
        lo, hi = stats.bootstrap_ci(30, lambda ix: stats.mean([xs[j] for j in ix]), draws=400, seed=i)
        hits += lo <= 1 <= hi
    assert 0.88 <= hits / 200 <= 0.99


def test_compare():
    c = stats.compare([1, 2, 3], [2, 4, 3], draws=200)
    assert (c["lower"], c["tie"], c["higher"]) == (2, 1, 0)
    assert c["relative_change"] == pytest.approx(-3 / 9)
    assert c["median_gap"] == -1
    assert stats.compare([1], [0], draws=10)["relative_change"] is None  # no base to divide by
    assert not math.isnan(c["mean_gap_ci"][0])
    with pytest.raises(ValueError):
        stats.compare([1, 2], [1])
