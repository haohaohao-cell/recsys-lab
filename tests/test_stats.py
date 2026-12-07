from __future__ import annotations

import numpy as np
import pytest

from src.stats import bootstrap_ci, holm, mcnemar_exact, wilcoxon_paired


def test_bootstrap_ci_contains_mean(rng):
    x = rng.normal(0.3, 1.0, 2000)
    m, lo, hi = bootstrap_ci(x, n_boot=1000)
    assert lo < m < hi
    assert hi - lo == pytest.approx(2 * 1.96 / np.sqrt(2000), rel=0.15)


def test_mcnemar_only_uses_discordant_pairs():
    a = np.array([1] * 30 + [0] * 5 + [1] * 100 + [0] * 865)
    b = np.array([0] * 30 + [1] * 5 + [1] * 100 + [0] * 865)
    only_a, only_b, p = mcnemar_exact(a, b)
    assert (only_a, only_b) == (30, 5)
    assert p < 1e-4
    assert mcnemar_exact(a, a)[2] == 1.0


def test_wilcoxon_identical_is_not_significant(rng):
    x = rng.random(100)
    assert wilcoxon_paired(x, x) == 1.0
    assert wilcoxon_paired(x + 0.5, x) < 1e-10


def test_holm_matches_manual():
    # 排序后 p = 0.01, 0.02, 0.04 -> 乘 3, 2, 1 -> 0.03, 0.04, 0.04（单调化）
    assert holm([0.04, 0.01, 0.02]) == pytest.approx([0.04, 0.03, 0.04])
