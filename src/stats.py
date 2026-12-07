"""统计显著性：配对 bootstrap 置信区间 + 配对检验。

为什么必须做：
    7,154 个测试用户、HR@10 在 0.01 量级时，两个模型差 0.001 可能只是十几个用户的差别。
    所有模型在**同一批用户**上评估，所以用配对方法（逐用户做差）而不是独立样本检验，
    方差更小、结论更可靠。

    · bootstrap：对用户有放回重采样 B 次，取差值的 2.5% / 97.5% 分位作为 95% CI
    · HR（0/1 指标）：McNemar 精确检验 —— 只看「A 中 B 不中」与「B 中 A 不中」的用户数
    · NDCG（连续指标）：Wilcoxon 符号秩检验
    · 多重比较：Holm-Bonferroni 校正
"""
from __future__ import annotations

import numpy as np
from scipy import stats


def bootstrap_ci(x: np.ndarray, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float, float]:
    """均值及其 (1-alpha) 置信区间。x 为逐用户指标（或逐用户差值）。"""
    x = np.asarray(x, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    means = x[idx].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(x.mean()), float(lo), float(hi)


def mcnemar_exact(a: np.ndarray, b: np.ndarray) -> tuple[int, int, float]:
    """配对 0/1 结果的 McNemar 精确检验（双侧）。返回 (仅 a 命中数, 仅 b 命中数, p 值)。"""
    a, b = np.asarray(a).astype(bool), np.asarray(b).astype(bool)
    n01, n10 = int((a & ~b).sum()), int((~a & b).sum())
    n = n01 + n10
    if n == 0:
        return n01, n10, 1.0
    return n01, n10, float(stats.binomtest(min(n01, n10), n, 0.5).pvalue)


def wilcoxon_paired(a: np.ndarray, b: np.ndarray) -> float:
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    if not np.any(d != 0):
        return 1.0
    return float(stats.wilcoxon(d, zero_method="wilcox").pvalue)


def holm(pvals: list[float]) -> list[float]:
    """Holm-Bonferroni 校正后的 p 值（保持输入顺序）。"""
    p = np.asarray(pvals, dtype=np.float64)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(running, 1.0)
    return adj.tolist()
