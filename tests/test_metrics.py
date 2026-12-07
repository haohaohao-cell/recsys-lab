from __future__ import annotations

import numpy as np
import pytest

from src.metrics import evaluate, summarize, topk_indices


def test_topk_is_stable_on_ties():
    scores = np.array([[1.0, 3.0, 3.0, 2.0, 3.0]])
    assert topk_indices(scores, 3)[0].tolist() == [1, 2, 4]  # 同分按下标升序


def _oracle(gt, n_items, pos=0):
    """把真值放在第 pos+1 名的打分函数。"""
    def fn(users):
        s = np.zeros((len(users), n_items), dtype=np.float32)
        for r, u in enumerate(users):
            s[r] = np.linspace(0.5, 0.0, n_items)  # 其余物品按下标递减
            s[r, gt[int(u)]] = 1.0 if pos == 0 else s[r, pos - 1] - 1e-6
        return s
    return fn


def test_oracle_hits_everything():
    gt = {0: 3, 1: 7, 2: 0}
    df = evaluate(_oracle(gt, 10), 3, gt, {}, 10, (10,), 2)
    s = summarize(df, (10,))
    assert s["HR@10"] == 1.0 and s["NDCG@10"] == 1.0 and s["MRR"] == 1.0


def test_ndcg_and_mrr_at_known_rank():
    # 真值物品 9 分数最低 -> 排第 10
    gt = {0: 9}
    df = evaluate(lambda u: np.linspace(1, 0, 10)[None, :].repeat(len(u), 0), 1, gt, {}, 10, (10, 20), 1)
    assert df.loc[0, "rank"] == 10
    assert df.loc[0, "ndcg@10"] == pytest.approx(1 / np.log2(11))
    assert df.loc[0, "mrr"] == pytest.approx(0.1)


def test_seen_items_are_masked():
    gt = {0: 5}
    seen = {0: {0, 1, 2}}  # 分数最高的三个被屏蔽，真值从第 6 名升到第 3 名
    df = evaluate(lambda u: np.linspace(1, 0, 10)[None, :].repeat(len(u), 0), 1, gt, seen, 10, (10,), 1)
    assert df.loc[0, "rank"] == 3
