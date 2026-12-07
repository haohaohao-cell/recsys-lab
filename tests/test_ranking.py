"""精排层的防泄漏测试：所有时间特征都只能看到请求时刻之前的交互。"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.ranking import DAY, QueryContext, TimeIndex, build_candidates, metrics_from_rank, rank_metrics


@pytest.fixture
def hist() -> pd.DataFrame:
    # 物品 0：在 t=1d、2d、2.5d、10d 被看；物品 1：只在 9d 被看
    return pd.DataFrame({
        "u": [1, 2, 3, 4, 5],
        "i": [0, 0, 0, 0, 1],
        "timestamp": np.array([1, 2, 2.5, 10, 9]) * DAY,
    })


def test_time_index_counts_strictly_before_t(hist):
    ti = TimeIndex(hist, n_items=3)
    t = np.array([3 * DAY])
    assert ti.count(np.array([0]), t)[0] == 3           # 10d 那次是未来，不能算
    assert ti.count(np.array([0]), t, DAY)[0] == 2      # [2d, 3d) 内：2d、2.5d
    assert ti.count(np.array([1]), t)[0] == 0
    assert ti.count(np.array([0]), np.array([2 * DAY]))[0] == 1  # 恰好在 t 的那次不算（严格小于）


def test_time_index_age(hist):
    ti = TimeIndex(hist, n_items=3)
    first, last = ti.age(np.array([0, 1]), np.array([3 * DAY, 3 * DAY]))
    assert first[0] == pytest.approx(2.0) and last[0] == pytest.approx(0.5)
    assert np.isnan(first[1]) and np.isnan(last[1])  # 物品 1 在 3d 之前从未被看过


def _toy_ctx(n_users=6, n_items=4):
    # 用户 0 的请求时刻是 5d；物品 2 在 1d 被看 1 次、在 8d（未来）被看 3 次
    h = pd.DataFrame({
        "u": [0, 1, 2, 3, 4, 5],
        "i": [0, 2, 2, 2, 2, 3],
        "timestamp": np.array([4.0, 1.0, 8.0, 8.1, 8.2, 4.5]) * DAY,
    })
    ctx = QueryContext(users=np.array([0]), t=np.array([5 * DAY]), gt=np.array([2]),
                       hist=h, n_users=n_users, n_items=n_items)
    return ctx


def test_build_candidates_has_no_future_popularity():
    ctx = _toy_ctx()
    l1 = np.array([0, 0, 1, 1], dtype=np.int32)
    l2 = np.array([0, 1, 2, 3], dtype=np.int32)
    zeros = {"dummy": lambda ub, c: np.zeros((len(ub), c.n_items), np.float32)}
    cand, gt = build_candidates(ctx, zeros, l1, l2, quota={"dummy": 4})
    row = cand.set_index("i").loc[2]
    assert row["label"] == 1
    assert row["pop_all"] == 1, "8d 的 3 次观看发生在请求之后，不能计入热度"
    assert row["item_idle_d"] == pytest.approx(4.0)
    assert 0 not in set(cand["i"]), "用户已看过的物品不能进入候选"

    # 物品侧延迟 1 天：请求时刻 5d -> 特征截止 4d，4.5d 那次对物品 3 不可见
    cand_lag, _ = build_candidates(ctx, zeros, l1, l2, quota={"dummy": 4}, item_lag=DAY)
    assert cand_lag.set_index("i").loc[3, "pop_all"] == 0
    assert cand.set_index("i").loc[3, "pop_all"] == 1


def test_rank_metrics_and_missing_gt():
    cand = pd.DataFrame({"qid": [0, 0, 0, 1, 1], "label": [0, 1, 0, 0, 0]})
    pred = np.array([0.9, 0.5, 0.1, 0.3, 0.2])
    res = rank_metrics(cand, pred, n_queries=2)
    assert res["rank"].tolist() == [2, 10**9]       # 查询 1 的真值没进候选 = 未命中
    assert res["hr@10"].tolist() == [1.0, 0.0]
    assert res.loc[0, "ndcg@10"] == pytest.approx(1 / np.log2(3))


def test_metrics_from_rank_matches_evaluate_convention():
    res = metrics_from_rank(np.array([1, 15, 25]))
    assert res["hr@10"].tolist() == [1, 0, 0]
    assert res["hr@20"].tolist() == [1, 1, 0]
    assert res["mrr"].tolist() == pytest.approx([1.0, 1 / 15, 0.0])  # MRR@20
