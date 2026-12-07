"""在仓库自带的真实精简数据上做端到端自检（原 scripts/test_sanity.py 的 pytest 版）。"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.metrics import evaluate
from src.models.itemcf import ItemCF


def test_oracle_gets_perfect_score(demo_split, demo_seen):
    """作弊模型把答案放第 1 名：HR@10 必须恰好为 1，否则评估链路在丢答案。"""
    sp = demo_split
    gt = sp.user_gt()

    def oracle(users):
        out = np.zeros((len(users), sp.n_items), dtype=np.float32)
        out[np.arange(len(users)), [gt[int(u)] for u in users]] = 1.0
        return out

    df = evaluate(oracle, sp.n_users, gt, demo_seen, sp.n_items, (10,), 1024)
    assert df["hr@10"].mean() == 1.0


def test_ground_truth_never_masked(demo_split, demo_seen):
    gt = demo_split.user_gt()
    assert sum(1 for u, i in gt.items() if i in demo_seen.get(u, set())) == 0


def test_random_model_matches_theory(demo_split, demo_seen):
    """随机打分的 HR@10 应接近 10 / 候选数；明显偏高说明有泄漏。"""
    sp = demo_split
    gt = sp.user_gt()
    r = np.random.default_rng(0)
    df = evaluate(lambda u: r.random((len(u), sp.n_items)).astype(np.float32),
                  sp.n_users, gt, demo_seen, sp.n_items, (10,), 1024)
    cand = np.mean([sp.n_items - len(demo_seen.get(u, ())) for u in gt])
    theory = 10 / cand
    se = np.sqrt(theory * (1 - theory) / len(gt))
    assert abs(df["hr@10"].mean() - theory) < 4 * se


def test_temporal_split_has_no_future_in_train(demo_split):
    sp = demo_split
    last_train = sp.train.groupby("u")["timestamp"].max()
    val_t = sp.val.set_index("u")["timestamp"]
    test_t = sp.test.set_index("u")["timestamp"]
    assert (last_train <= val_t.loc[last_train.index]).all()
    assert (val_t <= test_t.loc[val_t.index]).all()


@pytest.mark.slow
def test_itemcf_beats_random(demo_split, demo_seen):
    sp = demo_split
    m = ItemCF(k_neighbors=200).fit(sp.train, sp.n_users, sp.n_items)
    m.set_history(pd.concat([sp.train, sp.val]))
    df = evaluate(m.score, sp.n_users, sp.user_gt(), demo_seen, sp.n_items, (10,), 1024)
    assert df["hr@10"].mean() > 5 * 10 / sp.n_items
