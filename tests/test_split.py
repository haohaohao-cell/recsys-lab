from __future__ import annotations

import pandas as pd

from src.split import leave_last_out, random_holdout


def test_leave_last_out_is_strictly_temporal(toy_interactions):
    sp = leave_last_out(toy_interactions, min_interactions=5)
    assert len(sp.val) == len(sp.test) == sp.n_users == 4
    for u in range(sp.n_users):
        tr = sp.train[sp.train["u"] == u]["timestamp"]
        v = sp.val[sp.val["u"] == u]["timestamp"].item()
        t = sp.test[sp.test["u"] == u]["timestamp"].item()
        assert tr.max() < v < t, "训练集里不能出现 val/test 之后的交互"


def test_splits_partition_the_data(toy_interactions):
    for sp in (leave_last_out(toy_interactions), random_holdout(toy_interactions, seed=1)):
        all_ = pd.concat([sp.train, sp.val, sp.test])
        assert len(all_) == len(toy_interactions)
        assert not all_.duplicated(["u", "i"]).any()


def test_min_interactions_filter(toy_interactions):
    sp = leave_last_out(toy_interactions, min_interactions=6)
    assert sp.n_users == 1  # 只有用户 13 有 6 条
