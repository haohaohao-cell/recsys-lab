"""共享 fixtures：一个可以手算的小数据集 + 仓库自带的精简真实数据。"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def toy_interactions() -> pd.DataFrame:
    """4 个用户 × 6 个物品，时间戳严格递增，便于断言切分结果。"""
    rows = []
    t = 0
    for u, items in {10: [1, 2, 3, 4, 5], 11: [2, 3, 4, 5, 6], 12: [1, 3, 5, 6, 2], 13: [6, 5, 4, 3, 2, 1]}.items():
        for i in items:
            t += 1
            rows.append((u, i, float(t)))
    return pd.DataFrame(rows, columns=["user_id", "item_id", "timestamp"])


@pytest.fixture(scope="session")
def demo_split():
    """仓库自带的 assets/demo（10 MB，7,175 用户）；缺失时跳过。"""
    from src.config import DEMO_DIR

    if not (DEMO_DIR / "interactions.parquet").exists():
        pytest.skip("assets/demo 不存在")
    from src.split import leave_last_out

    inter = pd.read_parquet(DEMO_DIR / "interactions.parquet")
    return leave_last_out(inter)


@pytest.fixture(scope="session")
def demo_seen(demo_split):
    seen: dict[int, set[int]] = {}
    both = pd.concat([demo_split.train[["u", "i"]], demo_split.val[["u", "i"]]])
    for u, i in zip(both["u"].to_numpy(), both["i"].to_numpy()):
        seen.setdefault(int(u), set()).add(int(i))
    return seen


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(0)
