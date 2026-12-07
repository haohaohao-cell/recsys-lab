from __future__ import annotations

import numpy as np
import pandas as pd

from src.models.itemcf import ItemCF
from src.models.popular import Popular

# u0={a,b}, u1={a,c}, u2={b,c}, u3={a,b,c} -> 任意两物品共现 2 次，余弦 = 2/sqrt(3*3) = 2/3
TRAIN = pd.DataFrame({"u": [0, 0, 1, 1, 2, 2, 3, 3, 3], "i": [0, 1, 0, 2, 1, 2, 0, 1, 2], "timestamp": 0})


def test_itemcf_similarity_matches_hand_calculation():
    m = ItemCF(k_neighbors=10, alpha=0.5).fit(TRAIN, 4, 3)
    expected = np.full((3, 3), 2 / 3, dtype=np.float32)
    np.fill_diagonal(expected, 0)
    assert np.allclose(m.S.toarray(), expected, atol=1e-6)


def test_itemcf_scores_match_hand_calculation():
    m = ItemCF(k_neighbors=10, alpha=0.5).fit(TRAIN, 4, 3)
    sc = m.score(np.array([0]))[0]
    assert np.allclose(sc, [2 / 3, 2 / 3, 4 / 3], atol=1e-6)


def test_itemcf_set_history_keeps_similarity():
    m = ItemCF(k_neighbors=10).fit(TRAIN, 4, 3)
    S_before = m.S.toarray().copy()
    m.set_history(pd.DataFrame({"u": [0], "i": [2]}))  # 用户 0 的新历史只有 c
    assert np.allclose(m.S.toarray(), S_before)
    assert np.allclose(m.score(np.array([0]))[0], [2 / 3, 2 / 3, 0], atol=1e-6)


def test_popular_counts():
    m = Popular().fit(TRAIN.iloc[:5], 4, 3)
    assert m.score(np.array([0, 1])).tolist() == [[2, 2, 1]] * 2
