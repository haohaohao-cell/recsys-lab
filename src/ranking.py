"""两阶段推荐的精排层：多路召回 -> 候选合并 -> 特征工程 -> LambdaRank 重排。

为什么要有这一层：
    单路召回模型（SASRec / ItemCF / 语义 ...）各自只看到一种信号，诊断页已经证明
    它们的强项几乎不重叠（发现七：四路同时命中的用户为 0）。精排层的任务是把
    多路信号 + 上下文特征（时间、热度、类目偏好）放进同一个模型里统一打分。

防泄漏约定（本模块最重要的部分）：
    · 所有召回模型只在 train 上拟合；
    · 精排模型的训练样本 = val 那一条交互，特征只用 train 历史计算；
    · 测试时历史切换为 train + val，测试集那一条从不参与任何拟合；
    · 所有「热度 / 时间」特征都以**请求时刻 t**为界，只统计 ts < t 的交互
      （线上请求时刻天然已知，所以这不算偷看答案）。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import sparse

DAY = 86400.0
_KEY = 1e10  # item * _KEY + ts：把 (物品, 时间) 压成一个可二分查找的有序键


# ============================================================== 时间感知热度
class TimeIndex:
    """在 O(log n) 内回答「物品 i 在时刻 t 之前 / 最近 w 秒内被有效观看了几次」。"""

    def __init__(self, hist: pd.DataFrame, n_items: int):
        i = hist["i"].to_numpy(np.int64)
        ts = hist["timestamp"].to_numpy(np.float64)
        self.keys = np.sort(i * _KEY + ts)
        self.offset = np.searchsorted(self.keys, np.arange(n_items + 1) * _KEY)

    def _pos(self, items: np.ndarray, t: np.ndarray) -> np.ndarray:
        return np.searchsorted(self.keys, items * _KEY + t, side="left")

    def count(self, items: np.ndarray, t: np.ndarray, window: float | None = None) -> np.ndarray:
        """严格早于 t 的交互次数；给定 window 时只数 [t - window, t)。"""
        hi = self._pos(items, t)
        lo = self.offset[items] if window is None else self._pos(items, t - window)
        return (hi - lo).astype(np.float32)

    def age(self, items: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(距首次被看的天数, 距最近一次被看的天数)；t 之前从未被看过记为 NaN。"""
        hi = self._pos(items, t)
        lo = self.offset[items]
        has = hi > lo
        first = np.full(items.shape, np.nan, dtype=np.float64)
        last = np.full(items.shape, np.nan, dtype=np.float64)
        first[has] = self.keys[lo[has]] - items[has] * _KEY
        last[has] = self.keys[hi[has] - 1] - items[has] * _KEY
        return ((t - first) / DAY).astype(np.float32), ((t - last) / DAY).astype(np.float32)


# ============================================================== 类目
def item_categories(items: pd.DataFrame, item2idx: dict, n_items: int) -> tuple[np.ndarray, np.ndarray]:
    """内部物品下标 -> (一级类目 id, 二级类目 id)；缺失为 -1。"""
    l1 = np.full(n_items, -1, dtype=np.int32)
    l2 = np.full(n_items, -1, dtype=np.int32)
    parts = items["genres"].astype(str).str.split("|", expand=True).reindex(columns=[0, 1])
    c1 = {v: k for k, v in enumerate(sorted(parts[0].dropna().unique()))}
    c2 = {v: k for k, v in enumerate(sorted(parts[1].dropna().unique()))}
    for iid, a, b in zip(items["item_id"].to_numpy(), parts[0], parts[1]):
        idx = item2idx.get(int(iid))
        if idx is None:
            continue
        if isinstance(a, str) and a not in ("", "UNKNOWN"):
            l1[idx] = c1[a]
        if isinstance(b, str) and b not in ("", "UNKNOWN"):
            l2[idx] = c2[b]
    return l1, l2


def _onehot(cat: np.ndarray) -> sparse.csr_matrix:
    n_cat = int(cat.max()) + 1 if (cat >= 0).any() else 1
    ok = cat >= 0
    rows = np.arange(len(cat))[ok]
    return sparse.csr_matrix((np.ones(ok.sum(), np.float32), (rows, cat[ok])), shape=(len(cat), n_cat))


# ============================================================== 查询上下文
@dataclass
class QueryContext:
    """一次「请求」所需的全部上下文：谁、在什么时刻、历史是什么、哪些不能推。"""

    users: np.ndarray                 # (Q,) 内部用户下标
    t: np.ndarray                     # (Q,) 请求时刻（= 真值交互的时间戳）
    gt: np.ndarray                    # (Q,) 真值物品
    hist: pd.DataFrame                # 可见历史 [u, i, timestamp]
    n_users: int
    n_items: int
    R: sparse.csr_matrix = field(init=False)
    last_ts: np.ndarray = field(init=False)
    last_item: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        h = self.hist.sort_values(["u", "timestamp"], kind="mergesort")
        u, i = h["u"].to_numpy(), h["i"].to_numpy()
        self.R = sparse.csr_matrix(
            (np.ones(len(u), np.float32), (u, i)), shape=(self.n_users, self.n_items)
        )
        self.R.data[:] = 1.0
        last = h.groupby("u").tail(1)
        self.last_ts = np.full(self.n_users, np.nan)
        self.last_ts[last["u"].to_numpy()] = last["timestamp"].to_numpy()
        self.last_item = np.full(self.n_users, -1, dtype=np.int64)
        self.last_item[last["u"].to_numpy()] = last["i"].to_numpy()
        # 最近 10 条历史，用于「短期兴趣」特征
        recent = h.groupby("u").tail(10)
        self.R_recent = sparse.csr_matrix(
            (np.ones(len(recent), np.float32), (recent["u"].to_numpy(), recent["i"].to_numpy())),
            shape=(self.n_users, self.n_items),
        )


# ============================================================== 候选 + 特征
SOURCES_DEFAULT = {"sasrec": 100, "bpr": 50, "itemcf": 50, "semantic": 30, "recent_pop": 30}


def _ranks(scores: np.ndarray) -> np.ndarray:
    """每行的全库排名（1-based，稳定排序，同分按下标）。"""
    order = np.argsort(-scores, axis=1, kind="stable")
    ranks = np.empty_like(order)
    np.put_along_axis(ranks, order, np.arange(1, scores.shape[1] + 1)[None, :], axis=1)
    return ranks


def build_candidates(
    ctx: QueryContext,
    score_fns: dict,
    items_l1: np.ndarray,
    items_l2: np.ndarray,
    quota: dict[str, int] | None = None,
    item_lag: float = 0.0,
    batch: int = 512,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """对每个查询做多路召回 + 合并去重，并抽取精排特征。

    score_fns: {name: fn(users, ctx) -> (B, n_items) 分数}，需包含 quota 中除 recent_pop 外的所有路。
    item_lag:  物品侧统计（热度 / 新鲜度）的延迟秒数。0 = 实时特征；
               3600 = 每小时批量刷新一次（工业界常见做法）。用于检验时间特征的稳健性。
    返回：
        cand   长表，每行一个 (查询, 候选)，含 label 与全部特征
        gt_df  每个查询的真值在各路召回中的全库排名（用于单路基线与召回覆盖率）
    """
    quota = quota or SOURCES_DEFAULT
    tidx = TimeIndex(ctx.hist, ctx.n_items)
    all_items = np.arange(ctx.n_items, dtype=np.int64)
    hist_len = np.asarray(ctx.R.sum(axis=1)).ravel().astype(np.float32)

    oh1, oh2 = _onehot(items_l1), _onehot(items_l2)
    u_l1 = np.asarray((ctx.R @ oh1).todense(), dtype=np.float32)
    u_l2 = np.asarray((ctx.R @ oh2).todense(), dtype=np.float32)
    r_l2 = np.asarray((ctx.R_recent @ oh2).todense(), dtype=np.float32)

    out: list[pd.DataFrame] = []
    gt_rank: dict[str, list[np.ndarray]] = {}
    for s in range(0, len(ctx.users), batch):
        ub = ctx.users[s : s + batch]
        tb = ctx.t[s : s + batch]
        ti = tb - item_lag            # 物品侧统计的截止时刻
        gb = ctx.gt[s : s + batch]
        B = len(ub)

        seen_csr = ctx.R[ub]
        seen = seen_csr.toarray() > 0
        # 热度全部「截止到请求时刻」统计：每个用户的 t 不同，所以热度是查询相关的
        tt = np.repeat(ti, ctx.n_items)
        ii = np.tile(all_items, B)
        pop_1d = tidx.count(ii, tt, DAY).reshape(B, -1)
        pop_prior = tidx.count(ii, tt).reshape(B, -1)

        # 用户历史物品的平均 log 热度（同样只数截止时刻之前的交互）
        hr, hc = seen_csr.nonzero()
        lp = np.log1p(pop_prior[hr, hc])
        u_mean_logpop = np.bincount(hr, weights=lp, minlength=B) / np.maximum(np.bincount(hr, minlength=B), 1)

        mats = {name: np.asarray(fn(ub, ctx), dtype=np.float32) for name, fn in score_fns.items()}
        mats["recent_pop"] = pop_1d + 1e-3 * pop_prior  # 同分时用累计热度打破平局

        cand = np.zeros((B, ctx.n_items), dtype=bool)
        feats: dict[str, np.ndarray] = {}
        for name, m in mats.items():
            m = m.copy()
            m[seen] = -np.inf
            rk = _ranks(m)
            gt_rank.setdefault(name, []).append(rk[np.arange(B), gb])
            if name in quota:
                cand |= (rk <= quota[name]) & ~seen  # 配额超过可选物品数时，已看物品也不能混进来
            finite = np.where(np.isfinite(m), m, np.nan)
            mu = np.nanmean(finite, axis=1, keepdims=True)
            sd = np.nanstd(finite, axis=1, keepdims=True) + 1e-6
            feats[f"{name}_score"] = finite
            feats[f"{name}_rank"] = rk.astype(np.float32)
            feats[f"{name}_z"] = ((finite - mu) / sd).astype(np.float32)
            if name in quota:
                feats[f"in_{name}"] = (rk <= quota[name]).astype(np.int8)

        r, c = np.nonzero(cand)
        q_u, q_t, item = ub[r], tb[r], c.astype(np.int64)
        df = pd.DataFrame({"qid": s + r, "u": q_u, "i": item, "label": (item == gb[r]).astype(np.int8)})
        for k, v in feats.items():
            df[k] = v[r, c]
        df["n_sources"] = sum(df[f"in_{k}"] for k in quota)

        # ---- 物品热度 / 生命周期（只统计物品侧截止时刻 ti 之前的交互）----
        q_ti = ti[r]
        df["pop_all"] = pop_prior[r, c]
        df["pop_1d"] = pop_1d[r, c]
        df["pop_7d"] = tidx.count(item, q_ti, 7 * DAY)
        df["pop_trend"] = df["pop_1d"] * 7 / (df["pop_7d"] + 1)
        age_first, age_last = tidx.age(item, q_ti)
        df["item_age_d"] = age_first
        df["item_idle_d"] = age_last

        # ---- 类目偏好 ----
        hl = np.maximum(hist_len[q_u], 1)
        c1, c2 = items_l1[item], items_l2[item]
        df["cat1"] = np.where(c1 >= 0, c1, np.nan)  # 缺失类目交给 LightGBM 的 NaN 分支
        df["u_cat1_frac"] = np.where(c1 >= 0, u_l1[q_u, np.maximum(c1, 0)] / hl, np.nan)
        df["u_cat2_frac"] = np.where(c2 >= 0, u_l2[q_u, np.maximum(c2, 0)] / hl, np.nan)
        df["u_cat2_recent"] = np.where(c2 >= 0, r_l2[q_u, np.maximum(c2, 0)], np.nan)
        li = ctx.last_item[q_u]
        df["same_cat2_as_last"] = ((c2 >= 0) & (li >= 0) & (items_l2[np.maximum(li, 0)] == c2)).astype(np.int8)

        # ---- 用户（用户自己的序列是实时的，不受 item_lag 影响）----
        df["u_hist_len"] = hist_len[q_u]
        df["u_idle_h"] = ((q_t - ctx.last_ts[q_u]) / 3600).astype(np.float32)
        df["u_mean_logpop"] = u_mean_logpop[r].astype(np.float32)
        df["pop_gap"] = np.log1p(df["pop_all"]) - df["u_mean_logpop"]
        out.append(df)

    gt_df = pd.DataFrame({k: np.concatenate(v) for k, v in gt_rank.items()})
    gt_df.insert(0, "user", ctx.users)
    return pd.concat(out, ignore_index=True), gt_df


# ============================================================== 排序评估
def rank_metrics(cand: pd.DataFrame, pred: np.ndarray, n_queries: int, ks=(10, 20)) -> pd.DataFrame:
    """按预测分对每个查询的候选排序，返回逐查询的 rank / hr / ndcg / mrr。

    真值不在候选集里时视为未命中（rank = 1e9），这是两阶段系统的真实代价：
    召回漏掉的东西精排救不回来。
    """
    df = pd.DataFrame({"qid": cand["qid"].to_numpy(), "label": cand["label"].to_numpy(), "p": pred})
    df = df.sort_values(["qid", "p"], ascending=[True, False], kind="mergesort")
    df["pos"] = df.groupby("qid").cumcount() + 1
    hit = df.loc[df["label"] == 1, ["qid", "pos"]].set_index("qid")["pos"]
    rank = np.full(n_queries, 10**9, dtype=np.int64)
    rank[hit.index.to_numpy()] = hit.to_numpy()
    return metrics_from_rank(rank, ks)


def metrics_from_rank(rank: np.ndarray, ks=(10, 20)) -> pd.DataFrame:
    """真值的 1-based 排名 -> 逐查询指标（与 src.metrics.evaluate 的列名一致）。"""
    rank = np.asarray(rank, dtype=np.int64)
    res = {"rank": rank}
    for k in ks:
        res[f"hr@{k}"] = (rank <= k).astype(float)
        res[f"ndcg@{k}"] = np.where(rank <= k, 1.0 / np.log2(rank + 1.0), 0.0)
    res["mrr"] = np.where(rank <= max(ks), 1.0 / rank, 0.0)  # 与 evaluate 一致：MRR@max(ks)
    return pd.DataFrame(res)
