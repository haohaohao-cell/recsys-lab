"""两阶段推荐：多路召回 + LightGBM LambdaRank 精排。

用法：
    python -m scripts.train_ranker            # 完整实验（GPU 约 3-5 分钟）
    python -m scripts.train_ranker --smoke    # 冒烟测试：只取 800 个用户

协议（与全部基线完全一致，可直接对比）：
    召回模型   只在 train 上拟合
    精排训练   query = val 那一条；特征历史 = train
    精排测试   query = test 那一条；特征历史 = train + val
    指标       HR/NDCG@10/20、MRR@20；真值没进候选集 = 未命中（两阶段的真实代价）

消融：
    A. SASRec 单路（不精排）              <- 当前最强基线
    B. 精排，只用 SASRec 特征              <- 重排本身有没有用
    C. 精排，只用 5 路召回分数             <- 多路融合有没有用
    D. 精排，召回分数 + 时间/热度/类目上下文 <- 完整模型
"""
from __future__ import annotations

import argparse
import json
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch

from scripts.semantic_recall import encode_tfidf
from src.config import RESULTS
from src.data_utils import load_dataset
from src.metrics import evaluate, summarize
from src.models.bpr import BPR
from src.models.itemcf import ItemCF
from src.models.sasrec import SASRec, _Net
from src.models.semantic import Semantic
from src.ranking import (
    SOURCES_DEFAULT,
    QueryContext,
    build_candidates,
    item_categories,
    metrics_from_rank,
    rank_metrics,
)
from src.split import leave_last_out
from src.text import build_texts

SEED = 42


def seen_from(df: pd.DataFrame) -> dict[int, set[int]]:
    seen: dict[int, set[int]] = {}
    for u, i in zip(df["u"].to_numpy(), df["i"].to_numpy()):
        seen.setdefault(int(u), set()).add(int(i))
    return seen


# ------------------------------------------------------------------ 召回模型
def load_sasrec(split, device: str) -> SASRec:
    seq = SASRec(hidden=64, max_len=50, device=device)
    seq.net = _Net(split.n_items, 64, 50, 2, 2, 0.2).to(device)
    seq.net.load_state_dict(torch.load(RESULTS / "sasrec.pt", map_location=device))
    seq.net.eval()
    seq.n_items = split.n_items
    return seq


def load_or_train_bpr(split, device: str) -> BPR:
    """BPR 权重很小（4.5MB），缓存到 results/bpr.pt，避免每次重训。"""
    path = RESULTS / "bpr.pt"
    m = BPR(dim=64, epochs=60, device=device)
    if path.exists():
        st = torch.load(path, map_location=device)
        m.user_emb = torch.nn.Embedding.from_pretrained(st["u"].to(device), freeze=True)
        m.item_emb = torch.nn.Embedding.from_pretrained(st["i"].to(device), freeze=True)
        print("  BPR: 读取缓存 results/bpr.pt")
        return m
    print("  BPR: 训练中（早停看 val HR@10）...")
    val_gt = dict(zip(split.val["u"].to_numpy(), split.val["i"].to_numpy()))
    val_seen = seen_from(split.train)
    m.val_fn = lambda ep: float(summarize(
        evaluate(m.score, split.n_users, val_gt, val_seen, split.n_items, (10,), 512), (10,))["HR@10"])
    m.fit(split.train, split.n_users, split.n_items)
    torch.save({"u": m.user_emb.weight.detach().cpu(), "i": m.item_emb.weight.detach().cpu()}, path)
    return m


# ------------------------------------------------------------------ 精排
CTX_PREFIXES = ("pop_", "item_", "u_", "cat1", "same_cat2", "n_sources")


def feature_sets(cols: list[str]) -> dict[str, list[str]]:
    retr = [c for c in cols if c.split("_")[0] in {"sasrec", "bpr", "itemcf", "semantic", "recent"}
            or c.startswith("in_")]
    ctx = [c for c in cols if c.startswith(CTX_PREFIXES) and c not in retr]
    return {
        "B 精排·仅SASRec特征": [c for c in cols if c.startswith("sasrec_")],
        "C 精排·5路召回分数": retr,
        "E 精排·仅上下文特征": ctx,
        "D 精排·完整特征": retr + ctx,
    }


def train_lgb(tr: pd.DataFrame, va: pd.DataFrame, feats: list[str]) -> lgb.LGBMRanker:
    def groups(d: pd.DataFrame) -> np.ndarray:
        return d.groupby("qid", sort=False).size().to_numpy()

    model = lgb.LGBMRanker(
        objective="lambdarank",
        n_estimators=2000,
        learning_rate=0.03,
        num_leaves=63,
        min_child_samples=50,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        lambdarank_truncation_level=30,
        random_state=SEED,
        verbose=-1,
    )
    cat = ["cat1"] if "cat1" in feats else "auto"
    model.fit(
        tr[feats], tr["label"], group=groups(tr),
        eval_X=(va[feats],), eval_y=(va["label"],), eval_group=[groups(va)], eval_at=[10],
        categorical_feature=cat,
        callbacks=[lgb.early_stopping(100, verbose=False)],
    )
    return model


def split_train_valid(cand_val: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """只保留真值进入候选集的查询（无正样本的 query 对 LambdaRank 没有梯度），按查询 85/15 切分。"""
    pos_q = cand_val.loc[cand_val["label"] == 1, "qid"].unique()
    np.random.default_rng(SEED).shuffle(pos_q)
    cut = int(len(pos_q) * 0.85)
    return (cand_val[cand_val["qid"].isin(set(pos_q[:cut]))],
            cand_val[cand_val["qid"].isin(set(pos_q[cut:]))])


def coverage(cand: pd.DataFrame, n_q: int) -> float:
    return float(cand.groupby("qid")["label"].max().reindex(range(n_q), fill_value=0).mean())


class Experiment:
    """持有数据与召回模型；run(lag) 构建候选 -> 训练精排 -> 测试集评估。"""

    def __init__(self, smoke: bool):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        inter, items = load_dataset()
        self.split = sp = leave_last_out(inter)
        self.n_users, self.n_items = sp.n_users, sp.n_items
        self.l1, self.l2 = item_categories(items, sp.item2idx, self.n_items)
        print(f"数据: {self.n_users:,} 用户 | {self.n_items:,} 视频 | device={self.device}")

        print("\n[1/4] 召回模型（只在 train 上拟合）")
        self.seq = seq = load_sasrec(sp, self.device)
        bpr = load_or_train_bpr(sp, self.device)
        icf = ItemCF(k_neighbors=200).fit(sp.train, self.n_users, self.n_items)
        V = encode_tfidf(build_texts(items, sp, "category"), 256)
        sem = Semantic(V, mode="knn", k=100).fit(sp.train, self.n_users, self.n_items)
        self.score_fns = {
            "sasrec": lambda ub, ctx: seq.score(ub),
            "bpr": lambda ub, ctx: bpr.score(ub),
            "itemcf": lambda ub, ctx: (ctx.R[ub] @ icf.S).toarray(),
            "semantic": lambda ub, ctx: (ctx.R[ub] @ sem.S).toarray(),
        }

        users = np.sort(sp.test["u"].unique())
        if smoke:
            users = np.sort(np.random.default_rng(SEED).choice(users, 800, replace=False))
        self.users = users
        self.hist_test = pd.concat([sp.train, sp.val], ignore_index=True)
        self.ctx_val = self._ctx(sp.val, sp.train)
        self.ctx_test = self._ctx(sp.test, self.hist_test)

    def _ctx(self, target: pd.DataFrame, hist: pd.DataFrame) -> QueryContext:
        tg = target.set_index("u").loc[self.users]
        return QueryContext(users=self.users, t=tg["timestamp"].to_numpy(np.float64),
                            gt=tg["i"].to_numpy(np.int64), hist=hist,
                            n_users=self.n_users, n_items=self.n_items)

    def candidates(self, lag: float):
        sp = self.split
        self.seq.set_history(sp.train, self.n_users, self.n_items)
        cv, gv = build_candidates(self.ctx_val, self.score_fns, self.l1, self.l2, item_lag=lag)
        self.seq.set_history(self.hist_test, self.n_users, self.n_items)
        ct, gt = build_candidates(self.ctx_test, self.score_fns, self.l1, self.l2, item_lag=lag)
        return cv, gv, ct, gt


def fmt_table(results: dict[str, pd.DataFrame]) -> pd.DataFrame:
    cols = {"hr@10": "HR@10", "ndcg@10": "NDCG@10", "hr@20": "HR@20", "ndcg@20": "NDCG@20", "mrr": "MRR@20"}
    return pd.DataFrame({n: {v: df[k].mean() for k, v in cols.items()} for n, df in results.items()}).T


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--lags", default="1,24", help="稳健性实验：物品侧特征延迟（小时），逗号分隔；空串跳过")
    args = ap.parse_args()
    f4 = lambda x: f"{x:.4f}"  # noqa: E731

    t_all = time.time()
    exp = Experiment(args.smoke)
    nq = len(exp.users)

    # ---------------- 2. 候选 + 特征（实时特征）----------------
    print("\n[2/4] 多路召回 + 特征工程")
    t0 = time.time()
    cand_val, _, cand_test, gt_test = exp.candidates(lag=0.0)
    recall_val, recall_test = coverage(cand_val, nq), coverage(cand_test, nq)
    print(f"  耗时 {time.time() - t0:.0f}s | val {len(cand_val):,} 行 | test {len(cand_test):,} 行 | "
          f"人均候选 {len(cand_test) / nq:.0f}")
    print(f"  候选集覆盖真值：val {recall_val:.4f} | test {recall_test:.4f}（精排的理论上限）")

    # ---------------- 3. 训练 LambdaRank + 消融 ----------------
    print("\n[3/4] 训练 LightGBM LambdaRank（val 查询，按查询 85/15 切出早停集）")
    tr, va = split_train_valid(cand_val)
    feat_cols = [c for c in cand_val.columns if c not in ("qid", "u", "i", "label")]
    fsets = feature_sets(feat_cols)

    results: dict[str, pd.DataFrame] = {"A SASRec 单路": metrics_from_rank(gt_test["sasrec"].to_numpy())}
    for name, src in [("BPR-MF 单路", "bpr"), ("ItemCF 单路", "itemcf"), ("语义召回 单路", "semantic"),
                      ("实时热度(24h) 单路", "recent_pop")]:
        results[name] = metrics_from_rank(gt_test[src].to_numpy())

    models: dict[str, lgb.LGBMRanker] = {}
    for name, feats in fsets.items():
        t0 = time.time()
        m = models[name] = train_lgb(tr, va, feats)
        results[name] = rank_metrics(cand_test, m.predict(cand_test[feats]), nq)
        print(f"  {name:<14s} {len(feats):>3d} 维 | {m.best_iteration_:>4d} 棵树 | "
              f"test HR@10={results[name]['hr@10'].mean():.4f} | {time.time() - t0:.0f}s")

    # ---------------- 4. 报告 ----------------
    print("\n[4/4] 测试集结果")
    table = fmt_table(results)
    print(table.to_string(float_format=f4))

    full, base = results["D 精排·完整特征"], results["A SASRec 单路"]
    lift = {k: float(full[k].mean() / base[k].mean() - 1) for k in ["hr@10", "ndcg@10", "hr@20", "ndcg@20"]}
    print("\n完整精排 vs SASRec 单路：" + "  ".join(f"{k.upper()} {v:+.1%}" for k, v in lift.items()))

    # 长尾分桶（与发现三同一口径：真值物品在训练集中出现次数的 20% / 60% 分位）
    pop = exp.split.train.groupby("i").size().reindex(range(exp.n_items), fill_value=0).to_numpy()
    gp = pop[exp.ctx_test.gt]
    q20, q60 = np.quantile(gp, [0.2, 0.6])
    bucket = np.where(gp <= q20, "长尾", np.where(gp <= q60, "中部", "头部"))
    show = ["A SASRec 单路", "实时热度(24h) 单路", "D 精排·完整特征"]
    by_bucket = pd.DataFrame({n: pd.Series(results[n]["hr@10"].to_numpy()).groupby(bucket).mean()
                              for n in show}).T.reindex(columns=["长尾", "中部", "头部"])
    print("\n分桶 HR@10：\n" + by_bucket.to_string(float_format=f4))

    imp = pd.Series(models["D 精排·完整特征"].booster_.feature_importance("gain"), index=fsets["D 精排·完整特征"])
    imp = (imp / imp.sum()).sort_values(ascending=False)
    print("\n特征重要性（gain 占比，Top 12）：\n" + imp.head(12).to_string(float_format=lambda x: f"{x:.1%}"))

    # ---------------- 5. 稳健性：物品侧特征延迟 ----------------
    lag_rows = [{"lag_h": 0, "候选覆盖": recall_test, "实时热度单路 HR@10": results["实时热度(24h) 单路"]["hr@10"].mean(),
                 "精排 HR@10": full["hr@10"].mean(), "精排 NDCG@10": full["ndcg@10"].mean()}]
    for h in [float(x) for x in args.lags.split(",") if x.strip()]:
        t0 = time.time()
        cv, _, ct, gt = exp.candidates(lag=h * 3600)
        tr_l, va_l = split_train_valid(cv)
        m = train_lgb(tr_l, va_l, fsets["D 精排·完整特征"])
        r = rank_metrics(ct, m.predict(ct[fsets["D 精排·完整特征"]]), nq)
        lag_rows.append({"lag_h": h, "候选覆盖": coverage(ct, nq),
                         "实时热度单路 HR@10": (gt["recent_pop"].to_numpy() <= 10).mean(),
                         "精排 HR@10": r["hr@10"].mean(), "精排 NDCG@10": r["ndcg@10"].mean()})
        print(f"  [lag={h:g}h] 精排 HR@10={r['hr@10'].mean():.4f} | {time.time() - t0:.0f}s")
    lag_df = pd.DataFrame(lag_rows).set_index("lag_h")
    lag_df["SASRec HR@10"] = base["hr@10"].mean()
    print("\n稳健性（物品侧热度/新鲜度特征延迟 N 小时）：\n" + lag_df.to_string(float_format=f4))

    if args.smoke:
        print(f"\n[smoke] 未写入 results/ | 总耗时 {time.time() - t_all:.0f}s")
        return

    RESULTS.mkdir(parents=True, exist_ok=True)
    table.to_csv(RESULTS / "metrics_ranker.csv")
    lag_df.to_csv(RESULTS / "ranker_lag.csv")
    imp.rename("gain_share").to_csv(RESULTS / "ranker_importance.csv")
    for name, fname in [("D 精排·完整特征", "Ranker"), ("实时热度(24h) 单路", "RecentPop")]:
        pu = results[name].copy()
        pu.insert(0, "user", exp.users)
        pu.to_csv(RESULTS / f"per_user_{fname}.csv", index=False)
    summary = {
        "protocol": "leave-last-out, full ranking; ranker trained on val queries, evaluated on test",
        "candidate_quota": dict(SOURCES_DEFAULT),
        "avg_candidates": round(len(cand_test) / nq, 1),
        "candidate_recall": {"val": round(recall_val, 4), "test": round(recall_test, 4)},
        "n_features": len(fsets["D 精排·完整特征"]),
        "best_iteration": int(models["D 精排·完整特征"].best_iteration_),
        "test": {n: {k: round(float(v), 4) for k, v in r.items()} for n, r in table.iterrows()},
        "lift_vs_sasrec": {k: round(v, 4) for k, v in lift.items()},
        "hr10_by_bucket": {n: {k: round(float(v), 4) for k, v in r.items()} for n, r in by_bucket.iterrows()},
        "lag_robustness": {f"{k:g}h": {c: round(float(v), 4) for c, v in r.items()} for k, r in lag_df.iterrows()},
        "top_features": {k: round(float(v), 4) for k, v in imp.head(12).items()},
    }
    with open(RESULTS / "ranker.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\n已保存 results/ranker.json 等 | 总耗时 {time.time() - t_all:.0f}s")


if __name__ == "__main__":
    main()


