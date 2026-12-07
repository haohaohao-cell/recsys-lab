"""统计显著性：所有核心结论的配对 bootstrap 95% CI + 配对检验。

用法：python -m scripts.significance       （只读 results/per_user_*.csv，几秒跑完）

产物：results/significance.csv、results/significance.md
"""
from __future__ import annotations

import pandas as pd

from src.config import RESULTS
from src.stats import bootstrap_ci, holm, mcnemar_exact, wilcoxon_paired

FILES = {
    "精排(LambdaRank)": "per_user_Ranker.csv",
    "实时热度(24h)": "per_user_RecentPop.csv",
    "SASRec": "per_user_SASRec.csv",
    "BPR-MF": "per_user_BPR.csv",
    "ItemCF": "per_user_ItemCF_k200.csv",
    "Popular": "per_user_Popular.csv",
    "语义召回": "per_user_semantic_category.csv",
}

# (A, B, 对应 README 里的哪条结论)
COMPARISONS = [
    ("精排(LambdaRank)", "SASRec", "两阶段精排 > 最强单路"),
    ("精排(LambdaRank)", "实时热度(24h)", "精排 > 时效热度单路"),
    ("实时热度(24h)", "SASRec", "发现八：时效热度 > 序列模型"),
    ("SASRec", "BPR-MF", "发现二：序列 > 矩阵分解"),
    ("SASRec", "Popular", "发现二：序列 > 静态热门"),
    ("BPR-MF", "Popular", "发现二：MF > 静态热门"),
    ("ItemCF", "Popular", "发现二：ItemCF vs 静态热门"),
    ("Popular", "语义召回", "发现六：语义召回整体最弱"),
]
METRICS = ["hr@10", "ndcg@10"]


def load() -> dict[str, pd.DataFrame]:
    out = {}
    for name, f in FILES.items():
        p = RESULTS / f
        if p.exists():
            out[name] = pd.read_csv(p, usecols=["user", *METRICS]).set_index("user").sort_index()
        else:
            print(f"[跳过] 缺少 {f}")
    return out


def main() -> None:
    per_user = load()
    users = sorted(set.intersection(*(set(d.index) for d in per_user.values())))
    print(f"配对用户数：{len(users):,}（所有模型共同评估的测试用户）\n")

    rows = []
    for a, b, claim in COMPARISONS:
        if a not in per_user or b not in per_user:
            continue
        for m in METRICS:
            xa = per_user[a].loc[users, m].to_numpy()
            xb = per_user[b].loc[users, m].to_numpy()
            diff, lo, hi = bootstrap_ci(xa - xb, n_boot=5000, seed=0)
            if m.startswith("hr"):
                only_a, only_b, p = mcnemar_exact(xa, xb)
                test = f"McNemar（仅A中 {only_a} / 仅B中 {only_b}）"
            else:
                p = wilcoxon_paired(xa, xb)
                test = "Wilcoxon 符号秩"
            rows.append({
                "结论": claim, "A": a, "B": b, "指标": m.upper(),
                "A均值": xa.mean(), "B均值": xb.mean(),
                "差值": diff, "95%CI下": lo, "95%CI上": hi,
                "相对提升": xa.mean() / xb.mean() - 1 if xb.mean() > 0 else float("nan"),
                "检验": test, "p": p,
            })

    df = pd.DataFrame(rows)
    df["p(Holm)"] = holm(df["p"].tolist())
    df["显著(α=0.05)"] = df["p(Holm)"] < 0.05
    df["CI含0"] = (df["95%CI下"] <= 0) & (df["95%CI上"] >= 0)

    pd.set_option("display.width", 200)
    show = df[["结论", "指标", "A均值", "B均值", "差值", "95%CI下", "95%CI上", "p(Holm)", "显著(α=0.05)"]]
    print(show.to_string(index=False, float_format=lambda x: f"{x:.4g}"))

    RESULTS.mkdir(parents=True, exist_ok=True)
    df.to_csv(RESULTS / "significance.csv", index=False)

    md = ["| 结论 | 指标 | A | B | 差值 [95% CI] | p (Holm) | 显著 |", "|---|---|---|---|---|---|---|"]
    for r in df.to_dict("records"):
        p = r["p(Holm)"]
        p_txt = "<1e-300" if p == 0 else f"{p:.1e}"
        md.append(
            f"| {r['结论']} | {r['指标']} | {r['A']} {r['A均值']:.4f} | {r['B']} {r['B均值']:.4f} | "
            f"{r['差值']:+.4f} [{r['95%CI下']:+.4f}, {r['95%CI上']:+.4f}] | {p_txt} | "
            f"{'✅' if p < 0.05 else '❌ 不显著'} |"
        )
    (RESULTS / "significance.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n已保存 results/significance.csv / significance.md")


if __name__ == "__main__":
    main()
