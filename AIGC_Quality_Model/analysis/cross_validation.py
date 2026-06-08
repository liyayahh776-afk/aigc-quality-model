"""
跨模型对比验证 Cross-Model Validation
对比不同权重方案下的评估结果，验证模型的可靠性。

对比方案：
1. 熵权法 (客观权重)
2. 等权重 (基准对照)
3. AHP层次分析法 (主观权重，如适用)
"""

import numpy as np


def compare_weighting_schemes(all_results: list) -> dict:
    """
    使用三种权重方案对同一批图像评分，比较排序一致性。

    方案：
    - W1 (熵权法): 由数据离散度自动确定
    - W2 (等权重): w_S = w_T = w_C = 1/3
    - W3 (技术优先): w_S=0.25, w_T=0.50, w_C=0.25 (强调技术质量)
    - W4 (结构优先): w_S=0.25, w_T=0.25, w_C=0.50 (强调结构完整)
    """
    if not all_results:
        return {"error": "无评估结果"}

    schemes = {
        "W1 熵权法": _compute_entropy_weights_from_results(all_results),
        "W2 等权重": {"semantic": 1/3, "technical": 1/3, "structure": 1/3},
        "W3 技术优先": {"semantic": 0.25, "technical": 0.50, "structure": 0.25},
        "W4 结构优先": {"semantic": 0.25, "technical": 0.25, "structure": 0.50},
    }

    scheme_scores = {}
    for scheme_name, weights in schemes.items():
        scores = []
        for r in all_results:
            Q = (weights["semantic"] * r["semantic_score"] +
                 weights["technical"] * r["technical_score"] +
                 weights["structure"] * r["structure_score"])
            scores.append(Q * 100)
        scheme_scores[scheme_name] = {
            "scores": scores,
            "mean": np.mean(scores),
            "std": np.std(scores),
            "ranks": np.argsort(np.argsort(scores))[::-1].tolist(),  # 降序排名
        }

    # ── 计算排序一致性（Spearman秩相关系数） ──
    w1_ranks = scheme_scores["W1 熵权法"]["ranks"]
    consistency = {}
    for scheme_name in ["W2 等权重", "W3 技术优先", "W4 结构优先"]:
        ranks = scheme_scores[scheme_name]["ranks"]
        # Spearman correlation
        n = len(ranks)
        d2 = sum((r1 - r2) ** 2 for r1, r2 in zip(w1_ranks, ranks))
        rho = 1 - 6 * d2 / (n * (n**2 - 1)) if n > 1 else 1.0
        consistency[scheme_name] = rho

    return {
        "schemes": scheme_scores,
        "rank_consistency": consistency,
        "interpretation": _interpret_consistency(consistency),
    }


def _compute_entropy_weights_from_results(all_results: list) -> dict:
    """从结果中计算熵权法权重"""
    import numpy as np

    data = np.array([
        [r["semantic_score"], r["technical_score"], r["structure_score"]]
        for r in all_results
    ])

    n, m = data.shape
    x_min = data.min(axis=0)
    x_max = data.max(axis=0)
    x_range = x_max - x_min
    x_range[x_range == 0] = 1e-10
    x_norm = (data - x_min) / x_range + 1e-10

    col_sums = x_norm.sum(axis=0)
    p = x_norm / col_sums
    k = 1.0 / np.log(n)
    e = -k * np.sum(p * np.log(p), axis=0)
    d = 1.0 - e
    w = d / d.sum()

    return {"semantic": w[0], "technical": w[1], "structure": w[2]}


def _interpret_consistency(consistency: dict) -> str:
    avg_rho = np.mean(list(consistency.values()))
    if avg_rho > 0.8:
        return f"排序一致性高 (平均 ρ={avg_rho:.3f})，不同权重方案下的评估结论基本一致，模型可靠性好。"
    elif avg_rho > 0.6:
        return f"排序一致性中等 (平均 ρ={avg_rho:.3f})，权重选择对结果有一定影响，但整体趋势一致。"
    else:
        return f"排序一致性较低 (平均 ρ={avg_rho:.3f})，权重方案对结论有显著影响，建议结合实际应用场景选择。"
