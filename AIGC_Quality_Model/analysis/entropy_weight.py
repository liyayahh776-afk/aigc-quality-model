"""
熵权法 Entropy Weight Method
用于客观确定综合质量指数 Q = w₁S + w₂T + w₃C 中的权重。

原理：信息熵衡量指标的数据离散程度。
离散度越大 → 信息量越大 → 权重越高。
"""

import numpy as np


def compute_entropy_weights(data_matrix: np.ndarray) -> dict:
    """
    熵权法计算权重

    输入: data_matrix (n_samples × m_indicators)
    步骤:
    1. 归一化: p_ij = x_ij / Σ_i x_ij
    2. 信息熵: e_j = -k · Σ_i p_ij · ln(p_ij),  k = 1/ln(n)
    3. 信息冗余: d_j = 1 - e_j
    4. 权重: w_j = d_j / Σ_j d_j

    返回: {"weights": [w1, w2, ...], "entropy": [e1, e2, ...], ...}
    """
    n, m = data_matrix.shape

    # 归一化（min-max, 处理负值）
    x_min = data_matrix.min(axis=0)
    x_max = data_matrix.max(axis=0)
    x_range = x_max - x_min
    x_range[x_range == 0] = 1e-10
    x_norm = (data_matrix - x_min) / x_range

    # 加微小偏移避免 ln(0)
    x_norm = x_norm + 1e-10

    # 计算比重矩阵
    col_sums = x_norm.sum(axis=0)
    p = x_norm / col_sums

    # 信息熵
    k = 1.0 / np.log(n)
    e = -k * np.sum(p * np.log(p), axis=0)

    # 信息冗余度
    d = 1.0 - e

    # 权重
    w = d / d.sum()

    return {
        "weights": w.tolist(),
        "entropy": e.tolist(),
        "redundancy": d.tolist(),
    }


def compute_quality_weights(all_results: list) -> dict:
    """
    根据批量评估结果，使用熵权法计算 S, T, C 三者的客观权重。

    输入: all_results — 每项包含 semantic_score, technical_score, structure_score
    返回: 熵权法确定的权重及完整计算过程
    """
    if len(all_results) < 2:
        return {
            "weights": {"semantic": 1/3, "technical": 1/3, "structure": 1/3},
            "method": "等权重（样本不足）",
            "entropy_values": None,
        }

    data = np.array([
        [r["semantic_score"], r["technical_score"], r["structure_score"]]
        for r in all_results
    ])

    result = compute_entropy_weights(data)

    return {
        "weights": {
            "semantic": result["weights"][0],
            "technical": result["weights"][1],
            "structure": result["weights"][2],
        },
        "method": "熵权法",
        "entropy_values": {
            "S (语义保真)": result["entropy"][0],
            "T (技术质量)": result["entropy"][1],
            "C (结构完整)": result["entropy"][2],
        },
        "redundancy_values": {
            "S (语义保真)": result["redundancy"][0],
            "T (技术质量)": result["redundancy"][1],
            "C (结构完整)": result["redundancy"][2],
        },
        "formula": (
            "熵权法步骤：\n"
            "1. 归一化: p_ij = x_ij / Σx_i\n"
            "2. 信息熵: e_j = -(1/ln n)·Σ p_ij·ln(p_ij)\n"
            "3. 冗余度: d_j = 1 - e_j\n"
            "4. 权重: w_j = d_j / Σd_j\n\n"
            f"权重结果: w_S={result['weights'][0]:.3f}, w_T={result['weights'][1]:.3f}, w_C={result['weights'][2]:.3f}"
        ),
    }
