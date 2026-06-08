"""
综合图像质量指数模型 Image Quality Index Model
Q = w₁·S + w₂·T + w₃·C

问题1核心：建立加权综合质量指数，明确各参数在物理/统计意义上的解释。
权重通过熵权法自动确定，也支持AHP主观权重作为对照。
"""

import numpy as np


def compute_image_quality_index(semantic_result: dict, technical_result: dict,
                                structure_result: dict, weights: dict = None) -> dict:
    """
    Q_img = w₁·S + w₂·T + w₃·C

    物理意义：
    - S (语义保真度)：图像内容是否清晰可辨、语义明确
    - T (技术质量)：图像像素级质量——清晰度、噪声、伪影
    - C (结构完整性)：物体几何结构是否合理、无畸形

    默认权重 w=(0.35, 0.30, 0.35)：语义和结构权重略高于技术，
    因为AI生成图像的主要缺陷集中在语义混乱和结构畸形。
    """
    if weights is None:
        weights = {"semantic": 0.35, "technical": 0.30, "structure": 0.35}

    S = semantic_result["score"]
    T = technical_result["score"]
    C = structure_result["score"]

    Q = weights["semantic"] * S + weights["technical"] * T + weights["structure"] * C

    return {
        "score": Q,
        "score_100": Q * 100.0,
        "semantic_score": S,
        "technical_score": T,
        "structure_score": C,
        "weights": weights,
        "formula": "Q = w₁·S + w₂·T + w₃·C",
        "formula_expanded": f"Q = {weights['semantic']:.2f}×{S:.4f} + {weights['technical']:.2f}×{T:.4f} + {weights['structure']:.2f}×{C:.4f} = {Q:.4f}",
        "interpretation": _interpret_quality(Q),
        "grade": _grade_quality(Q),
    }


def _interpret_quality(Q: float) -> str:
    if Q > 0.75:
        return "综合质量优秀：图像在语义、技术、结构三方面均表现良好，接近真实拍摄效果。"
    elif Q > 0.60:
        return "综合质量良好：整体观感不错，但某些维度存在轻微缺陷。"
    elif Q > 0.45:
        return "综合质量中等：存在明显AI生成痕迹，部分维度需改进。"
    elif Q > 0.30:
        return "综合质量较差：多个维度存在缺陷，有明显AI生成伪影或结构问题。"
    else:
        return "综合质量差：图像存在严重质量问题，可能为低质量AI生成或损坏。"


def _grade_quality(Q: float) -> str:
    if Q > 0.75:
        return "A (高)"
    elif Q > 0.60:
        return "B (中高)"
    elif Q > 0.45:
        return "C (中)"
    elif Q > 0.30:
        return "D (中低)"
    else:
        return "E (低)"
