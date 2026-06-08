"""
视频时序质量模型 Video Temporal Quality Model
V = λ₁·Q_single + λ₂·F_flow + λ₃·C_cons + λ₄·R_flicker

问题3核心：视频质量不仅取决于单帧质量，更关键的是帧间时序连贯性。
"""

import numpy as np


def compute_video_quality_index(
    single_frame_score: float,
    flow_score: float,
    consistency_score: float,
    flicker_score: float,
    instability: int,
    instability_reasons: list,
    weights: dict = None
) -> dict:
    """
    V = λ₁·Q_single + λ₂·F_flow + λ₃·C_cons + λ₄·R_flicker

    物理意义：
    - Q_single: 平均单帧质量 → 保证每帧画面的基本水准
    - F_flow: 光流连续性 → 保证运动平滑无跳帧
    - C_cons: 内容一致性 → 保证物体在时间轴上形态稳定
    - R_flicker: 闪烁抑制 → 保证亮度/色彩无突变

    默认权重 λ=(0.30, 0.30, 0.20, 0.20): 单帧质量和光流并重。

    Instability判定：
    F_flow < τ₁ OR C_cons < τ₂ OR R_flicker < τ₃
    τ₁=0.50, τ₂=0.60, τ₃=0.70 (统计经验阈值)
    """
    if weights is None:
        weights = {"single_frame": 0.30, "flow": 0.30, "consistency": 0.20, "flicker": 0.20}

    V = (weights["single_frame"] * single_frame_score +
         weights["flow"] * flow_score +
         weights["consistency"] * consistency_score +
         weights["flicker"] * flicker_score)

    return {
        "score": V,
        "score_100": V * 100.0,
        "single_frame_score": single_frame_score,
        "flow_score": flow_score,
        "consistency_score": consistency_score,
        "flicker_score": flicker_score,
        "instability": instability,
        "instability_reasons": instability_reasons,
        "weights": weights,
        "formula": "V = λ₁·Q_single + λ₂·F_flow + λ₃·C_cons + λ₄·R_flicker",
        "formula_expanded": f"V = {weights['single_frame']:.2f}×{single_frame_score:.4f} + {weights['flow']:.2f}×{flow_score:.4f} + {weights['consistency']:.2f}×{consistency_score:.4f} + {weights['flicker']:.2f}×{flicker_score:.4f} = {V:.4f}",
        "is_unstable": instability == 1,
        "interpretation": _interpret_video_quality(V, instability),
    }


def _interpret_video_quality(V: float, instability: int) -> str:
    base = f"视频综合质量 V={V:.4f} ({V*100:.1f}/100)。"
    if instability == 1:
        return base + "检测到时序失稳——帧间连贯性不足，可能存在跳帧、闪烁或物体变形。"
    else:
        return base + "未检测到时序失稳——帧间过渡平滑，时序质量良好。"
