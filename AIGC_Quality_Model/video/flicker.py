"""
闪烁检测 Flicker Detection

R = 1 - (1/N) Σ |L_t - L_{t-1}| / (L_max - L_min + ε)

物理意义：归一化亮度差分衡量帧间亮度突变。
AI生成视频常见亮度闪烁 → |L_t - L_{t-1}| 大 → R低。
传统的亮度恒定假设在AI视频中可能不成立，改用归一化差分。
"""

import numpy as np
import cv2


def compute_flicker(frames: list, flicker_threshold: float = 0.70) -> dict:
    """
    检测帧间亮度/色彩突变（闪烁）

    公式：R = 1 - (1/(T-1)) Σ_{t=1}^{T-1} |L_t - L_{t-1}| / (L_max - L_min + ε)

    步骤：
    1. 计算每帧的灰度均值 L_t
    2. 计算归一化亮度差分 ΔL_t / (L_max - L_min)
    3. 得分 R = 1 - mean(归一化差分)

    改进：相比传统光流法（依赖亮度恒定假设），
    使用归一化差分避免了AI视频整体亮度变化的干扰。
    """
    T = len(frames)
    if T < 2:
        return {"score": 0.5, "luminance_diffs": [], "luminance": [],
                "formula": "R = 1 - (1/N) Σ |L_t - L_{t-1}| / (L_max - L_min)",
                "interpretation": "帧数不足"}

    lums = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY).mean() for f in frames]
    lum_range = max(lums) - min(lums) + 1e-8

    diffs = [abs(lums[t] - lums[t - 1]) / lum_range for t in range(1, T)]
    scores = [max(0.0, 1.0 - d * 5.0) for d in diffs]  # 5×拉伸因子
    mean_score = float(np.mean(scores))

    flicker_indices = [t for t, d in enumerate(diffs) if d > 0.05]  # 亮度突变>5%判定为闪烁

    return {
        "score": mean_score,
        "luminance": lums,
        "luminance_diffs": diffs,
        "flicker_indices": flicker_indices,
        "num_flickers": len(flicker_indices),
        "formula": "R = 1 - (1/N) Σ |L_t - L_{t-1}| / (L_max - L_min + ε)",
        "formula_expanded": f"R = {mean_score:.4f} (基于{T}帧, 检测到{len(flicker_indices)}处闪烁)",
        "interpretation": f"闪烁抑制 R={mean_score:.4f}。" +
                          ("亮度过渡平滑，无明显闪烁" if mean_score > 0.8 else f"检测到{len(flicker_indices)}处亮度突变，存在闪烁现象" if len(flicker_indices) > 0 else "亮度变化可接受"),
    }
