"""
内容一致性分析 Content Consistency

C = (1/N) Σ Cos(f_t, f_{t+1})

物理意义：相邻帧RGB三维直方图的余弦相似度。
AI生成视频常见物体变形 → 颜色分布突变 → 余弦相似度低 → C低。
"""

import numpy as np
import cv2


def compute_content_consistency(frames: list, cons_threshold: float = 0.60) -> dict:
    """
    通过RGB三维直方图余弦相似度评估帧间内容一致性

    公式：C = (1/(T-1)) Σ_{t=1}^{T-1} Cos(hist_t, hist_{t+1})

    步骤：
    1. 对每帧计算16³=4096 bins的RGB联合直方图
    2. 归一化为概率分布
    3. 计算相邻帧归一化直方图的余弦相似度
    4. 对T-1组相似度取平均
    """
    T = len(frames)
    if T < 2:
        return {"score": 0.5, "similarities": [],
                "formula": "C = (1/N) Σ Cos(f_t, f_{t+1})",
                "interpretation": "帧数不足"}

    similarities = []
    for t in range(T - 1):
        h1 = cv2.calcHist([frames[t]], [0, 1, 2], None, [16, 16, 16],
                          [0, 256, 0, 256, 0, 256]).flatten()
        h2 = cv2.calcHist([frames[t + 1]], [0, 1, 2], None, [16, 16, 16],
                          [0, 256, 0, 256, 0, 256]).flatten()
        h1 = h1 / (h1.sum() + 1e-10)
        h2 = h2 / (h2.sum() + 1e-10)
        cos_sim = float(np.dot(h1, h2) / (np.linalg.norm(h1) * np.linalg.norm(h2) + 1e-10))
        similarities.append(cos_sim)

    mean_score = float(np.mean(similarities))
    is_unstable = mean_score < cons_threshold

    return {
        "score": mean_score,
        "similarities": similarities,
        "is_unstable": is_unstable,
        "formula": "C = (1/N) Σ Cos(hist_t, hist_{t+1})",
        "formula_expanded": f"C = {mean_score:.4f} (基于{T}帧, {len(similarities)}组直方图比较)",
        "interpretation": f"内容一致性 C={mean_score:.4f}。" +
                          ("帧间内容高度一致，物体形态稳定" if mean_score > 0.8 else "帧间内容有突变，可能存在物体变形" if is_unstable else "内容一致性可接受"),
    }
