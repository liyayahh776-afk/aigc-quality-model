"""
光流连续性分析 Optical Flow Continuity

F = 1 - (1/N) Σ |Flow_t - Flow_{t-1}| / (|Flow_t| + ε)

物理意义：Farneback密集光流法计算相邻帧像素运动向量(u,v)。
相邻帧光流变化越小 → 运动越平滑 → F越高。
AI生成视频常见运动跳变 → |Flow_t - Flow_{t-1}| 大 → F低。
"""

import numpy as np
import cv2


def compute_optical_flow_continuity(frames: list, flow_threshold: float = 0.50) -> dict:
    """
    Farneback密集光流法计算帧间运动连续性

    公式：F = 1 - (1/(T-2)) Σ_{t=2}^{T-1} |Flow_t - Flow_{t-1}| / (|Flow_t| + ε)

    步骤：
    1. 对每对相邻帧计算Farneback光流场
    2. 计算光流幅度序列
    3. 计算相邻光流幅度的差分
    4. 归一化并取平均
    """
    T = len(frames)
    if T < 3:
        return {"scores": [], "mean_score": 0.5, "flow_magnitudes": [],
                "formula": "F = 1 - (1/N)Σ|Flow_t - Flow_{t-1}|/|Flow_t|",
                "interpretation": "帧数不足，无法计算光流连续性"}

    # 计算每对相邻帧的光流幅度
    flow_magnitudes = []
    for t in range(T - 1):
        prev = cv2.cvtColor(frames[t], cv2.COLOR_RGB2GRAY)
        nxt = cv2.cvtColor(frames[t + 1], cv2.COLOR_RGB2GRAY)
        flow = cv2.calcOpticalFlowFarneback(prev, nxt, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        mag = np.sqrt(flow[..., 0]**2 + flow[..., 1]**2).mean()
        flow_magnitudes.append(mag)

    # 计算连续性得分
    scores = []
    instability_indices = []
    for t in range(1, len(flow_magnitudes) - 1):
        delta = abs(flow_magnitudes[t] - flow_magnitudes[t - 1]) / (flow_magnitudes[t] + 1e-8)
        s = max(0.0, 1.0 - delta)
        scores.append(s)
        if s < flow_threshold:
            instability_indices.append(t)

    mean_score = float(np.mean(scores)) if scores else 0.5

    return {
        "scores": scores,
        "mean_score": mean_score,
        "flow_magnitudes": flow_magnitudes,
        "instability_indices": instability_indices,
        "formula": "F = 1 - (1/N) Σ_{t=2}^{T-1} |Flow_t - Flow_{t-1}| / (|Flow_t| + ε)",
        "formula_expanded": f"F = {mean_score:.4f} (基于{T}帧, {len(scores)}组光流差分)",
        "interpretation": f"光流连续性 F={mean_score:.4f}。" +
                          ("运动过渡平滑，无跳帧现象" if mean_score > 0.7 else "存在运动跳变，可能为AI生成时序缺陷" if mean_score < flow_threshold else "运动连续性一般"),
    }
