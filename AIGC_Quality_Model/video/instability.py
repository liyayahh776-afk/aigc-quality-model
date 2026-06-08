"""
时序失稳判定 Instability Detection

Instability = 1 if F < τ₁ or C < τ₂ or R < τ₃ else 0

其中 τ₁=0.50, τ₂=0.60, τ₃=0.70

物理意义（论文创新点）：
推导时序失稳的必要条件——任何一个时域指标跌破各自阈值，
即可判定视频出现时序不稳定性。

三个条件的物理含义：
- F < τ₁: 运动不连续 → 帧间光流跳变 → 物体"瞬移"
- C < τ₂: 物体不稳定 → 颜色分布突变 → 物体"变形"
- R < τ₃: 亮度闪烁 → 曝光突变 → 画面"闪烁"

三重条件的OR关系：任一指标异常即判定失稳，
因为视频观感由最差时刻决定（短板效应）。
"""


def judge_instability(flow_score: float, consistency_score: float, flicker_score: float,
                      thresholds: dict = None) -> dict:
    """
    判定视频是否出现时序失稳

    参数:
        flow_score: 光流连续性得分 F
        consistency_score: 内容一致性得分 C
        flicker_score: 闪烁抑制得分 R
        thresholds: {"flow": τ₁, "consistency": τ₂, "flicker": τ₃}

    返回:
        instability: 1 (失稳) / 0 (稳定)
        reasons: 触发失稳的具体原因列表
    """
    if thresholds is None:
        thresholds = {"flow": 0.50, "consistency": 0.60, "flicker": 0.70}

    reasons = []
    triggers = {}

    if flow_score < thresholds["flow"]:
        reasons.append(
            f"光流连续性 F={flow_score:.4f} < τ₁={thresholds['flow']} → "
            f"运动不连续，帧间光流存在跳变"
        )
        triggers["flow"] = True
    else:
        triggers["flow"] = False

    if consistency_score < thresholds["consistency"]:
        reasons.append(
            f"内容一致性 C={consistency_score:.4f} < τ₂={thresholds['consistency']} → "
            f"物体形态不稳定，帧间内容存在突变"
        )
        triggers["consistency"] = True
    else:
        triggers["consistency"] = False

    if flicker_score < thresholds["flicker"]:
        reasons.append(
            f"闪烁抑制 R={flicker_score:.4f} < τ₃={thresholds['flicker']} → "
            f"亮度不稳定，存在帧间闪烁现象"
        )
        triggers["flicker"] = True
    else:
        triggers["flicker"] = False

    instability = 1 if any(triggers.values()) else 0

    return {
        "instability": instability,
        "reasons": reasons,
        "triggers": triggers,
        "thresholds": thresholds,
        "formula": "Instability = 1 if (F < τ₁) ∨ (C < τ₂) ∨ (R < τ₃) else 0",
        "interpretation": _interpret_instability(instability, reasons, triggers),
    }


def _interpret_instability(instability: int, reasons: list, triggers: dict) -> str:
    if instability == 1:
        trigger_names = [k for k, v in triggers.items() if v]
        cn_map = {"flow": "光流连续性", "consistency": "内容一致性", "flicker": "闪烁抑制"}
        cn = [cn_map[t] for t in trigger_names]
        return f"判定为时序失稳。触发条件：{'、'.join(cn)}低于阈值。失稳对视频质量的影响：观看体验下降，存在可感知的跳帧/变形/闪烁。"
    else:
        return "未检测到时序失稳。三个时域指标均在阈值以上，帧间过渡平滑。"
