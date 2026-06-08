"""
敏感性分析 Sensitivity Analysis
分析内容类型对不同维度指标的敏感性差异。

核心方法：变异系数 (CV) + 偏导数模拟 (∂Q/∂S, ∂Q/∂T, ∂Q/∂C)
"""

import numpy as np


def compute_sensitivity_by_type(all_results: list) -> dict:
    """
    对批量评估结果进行敏感性分析。

    1. 变异系数分析：CV = σ/μ，识别高敏感性指标
    2. 按内容类型分组：分析各类型对不同维度的敏感性模式
    3. 偏导数模拟：改变各维度权重，观察Q的变化幅度
    """
    if not all_results:
        return {"error": "无评估结果"}

    # ── 1. 变异系数分析 ──
    metrics_keys = ["semantic_score", "technical_score", "structure_score"]
    metric_names = ["语义保真度 S", "技术质量 T", "结构完整性 C"]

    # 也包含子指标
    sub_metrics_keys = ["sharpness", "noise", "artifact", "edge", "shape", "symmetry"]
    sub_metric_names = ["清晰度", "噪声", "伪影", "边缘连续性", "形状紧致度", "对称性"]

    cv_results = []
    for mk, mn in zip(metrics_keys + sub_metrics_keys, metric_names + sub_metric_names):
        vals = []
        for r in all_results:
            if mk in ["semantic_score", "technical_score", "structure_score"]:
                vals.append(r[mk])
            else:
                # 子指标在 raw 结果中
                tech_raw = r.get("technical_raw", {})
                struct_raw = r.get("structure_raw", {})
                if mk in tech_raw:
                    vals.append(tech_raw[mk]["score"])
                elif mk in struct_raw:
                    vals.append(struct_raw[mk]["score"])
                elif isinstance(r.get(mk), dict):
                    vals.append(r[mk]["score"])
                else:
                    vals.append(r.get(mk, 0))

        mean_v = np.mean(vals)
        std_v = np.std(vals)
        cv = std_v / (mean_v + 1e-10)
        cv_results.append({
            "metric": mn,
            "mean": mean_v,
            "std": std_v,
            "cv": cv,
            "sensitivity_level": "高 ▲" if cv > 0.3 else ("中 ■" if cv > 0.15 else "低 ▼"),
        })

    # ── 2. 按内容类型分组分析 ──
    type_groups = {}
    for r in all_results:
        t = r.get("img_type", "unknown")
        if t not in type_groups:
            type_groups[t] = []
        type_groups[t].append(r)

    type_sensitivity = {}
    for img_type, group in type_groups.items():
        if len(group) < 2:
            continue
        type_cv = {}
        for mk, mn in zip(metrics_keys, metric_names):
            vals = [r[mk] for r in group]
            type_cv[mn] = np.std(vals) / (np.mean(vals) + 1e-10)
        type_sensitivity[img_type] = type_cv

    # ── 3. 偏导数模拟：改变权重看Q的变化 ──
    # 基于当前权重，对各维度分数做±20%扰动，计算Q的敏感度
    partial_derivatives = {}
    for img_type, group in type_groups.items():
        if not group:
            continue
        # 取该类型的均值代表
        mean_S = np.mean([r["semantic_score"] for r in group])
        mean_T = np.mean([r["technical_score"] for r in group])
        mean_C = np.mean([r["structure_score"] for r in group])

        base_w = {"semantic": 0.35, "technical": 0.30, "structure": 0.35}
        base_Q = base_w["semantic"] * mean_S + base_w["technical"] * mean_T + base_w["structure"] * mean_C

        # ∂Q/∂S ≈ Q(S+δS) - Q(S)  (保持T,C不变)
        delta = 0.20
        dQ_dS = abs((base_w["semantic"] * mean_S * (1 + delta) + base_w["technical"] * mean_T + base_w["structure"] * mean_C) - base_Q) / (mean_S * delta + 1e-10)
        dQ_dT = abs((base_w["semantic"] * mean_S + base_w["technical"] * mean_T * (1 + delta) + base_w["structure"] * mean_C) - base_Q) / (mean_T * delta + 1e-10)
        dQ_dC = abs((base_w["semantic"] * mean_S + base_w["technical"] * mean_T + base_w["structure"] * mean_C * (1 + delta)) - base_Q) / (mean_C * delta + 1e-10)

        partial_derivatives[img_type] = {
            "dQ/dS": dQ_dS,
            "dQ/dT": dQ_dT,
            "dQ/dC": dQ_dC,
        }

    return {
        "cv_analysis": cv_results,
        "type_sensitivity": type_sensitivity,
        "partial_derivatives": partial_derivatives,
        "summary": _generate_sensitivity_summary(type_sensitivity, partial_derivatives),
    }


def _generate_sensitivity_summary(type_sensitivity: dict, partial_derivatives: dict) -> str:
    type_cn = {
        "portrait": "人物肖像", "landscape": "写实风景",
        "illustration": "艺术插画", "product": "产品渲染",
    }
    lines = ["### 敏感性分析结论\n"]

    for img_type, pd_vals in partial_derivatives.items():
        cn_name = type_cn.get(img_type, img_type)
        dS, dT, dC = pd_vals["dQ/dS"], pd_vals["dQ/dT"], pd_vals["dQ/dC"]
        max_dim = max(dS, dT, dC)

        if max_dim == dS:
            dominant = "语义保真度 S"
            reason = "该类型图像对语义内容和风格一致性最为敏感"
        elif max_dim == dT:
            dominant = "技术质量 T"
            reason = "该类型图像对清晰度、噪声等技术指标最为敏感"
        else:
            dominant = "结构完整性 C"
            reason = "该类型图像对几何结构和边缘质量最为敏感"

        lines.append(f"- **{cn_name}**: ∂Q/∂S={dS:.3f}, ∂Q/∂T={dT:.3f}, ∂Q/∂C={dC:.3f} → 最敏感维度为 **{dominant}**。{reason}。")

    lines.append("\n> 物理意义：偏导数 ∂Q/∂X 越大，说明Q对该维度的微小变化越敏感。这指导我们：在优化特定类型的AI生成图像时，应优先关注其最敏感的质量维度。")
    return "\n".join(lines)
