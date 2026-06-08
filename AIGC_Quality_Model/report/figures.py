"""
可视化图表模块
为论文/报告生成各类型图表
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_radar_chart(scores_dict: dict, title: str = "质量多维度雷达图") -> plt.Figure:
    """五维雷达图：语义保真、技术质量、结构完整、类型专属、综合得分"""
    categories = ["语义保真 S", "技术质量 T", "结构完整 C", "综合得分 Q", "等级"]
    values = [
        scores_dict.get("semantic_score", 0) * 100,
        scores_dict.get("technical_score", 0) * 100,
        scores_dict.get("structure_score", 0) * 100,
        scores_dict.get("final_score", 0) * 100,
        {"A": 90, "B": 75, "C": 55, "D": 38, "E": 20}.get(scores_dict.get("grade", "C"), 55),
    ]

    N = len(categories)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    values_plot = values + values[:1]
    angles_plot = angles + angles[:1]

    fig, ax = plt.subplots(figsize=(5, 5), subplot_kw={"projection": "polar"})
    ax.fill(angles_plot, values_plot, alpha=0.25, color="#2196F3")
    ax.plot(angles_plot, values_plot, "o-", color="#1565C0", linewidth=2, markersize=6)
    for a, v in zip(angles, values):
        ax.annotate(f"{v:.0f}", (a, v + 4), ha="center", fontsize=8, color="#333")
    ax.set_xticks(angles)
    ax.set_xticklabels(categories, fontsize=9)
    ax.set_ylim(0, 100)
    ax.set_yticks([20, 40, 60, 80, 100])
    ax.set_yticklabels(["20", "40", "60", "80", "100"], fontsize=7, color="gray")
    ax.set_title(title, pad=15, fontsize=11, fontweight="bold")
    plt.tight_layout()
    return fig


def plot_sensitivity_heatmap(all_results: list) -> plt.Figure:
    """敏感性热力图：内容类型 × 质量维度"""
    if not all_results:
        return None
    metrics = ["semantic_score", "technical_score", "structure_score"]
    metric_labels = ["语义保真 S", "技术质量 T", "结构完整 C"]
    sub_metrics = ["sharpness", "noise", "artifact", "edge", "shape", "symmetry"]
    sub_labels = ["清晰度", "噪声", "伪影", "边缘连续", "形状紧致", "对称性"]

    all_metrics = metrics + sub_metrics
    all_labels = metric_labels + sub_labels

    rows, row_labels = [], []
    for r in all_results:
        row = [r.get(m, 0) * 100 if m in metrics else _extract_sub_score(r, m) * 100 for m in all_metrics]
        rows.append(row)
        type_cn = {"portrait": "人物", "landscape": "风景", "illustration": "插画", "product": "产品"}
        row_labels.append(f"{type_cn.get(r.get('img_type', ''), '?')} {r.get('name', '')[:8]}")

    data = np.array(rows)
    fig, ax = plt.subplots(figsize=(11, max(3, len(data) * 0.7)))
    im = ax.imshow(data, aspect="auto", cmap="RdYlGn", vmin=0, vmax=100)
    ax.set_xticks(range(len(all_labels)))
    ax.set_xticklabels(all_labels, fontsize=8, rotation=30, ha="right")
    ax.set_yticks(range(len(row_labels)))
    ax.set_yticklabels(row_labels, fontsize=9)
    for i in range(len(data)):
        for j in range(len(all_metrics)):
            color = "white" if data[i, j] < 40 or data[i, j] > 65 else "black"
            ax.text(j, i, f"{data[i, j]:.0f}", ha="center", va="center", fontsize=7, color=color)
    ax.set_title("内容类型 × 质量维度 敏感性热力图", fontsize=12, fontweight="bold")
    plt.colorbar(im, ax=ax, shrink=0.8, label="得分 (0-100)")
    plt.tight_layout()
    return fig


def plot_comparison_bar(all_results: list) -> plt.Figure:
    """跨类型综合得分对比柱状图"""
    if not all_results:
        return None
    type_cn = {"portrait": "人物", "landscape": "风景", "illustration": "插画", "product": "产品"}
    labels = [f"{type_cn.get(r['img_type'], r['img_type'])}\n{r['name'][:8]}" for r in all_results]
    final_scores = [r["final_score"] * 100 for r in all_results]
    s_scores = [r["semantic_score"] * 100 for r in all_results]
    t_scores = [r["technical_score"] * 100 for r in all_results]
    c_scores = [r["structure_score"] * 100 for r in all_results]

    x = np.arange(len(labels))
    w = 0.2
    fig, ax = plt.subplots(figsize=(max(8, len(labels) * 1.2), 5))
    ax.bar(x - 1.5*w, final_scores, w, label="综合得分 Q", color="#1565C0")
    ax.bar(x - 0.5*w, s_scores, w, label="语义保真 S", color="#43A047")
    ax.bar(x + 0.5*w, t_scores, w, label="技术质量 T", color="#FB8C00")
    ax.bar(x + 1.5*w, c_scores, w, label="结构完整 C", color="#E53935")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("得分 (0-100)", fontsize=10)
    ax.set_title("跨内容类型质量评分对比", fontsize=12, fontweight="bold")
    ax.legend(fontsize=8, loc="lower right")
    ax.set_ylim(0, 105)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    return fig


def plot_cv_bar_chart(cv_results: list) -> plt.Figure:
    """变异系数柱状图 — 展示各指标敏感性"""
    if not cv_results:
        return None
    names = [r["metric"] for r in cv_results]
    cvs = [r["cv"] for r in cv_results]
    colors = ["#E53935" if cv > 0.3 else "#FB8C00" if cv > 0.15 else "#43A047" for cv in cvs]

    fig, ax = plt.subplots(figsize=(10, 4.5))
    bars = ax.barh(names, cvs, color=colors, alpha=0.85)
    ax.axvline(x=0.15, color="#43A047", linestyle="--", linewidth=1, label="低敏感性 (CV=0.15)")
    ax.axvline(x=0.30, color="#E53935", linestyle="--", linewidth=1, label="高敏感性 (CV=0.30)")
    for bar, cv in zip(bars, cvs):
        ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2,
                f"{cv:.3f}", va="center", fontsize=9)
    ax.set_xlabel("变异系数 CV = σ/μ", fontsize=10)
    ax.set_title("各质量维度的跨类型敏感性 (变异系数)", fontsize=12, fontweight="bold")
    ax.legend(fontsize=8, loc="lower right")
    ax.invert_yaxis()
    plt.tight_layout()
    return fig


def plot_flow_chart(flow_result: dict) -> plt.Figure:
    """光流连续性时序图"""
    scores = flow_result.get("scores", [])
    mags = flow_result.get("flow_magnitudes", [])
    if not scores:
        fig, ax = plt.subplots()
        ax.text(0.5, 0.5, "数据不足", ha="center", va="center")
        return fig

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6))

    ax1.plot(range(len(mags)), mags, "o-", color="#1565C0", markersize=4, linewidth=1.5)
    ax1.set_ylabel("光流幅度 |Flow|", fontsize=10)
    ax1.set_title("光流幅度序列", fontsize=11)
    ax1.grid(alpha=0.3)

    x = list(range(1, len(scores) + 1))
    colors = ["#E53935" if s < 0.50 else "#2196F3" for s in scores]
    ax2.bar(x, scores, color=colors, width=0.7, alpha=0.85)
    ax2.axhline(y=0.50, color="#E53935", linestyle="--", linewidth=1.5, label="失稳阈值 τ₁=0.50")
    ax2.set_xlabel("帧对序号", fontsize=10)
    ax2.set_ylabel("光流连续性 F(t)", fontsize=10)
    ax2.set_title("光流连续性得分 (Farneback 密集光流)", fontsize=11, fontweight="bold")
    ax2.legend(fontsize=8)
    ax2.set_ylim(0, 1.05)
    ax2.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    return fig


def plot_flicker_chart(flicker_result: dict) -> plt.Figure:
    """闪烁检测图"""
    diffs = flicker_result.get("luminance_diffs", [])
    lums = flicker_result.get("luminance", [])
    if not diffs:
        fig, ax = plt.subplots()
        ax.text(0.5, 0.5, "数据不足", ha="center", va="center")
        return fig

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 5.5))

    ax1.plot(range(len(lums)), lums, "o-", color="#1565C0", markersize=3, linewidth=1.2)
    ax1.set_ylabel("帧均亮度 L(t)", fontsize=10)
    ax1.set_title("帧间亮度序列", fontsize=11)
    ax1.grid(alpha=0.3)

    x_diff = list(range(1, len(diffs) + 1))
    colors = ["#E53935" if d > 0.05 else "#43A047" for d in diffs]
    ax2.bar(x_diff, diffs, color=colors, width=0.7, alpha=0.85)
    ax2.axhline(y=0.05, color="#E53935", linestyle="--", linewidth=1, label="闪烁警戒线 (5%)")
    ax2.set_xlabel("帧对序号", fontsize=10)
    ax2.set_ylabel("|ΔL| / (Lmax-Lmin)", fontsize=10)
    ax2.set_title("帧间亮度差分 (闪烁检测)", fontsize=11, fontweight="bold")
    ax2.legend(fontsize=8)
    ax2.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    return fig


def _extract_sub_score(result: dict, key: str) -> float:
    """从raw结果中提取子指标得分"""
    tech_raw = result.get("technical_raw", {})
    struct_raw = result.get("structure_raw", {})
    for raw in [tech_raw, struct_raw]:
        if key in raw and isinstance(raw[key], dict):
            return raw[key].get("score", 0)
    return result.get(key, 0)
