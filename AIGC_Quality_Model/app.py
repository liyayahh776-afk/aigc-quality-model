#!/usr/bin/env python3
"""
AIGC质量评估 —— 中青杯2026 B题 数学建模解决方案
二代项目：基于纠正.pdf 完全重建

三问题结构：
  问题1：NR-IQA数学模型（语义保真/技术质量/结构完整性 + 综合质量指数）
  问题2：8张图片批量评估 + 敏感性分析 + 跨模型对比
  问题3：视频时序质量模型（光流/一致性/闪烁/失稳判定）
"""
#修改这是第三次
import streamlit as st
import numpy as np
import cv2
import matplotlib.pyplot as plt
from PIL import Image
import torch
import open_clip
import os
import sys
import tempfile
import warnings
from datetime import datetime

warnings.filterwarnings("ignore")
print("程序开始运行")

# 将当前目录加入路径，支持包内导入
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from image.image_loader import load_image_from_bytes, preprocess_image
from image.feature_extract import classify_image_type, TYPE_LABELS
from image.image_score import score_single_image
from models.technical_model import compute_technical_quality
from models.structure_model import compute_structure_integrity
from models.semantic_model import compute_semantic_fidelity
from models.image_quality_model import compute_image_quality_index
from models.video_quality_model import compute_video_quality_index
from analysis.entropy_weight import compute_quality_weights
from analysis.sensitivity_analysis import compute_sensitivity_by_type
from analysis.cross_validation import compare_weighting_schemes
from report.figures import (
    plot_radar_chart, plot_sensitivity_heatmap, plot_comparison_bar,
    plot_cv_bar_chart, plot_flow_chart, plot_flicker_chart,
)
from report.export import save_image_results, save_video_results
from video.frame_extract import extract_frames, get_video_info
from video.optical_flow import compute_optical_flow_continuity
from video.consistency import compute_content_consistency
from video.flicker import compute_flicker
from video.instability import judge_instability

st.set_page_config(page_title="AIGC质量评估 - 中青杯B题", layout="wide")

# ── 全局配置 ──
plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "Heiti SC", "PingFang SC", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
DEVICE = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")

RESULT_CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "image_results.csv")
VIDEO_CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "video_results.csv")


# ── CLIP 模型加载（缓存） ──
@st.cache_resource
def load_clip():
    model, preprocess, _ = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k")
    model = model.to(DEVICE).eval()
    return model, preprocess


# ============================================================
#  问题1：NR-IQA 数学模型
# ============================================================
def render_problem1_formulas():
    """渲染问题1的完整数学建模公式"""
    st.markdown("""
    ## 问题1：无参考图像质量评价 (NR-IQA) 数学模型

    ### 一、三层质量评价体系

    #### 1.1 语义保真度 S

    $$
    S = \\alpha_1 S_{subject} + \\alpha_2 S_{attribute} + \\alpha_3 S_{scene} + \\alpha_4 S_{style}
    $$

    | 符号 | 子维度 | 计算方法 | 物理意义 |
    |:---:|--------|---------|---------|
    | $S_{subject}$ | 主体清晰度 | CLIP零样本分类Top-1置信度 | 主体语义是否明确可辨 |
    | $S_{attribute}$ | 属性质量 | $\\sqrt{V_{sat} \\times B_{balance}}$ | 色彩丰富度与曝光均衡度 |
    | $S_{scene}$ | 场景质量 | 构图平衡度 + 空间复杂度 | 视觉重量分布与场景信息量 |
    | $S_{style}$ | 风格一致性 | CLIP风格分类置信度 | 艺术风格是否鲜明一致 |

    > **为什么不需要用户输入提示词？** NR-IQA (No-Reference IQA) 中的"无参考"意味着不依赖参考图像。
    主体清晰度通过CLIP零样本分类置信度衡量——高质量图像语义明确，分类置信度高；低质量
    图像语义模糊，分类置信度低。属性、场景、风格维度均从图像本身提取特征，完全无需文本输入。

    #### 1.2 技术质量 T

    $$
    T = \\beta_1 T_{sharp} + \\beta_2 T_{noise} + \\beta_3 T_{artifact}
    $$

    $$
    T_{sharp} = \\frac{\\text{Var}(\\nabla^2 I)}{500}, \\quad
    T_{noise} = \\frac{1}{1 + \\sigma_r^2 / 100}, \\quad
    T_{artifact} = \\frac{E_{low}}{E_{total}} \\times 2
    $$

    | 符号 | 含义 | 物理/统计解释 |
    |:---:|------|-------------|
    | $T_{sharp}$ | 清晰度 | 拉普拉斯方差——二阶梯度反映边缘锐度。分母500为归一化常数 |
    | $T_{noise}$ | 噪声水平 | 高斯残差方差倒数——$\\sigma_r^2$ ↑ → 噪声越大 → 得分越低 |
    | $T_{artifact}$ | 伪影程度 | FFT低频能量比——AI生成常有高频伪影 → $E_{low}/E_{total}$ ↓ |

    #### 1.3 结构完整性 C

    $$
    C = \\gamma_1 C_{edge} + \\gamma_2 C_{shape} + \\gamma_3 C_{sym}
    $$

    $$
    C_{edge} = \\frac{L_{max}}{L_{total}} \\times 5, \\quad
    C_{shape} = \\text{mean}\\left(\\frac{4\\pi A_i}{P_i^2}\\right), \\quad
    C_{sym} = 1 - \\frac{\\|I - \\text{flip}(I)\\|_1}{\\|I\\|_1}
    $$

    | 符号 | 含义 | 物理/统计解释 |
    |:---:|------|-------------|
    | $C_{edge}$ | 边缘连续性 | 最长轮廓占比——AI生成边缘常断裂 → $L_{max}/L_{total}$ ↓ |
    | $C_{shape}$ | 形状紧致度 | 等周长圆面积比——圆形≈1，畸形形状≈0（检测AI手部/肢体畸形） |
    | $C_{sym}$ | 对称性 | 水平翻转L1差——AI人脸常不对称 → 差异大 → 得分低 |

    ### 二、综合质量指数

    $$
    Q = w_1 S + w_2 T + w_3 C
    $$

    权重 $w_i$ 通过**熵权法**客观确定：信息熵衡量指标离散度，离散越大 → 权重越高。
    默认权重 $w_1=0.35, w_2=0.30, w_3=0.35$（可基于实际数据动态调整）。

    > **归一化**：$Q' = Q \\times 100$ 映射到 $[0, 100]$ 分制。
    """, unsafe_allow_html=True)


def problem1_tab():
    """问题1：模型展示 + 单张图像验证"""
    st.title("问题 1：NR-IQA 数学模型")

    with st.expander("数学模型完整定义（公式 + 物理意义）", expanded=True):
        render_problem1_formulas()

    st.markdown("---")
    st.subheader("模型验证：上传单张图像测试")

    test_file = st.file_uploader("上传一张 AI 生成图像", type=["png", "jpg", "jpeg", "webp", "bmp"],
                                 key="p1_uploader")

    if test_file and st.button("运行评估", type="primary", key="p1_run"):
        with st.spinner("正在计算... (首次需加载CLIP模型约30秒)"):
            model, preprocess = load_clip()
            file_bytes = test_file.read()
            result = score_single_image(file_bytes, model, preprocess, DEVICE)

            if "error" in result:
                st.error(result["error"])
                return

            # 结果展示
            col1, col2 = st.columns([1, 1])
            with col1:
                st.image(file_bytes, caption=f"识别类型: {result['type_cn']} (置信度 {result['type_confidence']:.1%})",
                         width=350)
            with col2:
                fig = plot_radar_chart(result, "质量五维雷达图")
                st.pyplot(fig)

            st.markdown(f"### 综合质量指数：**{result['final_score_100']:.1f} / 100** ({result['grade']})")

            # 展开公式计算过程
            with st.expander("查看完整计算过程（公式展开）", expanded=True):
                _render_score_detail(result)


def _render_score_detail(result: dict):
    """渲染单张图像的详细计算过程"""
    sem = result.get("semantic_raw", {})
    tech = result.get("technical_raw", {})
    struct = result.get("structure_raw", {})
    qual = result.get("quality_raw", {})

    st.markdown("#### 语义保真度")
    st.latex(sem.get("formula", ""))
    st.latex(sem.get("formula_expanded", ""))
    st.caption(f"解释：{sem.get('interpretation', '')}")

    st.markdown("#### 技术质量")
    st.latex(tech.get("formula", ""))
    st.latex(tech.get("formula_expanded", ""))
    st.caption(f"解释：{tech.get('interpretation', '')}")
    for key in ["sharpness", "noise", "artifact"]:
        sub = tech.get(key, {})
        st.caption(f"- {sub.get('formula', key)}: {sub.get('interpretation', '')}")

    st.markdown("#### 结构完整性")
    st.latex(struct.get("formula", ""))
    st.latex(struct.get("formula_expanded", ""))
    st.caption(f"解释：{struct.get('interpretation', '')}")
    for key in ["edge", "shape", "symmetry"]:
        sub = struct.get(key, {})
        st.caption(f"- {sub.get('formula', key)}: {sub.get('interpretation', '')}")

    st.markdown("#### 综合质量指数")
    st.latex(qual.get("formula", ""))
    st.latex(qual.get("formula_expanded", ""))
    st.caption(f"等级：{qual.get('grade', '')} — {qual.get('interpretation', '')}")


# ============================================================
#  问题2：批量评估 + 敏感性分析 + 跨模型对比
# ============================================================
def problem2_tab():
    """问题2：8张图片批量评估 + 敏感性分析 + 跨模型对比"""
    st.title("问题 2：批量图像质量评估与分析")

    st.markdown("""
    **要求**：对附件1提供的8张AI生成图像进行评估，样本需覆盖：
    写实风景、人物肖像、艺术插画、产品渲染四种内容类型，且每种类型包含高、中、低三个质量等级。

    基于问题1的模型，输出各图像的质量评估结果，分析内容类型对不同维度指标敏感性的影响，
    并通过跨模型对比分析评估结果的可靠性。
    """)

    # ── 上传区 ──
    uploaded_files = st.file_uploader(
        "上传附件1的8张AI生成图像（支持批量）",
        type=["png", "jpg", "jpeg", "webp", "bmp"],
        accept_multiple_files=True,
        key="p2_uploader",
    )

    if uploaded_files and st.button("开始批量评估", type="primary", key="p2_run"):
        model, preprocess = load_clip()
        all_results = []
        progress = st.progress(0)

        for i, f in enumerate(uploaded_files):
            file_bytes = f.read()
            result = score_single_image(file_bytes, model, preprocess, DEVICE)
            result["name"] = f.name
            all_results.append(result)
            progress.progress((i + 1) / len(uploaded_files))

        save_image_results(all_results, RESULT_CSV)
        st.success(f"完成！共评估 {len(all_results)} 张图像，结果已保存至 `{RESULT_CSV}`")

        # ── 按类型分组排序 ──
        type_order = {"landscape": 0, "portrait": 1, "illustration": 2, "product": 3}
        all_results.sort(key=lambda r: (type_order.get(r.get("img_type"), 99), -r.get("final_score", 0)))

        # ── 结果总览表 ──
        st.markdown("---")
        st.header("各图像质量评估结果")

        table_data = []
        for i, r in enumerate(all_results):
            table_data.append({
                "序号": i + 1,
                "图像": r["name"],
                "类型": r["type_cn"],
                "S (语义)": f"{r['semantic_score']*100:.1f}",
                "T (技术)": f"{r['technical_score']*100:.1f}",
                "C (结构)": f"{r['structure_score']*100:.1f}",
                "★ 综合 Q": f"{r['final_score_100']:.1f}",
                "等级": r["grade"],
            })
        st.dataframe(table_data, use_container_width=True)

        # ── 综合对比图 ──
        st.subheader("跨内容类型质量评分对比")
        fig_bar = plot_comparison_bar(all_results)
        if fig_bar:
            st.pyplot(fig_bar)

        # ── 逐张详情 ──
        st.markdown("---")
        st.header("各图像详细分析")
        for i, r in enumerate(all_results):
            with st.expander(f"图像 {i+1}: {r['name']} — {r['type_cn']} — Q={r['final_score_100']:.1f} ({r['grade']})"):
                c1, c2 = st.columns([1, 1])
                with c1:
                    _render_score_detail(r)
                with c2:
                    fig = plot_radar_chart(r, f"雷达图: {r['name'][:15]}")
                    st.pyplot(fig)

        # ── 问题2核心：敏感性分析 ──
        st.markdown("---")
        st.header("内容类型敏感性分析")

        st.markdown("""
        **敏感性分析目标**：量化不同内容类型对各质量维度的敏感性差异。

        **核心指标 — 变异系数 (CV)**：
        $$
        CV = \\frac{\\sigma}{\\mu}
        $$
        其中 $\\sigma$ 为标准差，$\\mu$ 为均值。
        CV > 0.30 → 高敏感性（受内容类型影响大）
        CV < 0.15 → 低敏感性（跨类型稳定）
        """)

        sens_result = compute_sensitivity_by_type(all_results)

        # CV表
        st.subheader("各维度变异系数 (CV) 分析")
        cv_data = []
        for item in sens_result["cv_analysis"]:
            cv_data.append({
                "指标": item["metric"],
                "均值": f"{item['mean']:.3f}",
                "标准差": f"{item['std']:.3f}",
                "变异系数 CV": f"{item['cv']:.3f}",
                "敏感性等级": item["sensitivity_level"],
            })
        st.dataframe(cv_data, use_container_width=True)

        # CV图
        fig_cv = plot_cv_bar_chart(sens_result["cv_analysis"])
        if fig_cv:
            st.pyplot(fig_cv)

        # 热力图
        st.subheader("内容类型 × 质量维度 热力图")
        fig_heat = plot_sensitivity_heatmap(all_results)
        if fig_heat:
            st.pyplot(fig_heat)

        # 偏导数分析
        st.subheader("偏导数分析：∂Q/∂S, ∂Q/∂T, ∂Q/∂C")
        if sens_result.get("partial_derivatives"):
            pd_data = []
            type_cn = {"portrait": "人物肖像", "landscape": "写实风景",
                       "illustration": "艺术插画", "product": "产品渲染"}
            for img_type, pds in sens_result["partial_derivatives"].items():
                pd_data.append({
                    "类型": type_cn.get(img_type, img_type),
                    "∂Q/∂S": f"{pds['dQ/dS']:.3f}",
                    "∂Q/∂T": f"{pds['dQ/dT']:.3f}",
                    "∂Q/∂C": f"{pds['dQ/dC']:.3f}",
                    "最敏感维度": max(pds, key=pds.get).replace("dQ/d", ""),
                })
            st.dataframe(pd_data, use_container_width=True)

        # 敏感性文字总结
        st.markdown(sens_result.get("summary", ""))

        # ── 熵权法权重 ──
        st.markdown("---")
        st.header("熵权法客观权重计算")
        ew_result = compute_quality_weights(all_results)
        st.markdown(ew_result.get("formula", ""))
        if ew_result.get("entropy_values"):
            st.json(ew_result["entropy_values"])

        # ── 跨模型对比验证 ──
        st.markdown("---")
        st.header("跨模型对比验证")

        st.markdown("""
        对比四种权重方案，验证模型结论的可靠性：
        - **W1 熵权法**：数据驱动客观权重
        - **W2 等权重**：w_S = w_T = w_C = 1/3
        - **W3 技术优先**：w_T = 0.50（强调技术质量）
        - **W4 结构优先**：w_C = 0.50（强调结构完整性）

        通过 Spearman 秩相关系数衡量不同方案下排序的一致性。
        """)

        cv_result = compare_weighting_schemes(all_results)
        if "schemes" in cv_result:
            cv_data = []
            for name, info in cv_result["schemes"].items():
                cv_data.append({
                    "方案": name,
                    "平均分": f"{info['mean']:.1f}",
                    "标准差": f"{info['std']:.1f}",
                    "排名序列": str(info["ranks"]),
                })
            st.dataframe(cv_data, use_container_width=True)

            st.subheader("排序一致性 (Spearman ρ)")
            for scheme, rho in cv_result.get("rank_consistency", {}).items():
                st.metric(f"{scheme} vs W1熵权法", f"ρ = {rho:.3f}",
                         delta="一致" if rho > 0.8 else ("中等" if rho > 0.6 else "偏差"))

            st.markdown(cv_result.get("interpretation", ""))


# ============================================================
#  问题3：视频时序质量模型
# ============================================================
def render_problem3_formulas():
    """渲染问题3的数学建模公式"""
    st.markdown("""
    ## 问题3：视频时序质量评估模型

    ### 核心公式

    #### 视频综合质量指数

    $$
    V = \\lambda_1 Q_{single} + \\lambda_2 F_{flow} + \\lambda_3 C_{cons} + \\lambda_4 R_{flicker}
    $$

    默认权重：$\\lambda_1=0.30, \\lambda_2=0.30, \\lambda_3=0.20, \\lambda_4=0.20$

    #### 光流连续性 F

    **Farneback 密集光流**计算相邻帧像素运动向量：

    $$
    \\mathbf{F}_t = (u_t, v_t) = \\text{Farneback}(\\text{Frame}_t, \\text{Frame}_{t+1})
    $$

    $$
    F = 1 - \\frac{1}{T-2}\\sum_{t=2}^{T-1}\\frac{|\\mathbf{F}_t - \\mathbf{F}_{t-1}|}{|\\mathbf{F}_t| + \\epsilon}
    $$

    > **改进**：传统光流法基于亮度恒定假设，AI生成视频可能存在亮度突变。
    本算法使用光流幅度的相对变化率而非绝对差，有效抑制整体亮度漂移的干扰。

    #### 内容一致性 C

    $$
    C = \\frac{1}{T-1}\\sum_{t=1}^{T-1}\\cos(\\mathbf{h}_t, \\mathbf{h}_{t+1})
    $$

    其中 $\\mathbf{h}_t$ 为第 $t$ 帧的 RGB 三维直方图 (16³=4096 bins) 归一化向量。

    #### 闪烁抑制 R

    $$
    R = 1 - \\frac{1}{T-1}\\sum_{t=1}^{T-1}\\frac{|L_t - L_{t-1}|}{L_{max} - L_{min} + \\epsilon}
    $$

    其中 $L_t$ 为第 $t$ 帧的灰度均值。

    #### 时序失稳判定（论文创新点）

    $$
    \\text{Instability} = \\begin{cases}
    1, & F < \\tau_1 \\;\\lor\\; C < \\tau_2 \\;\\lor\\; R < \\tau_3 \\\\
    0, & \\text{otherwise}
    \\end{cases}
    $$

    阈值：$\\tau_1 = 0.50, \\tau_2 = 0.60, \\tau_3 = 0.70$（统计经验阈值）。

    > **物理意义**：三重条件采用OR关系——视频观感由最差时刻决定（短板效应）。
    任一指标跌破阈值即判定时序失稳，确保不遗漏任何类型的时域缺陷。
    """, unsafe_allow_html=True)


def problem3_tab():
    """问题3：视频时序质量评估"""
    st.title("问题 3：视频时序质量评估")

    with st.expander("视频时序质量数学模型（完整公式）", expanded=True):
        render_problem3_formulas()

    st.markdown("---")

    video_file = st.file_uploader("上传测试视频（如附件2的车流视频）",
                                  type=["mp4", "avi", "mov", "mkv", "webm"], key="p3_uploader")

    if video_file and st.button("开始视频评估", type="primary", key="p3_run"):
        with st.spinner("处理中... (抽帧 + 光流计算)"):
            # 保存临时文件
            tmp_path = os.path.join(tempfile.gettempdir(), f"aigc_video_{datetime.now().timestamp()}.mp4")
            with open(tmp_path, "wb") as f:
                f.write(video_file.read())

            video_info = get_video_info(tmp_path)
            frames = extract_frames(tmp_path)
            os.unlink(tmp_path)

            if len(frames) < 2:
                st.error("视频帧数不足，无法评估")
                return

            st.info(f"视频信息：{video_info['width']}×{video_info['height']}, "
                    f"{video_info['fps']:.1f} FPS, {video_info['duration']:.1f}秒, "
                    f"总帧数 {video_info['frame_count']}, 抽帧 {len(frames)} 张")

            # ── 单帧质量 ──
            model_clip, preprocess_clip = load_clip()
            sample_indices = np.linspace(0, len(frames) - 1, min(8, len(frames)), dtype=int)
            single_scores = []
            for idx in sample_indices:
                prep = preprocess_image(cv2.cvtColor(frames[idx], cv2.COLOR_RGB2BGR))
                tech = compute_technical_quality(prep["gray"])
                struct = compute_structure_integrity(prep["gray"])
                single_scores.append((tech["score"] + struct["score"]) / 2)
            single_frame_score = np.mean(single_scores)

            # ── 时域分析 ──
            flow_result = compute_optical_flow_continuity(frames)
            cons_result = compute_content_consistency(frames)
            flicker_result = compute_flicker(frames)

            # ── 失稳判定 ──
            inst_result = judge_instability(
                flow_result["mean_score"], cons_result["score"], flicker_result["score"]
            )

            # ── 综合得分 ──
            video_quality = compute_video_quality_index(
                single_frame_score,
                flow_result["mean_score"],
                cons_result["score"],
                flicker_result["score"],
                inst_result["instability"],
                inst_result["reasons"],
            )

            # 保存结果
            save_video_results(video_quality, video_file.name, VIDEO_CSV)

        # ── 结果展示 ──
        st.markdown("---")
        st.header("视频时序评估结果")

        # 失稳判定
        if inst_result["instability"] == 1:
            st.error("### 判定结论：该视频出现时序失稳现象！")
        else:
            st.success("### 判定结论：该视频未出现时序失稳现象")

        # 指标卡片
        col_a, col_b, col_c, col_d = st.columns(4)
        with col_a:
            st.metric("单帧质量 Q_single", f"{single_frame_score:.3f}")
        with col_b:
            st.metric("光流连续性 F", f"{flow_result['mean_score']:.3f}",
                      delta=f"阈值 τ₁=0.50", delta_color="off")
        with col_c:
            st.metric("内容一致性 C", f"{cons_result['score']:.3f}",
                      delta=f"阈值 τ₂=0.60", delta_color="off")
        with col_d:
            st.metric("闪烁抑制 R", f"{flicker_result['score']:.3f}",
                      delta=f"阈值 τ₃=0.70", delta_color="off")

        st.markdown(f"### ★ 视频综合质量：{video_quality['score_100']:.1f} / 100")

        if inst_result["reasons"]:
            st.error("**失稳原因**：")
            for reason in inst_result["reasons"]:
                st.markdown(f"- {reason}")

        # 公式展开
        with st.expander("查看完整计算过程（公式展开）"):
            st.latex(video_quality["formula"])
            st.latex(video_quality["formula_expanded"])
            st.caption(video_quality["interpretation"])
            st.markdown("**失稳判定公式**")
            st.latex(inst_result["formula"])
            st.caption(inst_result["interpretation"])

        # 可视化
        st.subheader("光流连续性分析")
        st.pyplot(plot_flow_chart(flow_result))

        st.subheader("帧间亮度闪烁检测")
        st.pyplot(plot_flicker_chart(flicker_result))

        st.markdown(f"> 结果已保存至 `{VIDEO_CSV}`")


# ============================================================
#  主入口
# ============================================================
def main():
    st.sidebar.title("AIGC质量评估系统")
    st.sidebar.markdown("*2026中青杯 B题 — 数学建模方案*")

    page = st.sidebar.radio(
        "导航",
        ["问题1：NR-IQA 数学模型", "问题2：批量评估 & 敏感性分析", "问题3：视频时序质量评估"],
    )

    st.sidebar.markdown("---")
    st.sidebar.markdown(f"**计算设备**: `{DEVICE}`")
    st.sidebar.markdown(f"**图像结果**: `image_results.csv`")
    st.sidebar.markdown(f"**视频结果**: `video_results.csv`")
    st.sidebar.markdown("---")
    st.sidebar.caption("NR-IQA = 无参考图像质量评价，无需输入提示词")

    if "问题1" in page:
        problem1_tab()
    elif "问题2" in page:
        problem2_tab()
    else:
        problem3_tab()


if __name__ == "__main__":
    main()
