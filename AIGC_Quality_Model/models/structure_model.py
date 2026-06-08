"""
结构完整性模型 Structure Integrity Model
C = γ₁·C_edge + γ₂·C_shape + γ₃·C_sym

物理意义：检测AI生成图像常见的结构缺陷——肢体错位、手指变形、面部不对称。
"""

import numpy as np
import cv2
from skimage import feature, measure


def compute_edge_continuity(gray: np.ndarray) -> dict:
    """
    C_edge = L_max / L_total × 5

    物理意义：最长轮廓与总轮廓长度之比反映边缘的连贯性。
    AI生成图像边缘常断裂（如肢体线条不连续） → L_max/L_total ↓ → C_edge ↓。
    乘5为线性拉伸因子，使连续边缘得分趋近1.0。
    """
    edges = feature.canny(gray.astype(float), sigma=2.0)
    contours, _ = cv2.findContours(
        (edges * 255).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        return {"score": 0.3, "raw_edge_ratio": 0,
                "formula": "C_edge = L_max / L_total × 5",
                "interpretation": "未检测到有效轮廓，结构完整性极差"}
    total_len = sum(cv2.arcLength(c, False) for c in contours)
    max_len = max(cv2.arcLength(c, False) for c in contours)
    if total_len < 1:
        return {"score": 0.3, "raw_edge_ratio": 0,
                "formula": "C_edge = L_max / L_total × 5",
                "interpretation": "轮廓总长度过小"}
    ratio = max_len / total_len
    score = min(ratio * 5.0, 1.0)
    return {
        "score": score,
        "raw_edge_ratio": ratio,
        "num_contours": len(contours),
        "formula": "C_edge = L_max / L_total × 5",
        "interpretation": f"最长/总轮廓比={ratio:.3f} → 边缘连续性得分={score:.4f}。" +
                          ("边缘连续性好，物体轮廓完整" if score > 0.6 else "边缘断裂明显，疑似AI生成结构缺陷" if score < 0.3 else "边缘连续性一般")
    }


def compute_shape_compactness(gray: np.ndarray) -> dict:
    """
    C_shape = mean(4πA_i / P_i²)

    物理意义：等周长圆面积比（圆形=1.0，不规则形状<1.0）。
    AI生成常见手指/肢体畸形 → 形状不规则 → A/P² ↓ → C_shape ↓。
    """
    edges = feature.canny(gray.astype(float), sigma=2.0)
    labels = measure.label(edges, connectivity=2)
    props = measure.regionprops(labels)
    if not props:
        return {"score": 0.3, "raw_compactness": 0,
                "formula": "C_shape = mean(4πA_i / P_i²)",
                "interpretation": "未检测到有效区域"}
    compacts = []
    for p in props:
        if p.perimeter > 0 and p.area > 10:
            c = 4 * np.pi * p.area / (p.perimeter ** 2)
            compacts.append(min(c, 1.0))
    if not compacts:
        return {"score": 0.3, "raw_compactness": 0,
                "formula": "C_shape = mean(4πA_i / P_i²)",
                "interpretation": "无有效闭合区域"}
    mean_compact = np.mean(compacts)
    return {
        "score": mean_compact,
        "raw_compactness": mean_compact,
        "num_regions": len(compacts),
        "formula": "C_shape = mean(4πA_i / P_i²)",
        "interpretation": f"平均形状紧致度={mean_compact:.3f} → 形状得分={mean_compact:.4f}。" +
                          ("物体形状规则，轮廓完整" if mean_compact > 0.6 else "形状不规则，可能存在AI生成畸形" if mean_compact < 0.3 else "形状规则度一般")
    }


def compute_symmetry(gray: np.ndarray) -> dict:
    """
    C_sym = 1 - ||I - flip(I)||₁ / ||I||₁

    物理意义：水平翻转后的L1差异衡量左右对称性。
    AI生成人脸常有左右不对称（眼、嘴位置偏移） → 差异大 → C_sym ↓。
    """
    img = gray.astype(np.float64)
    flipped = np.fliplr(img)
    diff_norm = np.abs(img - flipped).sum()
    img_norm = np.abs(img).sum() + 1e-10
    ratio = diff_norm / img_norm
    score = max(0.0, 1.0 - ratio)
    return {
        "score": score,
        "raw_asymmetry": ratio,
        "formula": "C_sym = 1 - ||I - flip(I)||₁ / ||I||₁",
        "interpretation": f"不对称度={ratio:.3f} → 对称性得分={score:.4f}。" +
                          ("画面左右对称性好" if score > 0.7 else "左右不对称明显，可能为AI生成结构缺陷" if score < 0.4 else "对称性一般")
    }


def compute_structure_integrity(gray: np.ndarray, weights: dict = None) -> dict:
    """
    C = γ₁·C_edge + γ₂·C_shape + γ₃·C_sym

    物理意义：结构完整性反映AI生成图像是否存在"一眼假"的结构缺陷。
    默认权重 γ=(0.35, 0.35, 0.30)：边缘和形状权重相当，对称性略低。
    """
    if weights is None:
        weights = {"edge": 0.35, "shape": 0.35, "symmetry": 0.30}

    edge = compute_edge_continuity(gray)
    shape = compute_shape_compactness(gray)
    symmetry = compute_symmetry(gray)

    C = (weights["edge"] * edge["score"] +
         weights["shape"] * shape["score"] +
         weights["symmetry"] * symmetry["score"])

    return {
        "score": C,
        "edge": edge,
        "shape": shape,
        "symmetry": symmetry,
        "weights": weights,
        "formula": "C = γ₁·C_edge + γ₂·C_shape + γ₃·C_sym",
        "formula_expanded": f"C = {weights['edge']:.2f}×{edge['score']:.4f} + {weights['shape']:.2f}×{shape['score']:.4f} + {weights['symmetry']:.2f}×{symmetry['score']:.4f} = {C:.4f}",
        "interpretation": f"结构完整性得分 C={C:.4f}。" +
                          ("结构完整，无明显畸形" if C > 0.7 else "存在明显结构缺陷（疑似AI畸形）" if C < 0.4 else "结构完整性中等")
    }
