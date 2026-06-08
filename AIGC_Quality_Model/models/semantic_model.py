"""
语义保真度模型 Semantic Fidelity Model
S = α₁·S_subject + α₂·S_attribute + α₃·S_scene + α₄·S_style

NR-IQA核心理念：无参考图像质量评价——
语义保真度通过CLIP零样本分类+图像特征分析实现，无需用户输入提示词。
"""

import numpy as np
import cv2
from PIL import Image


def compute_subject_clarity(image_pil: Image.Image, clip_model, clip_preprocess,
                            device: str, type_labels: list) -> dict:
    """
    S_subject = CLIP零样本分类的Top-1置信度

    物理意义：CLIP模型对图像主体类别的分类置信度反映语义清晰度。
    高质量图像主体明确 → CLIP分类置信度高 → S_subject ↑
    低质量图像主体模糊 → CLIP分类置信度低 → S_subject ↑

    使用CLIP ViT-B-32对图像进行零样本分类，
    Top-1 Softmax概率作为主体语义清晰度得分。
    """
    import torch
    import open_clip

    img_tensor = clip_preprocess(image_pil).unsqueeze(0).to(device)
    tokenizer = open_clip.get_tokenizer("ViT-B-32")
    text_tensors = tokenizer(type_labels).to(device)

    with torch.no_grad():
        img_feat = clip_model.encode_image(img_tensor)
        text_feat = clip_model.encode_text(text_tensors)
        img_feat = img_feat / img_feat.norm(dim=-1, keepdim=True)
        text_feat = text_feat / text_feat.norm(dim=-1, keepdim=True)
        logits = (100.0 * img_feat @ text_feat.T).softmax(dim=-1)
        top_conf = logits.max(dim=-1)[0].item()

    return {
        "score": top_conf,
        "formula": "S_subject = max_i P(type_i | I)  (CLIP零样本分类置信度)",
        "interpretation": f"CLIP分类置信度={top_conf:.4f} → " +
                          ("主体语义明确，类别特征清晰" if top_conf > 0.7 else "主体语义模糊，类别特征不显著" if top_conf < 0.4 else "主体语义尚可")
    }


def compute_attribute_quality(prep: dict) -> dict:
    """
    S_attribute = (颜色丰富度 × 亮度均衡度)^(1/2)

    物理意义：通过HSV颜色空间统计评估图像属性质量。
    - 颜色丰富度 = 饱和度的变异系数 → 衡量色彩是否为单一色调
    - 亮度均衡度 = 1 - |均值亮度-128|/128 → 衡量曝光是否正常
    AI生成图像常见色彩单一或过曝/欠曝 → S_attribute ↓
    """
    hsv = prep["hsv"]
    lab = prep["lab"]

    # 颜色丰富度：饱和度通道的变异系数
    sat = hsv[:, :, 1].astype(np.float64)
    sat_cv = sat.std() / (sat.mean() + 1e-10)
    color_richness = min(sat_cv / 0.8, 1.0)

    # 亮度均衡度
    L = lab[:, :, 0].astype(np.float64)
    mean_L = L.mean()
    brightness_balance = 1.0 - abs(mean_L - 128.0) / 128.0

    score = np.sqrt(color_richness * brightness_balance)

    return {
        "score": score,
        "color_richness": color_richness,
        "brightness_balance": brightness_balance,
        "mean_brightness": mean_L,
        "formula": "S_attribute = sqrt(V_sat × B_balance)",
        "interpretation": f"颜色丰富度={color_richness:.3f}, 亮度均衡={brightness_balance:.3f} → S_attribute={score:.4f}。" +
                          ("色彩丰富且曝光正常" if score > 0.6 else "色彩单一或曝光异常" if score < 0.3 else "属性质量一般")
    }


def compute_scene_quality(prep: dict) -> dict:
    """
    S_scene = (构图平衡度 + 空间复杂度) / 2

    物理意义：
    - 构图平衡度：四分区域标准差的一致性 → 衡量视觉重量分布
    - 空间复杂度：Canny边缘的空间分布熵 → 衡量场景信息量
    AI生成图像常见构图失衡或场景空洞 → S_scene ↓
    """
    gray = prep["gray"]
    h, w = prep["h"], prep["w"]

    # 构图平衡度：四分区域梯度能量的一致性
    regions = [
        gray[:h//2, :w//2],
        gray[:h//2, w//2:],
        gray[h//2:, :w//2],
        gray[h//2:, w//2:],
    ]
    region_energies = [r.var() for r in regions]
    if max(region_energies) > 0:
        composition_balance = 1.0 - np.std(region_energies) / (np.mean(region_energies) + 1e-10)
    else:
        composition_balance = 0.5
    composition_balance = max(0, min(composition_balance, 1.0))

    # 空间复杂度：边缘密度 + Hough直线检测
    edges = cv2.Canny(gray, 50, 150)
    edge_density = edges.mean() / 255.0

    lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=80, minLineLength=w//4, maxLineGap=30)
    num_lines = len(lines) if lines is not None else 0
    structure_score = min(num_lines / 20.0, 1.0)

    score = (composition_balance * 0.6 + (edge_density * 0.4 + structure_score * 0.6) * 0.4)

    return {
        "score": score,
        "composition_balance": composition_balance,
        "edge_density": edge_density,
        "num_lines": num_lines,
        "formula": "S_scene = 0.6·B_comp + 0.4·(0.4·ρ_edge + 0.6·S_lines)",
        "interpretation": f"构图平衡={composition_balance:.3f}, 边缘密度={edge_density:.3f}, 检测直线数={num_lines} → S_scene={score:.4f}。" +
                          ("场景构图合理，空间信息丰富" if score > 0.6 else "场景构图失衡或内容空洞" if score < 0.3 else "场景质量一般")
    }


def compute_style_consistency(image_pil: Image.Image, clip_model, clip_preprocess,
                              device: str) -> dict:
    """
    S_style = CLIP风格分类置信度

    物理意义：使用4种风格标签进行零样本分类，Top-1置信度反映风格一致性。
    风格标签：写实摄影、人物肖像、艺术插画、产品渲染
    高置信度 → 风格鲜明 → S_style ↑
    低置信度 → 风格混杂 → S_style ↓
    """
    import torch
    import open_clip

    style_labels = [
        "a realistic photograph, photorealistic, natural lighting",
        "a portrait photo of a person, human subject, facial features",
        "a digital illustration, artistic drawing, painting style",
        "a product photo, commercial photography, clean background",
    ]

    img_tensor = clip_preprocess(image_pil).unsqueeze(0).to(device)
    tokenizer = open_clip.get_tokenizer("ViT-B-32")
    text_tensors = tokenizer(style_labels).to(device)

    with torch.no_grad():
        img_feat = clip_model.encode_image(img_tensor)
        text_feat = clip_model.encode_text(text_tensors)
        img_feat = img_feat / img_feat.norm(dim=-1, keepdim=True)
        text_feat = text_feat / text_feat.norm(dim=-1, keepdim=True)
        logits = (100.0 * img_feat @ text_feat.T).softmax(dim=-1)
        top_conf = logits.max(dim=-1)[0].item()
        top_idx = logits.argmax(dim=-1).item()

    style_names = ["写实摄影", "人物肖像", "艺术插画", "产品渲染"]

    return {
        "score": top_conf,
        "detected_style": style_names[top_idx],
        "formula": "S_style = max_i P(style_i | I)  (CLIP风格分类置信度)",
        "interpretation": f"检测风格={style_names[top_idx]}, 置信度={top_conf:.4f} → " +
                          ("风格特征明确一致" if top_conf > 0.7 else "风格混杂或不明确" if top_conf < 0.4 else "风格特征一般")
    }


def compute_semantic_fidelity(image_pil: Image.Image, prep: dict,
                              clip_model, clip_preprocess, device: str,
                              type_labels: list, weights: dict = None) -> dict:
    """
    S = α₁·S_subject + α₂·S_attribute + α₃·S_scene + α₄·S_style

    物理意义：综合评估图像语义层面的质量——主体是否清晰可辨、属性是否丰富、
    场景构图是否合理、风格是否一致。
    默认权重 α=(0.35, 0.25, 0.25, 0.15)：主体清晰度权重最高。
    """
    if weights is None:
        weights = {"subject": 0.35, "attribute": 0.25, "scene": 0.25, "style": 0.15}

    subject = compute_subject_clarity(image_pil, clip_model, clip_preprocess, device, type_labels)
    attribute = compute_attribute_quality(prep)
    scene = compute_scene_quality(prep)
    style = compute_style_consistency(image_pil, clip_model, clip_preprocess, device)

    S = (weights["subject"] * subject["score"] +
         weights["attribute"] * attribute["score"] +
         weights["scene"] * scene["score"] +
         weights["style"] * style["score"])

    return {
        "score": S,
        "subject": subject,
        "attribute": attribute,
        "scene": scene,
        "style": style,
        "weights": weights,
        "formula": "S = α₁·S_subject + α₂·S_attribute + α₃·S_scene + α₄·S_style",
        "formula_expanded": f"S = {weights['subject']:.2f}×{subject['score']:.4f} + {weights['attribute']:.2f}×{attribute['score']:.4f} + {weights['scene']:.2f}×{scene['score']:.4f} + {weights['style']:.2f}×{style['score']:.4f} = {S:.4f}",
        "interpretation": f"语义保真度 S={S:.4f}。" +
                          ("语义清晰、内容明确" if S > 0.7 else "语义模糊、内容混杂" if S < 0.4 else "语义保真度中等")
    }
