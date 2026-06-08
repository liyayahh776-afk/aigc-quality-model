"""
单张图像综合评分
整合语义保真度、技术质量、结构完整性 → Q = w₁S + w₂T + w₃C
"""

from image.image_loader import load_image_from_bytes, preprocess_image
from image.feature_extract import classify_image_type, TYPE_LABELS
from models.semantic_model import compute_semantic_fidelity
from models.technical_model import compute_technical_quality
from models.structure_model import compute_structure_integrity
from models.image_quality_model import compute_image_quality_index


def score_single_image(file_bytes: bytes, clip_model, clip_preprocess, device: str,
                       weights: dict = None) -> dict:
    """
    对单张图像进行完整质量评估。

    返回：包含所有维度得分、公式展开、物理意义解释的完整字典
    """
    img_bgr = load_image_from_bytes(file_bytes)
    if img_bgr is None:
        return {"error": "无法解码图像"}

    prep = preprocess_image(img_bgr)

    # 类型识别
    type_result = classify_image_type(prep["pil"], clip_model, clip_preprocess, device)

    # 三层模型
    semantic = compute_semantic_fidelity(
        prep["pil"], prep, clip_model, clip_preprocess, device, TYPE_LABELS
    )
    technical = compute_technical_quality(prep["gray"])
    structure = compute_structure_integrity(prep["gray"])

    # 综合质量指数
    quality = compute_image_quality_index(semantic, technical, structure, weights)

    return {
        "semantic_score": semantic["score"],
        "technical_score": technical["score"],
        "structure_score": structure["score"],
        "final_score": quality["score"],
        "final_score_100": quality["score_100"],
        "grade": quality["grade"],
        "img_type": type_result["type"],
        "type_cn": type_result["type_cn"],
        "type_confidence": type_result["confidence"],
        # 完整详情（含公式和物理解释）
        "semantic_raw": semantic,
        "technical_raw": technical,
        "structure_raw": structure,
        "quality_raw": quality,
    }
