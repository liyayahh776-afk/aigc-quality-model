"""
图像特征提取与类型识别
使用CLIP零样本分类识别4种内容类型。
"""

TYPE_LABELS = [
    "a realistic photograph of natural landscape, scenery, mountains, ocean, trees, sky",
    "a realistic portrait photo of a person, human face, people, man, woman",
    "an artistic illustration, digital painting, cartoon, anime, drawing, graphic art",
    "a commercial product photo, object on clean background, e-commerce, still life",
]

TYPE_MAP = {
    TYPE_LABELS[0]: "landscape",
    TYPE_LABELS[1]: "portrait",
    TYPE_LABELS[2]: "illustration",
    TYPE_LABELS[3]: "product",
}

TYPE_NAMES_CN = {
    "landscape": "写实风景",
    "portrait": "人物肖像",
    "illustration": "艺术插画",
    "product": "产品渲染",
}


def classify_image_type(image_pil, clip_model, clip_preprocess, device: str) -> dict:
    """CLIP零样本分类 → 4种内容类型"""
    import torch
    import open_clip
    img_tensor = clip_preprocess(image_pil).unsqueeze(0).to(device)
    tokenizer = open_clip.get_tokenizer("ViT-B-32")
    text_tensors = tokenizer(TYPE_LABELS).to(device)

    with torch.no_grad():
        img_feat = clip_model.encode_image(img_tensor)
        text_feat = clip_model.encode_text(text_tensors)
        img_feat = img_feat / img_feat.norm(dim=-1, keepdim=True)
        text_feat = text_feat / text_feat.norm(dim=-1, keepdim=True)
        logits = (100.0 * img_feat @ text_feat.T).softmax(dim=-1)
        idx = logits.argmax(dim=-1).item()

    detected_label = TYPE_LABELS[idx]
    img_type = TYPE_MAP[detected_label]
    confidence = logits[0, idx].item()

    return {
        "type": img_type,
        "type_cn": TYPE_NAMES_CN[img_type],
        "confidence": confidence,
        "all_confidences": {TYPE_MAP[l]: logits[0, i].item() for i, l in enumerate(TYPE_LABELS)},
    }
