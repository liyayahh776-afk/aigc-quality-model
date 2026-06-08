"""
图像加载与预处理模块
"""

import cv2
import numpy as np
from PIL import Image


class Config:
    IMG_SIZE = 512


def load_image_from_bytes(file_bytes: bytes) -> np.ndarray:
    """从字节流解码为BGR图像"""
    arr = np.frombuffer(file_bytes, np.uint8)
    img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return img_bgr


def preprocess_image(img_bgr: np.ndarray) -> dict:
    """
    预处理：缩放 + 色彩空间转换

    返回包含 rgb, pil, hsv, lab, gray 多表示的字典
    """
    h, w = img_bgr.shape[:2]
    scale = Config.IMG_SIZE / max(h, w)
    new_w, new_h = int(w * scale), int(h * scale)
    img_rgb = cv2.resize(img_bgr, (new_w, new_h))
    img_rgb = cv2.cvtColor(img_rgb, cv2.COLOR_BGR2RGB)

    img_pil = Image.fromarray(img_rgb)
    img_hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    img_lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2Lab)
    img_gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)

    return {
        "rgb": img_rgb, "pil": img_pil,
        "hsv": img_hsv, "lab": img_lab, "gray": img_gray,
        "h": new_h, "w": new_w,
    }
