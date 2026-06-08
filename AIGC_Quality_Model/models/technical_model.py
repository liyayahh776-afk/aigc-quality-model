"""
技术质量模型 Technical Quality Model
T = β₁·T_sharp + β₂·T_noise + β₃·T_artifact

物理意义：量化图像的"看起来很真"程度——清晰度、噪声水平、生成伪影。
"""

import numpy as np
import cv2


def compute_sharpness(gray: np.ndarray) -> dict:
    """
    T_sharp = Var(Laplacian(I)) / 500

    物理意义：拉普拉斯算子检测二阶梯度（边缘变化率）。
    AI生成图像常因平滑过度导致边缘模糊 → Var(Δ²I) ↓ → T_sharp ↓。
    分母500为经验归一化常数，使典型清晰图像得分趋近1.0。
    """
    lap = cv2.Laplacian(gray.astype(np.float64), cv2.CV_64F)
    lap_var = lap.var()
    score = min(lap_var / 500.0, 1.0)
    return {
        "score": score,
        "raw_laplacian_var": lap_var,
        "formula": "T_sharp = Var(∇²I) / 500",
        "interpretation": f"拉普拉斯方差={lap_var:.2f} → 归一化得分={score:.4f}。" +
                          ("边缘清晰，纹理丰富" if score > 0.6 else "边缘模糊，可能为AI平滑伪影" if score < 0.3 else "清晰度适中")
    }


def compute_noise(gray: np.ndarray) -> dict:
    """
    T_noise = 1 / (1 + σ²_r / 100)

    物理意义：高斯滤波残差方差 σ²_r 衡量高频噪声能量。
    AI生成图像常见棋盘格噪声或色斑 → σ²_r ↑ → T_noise ↓。
    分母100为尺度常数，保证信噪比适中时得分为0.5左右。
    """
    denoised = cv2.GaussianBlur(gray, (5, 5), 1.5)
    residual = gray.astype(np.float32) - denoised.astype(np.float32)
    sigma2 = residual.var()
    score = 1.0 / (1.0 + sigma2 / 100.0)
    return {
        "score": score,
        "raw_noise_var": sigma2,
        "formula": "T_noise = 1 / (1 + σ²_r / 100)",
        "interpretation": f"残差方差 σ²_r={sigma2:.2f} → 噪声得分={score:.4f}。" +
                          ("噪声水平低，画面干净" if score > 0.7 else "噪声明显，可能为AI生成伪影" if score < 0.4 else "噪声水平可接受")
    }


def compute_artifact(gray: np.ndarray) -> dict:
    """
    T_artifact = E_low / E_total × 2

    物理意义：FFT频谱中低频能量占比反映结构信息的集中程度。
    AI生成图像常在高频区域出现网格状伪影 → E_low/E_total ↓ → T_artifact ↓。
    低频半径 = min(H,W) × 0.3。
    乘2为线性拉伸，使无伪影图像得分趋近1.0。
    """
    f = np.fft.fft2(gray.astype(np.float32))
    fshift = np.fft.fftshift(f)
    mag = np.abs(fshift)
    h, w = mag.shape
    cy, cx = h // 2, w // 2
    r = min(cy, cx)
    y, x = np.ogrid[:h, :w]
    mask_low = (y - cy)**2 + (x - cx)**2 <= (r * 0.3)**2
    e_low = mag[mask_low].sum()
    e_total = mag.sum()
    ratio = e_low / (e_total + 1e-10)
    score = min(ratio * 2.0, 1.0)
    return {
        "score": score,
        "low_freq_ratio": ratio,
        "formula": "T_artifact = (E_low / E_total) × 2",
        "interpretation": f"低频能量比={ratio:.3f} → 伪影得分={score:.4f}。" +
                          ("频谱结构集中，无明显伪影" if score > 0.7 else "高频伪影较多，可能存在AI生成网格" if score < 0.4 else "伪影水平可接受")
    }


def compute_technical_quality(gray: np.ndarray, weights: dict = None) -> dict:
    """
    T = β₁·T_sharp + β₂·T_noise + β₃·T_artifact

    物理意义：综合三个子指标评估图像的技术质量。
    默认权重 β=(0.40, 0.30, 0.30)：清晰度权重最高，因为人类视觉对边缘锐度最敏感。
    """
    if weights is None:
        weights = {"sharpness": 0.40, "noise": 0.30, "artifact": 0.30}

    sharp = compute_sharpness(gray)
    noise = compute_noise(gray)
    artifact = compute_artifact(gray)

    T = (weights["sharpness"] * sharp["score"] +
         weights["noise"] * noise["score"] +
         weights["artifact"] * artifact["score"])

    return {
        "score": T,
        "sharpness": sharp,
        "noise": noise,
        "artifact": artifact,
        "weights": weights,
        "formula": "T = β₁·T_sharp + β₂·T_noise + β₃·T_artifact",
        "formula_expanded": f"T = {weights['sharpness']:.2f}×{sharp['score']:.4f} + {weights['noise']:.2f}×{noise['score']:.4f} + {weights['artifact']:.2f}×{artifact['score']:.4f} = {T:.4f}",
        "interpretation": f"技术质量综合得分 T={T:.4f}。" +
                          ("技术质量优秀" if T > 0.7 else "技术质量较差，存在明显生成缺陷" if T < 0.4 else "技术质量中等")
    }
