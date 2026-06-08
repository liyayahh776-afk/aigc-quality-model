"""
结果导出模块
"""

import csv
import os
from datetime import datetime


def save_image_results(results: list, output_path: str):
    """保存图像评估结果到CSV"""
    headers = [
        "时间戳", "图像名称", "类型", "类型中文",
        "综合得分", "等级",
        "语义保真度 S", "技术质量 T", "结构完整性 C",
        "清晰度", "噪声", "伪影",
        "边缘连续性", "形状紧致度", "对称性",
    ]
    file_exists = os.path.exists(output_path)
    with open(output_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(headers)
        for r in results:
            t = r.get("technical_raw", {})
            s = r.get("structure_raw", {})
            writer.writerow([
                datetime.now().isoformat(),
                r.get("name", ""),
                r.get("img_type", ""),
                r.get("type_cn", ""),
                f"{r.get('final_score', 0) * 100:.2f}",
                r.get("grade", ""),
                f"{r.get('semantic_score', 0) * 100:.2f}",
                f"{r.get('technical_score', 0) * 100:.2f}",
                f"{r.get('structure_score', 0) * 100:.2f}",
                f"{t.get('sharpness', {}).get('score', 0) * 100:.2f}",
                f"{t.get('noise', {}).get('score', 0) * 100:.2f}",
                f"{t.get('artifact', {}).get('score', 0) * 100:.2f}",
                f"{s.get('edge', {}).get('score', 0) * 100:.2f}",
                f"{s.get('shape', {}).get('score', 0) * 100:.2f}",
                f"{s.get('symmetry', {}).get('score', 0) * 100:.2f}",
            ])


def save_video_results(video_result: dict, video_name: str, output_path: str):
    """保存视频评估结果到CSV"""
    headers = [
        "时间戳", "视频名称",
        "单帧质量 Q", "光流连续性 F", "内容一致性 C", "闪烁抑制 R",
        "综合得分 V", "是否失稳", "失稳原因",
    ]
    file_exists = os.path.exists(output_path)
    with open(output_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(headers)
        writer.writerow([
            datetime.now().isoformat(),
            video_name,
            f"{video_result.get('single_frame_score', 0):.4f}",
            f"{video_result.get('flow_score', 0):.4f}",
            f"{video_result.get('consistency_score', 0):.4f}",
            f"{video_result.get('flicker_score', 0):.4f}",
            f"{video_result.get('score', 0) * 100:.1f}",
            str(video_result.get("instability", 0)),
            "; ".join(video_result.get("instability_reasons", [])),
        ])
