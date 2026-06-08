"""
视频抽帧模块
"""

import cv2
import numpy as np


def extract_frames(video_path: str, max_frames: int = 60, frame_step: int = 3) -> list:
    """
    从视频中均匀抽取帧

    参数:
        video_path: 视频文件路径
        max_frames: 最大帧数
        frame_step: 抽取间隔（每隔frame_step帧取一帧）
    """
    cap = cv2.VideoCapture(video_path)
    frames = []
    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % frame_step == 0:
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        frame_idx += 1
        if len(frames) >= max_frames:
            break
    cap.release()
    return frames


def get_video_info(video_path: str) -> dict:
    """获取视频基本信息"""
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    duration = frame_count / fps if fps > 0 else 0
    cap.release()
    return {
        "fps": fps,
        "frame_count": frame_count,
        "width": width,
        "height": height,
        "duration": duration,
    }
