#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Face Landmarks Detector Module
===============================

This module provides a wrapper for MediaPipe Face Mesh to detect face landmarks.
It encapsulates the MediaPipe initialization and provides a simple interface
for detecting face landmarks from video frames.

Author: [Your Name]
License: MIT
Version: 1.0.0
"""

import cv2
from typing import Optional, Tuple
import numpy as np

try:
    import mediapipe as mp
except ImportError:
    mp = None
    print("警告：无法导入 MediaPipe，请安装 mediapipe 库")


class FaceLandmarksDetector:
    """人脸关键点检测器"""
    
    def __init__(
        self,
        static_image_mode: bool = False,
        max_num_faces: int = 1,
        refine_landmarks: bool = True,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5
    ):
        """
        初始化人脸关键点检测器
        
        Parameters
        ----------
        static_image_mode : bool
            是否为静态图像模式（False 表示视频模式）
        max_num_faces : int
            最大检测人脸数量
        refine_landmarks : bool
            是否使用精细关键点（包括瞳孔位置）
        min_detection_confidence : float
            最小检测置信度
        min_tracking_confidence : float
            最小跟踪置信度
        """
        if mp is None:
            raise ImportError("MediaPipe 未安装，请运行: pip install mediapipe")
        
        self.face_mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=static_image_mode,
            max_num_faces=max_num_faces,
            refine_landmarks=refine_landmarks,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence
        )
        
        # 绘图工具（用于可视化）
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles
    
    def detect(self, frame: np.ndarray) -> Optional[object]:
        """
        检测人脸关键点
        
        Parameters
        ----------
        frame : np.ndarray
            输入图像帧（BGR格式，OpenCV格式）
        
        Returns
        -------
        Optional[object]
            MediaPipe 检测结果对象，如果没有检测到人脸则返回 None
            可以通过 results.multi_face_landmarks 访问关键点
        """
        if frame is None:
            return None
        
        # MediaPipe 需要 RGB 格式
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # 检测人脸关键点
        results = self.face_mesh.process(rgb_frame)
        
        return results
    
    def get_first_face_landmarks(self, frame: np.ndarray) -> Optional[object]:
        """
        获取第一张人脸的关键点
        
        Parameters
        ----------
        frame : np.ndarray
            输入图像帧（BGR格式）
        
        Returns
        -------
        Optional[object]
            第一张人脸的关键点对象，如果没有检测到人脸则返回 None
        """
        results = self.detect(frame)
        
        if results and results.multi_face_landmarks:
            return results.multi_face_landmarks[0]
        
        return None
    
    def draw_landmarks(
        self,
        frame: np.ndarray,
        face_landmarks: object,
        draw_face_connections: bool = True,
        draw_eye_connections: bool = True
    ) -> np.ndarray:
        """
        在图像上绘制人脸关键点
        
        Parameters
        ----------
        frame : np.ndarray
            输入图像帧（BGR格式）
        face_landmarks : object
            MediaPipe 人脸关键点对象
        draw_face_connections : bool
            是否绘制面部连接线
        draw_eye_connections : bool
            是否绘制眼部连接线
        
        Returns
        -------
        np.ndarray
            绘制了关键点的图像帧
        """
        if face_landmarks is None:
            return frame
        
        # 转换为 RGB 格式（MediaPipe 绘图需要）
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # 绘制关键点
        if draw_face_connections:
            self.mp_drawing.draw_landmarks(
                rgb_frame,
                face_landmarks,
                mp.solutions.face_mesh.FACEMESH_CONTOURS,
                None,
                self.mp_drawing_styles.get_default_face_mesh_contours_style()
            )
        
        if draw_eye_connections:
            self.mp_drawing.draw_landmarks(
                rgb_frame,
                face_landmarks,
                mp.solutions.face_mesh.FACEMESH_IRISES,
                None,
                self.mp_drawing_styles.get_default_face_mesh_iris_connections_style()
            )
        
        # 转换回 BGR 格式
        return cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2BGR)
    
    def close(self):
        """关闭检测器并释放资源"""
        if self.face_mesh:
            self.face_mesh.close()
    
    def __enter__(self):
        """上下文管理器入口"""
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """上下文管理器出口"""
        self.close()

