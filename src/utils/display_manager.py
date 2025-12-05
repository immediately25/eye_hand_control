#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
眼部追踪可视化管理器
===================

提供独立的可视化窗口管理功能，包括：
- 显示信息绘制
- 视频录制管理
- 按键处理和回调机制

Author: [Your Name]
License: MIT
Version: 1.0.0
"""

import os
import json
import cv2
import numpy as np
from datetime import datetime
from typing import Optional, Callable, Dict, Any

# 不在这里导入 BlinkStatus，避免循环导入
# 将在方法内部延迟导入


class EyeTrackingDisplayManager:
    """眼部追踪可视化管理器"""
    
    def __init__(self, window_name: str = "Eye Tracking Display", fps: float = 30.0):
        """
        初始化可视化管理器
        
        Parameters
        ----------
        window_name : str
            窗口名称
        fps : float
            录制帧率
        """
        self.window_name = window_name
        self.fps = fps
        
        # 录制相关变量
        self.is_recording = False
        self.video_writer: Optional[cv2.VideoWriter] = None
        self.output_filename: Optional[str] = None
        
        # 按键回调映射：{key_code: callback_function}
        # callback 签名: callback(key_code: int, frame: np.ndarray) -> None
        self.key_callbacks: Dict[int, Callable[[int, np.ndarray], None]] = {}
        
        # 默认按键处理（'q' 和 'r' 由内部处理）
        self._default_key_handlers = {
            ord('q'): self._handle_quit,
            ord('r'): self._handle_recording,
        }
        
        # 阈值信息构建回调（用于录制时保存阈值信息）
        # 回调签名: callback() -> dict
        self.threshold_info_callback: Optional[Callable[[], dict]] = None
    
    def set_threshold_info_callback(self, callback: Callable[[], dict]):
        """
        设置阈值信息构建回调
        
        Parameters
        ----------
        callback : Callable[[], dict]
            回调函数，返回包含阈值信息的字典
        """
        self.threshold_info_callback = callback
    
    def register_key_callback(self, key_char: str, callback: Callable[[int, np.ndarray], None]):
        """
        注册按键回调
        
        Parameters
        ----------
        key_char : str
            按键字符（如 's', 'space' 等）
        callback : Callable[[int, np.ndarray], None]
            回调函数，参数为按键码和当前帧
        """
        if key_char == 'space':
            key_code = ord(' ')
        else:
            key_code = ord(key_char.lower())
        
        self.key_callbacks[key_code] = callback
    
    def draw_display_info(self, frame: np.ndarray, result: dict, face_landmarks=None):
        """
        在帧上绘制识别信息（仅显示眼动方向、眨眼状态）
        
        Parameters
        ----------
        frame : np.ndarray
            要绘制的帧
        result : dict
            包含检测结果和调试信息的字典
        face_landmarks : optional
            人脸关键点，用于闭眼检测（当前未使用）
        """
        # 延迟导入 BlinkStatus，避免循环导入
        try:
            from src.eye import BlinkStatus
        except ImportError:
            BlinkStatus = None
        
        try:
            # 获取视线方向和眨眼状态
            gaze_direction = result.get("gaze_direction", "CENTER")
            blink_status = result.get("filtered_blink_status", result.get("blink_status", None))
            if blink_status is None and BlinkStatus:
                blink_status = BlinkStatus.NONE
            
            # 视线方向颜色
            gaze_colors = {
                "UP": (0, 255, 255),      # 黄色
                "DOWN": (0, 255, 255),     # 黄色
                "LEFT": (255, 255, 0),     # 青色
                "RIGHT": (255, 255, 0),    # 青色
                "CENTER": (128, 128, 128)  # 灰色
            }
            gaze_color = gaze_colors.get(gaze_direction, (128, 128, 128))
            
            # 眨眼状态颜色
            blink_colors = {}
            if BlinkStatus:
                blink_colors = {
                    BlinkStatus.LEFT: (0, 0, 255),    # 红色
                    BlinkStatus.RIGHT: (0, 0, 255),   # 红色
                    BlinkStatus.BOTH: (255, 0, 255),  # 洋红色
                    BlinkStatus.NONE: (128, 128, 128) # 灰色
                }
            blink_color = blink_colors.get(blink_status, (128, 128, 128))
            
            # 眨眼状态文本
            blink_text_map = {}
            if BlinkStatus:
                blink_text_map = {
                    BlinkStatus.LEFT: "LEFT_EYE_CLOSED",
                    BlinkStatus.RIGHT: "RIGHT_EYE_CLOSED",
                    BlinkStatus.BOTH: "BOTH_EYES_CLOSED",
                    BlinkStatus.NONE: "NONE"
                }
            blink_text = blink_text_map.get(blink_status, "NONE")
            
            # 在左上角显示视线方向和眨眼状态
            cv2.putText(frame, f"Gaze: {gaze_direction}", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, gaze_color, 2)
            cv2.putText(frame, f"Blink: {blink_text}", (10, 65), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, blink_color, 2)
            
        except Exception as e:
            # 如果绘制出错，只显示基本信息
            gaze_direction = result.get("gaze_direction", "CENTER")
            blink_status = result.get("filtered_blink_status", result.get("blink_status", None))
            cv2.putText(frame, f"Gaze: {gaze_direction}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            if blink_status:
                if BlinkStatus:
                    if blink_status != BlinkStatus.NONE:
                        blink_text = "LEFT_EYE_CLOSED" if blink_status == BlinkStatus.LEFT else "RIGHT_EYE_CLOSED"
                        cv2.putText(frame, f"Blink: {blink_text}", (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    
    def draw_recording_info(self, frame: np.ndarray, result: dict, face_landmarks=None):
        """
        在录制帧上绘制基本信息（眼动方向、眨眼状态）
        
        Parameters
        ----------
        frame : np.ndarray
            要绘制的帧
        result : dict
            包含检测结果和调试信息的字典
        face_landmarks : optional
            人脸关键点，用于闭眼检测（当前未使用）
        """
        # 延迟导入 BlinkStatus，避免循环导入
        try:
            from src.eye import BlinkStatus
        except ImportError:
            BlinkStatus = None
        
        x0, y0 = 10, 20
        font_scale = 0.8
        font_thickness = 2
        
        # 获取视线方向和眨眼状态
        gaze_direction = result.get("gaze_direction", "CENTER")
        blink_status = result.get("filtered_blink_status", result.get("blink_status", None))
        if blink_status is None and BlinkStatus:
            blink_status = BlinkStatus.NONE
        
        # 视线方向颜色
        gaze_colors = {
            "UP": (0, 255, 255),      # 黄色
            "DOWN": (0, 255, 255),     # 黄色
            "LEFT": (255, 255, 0),     # 青色
            "RIGHT": (255, 255, 0),    # 青色
            "CENTER": (128, 128, 128)  # 灰色
        }
        gaze_color = gaze_colors.get(gaze_direction, (128, 128, 128))
        
        # 眨眼状态颜色
        blink_colors = {}
        if BlinkStatus:
            blink_colors = {
                BlinkStatus.LEFT: (0, 0, 255),    # 红色
                BlinkStatus.RIGHT: (0, 0, 255),   # 红色
                BlinkStatus.BOTH: (255, 0, 255),  # 洋红色
                BlinkStatus.NONE: (128, 128, 128) # 灰色
            }
        blink_color = blink_colors.get(blink_status, (128, 128, 128))
        
        # 眨眼状态文本
        blink_text_map = {}
        if BlinkStatus:
            blink_text_map = {
                BlinkStatus.LEFT: "LEFT_EYE_CLOSED",
                BlinkStatus.RIGHT: "RIGHT_EYE_CLOSED",
                BlinkStatus.BOTH: "BOTH_EYES_CLOSED",
                BlinkStatus.NONE: "NONE"
            }
        blink_text = blink_text_map.get(blink_status, "NONE")
        
        # 显示视线方向
        cv2.putText(frame, f"Gaze: {gaze_direction}", (x0, y0), 
                   cv2.FONT_HERSHEY_SIMPLEX, font_scale, gaze_color, font_thickness)
        y0 += 35
        
        # 显示眨眼状态
        cv2.putText(frame, f"Blink: {blink_text}", (x0, y0), 
                   cv2.FONT_HERSHEY_SIMPLEX, font_scale, blink_color, font_thickness)
    
    def toggle_recording(self, frame: np.ndarray):
        """
        切换录制状态
        
        Parameters
        ----------
        frame : np.ndarray
            当前帧（用于获取尺寸）
        """
        if not self.is_recording:
            # 开始录制
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_dir = "recordings"
            os.makedirs(output_dir, exist_ok=True)
            self.output_filename = os.path.join(output_dir, f"eye_tracking_{timestamp}.mp4")
            
            # 获取帧的尺寸
            h, w = frame.shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            self.video_writer = cv2.VideoWriter(self.output_filename, fourcc, self.fps, (w, h))
            
            if self.video_writer.isOpened():
                self.is_recording = True
                print(f"[Display Manager] 开始录制视频: {self.output_filename}")
                
                # 保存阈值信息到 JSON 文件（如果有回调）
                if self.threshold_info_callback:
                    try:
                        threshold_info = self.threshold_info_callback()
                        if threshold_info:
                            threshold_info["video_filename"] = self.output_filename
                            threshold_info["timestamp"] = timestamp
                            threshold_info["recording_date"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                            threshold_info["recording_settings"] = {
                                "fps": float(self.fps),
                                "width": int(w),
                                "height": int(h),
                            }
                            
                            json_filename = os.path.join(output_dir, f"eye_tracking_{timestamp}_thresholds.json")
                            with open(json_filename, 'w', encoding='utf-8') as f:
                                json.dump(threshold_info, f, indent=2, ensure_ascii=False)
                            print(f"[Display Manager] 阈值信息已保存: {json_filename}")
                    except Exception as e:
                        print(f"[Display Manager] 保存阈值信息失败: {e}")
            else:
                print(f"[Display Manager] 无法创建视频文件: {self.output_filename}")
                self.video_writer = None
        else:
            # 停止录制
            if self.video_writer is not None:
                self.video_writer.release()
                self.video_writer = None
            self.is_recording = False
            print(f"[Display Manager] 录制已停止，视频已保存: {self.output_filename}")
            self.output_filename = None
    
    def write_recording_frame(self, frame: np.ndarray, result: dict, face_landmarks=None):
        """
        写入录制帧（如果正在录制）
        
        Parameters
        ----------
        frame : np.ndarray
            要写入的帧
        result : dict
            包含检测结果的字典
        face_landmarks : optional
            人脸关键点
        """
        if self.is_recording and self.video_writer is not None:
            # 创建一个副本用于录制，避免影响显示
            recording_frame = frame.copy()
            # 在录制帧上绘制信息
            self.draw_recording_info(recording_frame, result, face_landmarks)
            self.video_writer.write(recording_frame)
    
    def show_frame(self, frame: np.ndarray, result: dict, face_landmarks=None) -> bool:
        """
        显示帧并处理按键
        
        Parameters
        ----------
        frame : np.ndarray
            要显示的帧
        result : dict
            包含检测结果的字典
        face_landmarks : optional
            人脸关键点
        
        Returns
        -------
        bool
            True 表示继续运行，False 表示需要退出
        """
        # 绘制显示信息
        self.draw_display_info(frame, result, face_landmarks)
        
        # 显示窗口
        cv2.imshow(self.window_name, frame)
        
        # 检查按键
        key = cv2.waitKey(1) & 0xFF
        
        if key != 255:  # 有按键按下
            # 先检查默认按键处理（'q' 和 'r'）
            if key in self._default_key_handlers:
                self._default_key_handlers[key](frame)
                # 'q' 键返回 False 表示需要退出
                if key == ord('q'):
                    return False
            # 再检查自定义按键回调
            elif key in self.key_callbacks:
                self.key_callbacks[key](key, frame)
        
        return True
    
    def _handle_quit(self, frame: np.ndarray):
        """处理退出按键"""
        print("用户关闭了显示窗口")
        cv2.destroyAllWindows()
    
    def _handle_recording(self, frame: np.ndarray):
        """处理录制按键"""
        self.toggle_recording(frame)
    
    def cleanup(self):
        """清理资源"""
        if self.video_writer is not None:
            self.video_writer.release()
            self.video_writer = None
        if self.is_recording:
            self.is_recording = False
        cv2.destroyAllWindows()

