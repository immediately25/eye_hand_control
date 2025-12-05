#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Eye Signal Interface Module
==========================

This module provides a standardized interface for eye tracking signals.
It integrates with the local eye tracking system and provides real-time
eye movement and blink detection.

Supported Eye Signals:
- UP/DOWN/LEFT/RIGHT: Eye movement directions
- LEFT_EYE_CLOSED/RIGHT_EYE_CLOSED: Individual eye blink detection
- CENTER: Neutral eye position

Author: [Your Name]
License: MIT
Version: 1.0.0
"""

import sys
import os
import json
import cv2
import threading
import time
from datetime import datetime
from typing import Optional, Callable, Dict, Any
from pathlib import Path

# 使用相对导入（文件位于 src/eye/ 目录下）
try:
    from ..utils import VideoInput, EyeTrackingDisplayManager
    from .gaze_direction_estimator import GazeDirectionEstimator
    from .face_landmarks_detector import FaceLandmarksDetector
    # 尝试从 core.types 导入枚举类型，如果失败则从 gaze_direction_estimator 导入
    try:
        from ..core.types import GazeDirection, BlinkStatus
    except ImportError:
        from .gaze_direction_estimator import GazeDirection, BlinkStatus
except ImportError as e:
    print(f"错误：无法导入眼部控制模块: {e}")
    VideoInput = None
    EyeTrackingDisplayManager = None
    GazeDirectionEstimator = None
    GazeDirection = None
    BlinkStatus = None
    FaceLandmarksDetector = None


class EyeSignalInterface:
    """眼部信号接口类"""
    
    def __init__(
        self, 
        camera_index: int = 0, 
        width: int = 640, 
        height: int = 480, 
        show_display: bool = False,
        ear_threshold: float = None,
        eye_height_threshold: float = None,
        blink_confirm_frames: int = 10,
        blink_cooldown_frames: int = 20,
        blink_mode: str = "frame",
        auto_calibrate: bool = False,
        gaze_cooldown_frames: int = 15,
    ):
        """
        初始化眼部信号接口
        
        Parameters
        ----------
        camera_index : int
            摄像头索引
        width : int
            图像宽度
        height : int
            图像高度
        show_display : bool
            是否显示实时识别窗口
        ear_threshold : float, optional
            EAR阈值，低于此值认为眨眼。默认0.25
            降低此值：更严格，减少误检，但可能漏检轻微眨眼
            提高此值：更敏感，更容易检测到眨眼，但可能误检
        eye_height_threshold : float, optional
            眼睛高度阈值（像素），低于此值认为眨眼。默认3
            降低此值：更严格，减少误检，但可能漏检轻微眨眼
            提高此值：更敏感，更容易检测到眨眼，但可能误检
        blink_confirm_frames : int, optional
            眨眼确认需要的连续帧数，默认15帧（约0.5秒，30fps）
            用于过滤正常眨眼，只有连续N帧都检测到眨眼才认为是有意眨眼
            正常眨眼通常<10帧，有意眨眼通常>15帧
        blink_cooldown_frames : int, optional
            眨眼信号输出后的冷却期帧数，默认30帧（约1秒，30fps）
            冷却期内不会重复触发相同眼的眨眼信号
        gaze_cooldown_frames : int, optional
            眨眼后视线方向识别的冷却期帧数，默认15帧（约0.5秒，30fps）
            冷却期内不进行视线方向识别，避免眨眼后误判为DOWN
            设置为0表示禁用此功能
        blink_mode : str, optional
            眨眼检测模式：
            - "single"：方案A，只使用单眼眨眼检测，屏蔽双眼同时闭合，不做帧数过滤
            - "frame"：方案B，对眨眼（单眼或双眼）使用帧数过滤，不再区分单眼/双眼的过滤方式
            默认值为 "frame"（帧数过滤）
        auto_calibrate : bool, optional
            是否在首次 start() 时自动运行用户校准流程（run_user_calibration）。
            - False：不自动校准（需要手动调用 run_user_calibration）
            - True：第一次 start() 前先弹出校准界面并完成三步校准
        """
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self.show_display = show_display
        self.ear_threshold = ear_threshold
        self.eye_height_threshold = eye_height_threshold
        
        # 眨眼过滤配置
        self.blink_confirm_frames = blink_confirm_frames
        self.blink_cooldown_frames = blink_cooldown_frames
        # 眨眼检测模式："single" 或 "frame"
        self.blink_mode = blink_mode
        
        # 视线方向冷却期配置（用于避免眨眼后误判为DOWN）
        self.gaze_cooldown_frames = gaze_cooldown_frames
        self._gaze_cooldown_counter = 0  # 视线方向冷却期计数器
        self._last_stable_gaze_direction = "CENTER"  # 上一次稳定的视线方向
        # 是否在首次 start() 前自动做一次用户校准
        self.auto_calibrate = auto_calibrate
        self._calibrated = False
        
        # 组件初始化
        self.video_input = None
        self.gaze_estimator = None
        self.face_landmarks_detector = None
        
        # 运行状态
        self.is_running = False
        self.thread = None
        
        # 回调函数
        self.signal_callback: Optional[Callable[[str], None]] = None
        self.keypress_callback: Optional[Callable[[int], None]] = None  # 按键回调函数
        
        # 信号缓存
        self.last_signal = None
        self.signal_buffer = []
        
        # 眨眼过滤状态跟踪（帧数阈值过滤）
        self._blink_state = {
            'left': {'count': 0, 'last_status': False},
            'right': {'count': 0, 'last_status': False}
        }
        self._blink_cooldown_counter = {'left': 0, 'right': 0}
        
        # 可视化管理器（如果启用显示）
        self.display_manager: Optional[EyeTrackingDisplayManager] = None
        if self.show_display and EyeTrackingDisplayManager:
            self.display_manager = EyeTrackingDisplayManager(
                window_name="Eye Tracking Display",
                fps=30.0
            )
            # 设置阈值信息回调
            self.display_manager.set_threshold_info_callback(self._build_threshold_info)
        
        # 向下看多帧验证相关（用于区分眨眼和向下看）
        self._down_verification_history_size = 5  # 验证窗口大小（帧数）
        self._down_verification_history = []  # 历史记录：[(gaze_direction, is_closing, height_ratio), ...]
        self._down_verification_min_frames = 3  # 最少需要连续N帧满足条件才确认向下看
        
        # 静默初始化
    
    def set_signal_callback(self, callback: Callable[[str], None]):
        """设置信号回调函数"""
        self.signal_callback = callback
    
    def set_keypress_callback(self, callback: Callable[[int], None]):
        """
        设置按键回调函数
        
        Parameters
        ----------
        callback : Callable[[int], None]
            回调函数，参数为按键的ASCII码（int）
            当检测到非 'q' 和 'r' 的按键时会被调用
        """
        self.keypress_callback = callback

    # ===================== 用户校准逻辑 =====================

    def run_user_calibration(self, frames_per_step: int = 30, 
                            enable_ml_training: bool = True,
                            model_trainer = None,
                            save_model: bool = False):
        """
        运行用户校准流程（7 步）用于ML模型训练数据收集。

        新逻辑：
        - 运行后立即显示摄像头画面，并在画面上显示当前步骤和提示；
        - 用户通过窗口键盘操作开始/结束每一步采集，而不是在终端输入。

        步骤：
        1. 视线居中：获取瞳孔相对于眼眶中心的偏移，作为后续归一化偏移补偿的基准。
           - 提示：按 's' 开始采集本步骤的帧。
        2. 向上看：收集向上看的训练数据。
        3. 向下看：收集向下看的训练数据。
        4. 向左看：收集向左看的训练数据。
        5. 向右看：收集向右看的训练数据。
        6. 闭左眼、睁右眼：收集左眼眨眼的训练数据。
        7. 闭右眼、睁左眼：收集右眼眨眼的训练数据。

        每步采集 frames_per_step 帧用于ML训练。
        
        Parameters
        ----------
        frames_per_step : int
            每个步骤采集的帧数
        enable_ml_training : bool
            是否启用机器学习训练（在校准过程中收集数据并训练模型）
        model_trainer : ModelTrainer, optional
            模型训练器实例，如果为None且enable_ml_training=True，则自动创建
        save_model : bool, optional
            是否保存训练好的模型到文件，默认为False（不保存）
        """
        if not self.initialize():
            print("校准失败：眼部组件初始化失败")
            return

        # 初始化ML训练器（默认启用）
        try:
            from ..ml import ModelTrainer
            if model_trainer is None:
                ml_trainer = ModelTrainer()
            else:
                ml_trainer = model_trainer
            data_collector = ml_trainer.get_data_collector()
            print("=== ML训练模式已启用，校准过程中将收集训练数据 ===")
        except ImportError as e:
            print(f"错误：无法导入ML训练模块: {e}")
            import traceback
            traceback.print_exc()
            return

        window_name = "Eye Calibration"
        print("=== 眼部参数校准开始 ===")
        print("操作说明：")
        print(" - 每一步请根据窗口左上角的提示调整姿势；")
        print(" - 调整好后，在窗口中按 's' 键开始采集当前步骤的数据；")
        print(" - 采集中会显示 (当前帧数/总帧数)；")
        print(" - 任何时候按 'q' 可以中止整个校准流程。")
        print(" - ML训练模式：校准完成后将自动训练模型")

        # 采集数据缓存（仅用于计算center_offset）
        # 步骤1：视线居中（仅用于计算center_offset，不收集ML训练数据）
        offsets_x, offsets_y = [], []

        # 步骤编号：1=计算center_offset, 2=重新收集中心(ML), 3=向上看, 4=向下看, 5=向左看, 6=向右看, 7=闭左睁右, 8=闭右睁左
        step = 1
        collecting = False
        collected = 0

        def _read_frame():
            ok, frm = self.video_input.read()
            if not ok or frm is None:
                return None
            return cv2.flip(frm, 1)

        while True:
            frame = _read_frame()
            if frame is None:
                time.sleep(0.01)
                continue

            h, w = frame.shape[:2]

            # 公共提示
            cv2.putText(frame, "Eye Calibration", (10, h - 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)
            cv2.putText(frame, "Press 'q' to quit calibration", (10, h - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

            # 获取人脸关键点（仅用于当前帧的显示/计算）
            face_landmarks = self.face_landmarks_detector.get_first_face_landmarks(frame)

            # --- 步骤 1：视线居中（仅用于计算center_offset） ---
            if step == 1:
                if not collecting:
                    # 等待用户按 's' 开始采集
                    cv2.putText(frame, "Step 1: Look at center (calculate offset)",
                                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                    cv2.putText(frame, "Press 's' to start collecting",
                                (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 1)
                else:
                    cv2.putText(frame, f"Step 1: Collecting {collected}/{frames_per_step}",
                                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                    if face_landmarks:
                        info = self.gaze_estimator.get_detailed_info(face_landmarks)
                        offset = info.get("normalized_offset")
                        if offset is not None:
                            offsets_x.append(float(offset[0]))
                            offsets_y.append(float(offset[1]))
                            collected += 1
                            if collected >= frames_per_step:
                                # 完成步骤1：计算center_offset
                                if offsets_x and offsets_y and self.gaze_estimator:
                                    avg_dx = float(sum(offsets_x) / len(offsets_x))
                                    avg_dy = float(sum(offsets_y) / len(offsets_y))
                                    try:
                                        import numpy as _np
                                        if hasattr(self.gaze_estimator, "center_offset"):
                                            self.gaze_estimator.center_offset = _np.array(
                                                [avg_dx, avg_dy], dtype=_np.float64
                                            )
                                        print(f"[步骤1] 视线中心校准完成：")
                                        print(f"  平均偏移(原始归一化): dx={avg_dx:.4f}, dy={avg_dy:.4f}")
                                        print(f"  已设置中心补偿 center_offset=({avg_dx:.4f}, {avg_dy:.4f})")
                                    except Exception as _e:
                                        print(f"[步骤1] 写入中心补偿失败: {_e}")
                                else:
                                    print("[步骤1] 未能成功采集到足够的有效数据。")
                                step = 2
                                collecting = False
                                collected = 0

            # --- 步骤 2-8：统一处理（收集ML训练数据） ---
            elif step in [2, 3, 4, 5, 6, 7, 8]:
                step_info = {
                    2: ("Step 2: Look at center (ML training)", (0, 255, 0)),
                    3: ("Step 3: Look UP", (0, 255, 255)),
                    4: ("Step 4: Look DOWN", (255, 255, 0)),
                    5: ("Step 5: Look LEFT", (0, 255, 255)),
                    6: ("Step 6: Look RIGHT", (255, 255, 0)),
                    7: ("Step 7: Close LEFT, open RIGHT", (0, 255, 255)),
                    8: ("Step 8: Close RIGHT, open LEFT", (255, 255, 0))
                }
                step_text, step_color = step_info[step]
                
                # 步骤2对应ML训练数据的step=1（CENTER），其他步骤对应step-1
                ml_step = 1 if step == 2 else step - 1
                
                if not collecting:
                    cv2.putText(frame, step_text, (10, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, step_color, 2)
                    cv2.putText(frame, "Press 's' to start collecting", (10, 60),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, step_color, 1)
                else:
                    cv2.putText(frame, f"{step_text}: Collecting {collected}/{frames_per_step}",
                                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, step_color, 2)
                    if face_landmarks:
                        # ML数据收集（应用中心补偿）
                        center_offset = getattr(self.gaze_estimator, 'center_offset', None)
                        data_collector.collect_from_calibration_step(
                            face_landmarks, self.width, self.height, 
                            step=ml_step, center_offset=center_offset
                        )
                        collected += 1
                        if collected >= frames_per_step:
                            step += 1
                            collecting = False
                            collected = 0
                            if step > 8:
                                # 所有步骤完成，开始ML训练
                                cv2.destroyWindow(window_name)
                                print("=== 校准数据收集完成 ===")
                                
                                # ML训练
                                try:
                                    print("\n=== 开始ML模型训练 ===")
                                    training_result = ml_trainer.train_from_collector(
                                        test_size=0.2,
                                        random_state=42,
                                        C=1.0,
                                        max_iter=1000,
                                        save_model=save_model,
                                        save_data=True
                                    )
                                    print("\n=== ML模型训练完成 ===")
                                    print(f"统一分类器 - 测试准确率: {training_result['training_result']['test_accuracy']:.4f}")
                                    print(f"类别: {training_result['training_result']['classes']}")
                                    
                                    # 将训练好的模型保存到gaze_estimator（供后续使用）
                                    if hasattr(self.gaze_estimator, 'set_ml_classifier'):
                                        self.gaze_estimator.set_ml_classifier(ml_trainer.get_classifier())
                                    else:
                                        self.gaze_estimator.ml_classifier = ml_trainer.get_classifier()
                                        self.gaze_estimator.use_ml_model = True
                                    
                                    print("模型已加载到GazeDirectionEstimator，可在实时检测中使用")
                                except Exception as e:
                                    print(f"ML模型训练失败: {e}")
                                    import traceback
                                    traceback.print_exc()
                                
                                return

            # 显示当前帧
            cv2.imshow(window_name, frame)
            key = cv2.waitKey(1) & 0xFF

            if key == ord('q'):
                print("用户中止校准。")
                cv2.destroyWindow(window_name)
                return
            elif key == ord('s'):
                # 在任一步骤按 's' 开始采集
                if not collecting:
                    collecting = True
                    collected = 0

    
    def initialize(self) -> bool:
        """初始化眼部控制组件"""
        # 如果组件已经初始化过，直接返回 True（避免在校准后被重新覆盖）
        if (
            self.video_input is not None
            and self.gaze_estimator is not None
            and self.face_landmarks_detector is not None
        ):
            return True

        if not all([VideoInput, GazeDirectionEstimator, FaceLandmarksDetector]):
            print("错误：眼部控制模块未正确导入")
            return False
        
        try:
            # 初始化视频输入
            self.video_input = VideoInput(
                self.camera_index, 
                width=self.width, 
                height=self.height, 
                api_preference="msmf"
            )
            
            if not self.video_input.is_opened():
                print(f"错误：无法打开摄像头 {self.camera_index}")
                return False
            
            # 初始化人脸关键点检测器
            self.face_landmarks_detector = FaceLandmarksDetector(
                static_image_mode=False,
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5
            )
            
            # 初始化视线方向估计器
            self.gaze_estimator = GazeDirectionEstimator(
                image_width=self.width,
                image_height=self.height,
                ear_threshold=self.ear_threshold,
                eye_height_threshold=self.eye_height_threshold
            )
            
            # 静默初始化成功
            return True
            
        except Exception as e:
            print(f"错误：初始化眼部控制组件失败: {e}")
            return False
    
    def start(self) -> bool:
        """启动眼部信号采集"""
        # 自动校准（仅在首次 start 时触发一次）
        if self.auto_calibrate and not self._calibrated:
            try:
                # 运行用户校准流程（内部会打开单独窗口并在完成后返回）
                self.run_user_calibration()
                self._calibrated = True
            except Exception as e:
                print(f"自动校准失败，将使用默认阈值: {e}")
        
        if not self.initialize():
            return False
        
        self.is_running = True
        self.thread = threading.Thread(target=self._capture_loop, daemon=True)
        self.thread.start()
        
        # 静默启动
        return True
    
    def stop(self):
        """停止眼部信号采集"""
        self.is_running = False
        
        if self.thread:
            self.thread.join(timeout=2)
        
        # 清理可视化管理器（包括录制）
        if self.display_manager:
            self.display_manager.cleanup()
            self.display_manager = None
        
        if self.video_input:
            self.video_input.release()
        
        if self.face_landmarks_detector:
            self.face_landmarks_detector.close()
        
        # 静默停止
        if self.display_manager:
            self.display_manager.cleanup()
            self.display_manager = None
    
    def _get_estimator_attr(self, attr_name: str, default=None):
        """获取gaze_estimator属性的辅助方法"""
        if not self.gaze_estimator:
            return default
        return getattr(self.gaze_estimator, attr_name, default)
    
    def _build_threshold_info(self) -> dict:
        """构建阈值信息字典（用于录制时的回调）"""
        if not self.gaze_estimator:
            return {}
        return {
            "thresholds": {
                "horizontal_threshold": float(self.gaze_estimator.horizontal_threshold),
                "vertical_threshold_up": float(self.gaze_estimator.vertical_threshold_up),
                "vertical_threshold_down": float(self.gaze_estimator.vertical_threshold_down),
                "center_offset": {
                    "x": float(self.gaze_estimator.center_offset[0]),
                    "y": float(self.gaze_estimator.center_offset[1])
                },
                "ear_threshold": float(self.gaze_estimator.ear_threshold),
                "left_ear_threshold": float(self._get_estimator_attr("left_ear_threshold", self.gaze_estimator.ear_threshold)),
                "right_ear_threshold": float(self._get_estimator_attr("right_ear_threshold", self.gaze_estimator.ear_threshold)),
                "eye_height_threshold": float(self.gaze_estimator.eye_height_threshold),
                "left_center_eye_height": float(self._get_estimator_attr("left_center_eye_height", 0.0)),
                "right_center_eye_height": float(self._get_estimator_attr("right_center_eye_height", 0.0)),
                "center_eye_height": float(self._get_estimator_attr("center_eye_height", 0.0)),
                "vertical_shape_ratio_up": float(self._get_estimator_attr("vertical_shape_ratio_up", 1.0)),
                "vertical_shape_ratio_down": float(self._get_estimator_attr("vertical_shape_ratio_down", 1.0)),
                "left_blink_eye_height_ratio": float(self._get_estimator_attr("left_blink_eye_height_ratio", 0.0)),
                "right_blink_eye_height_ratio": float(self._get_estimator_attr("right_blink_eye_height_ratio", 0.0)),
                "blink_eye_height_ratio": float(self._get_estimator_attr("blink_eye_height_ratio", 0.0)),
            },
            "recording_settings": {
                "camera_index": int(self.camera_index)
            }
        }
    
    def _capture_loop(self):
        """信号采集主循环"""
        while self.is_running:
            try:
                ok, frame = self.video_input.read()
                if not ok:
                    time.sleep(0.01)
                    continue
                
                # 水平翻转（镜像效果）
                frame = cv2.flip(frame, 1)
                
                # 使用人脸关键点检测器获取关键点
                face_landmarks = self.face_landmarks_detector.get_first_face_landmarks(frame)
                
                # 初始化结果
                result = {"action": "CENTER", "pupil": None}
                
                if face_landmarks:
                    # 使用视线方向估计器
                    gaze_direction, blink_status = self.gaze_estimator.estimate(face_landmarks)
                    
                    # 获取详细信息用于调试
                    debug_info = self.gaze_estimator.get_detailed_info(face_landmarks)
                    result["debug_info"] = debug_info
                    
                    # 保存视线方向和眨眼状态（用于分开显示）
                    result["gaze_direction"] = gaze_direction.value.upper() if gaze_direction else "CENTER"
                    result["blink_status"] = blink_status
                    
                    # 根据配置选择眨眼检测方案：
                    # 方案A（single）：只保留单眼眨眼，屏蔽双眼，同时不过滤正常眨眼
                    # 方案B（frame）：对眨眼使用帧数过滤，不过滤阶段不再区分单眼/双眼
                    if self.blink_mode == "single":
                        # 方案A：直接使用当前眨眼状态（检测层已屏蔽双眼同时闭合）
                        filtered_blink_status = blink_status
                    else:
                        # 方案B：使用帧数阈值过滤正常眨眼
                        filtered_blink_status = self._filter_blink_signal(blink_status)
                    
                    # 更新视线方向冷却期计数器
                    if self._gaze_cooldown_counter > 0:
                        self._gaze_cooldown_counter -= 1
                    
                    # 优先处理眨眼信号（用于信号处理逻辑）
                    if filtered_blink_status == BlinkStatus.LEFT:
                        result["action"] = "LEFT_EYE_CLOSED"
                        # 检测到有效眨眼，启动视线方向冷却期
                        if self.gaze_cooldown_frames > 0:
                            self._gaze_cooldown_counter = self.gaze_cooldown_frames
                    elif filtered_blink_status == BlinkStatus.RIGHT:
                        result["action"] = "RIGHT_EYE_CLOSED"
                        # 检测到有效眨眼，启动视线方向冷却期
                        if self.gaze_cooldown_frames > 0:
                            self._gaze_cooldown_counter = self.gaze_cooldown_frames
                    elif self._gaze_cooldown_counter > 0:
                        # 冷却期内：屏蔽视线方向识别，使用上一次稳定方向或CENTER
                        result["action"] = self._last_stable_gaze_direction
                        # 更新result中的gaze_direction为冷却期状态（用于显示）
                        result["gaze_direction"] = self._last_stable_gaze_direction
                    elif gaze_direction:
                        # 正常情况：使用当前视线方向
                        gaze_dir_str = gaze_direction.value.upper()
                        
                        # 特殊处理DOWN：需要多帧验证以区分眨眼和向下看
                        if gaze_dir_str == "DOWN":
                            # 使用多帧验证
                            if self._verify_down_with_history(gaze_direction, debug_info, face_landmarks):
                                # 验证通过，确认向下看
                                result["action"] = "DOWN"
                                result["gaze_direction"] = "DOWN"
                                self._last_stable_gaze_direction = "DOWN"
                            else:
                                # 验证失败，可能是眨眼，输出CENTER或保持上一次稳定方向
                                result["action"] = self._last_stable_gaze_direction
                                result["gaze_direction"] = self._last_stable_gaze_direction
                        else:
                            # 非DOWN方向，正常处理
                            # 如果切换到非DOWN方向，清空向下看验证历史
                            if len(self._down_verification_history) > 0:
                                self._down_verification_history.clear()
                            
                            result["action"] = gaze_dir_str
                            result["gaze_direction"] = gaze_dir_str
                            # 更新上一次稳定方向（排除CLOSE状态）
                            if gaze_dir_str != "CLOSE":
                                self._last_stable_gaze_direction = gaze_dir_str
                    else:
                        result["action"] = "CENTER"
                        self._last_stable_gaze_direction = "CENTER"
                    
                    # 保存过滤后的眨眼状态（用于显示）
                    result["filtered_blink_status"] = filtered_blink_status
                    
                    # 获取瞳孔位置用于显示
                    if GazeDirectionEstimator:
                        landmarks = face_landmarks.landmark
                        left_pupil_idx = GazeDirectionEstimator.LEFT_EYE_PUPIL_INDEX
                        right_pupil_idx = GazeDirectionEstimator.RIGHT_EYE_PUPIL_INDEX
                        h, w = frame.shape[:2]
                        left_px = int(landmarks[left_pupil_idx].x * w)
                        left_py = int(landmarks[left_pupil_idx].y * h)
                        right_px = int(landmarks[right_pupil_idx].x * w)
                        right_py = int(landmarks[right_pupil_idx].y * h)
                        # 使用平均位置作为瞳孔位置
                        result["pupil"] = ((left_px + right_px) // 2, (left_py + right_py) // 2)
                
                action = result.get("action")
                
                # 使用可视化管理器处理显示和录制
                if self.display_manager:
                    # 写入录制帧（如果正在录制）
                    self.display_manager.write_recording_frame(frame, result, face_landmarks)
                    
                    # 显示帧并处理按键
                    should_continue = self.display_manager.show_frame(frame, result, face_landmarks)
                    if not should_continue:
                        # 用户按了 'q' 键，关闭显示
                        self.show_display = False
                        self.display_manager.cleanup()
                        self.display_manager = None
                
                if action and action != "CENTER":
                    # 在真正输出眼部信号前，打印中心补偿、补偿前后的归一化偏移
                    # try:
                    #     debug_info = result.get("debug_info", {})
                    #     offset_raw = debug_info.get("normalized_offset_raw", None)
                    #     offset = debug_info.get("normalized_offset", None)
                    #     center_offset = None
                    #     if self.gaze_estimator and hasattr(self.gaze_estimator, "center_offset"):
                    #         center_offset = self.gaze_estimator.center_offset

                    #     # 构造日志字符串
                    #     log_parts = [f"[Eye Signal] action={action}"]

                    #     if center_offset is not None:
                    #         cx, cy = float(center_offset[0]), float(center_offset[1])
                    #         log_parts.append(f"center_offset=({cx:.4f}, {cy:.4f})")
                    #     else:
                    #         log_parts.append("center_offset=None")

                    #     if offset_raw is not None:
                    #         rx, ry = float(offset_raw[0]), float(offset_raw[1])
                    #         log_parts.append(f"offset_raw=({rx:.4f}, {ry:.4f})")
                    #     else:
                    #         log_parts.append("offset_raw=None")

                    #     if offset is not None:
                    #         dx, dy = float(offset[0]), float(offset[1])
                    #         log_parts.append(f"offset_compensated=({dx:.4f}, {dy:.4f})")
                    #     else:
                    #         log_parts.append("offset_compensated=None")

                    #     print(", ".join(log_parts))
                    # except Exception as _e:
                    #     print(f"[Eye Signal] 打印中心与偏移时出错: {_e}")

                    # 处理眼动信号
                    self._process_eye_signal(action)
                
                time.sleep(0.01)  # 控制帧率
                
            except Exception as e:
                print(f"眼部信号采集错误: {e}")
                time.sleep(0.1)
    
    def _filter_blink_signal(self, blink_status: BlinkStatus) -> BlinkStatus:
        """
        使用帧数阈值过滤正常眨眼，只保留有意眨眼
        
        原理：
        - 正常眨眼持续时间短（< 10帧），有意眨眼持续时间长（> 15帧）
        - 统计连续检测到眨眼的帧数，只有连续N帧才认为是有意眨眼
        - 输出后进入冷却期，防止重复触发
        
        Parameters
        ----------
        blink_status : BlinkStatus
            原始眨眼状态
        
        Returns
        -------
        BlinkStatus
            过滤后的眨眼状态，如果是正常眨眼则返回 NONE
        """
        # 1. 更新冷却期计数器
        if self._blink_cooldown_counter['left'] > 0:
            self._blink_cooldown_counter['left'] -= 1
        if self._blink_cooldown_counter['right'] > 0:
            self._blink_cooldown_counter['right'] -= 1
        
        # 2. 获取当前眨眼状态
        left_blink = (blink_status == BlinkStatus.LEFT)
        right_blink = (blink_status == BlinkStatus.RIGHT)
        
        # 3. 处理左眼眨眼
        if left_blink:
            # 如果不在冷却期，增加计数
            if self._blink_cooldown_counter['left'] == 0:
                self._blink_state['left']['count'] += 1
                
                # 如果连续帧数达到确认阈值，认为是有意眨眼
                if self._blink_state['left']['count'] >= self.blink_confirm_frames:
                    # 确认有意眨眼，重置计数，进入冷却期
                    self._blink_state['left']['count'] = 0
                    self._blink_cooldown_counter['left'] = self.blink_cooldown_frames
                    return BlinkStatus.LEFT
        else:
            # 检测不到眨眼，重置计数（允许去抖动）
            if self._blink_state['left']['count'] > 0:
                self._blink_state['left']['count'] = 0
        
        # 4. 处理右眼眨眼（逻辑同左眼）
        if right_blink:
            if self._blink_cooldown_counter['right'] == 0:
                self._blink_state['right']['count'] += 1
                
                if self._blink_state['right']['count'] >= self.blink_confirm_frames:
                    self._blink_state['right']['count'] = 0
                    self._blink_cooldown_counter['right'] = self.blink_cooldown_frames
                    return BlinkStatus.RIGHT
        else:
            if self._blink_state['right']['count'] > 0:
                self._blink_state['right']['count'] = 0
        
        # 5. 无有效眨眼（正常眨眼被过滤）
        return BlinkStatus.NONE
    
    def _check_if_closing(self, face_landmarks) -> bool:
        """
        检查当前帧是否处于闭眼状态
        
        用于向下看多帧验证：如果序列中有闭眼帧，则判定为眨眼而非向下看
        
        Parameters
        ----------
        face_landmarks : MediaPipe face landmarks
            人脸关键点
        
        Returns
        -------
        bool
            True表示当前帧处于闭眼状态，False表示未闭眼
        """
        if not self.gaze_estimator or not face_landmarks:
            return False
        
        # 使用与底层相同的闭眼检测逻辑
        left_blink = self.gaze_estimator.detect_blink(face_landmarks, is_left_eye=True)
        right_blink = self.gaze_estimator.detect_blink(face_landmarks, is_left_eye=False)
        
        # 如果任一眼睛闭眼，认为处于闭眼状态
        return left_blink or right_blink
    
    def _verify_down_with_history(
        self, 
        current_gaze: GazeDirection, 
        debug_info: dict,
        face_landmarks
    ) -> bool:
        """
        使用多帧历史验证向下看，区分眨眼和真正的向下看
        
        原理：
        - 维护最近N帧的状态（视线方向、是否闭眼、眼高比例等）
        - 只有所有帧都满足向下看条件，才确认向下看
        - 如果序列中有闭眼帧，判定为眨眼而非向下看
        
        Parameters
        ----------
        current_gaze : GazeDirection
            当前帧的视线方向
        debug_info : dict
            调试信息字典，包含眼高比例等信息
        face_landmarks : MediaPipe face landmarks
            人脸关键点，用于闭眼检测
        
        Returns
        -------
        bool
            True表示通过多帧验证，确认向下看；False表示验证失败（可能是眨眼）
        """
        # 1. 获取当前帧的闭眼状态
        is_closing = self._check_if_closing(face_landmarks)
        
        # 2. 获取当前帧的眼高比例
        height_ratio = debug_info.get("height_ratio", 1.0)
        
        # 3. 更新历史记录
        self._down_verification_history.append({
            'gaze': current_gaze,
            'is_closing': is_closing,
            'height_ratio': height_ratio,
        })
        
        # 只保留最近N帧
        if len(self._down_verification_history) > self._down_verification_history_size:
            self._down_verification_history.pop(0)
        
        # 4. 如果历史记录不足，无法判断
        if len(self._down_verification_history) < self._down_verification_min_frames:
            return False
        
        # 5. 检查历史记录中是否有闭眼帧
        recent_closing_count = sum(1 for h in self._down_verification_history 
                                   if h['is_closing'])
        if recent_closing_count > 0:
            # 有闭眼帧，判定为眨眼而非向下看，清空历史重新开始
            self._down_verification_history.clear()
            return False
        
        # 6. 检查是否所有帧都是DOWN
        recent_down_count = sum(1 for h in self._down_verification_history 
                                if h['gaze'] == GazeDirection.DOWN)
        if recent_down_count == len(self._down_verification_history):
            # 所有帧都是DOWN且没有闭眼帧，确认向下看
            return True
        
        # 7. 如果序列中有非DOWN帧（如CENTER、UP等），清空历史重新开始验证
        # 这样可以避免在快速切换方向时误判
        non_down_count = sum(1 for h in self._down_verification_history 
                            if h['gaze'] != GazeDirection.DOWN)
        if non_down_count > 0:
            # 有非DOWN帧，清空历史重新开始验证
            self._down_verification_history.clear()
            return False
        
        # 8. 其他情况（历史中有部分DOWN但未达到全部），不确认
        return False
    
    def _process_eye_signal(self, signal: str):
        """处理眼部信号"""
        # 信号去重
        if signal == self.last_signal:
            return
        
        self.last_signal = signal
        
        # 信号映射（将眼部控制C的输出映射到协同控制器需要的格式）
        mapped_signal = self._map_eye_signal(signal)
        
        if mapped_signal:
            # 调用回调函数
            if self.signal_callback:
                self.signal_callback(mapped_signal)
    
    def _map_eye_signal(self, signal: str) -> Optional[str]:
        """映射眼部信号到协同控制器格式"""
        # 直接映射，因为眼部控制C已经输出了正确的格式
        signal_mapping = {
            "UP": "UP",
            "DOWN": "DOWN", 
            "LEFT": "LEFT",
            "RIGHT": "RIGHT",
            "LEFT_EYE_CLOSED": "LEFT_EYE_CLOSED",
            "RIGHT_EYE_CLOSED": "RIGHT_EYE_CLOSED",
            "CLOSE": "CLOSE"
        }
        
        return signal_mapping.get(signal)
    
    def get_status(self) -> Dict[str, Any]:
        """获取接口状态"""
        status = {
            "is_running": self.is_running,
            "camera_index": self.camera_index,
            "last_signal": self.last_signal,
            "components_initialized": all([
                self.video_input is not None,
                self.gaze_estimator is not None,
                self.face_landmarks_detector is not None
            ])
        }
        
        # 添加眨眼检测阈值信息
        if self.gaze_estimator:
            status["blink_thresholds"] = self.gaze_estimator.get_blink_thresholds()
        
        return status
    
    def set_blink_thresholds(self, ear_threshold: float = None, eye_height_threshold: float = None):
        """
        设置眨眼检测阈值
        
        Parameters
        ----------
        ear_threshold : float, optional
            EAR阈值，低于此值认为眨眼
        eye_height_threshold : float, optional
            眼睛高度阈值（像素），低于此值认为眨眼
        
        Examples
        --------
        >>> interface = EyeSignalInterface()
        >>> # 降低阈值，使检测更严格（减少误检）
        >>> interface.set_blink_thresholds(ear_threshold=0.20, eye_height_threshold=2)
        >>> # 提高阈值，使检测更敏感（更容易检测到眨眼）
        >>> interface.set_blink_thresholds(ear_threshold=0.30, eye_height_threshold=5)
        """
        if self.gaze_estimator:
            self.gaze_estimator.set_blink_thresholds(ear_threshold, eye_height_threshold)
        else:
            # 如果还未初始化，保存参数供初始化时使用
            if ear_threshold is not None:
                self.ear_threshold = ear_threshold
            if eye_height_threshold is not None:
                self.eye_height_threshold = eye_height_threshold


def test_eye_interface(frames_per_step: int = 30):
    """
    测试眼部信号接口
    
    Parameters
    ----------
    enable_ml_training : bool
        是否启用ML训练（在校准过程中收集数据并训练模型）
    frames_per_step : int
        每个校准步骤采集的帧数
    """
    interface = EyeSignalInterface(
        camera_index=0,
        show_display=True,
        auto_calibrate=False,   # 手动控制校准，以便传递ML训练参数
    )
    
    def signal_handler(signal: str):
        print(f"[信号处理器] 收到眼部信号: {signal}")
        # 打印分类器输出的每类概率
        if interface.gaze_estimator:
            # 如果使用ML模型，显示每类的概率
            if hasattr(interface.gaze_estimator, 'use_ml_model') and interface.gaze_estimator.use_ml_model:
                if hasattr(interface.gaze_estimator, '_last_prediction_info'):
                    pred_info = interface.gaze_estimator._last_prediction_info
                    if pred_info and 'class_probabilities' in pred_info:
                        class_probs = pred_info['class_probabilities']
                        # 按概率从高到低排序
                        sorted_probs = sorted(class_probs.items(), key=lambda x: x[1], reverse=True)
                        prob_str = ", ".join([f"{cls}={prob:.4f}" for cls, prob in sorted_probs])
                        print(f"[分类概率] {prob_str}")
                    else:
                        print("[分类概率] 暂无概率信息")
                else:
                    print("[分类概率] 模型未初始化")
    
    interface.set_signal_callback(signal_handler)
    
    try:
        # 先运行校准（默认启用ML训练）
        interface.run_user_calibration(frames_per_step=frames_per_step)
        
        # 校准完成后，启动实时检测
        if interface.start():
            while True:
                time.sleep(1)
                status = interface.get_status()
        else:
            print("眼部信号接口启动失败")
    except KeyboardInterrupt:
        print("\n用户中断测试")
    finally:
        interface.stop()


if __name__ == "__main__":
    try:
        test_eye_interface()
    except Exception as e:
        print(f"\n错误：程序执行失败: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

