#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Eye Debug Visualizer
====================

用途：
    - 可视化当前检测到的眼部关键点（轮廓 + 瞳孔）；
    - 可视化眉毛关键点和形状（左眉毛：绿色，右眉毛：洋红色）；
    - 可视化鼻尖关键点（青色）；
    - 重点显示眉毛相关信息：
        * 眉毛到瞳孔的距离（像素）
        * 眉毛形状变化（眉毛高度）
        * 眉毛到鼻尖的距离（像素）
    - 绘制距离连线（眉毛到瞳孔、眉毛到鼻尖）；
    - 可视化所有与视线方向判断相关的关键参数，便于调试上下/左右判定逻辑。

依赖本项目中的：
    - VideoInput
    - FaceLandmarksDetector
    - GazeDirectionEstimator
"""

import time
import os
from datetime import datetime
from typing import Optional

import cv2
import numpy as np

from video_input import VideoInput
from face_landmarks_detector import FaceLandmarksDetector
from gaze_direction_estimator import (
    GazeDirectionEstimator,
    GazeDirection,
    BlinkStatus,
)


def _draw_eye_landmarks_and_pupils(
    frame,
    face_landmarks,
    estimator: GazeDirectionEstimator,
) -> dict:
    """
    在帧上绘制眼部轮廓关键点、瞳孔位置、眉毛关键点和鼻尖，并计算相关距离和高度。
    
    Returns
    -------
    dict
        包含计算出的距离和形状信息：
        - left_eyebrow_to_pupil_dist: 左眉毛到瞳孔的距离
        - right_eyebrow_to_pupil_dist: 右眉毛到瞳孔的距离
        - left_eyebrow_to_nose_height: 左眉毛到鼻尖的高度（垂直距离）
        - right_eyebrow_to_nose_height: 右眉毛到鼻尖的高度（垂直距离）
        - left_eyebrow_height: 左眉毛高度（形状指标）
        - right_eyebrow_height: 右眉毛高度（形状指标）
    """
    result = {
        'left_eyebrow_to_pupil_dist': 0.0,
        'right_eyebrow_to_pupil_dist': 0.0,
        'left_eyebrow_to_nose_height': 0.0,
        'right_eyebrow_to_nose_height': 0.0,
        'left_eyebrow_height': 0.0,
        'right_eyebrow_height': 0.0,
    }
    
    try:
        landmarks = face_landmarks.landmark
        h, w = frame.shape[:2]

        # MediaPipe Face Mesh 关键点索引（468点模型）
        LEFT_EYEBROW_LANDMARKS = [107, 55, 65, 52, 53, 46]  # 左眉毛
        RIGHT_EYEBROW_LANDMARKS = [336, 285, 295, 282, 283, 276]  # 右眉毛
        NOSE_TIP_INDEX = 1  # 鼻尖

        # 获取鼻尖位置
        nose_tip_x = int(landmarks[NOSE_TIP_INDEX].x * w)
        nose_tip_y = int(landmarks[NOSE_TIP_INDEX].y * h)
        cv2.circle(frame, (nose_tip_x, nose_tip_y), 6, (255, 255, 0), -1)  # 青色表示鼻尖

        # 获取瞳孔位置
        left_pupil_idx = estimator.LEFT_EYE_PUPIL_INDEX
        right_pupil_idx = estimator.RIGHT_EYE_PUPIL_INDEX
        lx = int(landmarks[left_pupil_idx].x * w)
        ly = int(landmarks[left_pupil_idx].y * h)
        rx = int(landmarks[right_pupil_idx].x * w)
        ry = int(landmarks[right_pupil_idx].y * h)

        cv2.circle(frame, (lx, ly), 5, (0, 0, 255), -1)   # 左瞳孔 红色
        cv2.circle(frame, (rx, ry), 5, (0, 0, 255), -1)   # 右瞳孔

        # 计算左眉毛中心点和形状
        left_eyebrow_points = []
        for idx in LEFT_EYEBROW_LANDMARKS:
            x = int(landmarks[idx].x * w)
            y = int(landmarks[idx].y * h)
            left_eyebrow_points.append((x, y))
            cv2.circle(frame, (x, y), 3, (0, 255, 0), -1)  # 绿色表示左眉毛
        
        # 绘制左眉毛形状（连接关键点）
        if len(left_eyebrow_points) > 1:
            for i in range(len(left_eyebrow_points) - 1):
                cv2.line(frame, left_eyebrow_points[i], left_eyebrow_points[i+1], 
                        (0, 255, 0), 2)  # 绿色线条
        
        # 计算左眉毛中心
        left_eyebrow_center_x = int(np.mean([p[0] for p in left_eyebrow_points]))
        left_eyebrow_center_y = int(np.mean([p[1] for p in left_eyebrow_points]))
        cv2.circle(frame, (left_eyebrow_center_x, left_eyebrow_center_y), 4, (0, 255, 0), 2)  # 左眉毛中心
        
        # 计算左眉毛高度（最高点和最低点的Y坐标差）
        left_eyebrow_y_coords = [p[1] for p in left_eyebrow_points]
        left_eyebrow_height = max(left_eyebrow_y_coords) - min(left_eyebrow_y_coords)
        result['left_eyebrow_height'] = left_eyebrow_height

        # 计算右眉毛中心点和形状
        right_eyebrow_points = []
        for idx in RIGHT_EYEBROW_LANDMARKS:
            x = int(landmarks[idx].x * w)
            y = int(landmarks[idx].y * h)
            right_eyebrow_points.append((x, y))
            cv2.circle(frame, (x, y), 3, (255, 0, 255), -1)  # 洋红色表示右眉毛
        
        # 绘制右眉毛形状（连接关键点）
        if len(right_eyebrow_points) > 1:
            for i in range(len(right_eyebrow_points) - 1):
                cv2.line(frame, right_eyebrow_points[i], right_eyebrow_points[i+1], 
                        (255, 0, 255), 2)  # 洋红色线条
        
        # 计算右眉毛中心
        right_eyebrow_center_x = int(np.mean([p[0] for p in right_eyebrow_points]))
        right_eyebrow_center_y = int(np.mean([p[1] for p in right_eyebrow_points]))
        cv2.circle(frame, (right_eyebrow_center_x, right_eyebrow_center_y), 4, (255, 0, 255), 2)  # 右眉毛中心
        
        # 计算右眉毛高度
        right_eyebrow_y_coords = [p[1] for p in right_eyebrow_points]
        right_eyebrow_height = max(right_eyebrow_y_coords) - min(right_eyebrow_y_coords)
        result['right_eyebrow_height'] = right_eyebrow_height

        # 计算距离
        # 左眉毛到左瞳孔的距离
        left_eyebrow_to_pupil_dist = np.sqrt((left_eyebrow_center_x - lx)**2 + (left_eyebrow_center_y - ly)**2)
        result['left_eyebrow_to_pupil_dist'] = left_eyebrow_to_pupil_dist
        cv2.line(frame, (left_eyebrow_center_x, left_eyebrow_center_y), (lx, ly), 
                (0, 255, 0), 1)  # 绿色虚线表示距离
        
        # 右眉毛到右瞳孔的距离
        right_eyebrow_to_pupil_dist = np.sqrt((right_eyebrow_center_x - rx)**2 + (right_eyebrow_center_y - ry)**2)
        result['right_eyebrow_to_pupil_dist'] = right_eyebrow_to_pupil_dist
        cv2.line(frame, (right_eyebrow_center_x, right_eyebrow_center_y), (rx, ry), 
                (255, 0, 255), 1)  # 洋红色虚线表示距离
        
        # 左眉毛到鼻尖的高度（垂直距离，只计算Y坐标差值）
        left_eyebrow_to_nose_height = abs(left_eyebrow_center_y - nose_tip_y)
        result['left_eyebrow_to_nose_height'] = left_eyebrow_to_nose_height
        # 绘制垂直方向的线表示高度
        cv2.line(frame, (left_eyebrow_center_x, left_eyebrow_center_y), 
                (left_eyebrow_center_x, nose_tip_y), (0, 255, 255), 2)  # 黄色垂直线表示高度
        
        # 右眉毛到鼻尖的高度（垂直距离，只计算Y坐标差值）
        right_eyebrow_to_nose_height = abs(right_eyebrow_center_y - nose_tip_y)
        result['right_eyebrow_to_nose_height'] = right_eyebrow_to_nose_height
        # 绘制垂直方向的线表示高度
        cv2.line(frame, (right_eyebrow_center_x, right_eyebrow_center_y), 
                (right_eyebrow_center_x, nose_tip_y), (0, 255, 255), 2)  # 黄色垂直线表示高度

        # 简化显示：只绘制关键的眼部轮廓点（可选）
        # 左眼轮廓（简化显示）
        for idx in estimator.LEFT_EYE_LANDMARKS[::2]:  # 每隔一个点显示
            x = int(landmarks[idx].x * w)
            y = int(landmarks[idx].y * h)
            cv2.circle(frame, (x, y), 1, (0, 255, 255), -1)  # 小黄点

        # 右眼轮廓（简化显示）
        for idx in estimator.RIGHT_EYE_LANDMARKS[::2]:  # 每隔一个点显示
            x = int(landmarks[idx].x * w)
            y = int(landmarks[idx].y * h)
            cv2.circle(frame, (x, y), 1, (0, 255, 255), -1)  # 小黄点

    except Exception as e:
        print(f"[EyeDebug] 绘制眼部关键点失败: {e}")
    
    return result


def _draw_param_text(
    frame,
    gaze_direction: Optional[GazeDirection],
    blink_status: BlinkStatus,
    debug_info: dict,
    estimator: GazeDirectionEstimator,
    eyebrow_info: dict,
    is_recording: bool = False,
) -> None:
    """
    在帧左侧叠加显示所有与视线方向相关的重要参数，重点显示眉毛相关信息。
    """
    h, w = frame.shape[:2]
    x0, y0 = 10, 20
    dy = 18
    
    # 显示录制状态
    if is_recording:
        cv2.putText(frame, "REC", (w - 80, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        cv2.circle(frame, (w - 100, 25), 8, (0, 0, 255), -1)  # 红色录制指示器

    g = gaze_direction.value.upper() if gaze_direction else "CENTER"
    cv2.putText(frame, f"Gaze: {g}", (x0, y0),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    y0 += dy

    cv2.putText(frame, f"Blink: {blink_status.value}", (x0, y0),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
    y0 += dy + 5

    # ===== 眉毛相关信息（重点显示） =====
    cv2.putText(frame, "--- Eyebrow Info ---", (x0, y0),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    y0 += dy

    # 眉毛到瞳孔的距离
    left_eb_to_pupil = eyebrow_info.get('left_eyebrow_to_pupil_dist', 0.0)
    right_eb_to_pupil = eyebrow_info.get('right_eyebrow_to_pupil_dist', 0.0)
    cv2.putText(frame, f"L_Eb->Pupil: {left_eb_to_pupil:.1f}px", (x0, y0),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)  # 绿色，加粗
    y0 += dy
    cv2.putText(frame, f"R_Eb->Pupil: {right_eb_to_pupil:.1f}px", (x0, y0),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 0, 255), 2)  # 洋红色，加粗
    y0 += dy

    # 眉毛到鼻尖的高度（垂直距离）
    left_eb_to_nose_height = eyebrow_info.get('left_eyebrow_to_nose_height', 0.0)
    right_eb_to_nose_height = eyebrow_info.get('right_eyebrow_to_nose_height', 0.0)
    cv2.putText(frame, f"L_Eb->Nose H: {left_eb_to_nose_height:.1f}px", (x0, y0),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)  # 黄色，加粗
    y0 += dy
    cv2.putText(frame, f"R_Eb->Nose H: {right_eb_to_nose_height:.1f}px", (x0, y0),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)  # 黄色，加粗
    y0 += dy

    # 眉毛形状（高度）
    left_eb_height = eyebrow_info.get('left_eyebrow_height', 0.0)
    right_eb_height = eyebrow_info.get('right_eyebrow_height', 0.0)
    cv2.putText(frame, f"L_Eb Height: {left_eb_height:.1f}px", (x0, y0),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)  # 绿色，加粗
    y0 += dy
    cv2.putText(frame, f"R_Eb Height: {right_eb_height:.1f}px", (x0, y0),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 0, 255), 2)  # 洋红色，加粗
    y0 += dy + 5

    # ===== 其他参数（次要显示） =====
    cv2.putText(frame, "--- Other Params ---", (x0, y0),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    y0 += dy

    # 偏移相关
    off_raw = debug_info.get("normalized_offset_raw")
    off = debug_info.get("normalized_offset")
    cv2.putText(
        frame,
        f"Offset_raw: {off_raw[0]:+.3f}, {off_raw[1]:+.3f}" if off_raw is not None else "Offset_raw: None",
        (x0, y0),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (255, 255, 255),
        1,
    )
    y0 += dy

    cv2.putText(
        frame,
        f"Offset_cmp: {off[0]:+.3f}, {off[1]:+.3f}" if off is not None else "Offset_cmp: None",
        (x0, y0),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (255, 255, 255),
        1,
    )
    y0 += dy

    # 阈值与中心补偿
    cx, cy = estimator.center_offset
    cv2.putText(frame, f"Center_off: {cx:+.3f}, {cy:+.3f}", (x0, y0),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
    y0 += dy

    cv2.putText(frame, f"H_th: {estimator.horizontal_threshold:.3f}", (x0, y0),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
    y0 += dy

    cv2.putText(frame,
                f"V_up_th: {estimator.vertical_threshold_up:.3f}, V_dn_th: {estimator.vertical_threshold_down:.3f}",
                (x0, y0),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
    y0 += dy

    # EAR 与高度
    le = debug_info.get("left_ear", 0.0)
    re = debug_info.get("right_ear", 0.0)
    lh = debug_info.get("left_eye_height", 0.0)
    rh = debug_info.get("right_eye_height", 0.0)
    cv2.putText(frame, f"L/R EAR: {le:.3f} / {re:.3f}", (x0, y0),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 200, 200), 1)
    y0 += dy
    cv2.putText(frame, f"L/R H: {lh:.1f} / {rh:.1f}", (x0, y0),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 200, 200), 1)
    y0 += dy

    # 形状辅助参数
    eye_h = debug_info.get("eye_height", 0.0)
    center_h = debug_info.get("center_eye_height", 0.0)
    h_ratio = debug_info.get("height_ratio", 1.0)
    r_up = debug_info.get("vertical_shape_ratio_up", 1.0)
    r_dn = debug_info.get("vertical_shape_ratio_down", 1.0)

    cv2.putText(frame, f"EyeH: {eye_h:.1f} / Center: {center_h:.1f}", (x0, y0),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 255), 1)
    y0 += dy
    cv2.putText(frame, f"H_ratio: {h_ratio:.3f}", (x0, y0),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 255), 1)
    y0 += dy
    cv2.putText(frame, f"R_up/R_dn: {r_up:.3f}/{r_dn:.3f}", (x0, y0),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 255), 1)
    y0 += dy

    # 眨眼阈值
    ear_th = estimator.ear_threshold
    h_th = estimator.eye_height_threshold
    cv2.putText(frame, f"Blink EAR_th: {ear_th:.3f}, H_th: {h_th:.2f}", (x0, y0),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 255, 180), 1)


def run_eye_debug_visualizer(
    camera_index: int = 0,
    width: int = 640,
    height: int = 480,
) -> None:
    """
    启动一个调试窗口：
        - 显示摄像头画面；
        - 绘制眼部关键点和瞳孔位置；
        - 绘制眉毛关键点和形状（左眉毛：绿色，右眉毛：洋红色）；
        - 绘制鼻尖关键点（青色）；
        - 绘制距离连线（眉毛到瞳孔、眉毛到鼻尖）；
        - 重点显示眉毛相关信息：眉毛到瞳孔的距离、眉毛形状变化、眉毛到鼻尖的距离；
        - 实时展示与视线方向相关的参数。

    按键：
        - q: 退出调试。
        - r: 开始/停止录制视频。
    """
    print("=== Eye Debug Visualizer ===")

    # 先探测可用摄像头，便于排查问题
    try:
        from video_input import VideoInput as _VI  # 避免与下方 video 变量冲突
        cams = _VI.list_available_cameras(max_index=5, api_preference="msmf")
        print(f"[EyeDebug] 可用摄像头索引: {cams}")
    except Exception as e:
        print(f"[EyeDebug] 探测可用摄像头时出错: {e}")

    # 初始化视频输入
    try:
        print(f"[EyeDebug] 正在打开摄像头 {camera_index} ...")
        video = VideoInput(
            source=camera_index,
            width=width,
            height=height,
            api_preference="msmf",
        )
        opened = video.is_opened()
        print(f"[EyeDebug] VideoInput.is_opened() = {opened}")
        if not opened:
            print(f"[EyeDebug] 无法打开摄像头 {camera_index}")
            return
    except Exception as e:
        print(f"[EyeDebug] 创建 VideoInput 时出错: {e}")
        return

    # 初始化人脸关键点与视线估计
    try:
        print("[EyeDebug] 正在初始化 FaceLandmarksDetector ...")
        face_detector = FaceLandmarksDetector(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        print("[EyeDebug] FaceLandmarksDetector 初始化完成")
    except Exception as e:
        print(f"[EyeDebug] 初始化 FaceLandmarksDetector 失败: {e}")
        video.release()
        return

    try:
        print("[EyeDebug] 正在初始化 GazeDirectionEstimator ...")
        estimator = GazeDirectionEstimator(
            image_width=width,
            image_height=height,
        )
        print("[EyeDebug] GazeDirectionEstimator 初始化完成")
    except Exception as e:
        print(f"[EyeDebug] 初始化 GazeDirectionEstimator 失败: {e}")
        video.release()
        face_detector.close()
        return

    window_name = "Eye Debug Visualizer"
    print("按 'q' 退出调试")
    print("按 'r' 开始/停止录制视频")

    # 视频录制相关变量
    is_recording = False
    video_writer = None
    output_filename = None
    fps = 30.0  # 录制帧率

    try:
        while True:
            ok, frame = video.read()
            if not ok or frame is None:
                time.sleep(0.01)
                continue

            # 镜像
            frame = cv2.flip(frame, 1)

            face_landmarks = face_detector.get_first_face_landmarks(frame)
            gaze_direction = None
            blink_status = BlinkStatus.NONE
            debug_info = {}
            eyebrow_info = {
                'left_eyebrow_to_pupil_dist': 0.0,
                'right_eyebrow_to_pupil_dist': 0.0,
                'left_eyebrow_to_nose_height': 0.0,
                'right_eyebrow_to_nose_height': 0.0,
                'left_eyebrow_height': 0.0,
                'right_eyebrow_height': 0.0,
            }

            if face_landmarks:
                # 估计视线与眨眼
                gaze_direction, blink_status = estimator.estimate(face_landmarks)
                debug_info = estimator.get_detailed_info(face_landmarks)

                # 绘制眼部关键点、眉毛和鼻尖，并计算距离
                eyebrow_info = _draw_eye_landmarks_and_pupils(frame, face_landmarks, estimator)

            # 叠加参数文本（重点显示眉毛相关信息）
            _draw_param_text(frame, gaze_direction, blink_status, debug_info, estimator, eyebrow_info, is_recording)

            # 如果正在录制，写入帧
            if is_recording and video_writer is not None:
                video_writer.write(frame)

            cv2.imshow(window_name, frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                print("[EyeDebug] 用户退出调试。")
                break
            elif key == ord('r'):
                if not is_recording:
                    # 开始录制
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    output_dir = "recordings"
                    os.makedirs(output_dir, exist_ok=True)
                    output_filename = os.path.join(output_dir, f"eye_debug_{timestamp}.mp4")
                    
                    # 获取帧的尺寸
                    h, w = frame.shape[:2]
                    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                    video_writer = cv2.VideoWriter(output_filename, fourcc, fps, (w, h))
                    
                    if video_writer.isOpened():
                        is_recording = True
                        print(f"[EyeDebug] 开始录制视频: {output_filename}")
                    else:
                        print(f"[EyeDebug] 无法创建视频文件: {output_filename}")
                        video_writer = None
                else:
                    # 停止录制
                    if video_writer is not None:
                        video_writer.release()
                        video_writer = None
                    is_recording = False
                    print(f"[EyeDebug] 录制已停止，视频已保存: {output_filename}")
                    output_filename = None

    except KeyboardInterrupt:
        print("\n[EyeDebug] 用户中断。")
    finally:
        # 如果正在录制，停止录制
        try:
            if is_recording and video_writer is not None:
                video_writer.release()
                if output_filename:
                    print(f"[EyeDebug] 录制已停止，视频已保存: {output_filename}")
        except Exception as e:
            print(f"[EyeDebug] 停止录制时出错: {e}")
        
        # 清理资源
        try:
            if 'video' in locals():
                video.release()
        except Exception as e:
            print(f"[EyeDebug] 释放视频资源时出错: {e}")
        
        try:
            if 'face_detector' in locals():
                face_detector.close()
        except Exception as e:
            print(f"[EyeDebug] 关闭人脸检测器时出错: {e}")
        
        cv2.destroyAllWindows()


if __name__ == "__main__":
    run_eye_debug_visualizer()


