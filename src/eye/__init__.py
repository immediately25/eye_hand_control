"""
眼部控制模块
============

包含人脸关键点检测、视线方向估计和眼部信号接口。
"""

from .face_landmarks_detector import FaceLandmarksDetector
from .gaze_direction_estimator import GazeDirectionEstimator
from .feature_extractor import EyeFeatureExtractor, create_default_extractor

# 从 types 模块导入枚举类型（向后兼容）
try:
    from ..core.types import GazeDirection, BlinkStatus
except ImportError:
    # 向后兼容：如果新模块不存在，从 gaze_direction_estimator 导入
    from .gaze_direction_estimator import GazeDirection, BlinkStatus

# 导入 eye_interface
from .eye_interface import EyeSignalInterface

__all__ = [
    'FaceLandmarksDetector',
    'GazeDirectionEstimator', 
    'EyeSignalInterface',
    'EyeFeatureExtractor',
    'create_default_extractor',
    'GazeDirection',
    'BlinkStatus'
]

