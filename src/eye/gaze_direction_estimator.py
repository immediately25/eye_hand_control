"""
视线方向估计器
根据MediaPipe输出的眼部瞳孔和眼眶关键点判断视线方向（上下左右）和眨眼情况
"""
import numpy as np
import numpy.typing as npt
from typing import Optional, Tuple, Literal

# 从核心模块导入类型定义（使用相对导入）
try:
    from ..core.types import GazeDirection, BlinkStatus
    from ..core.constants import (
        LEFT_EYE_PUPIL_INDEX,
        RIGHT_EYE_PUPIL_INDEX,
        LEFT_EYE_INNER_CORNER,
        LEFT_EYE_OUTER_CORNER,
        LEFT_EYE_TOP,
        LEFT_EYE_BOTTOM,
        LEFT_EYE_LANDMARKS,
        RIGHT_EYE_INNER_CORNER,
        RIGHT_EYE_OUTER_CORNER,
        RIGHT_EYE_TOP,
        RIGHT_EYE_BOTTOM,
        RIGHT_EYE_LANDMARKS,
        LEFT_EYEBROW_LANDMARKS,
        RIGHT_EYEBROW_LANDMARKS,
        NOSE_TIP_INDEX,
        DEFAULT_EAR_THRESHOLD,
        DEFAULT_EYE_HEIGHT_THRESHOLD,
        DEFAULT_EYEBROW_HEIGHT_DIFF_THRESHOLD
    )
except ImportError:
    # 向后兼容：如果新模块不存在，尝试绝对导入
    try:
        from src.core.types import GazeDirection, BlinkStatus
        from src.core.constants import (
            LEFT_EYE_PUPIL_INDEX,
            RIGHT_EYE_PUPIL_INDEX,
            LEFT_EYE_INNER_CORNER,
            LEFT_EYE_OUTER_CORNER,
            LEFT_EYE_TOP,
            LEFT_EYE_BOTTOM,
            LEFT_EYE_LANDMARKS,
            RIGHT_EYE_INNER_CORNER,
            RIGHT_EYE_OUTER_CORNER,
            RIGHT_EYE_TOP,
            RIGHT_EYE_BOTTOM,
            RIGHT_EYE_LANDMARKS,
            LEFT_EYEBROW_LANDMARKS,
            RIGHT_EYEBROW_LANDMARKS,
            NOSE_TIP_INDEX,
            DEFAULT_EAR_THRESHOLD,
            DEFAULT_EYE_HEIGHT_THRESHOLD,
            DEFAULT_EYEBROW_HEIGHT_DIFF_THRESHOLD
        )
    except ImportError:
        # 向后兼容：如果新模块不存在，使用本地定义
        from enum import Enum
        
        class GazeDirection(Enum):
            """视线方向枚举"""
            UP = "up"
            DOWN = "down"
            LEFT = "left"
            RIGHT = "right"
            CENTER = "center"  # 居中/正前方
            CLOSE = "close"    # 闭眼
        
        class BlinkStatus(Enum):
            """眨眼状态枚举"""
            NONE = "none"      # 无眨眼
            LEFT = "left"      # 左眼眨眼
            RIGHT = "right"    # 右眼眨眼
            BOTH = "both"      # 双眼眨眼
        
        # 向后兼容：定义常量
        LEFT_EYE_PUPIL_INDEX = 473
        RIGHT_EYE_PUPIL_INDEX = 468
        LEFT_EYE_INNER_CORNER = 33
        LEFT_EYE_OUTER_CORNER = 133
        LEFT_EYE_TOP = 159
        LEFT_EYE_BOTTOM = 145
        LEFT_EYE_LANDMARKS = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
        RIGHT_EYE_INNER_CORNER = 362
        RIGHT_EYE_OUTER_CORNER = 263
        RIGHT_EYE_TOP = 386
        RIGHT_EYE_BOTTOM = 374
        RIGHT_EYE_LANDMARKS = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
        LEFT_EYEBROW_LANDMARKS = [107, 55, 65, 52, 53, 46]
        RIGHT_EYEBROW_LANDMARKS = [336, 285, 295, 282, 283, 276]
        NOSE_TIP_INDEX = 1
        DEFAULT_EAR_THRESHOLD = 0.25
        DEFAULT_EYE_HEIGHT_THRESHOLD = 3
        DEFAULT_EYEBROW_HEIGHT_DIFF_THRESHOLD = 5.0


class GazeDirectionEstimator:
    """视线方向估计器"""
    
    # MediaPipe Face Mesh 关键点索引
    # 注意：这些类属性用于向后兼容，值从常量模块导入（如果可用）
    try:
        LEFT_EYE_PUPIL_INDEX = LEFT_EYE_PUPIL_INDEX
        RIGHT_EYE_PUPIL_INDEX = RIGHT_EYE_PUPIL_INDEX
        LEFT_EYE_INNER_CORNER = LEFT_EYE_INNER_CORNER
        LEFT_EYE_OUTER_CORNER = LEFT_EYE_OUTER_CORNER
        LEFT_EYE_TOP = LEFT_EYE_TOP
        LEFT_EYE_BOTTOM = LEFT_EYE_BOTTOM
        LEFT_EYE_LANDMARKS = LEFT_EYE_LANDMARKS
        RIGHT_EYE_INNER_CORNER = RIGHT_EYE_INNER_CORNER
        RIGHT_EYE_OUTER_CORNER = RIGHT_EYE_OUTER_CORNER
        RIGHT_EYE_TOP = RIGHT_EYE_TOP
        RIGHT_EYE_BOTTOM = RIGHT_EYE_BOTTOM
        RIGHT_EYE_LANDMARKS = RIGHT_EYE_LANDMARKS
        LEFT_EYEBROW_LANDMARKS = LEFT_EYEBROW_LANDMARKS
        RIGHT_EYEBROW_LANDMARKS = RIGHT_EYEBROW_LANDMARKS
        NOSE_TIP_INDEX = NOSE_TIP_INDEX
        DEFAULT_EAR_THRESHOLD = DEFAULT_EAR_THRESHOLD
        DEFAULT_EYE_HEIGHT_THRESHOLD = DEFAULT_EYE_HEIGHT_THRESHOLD
    except NameError:
        # 向后兼容：如果常量未导入，使用默认值
        LEFT_EYE_PUPIL_INDEX = 473
        RIGHT_EYE_PUPIL_INDEX = 468
        LEFT_EYE_INNER_CORNER = 33
        LEFT_EYE_OUTER_CORNER = 133
        LEFT_EYE_TOP = 159
        LEFT_EYE_BOTTOM = 145
        LEFT_EYE_LANDMARKS = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
        RIGHT_EYE_INNER_CORNER = 362
        RIGHT_EYE_OUTER_CORNER = 263
        RIGHT_EYE_TOP = 386
        RIGHT_EYE_BOTTOM = 374
        RIGHT_EYE_LANDMARKS = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
        LEFT_EYEBROW_LANDMARKS = [107, 55, 65, 52, 53, 46]
        RIGHT_EYEBROW_LANDMARKS = [336, 285, 295, 282, 283, 276]
        NOSE_TIP_INDEX = 1
        DEFAULT_EAR_THRESHOLD = 0.25
        DEFAULT_EYE_HEIGHT_THRESHOLD = 3
    
    def __init__(
        self, 
        image_width: int = 640, 
        image_height: int = 480,
        ear_threshold: float = None,
        eye_height_threshold: float = None,
        use_ml_model: bool = False,
        ml_classifier = None
    ):
        """
        初始化视线方向估计器
        
        Parameters
        ----------
        image_width : int
            图像宽度
        image_height : int
            图像高度
        ear_threshold : float, optional
            EAR阈值，低于此值认为眨眼。默认使用 DEFAULT_EAR_THRESHOLD (0.25)
            降低此值：更严格，减少误检，但可能漏检轻微眨眼
            提高此值：更敏感，更容易检测到眨眼，但可能误检
        eye_height_threshold : float, optional
            眼睛高度阈值（像素），低于此值认为眨眼。默认使用 DEFAULT_EYE_HEIGHT_THRESHOLD (3)
            降低此值：更严格，减少误检，但可能漏检轻微眨眼
            提高此值：更敏感，更容易检测到眨眼，但可能误检
        use_ml_model : bool, optional
            是否使用机器学习模型进行预测。默认False（使用规则方法）
        ml_classifier : GazeClassifier, optional
            机器学习分类器实例。如果use_ml_model=True但未提供，需要后续通过set_ml_classifier设置
        """
        self.image_width = image_width
        self.image_height = image_height
        
        # ML模型支持
        self.use_ml_model = use_ml_model
        self.ml_classifier = ml_classifier
        self.feature_extractor = None  # 延迟初始化
        self._last_prediction_info = None  # 保存最后一次预测的概率信息
        
        # 眨眼检测阈值（可配置）
        # 支持左右眼分别设置EAR阈值
        default_ear = ear_threshold if ear_threshold is not None else self.DEFAULT_EAR_THRESHOLD
        self.left_ear_threshold = default_ear
        self.right_ear_threshold = default_ear
        # 为兼容旧代码，保留 ear_threshold 作为左右眼阈值的平均值
        self.ear_threshold = default_ear
        self.eye_height_threshold = eye_height_threshold if eye_height_threshold is not None else self.DEFAULT_EYE_HEIGHT_THRESHOLD

        # 视线中心偏移补偿（在用户校准步骤1中写入）
        # normalized_offset_compensated = normalized_offset - center_offset
        # 默认为 (0, 0)，即不做补偿
        self.center_offset = np.zeros(2, dtype=np.float64)
        
        # 视线方向判断的阈值（相对于眼眶大小的比例）
        # 水平方向支持左右不同阈值（在用户校准阶段写入）
        # 使用绝对值比较偏移量大小
        self.horizontal_threshold_left = 0.15   # 向左看的阈值（|X|，默认15%）
        self.horizontal_threshold_right = 0.15  # 向右看的阈值（|X|，默认15%）
        # 为兼容旧代码，保留一个 horizontal_threshold 只读视图（取左右阈值平均值）
        self.horizontal_threshold = (self.horizontal_threshold_left + self.horizontal_threshold_right) / 2.0
        # 垂直方向支持上下不同阈值（单位同为归一化比例）
        # 默认情况下，上下阈值相同；用户校准时可单独设置
        self.vertical_threshold_up = 0.15     # 向上看的阈值（负方向使用）
        self.vertical_threshold_down = 0.15   # 向下看的阈值（正方向使用）
        # 为兼容旧代码，保留一个 vertical_threshold 只读视图（取上下阈值中的较小值）
        self.vertical_threshold = min(self.vertical_threshold_up, self.vertical_threshold_down)

        # 垂直方向形状辅助判定相关参数（在校准阶段写入）
        # 以"中心视线状态"的眼高为基准，记录向上/向下看的高度比例
        # 支持左右眼分别设置
        self.left_center_eye_height: float = 0.0
        self.right_center_eye_height: float = 0.0
        # 为兼容旧代码，保留 center_eye_height 作为左右眼高度的平均值
        self.center_eye_height: float = 0.0
        self.vertical_shape_ratio_up: float = 1.0
        self.vertical_shape_ratio_down: float = 1.0
        # 允许的比例偏差容差（例如 0.2 表示 ±20%）
        self.vertical_shape_tolerance_up: float = 0.25
        self.vertical_shape_tolerance_down: float = 0.1
        # 闭眼时的眼眶大小相对于初始眼眶大小的比例（用于区分闭眼和向下看）
        # 支持左右眼分别设置
        self.left_blink_eye_height_ratio: float = 0.0
        self.right_blink_eye_height_ratio: float = 0.0
        # 为兼容旧代码，保留 blink_eye_height_ratio 作为左右眼比率的平均值
        self.blink_eye_height_ratio: float = 0.0
        
        # 基于眉毛到鼻尖高度差的眨眼检测参数
        # 初始化阶段（眼睛直视中心时）记录的左右眉毛到鼻尖的高度差
        self.initial_left_eyebrow_to_nose_height: float = 0.0  # 左眉毛到鼻尖的高度差
        self.initial_right_eyebrow_to_nose_height: float = 0.0  # 右眉毛到鼻尖的高度差
        self.initial_eyebrow_height_diff: float = 0.0  # 初始左右眉毛高度差（左-右）
        
        # 闭左眼时记录的左右眉毛到鼻尖的高度差
        self.left_blink_left_eyebrow_to_nose_height: float = 0.0
        self.left_blink_right_eyebrow_to_nose_height: float = 0.0
        self.left_blink_eyebrow_height_diff: float = 0.0  # 闭左眼时的左右眉毛高度差（左-右）
        
        # 闭右眼时记录的左右眉毛到鼻尖的高度差
        self.right_blink_left_eyebrow_to_nose_height: float = 0.0
        self.right_blink_right_eyebrow_to_nose_height: float = 0.0
        self.right_blink_eyebrow_height_diff: float = 0.0  # 闭右眼时的左右眉毛高度差（左-右）
        
        # 使用眉毛高度差判断眨眼的阈值（相对于初始高度差的变化量）
        self.eyebrow_height_diff_threshold: float = DEFAULT_EYEBROW_HEIGHT_DIFF_THRESHOLD
    
    def calculate_ear(self, eye_landmarks: npt.NDArray) -> float:
        """
        计算眼睛纵横比 (Eye Aspect Ratio, EAR)
        EAR = (|p2-p6| + |p3-p5|) / (2 * |p1-p4|)
        
        Parameters
        ----------
        eye_landmarks : npt.NDArray
            眼睛关键点坐标，shape为(n, 2)
        
        Returns
        -------
        float
            EAR值，值越小表示眼睛越闭合
        """
        if eye_landmarks.shape[0] < 6:
            return 1.0
        
        # 使用简化的EAR计算：使用上下边缘和左右边缘
        # 计算垂直距离（上下边缘）
        top_y = np.min(eye_landmarks[:, 1])
        bottom_y = np.max(eye_landmarks[:, 1])
        vertical_dist = abs(bottom_y - top_y)
        
        # 计算水平距离（左右边缘）
        left_x = np.min(eye_landmarks[:, 0])
        right_x = np.max(eye_landmarks[:, 0])
        horizontal_dist = abs(right_x - left_x)
        
        if horizontal_dist < 1e-6:
            return 0.0
        
        # EAR = 垂直距离 / 水平距离
        ear = vertical_dist / horizontal_dist
        return ear
    
    def get_eye_landmarks(self, face_landmarks, is_left_eye: bool) -> Optional[npt.NDArray]:
        """
        获取眼睛关键点坐标（用于EAR计算和眼眶中心计算）
        
        Parameters
        ----------
        face_landmarks : MediaPipe face landmarks
            人脸关键点
        is_left_eye : bool
            是否为左眼
        
        Returns
        -------
        Optional[npt.NDArray]
            眼睛关键点坐标，shape为(n, 2)，如果失败返回None
        """
        try:
            landmarks = face_landmarks.landmark
            
            if is_left_eye:
                # 使用左眼轮廓的关键点
                eye_indices = self.LEFT_EYE_LANDMARKS
            else:
                # 使用右眼轮廓的关键点
                eye_indices = self.RIGHT_EYE_LANDMARKS
            
            eye_landmarks = np.array([
                [landmarks[idx].x * self.image_width, 
                 landmarks[idx].y * self.image_height]
                for idx in eye_indices
            ], dtype=np.float64)
            
            return eye_landmarks
        except Exception as e:
            print(f"获取眼睛关键点失败: {e}")
            return None
    
    def get_eye_corners(self, face_landmarks, is_left_eye: bool) -> Optional[npt.NDArray]:
        """
        获取眼角关键点（内眼角和外眼角）
        
        Parameters
        ----------
        face_landmarks : MediaPipe face landmarks
            人脸关键点
        is_left_eye : bool
            是否为左眼
        
        Returns
        -------
        Optional[npt.NDArray]
            眼角关键点坐标，shape为(2, 2)，[内眼角, 外眼角]，如果失败返回None
        """
        try:
            landmarks = face_landmarks.landmark
            
            if is_left_eye:
                inner_idx = self.LEFT_EYE_INNER_CORNER
                outer_idx = self.LEFT_EYE_OUTER_CORNER
            else:
                inner_idx = self.RIGHT_EYE_INNER_CORNER
                outer_idx = self.RIGHT_EYE_OUTER_CORNER
            
            corners = np.array([
                [landmarks[inner_idx].x * self.image_width, 
                 landmarks[inner_idx].y * self.image_height],
                [landmarks[outer_idx].x * self.image_width, 
                 landmarks[outer_idx].y * self.image_height]
            ], dtype=np.float64)
            
            return corners
        except Exception as e:
            print(f"获取眼角关键点失败: {e}")
            return None
    
    def calculate_eyebrow_to_nose_heights(self, face_landmarks) -> Optional[Tuple[float, float, float]]:
        """
        计算左右眉毛到鼻尖的高度差
        
        Parameters
        ----------
        face_landmarks : MediaPipe face landmarks
            人脸关键点
        
        Returns
        -------
        Optional[Tuple[float, float, float]]
            如果成功，返回 (left_height, right_height, height_diff)
            left_height: 左眉毛到鼻尖的高度差（像素）
            right_height: 右眉毛到鼻尖的高度差（像素）
            height_diff: 左右眉毛高度差（left_height - right_height，像素）
            如果失败返回None
        """
        try:
            landmarks = face_landmarks.landmark
            
            # 获取鼻尖位置
            nose_tip_y = landmarks[self.NOSE_TIP_INDEX].y * self.image_height
            
            # 计算左眉毛中心Y坐标（使用所有左眉毛关键点的平均Y坐标）
            left_eyebrow_y_coords = [
                landmarks[idx].y * self.image_height 
                for idx in self.LEFT_EYEBROW_LANDMARKS
            ]
            left_eyebrow_center_y = np.mean(left_eyebrow_y_coords)
            
            # 计算右眉毛中心Y坐标
            right_eyebrow_y_coords = [
                landmarks[idx].y * self.image_height 
                for idx in self.RIGHT_EYEBROW_LANDMARKS
            ]
            right_eyebrow_center_y = np.mean(right_eyebrow_y_coords)
            
            # 计算左右眉毛到鼻尖的高度差（Y坐标差，因为Y坐标向下为正）
            left_height = left_eyebrow_center_y - nose_tip_y
            right_height = right_eyebrow_center_y - nose_tip_y
            
            # 计算左右眉毛高度差（左-右）
            height_diff = left_height - right_height
            
            return (left_height, right_height, height_diff)
        except Exception as e:
            print(f"计算眉毛到鼻尖高度差失败: {e}")
            return None
    
    def detect_blink(self, face_landmarks, is_left_eye: bool) -> bool:
        """
        检测单眼眨眼
        
        Parameters
        ----------
        face_landmarks : MediaPipe face landmarks
            人脸关键点
        is_left_eye : bool
            是否为左眼
        
        Returns
        -------
        bool
            True表示眨眼，False表示未眨眼
        """
        eye_landmarks = self.get_eye_landmarks(face_landmarks, is_left_eye)
        if eye_landmarks is None:
            return False
        
        # 方法1：使用EAR（眼睛纵横比）
        # ear = self.calculate_ear(eye_landmarks)
        # # 根据左右眼使用对应的阈值
        # ear_thresh = self.left_ear_threshold if is_left_eye else self.right_ear_threshold
        # if ear < ear_thresh:
        #     return True
        
        # 方法2：使用眼睛高度（优先使用闭眼比例方法）
        eye_height = np.max(eye_landmarks[:, 1]) - np.min(eye_landmarks[:, 1])
        
        # 优先使用闭眼比例方法（如果已校准）
        # 根据左右眼使用对应的中心眼高和闭眼比例
        if is_left_eye:
            center_h = float(getattr(self, "left_center_eye_height", 0.0))
            blink_ratio = float(getattr(self, "left_blink_eye_height_ratio", 0.0))
        else:
            center_h = float(getattr(self, "right_center_eye_height", 0.0))
            blink_ratio = float(getattr(self, "right_blink_eye_height_ratio", 0.0))
        
        # 如果没有左右眼分别的中心眼高或闭眼比例，使用兼容属性
        if center_h <= 1e-6:
            center_h = float(getattr(self, "center_eye_height", 0.0))
        if blink_ratio <= 1e-6:
            blink_ratio = float(getattr(self, "blink_eye_height_ratio", 0.0))
        
        if center_h > 1e-6 and blink_ratio > 1e-6:
            # 使用闭眼比例方法：计算当前眼高相对于中心眼高的比例
            height_ratio = eye_height / center_h
            # 如果当前比例 <= 闭眼比例（或接近闭眼比例，允许小容差），则判定为眨眼
            # 容差设置为闭眼比例的10%，避免边界情况
            tolerance = blink_ratio * 0.1
            if height_ratio <= (blink_ratio + tolerance):
                return True
        else:
            # 如果没有闭眼比例信息，退化为原来的固定阈值方法
            if eye_height < self.eye_height_threshold:
                return True
        
        return False
    
    def detect_blinks(self, face_landmarks) -> BlinkStatus:
        """
        检测双眼眨眼状态
        
        使用左右眉毛到鼻尖的高度差来判断左右眨眼
        
        注意：此方法只检测单独左眼或单独右眼的眨眼，屏蔽双眼同时眨眼的情况
        
        Parameters
        ----------
        face_landmarks : MediaPipe face landmarks
            人脸关键点
        
        Returns
        -------
        BlinkStatus
            眨眼状态：
            - NONE: 无眨眼或双眼同时眨眼（双眼同时眨眼被屏蔽）
            - LEFT: 仅左眼眨眼
            - RIGHT: 仅右眼眨眼
        """
        # 首先使用原有的眼睛检测方法判断是否有眨眼
        left_blink = self.detect_blink(face_landmarks, is_left_eye=True)
        right_blink = self.detect_blink(face_landmarks, is_left_eye=False)
        
        # 如果检测到眨眼，使用眉毛高度差来判断是左眼还是右眼
        if left_blink or right_blink:
            # 计算当前眉毛到鼻尖的高度差
            eyebrow_heights = self.calculate_eyebrow_to_nose_heights(face_landmarks)
            
            if eyebrow_heights is not None:
                left_height, right_height, current_height_diff = eyebrow_heights
                
                # 检查是否已初始化眉毛高度差参数
                if (self.initial_eyebrow_height_diff != 0.0 and 
                    self.left_blink_eyebrow_height_diff != 0.0 and 
                    self.right_blink_eyebrow_height_diff != 0.0):
                    
                    # 计算当前高度差相对于初始高度差的变化
                    height_diff_change = current_height_diff - self.initial_eyebrow_height_diff
                    
                    # 计算闭左眼和闭右眼时的高度差变化
                    left_blink_diff_change = self.left_blink_eyebrow_height_diff - self.initial_eyebrow_height_diff
                    right_blink_diff_change = self.right_blink_eyebrow_height_diff - self.initial_eyebrow_height_diff
                    
                    # 判断当前高度差变化更接近闭左眼还是闭右眼
                    # 使用阈值来判断，避免误判
                    if abs(left_blink_diff_change) > 1e-6 and abs(right_blink_diff_change) > 1e-6:
                        # 计算相似度（使用距离）
                        dist_to_left_blink = abs(height_diff_change - left_blink_diff_change)
                        dist_to_right_blink = abs(height_diff_change - right_blink_diff_change)
                        
                        # 如果更接近闭左眼的模式，且距离小于阈值
                        if dist_to_left_blink < dist_to_right_blink and dist_to_left_blink < self.eyebrow_height_diff_threshold:
                            return BlinkStatus.LEFT
                        # 如果更接近闭右眼的模式，且距离小于阈值
                        elif dist_to_right_blink < dist_to_left_blink and dist_to_right_blink < self.eyebrow_height_diff_threshold:
                            return BlinkStatus.RIGHT
                        # 如果都不接近，可能是双眼同时眨眼，返回NONE
                        else:
                            return BlinkStatus.NONE
                    else:
                        # 如果校准数据不完整，退化为原有方法
                        pass
        
        # 如果未使用眉毛高度差方法，或校准数据不完整，使用原有方法
        # 屏蔽双眼同时眨眼的情况，只返回单独左眼或单独右眼的眨眼
        if left_blink and right_blink:
            # 双眼同时眨眼，返回 NONE（屏蔽）
            return BlinkStatus.NONE
        elif left_blink:
            # 仅左眼眨眼
            return BlinkStatus.LEFT
        elif right_blink:
            # 仅右眼眨眼
            return BlinkStatus.RIGHT
        else:
            # 无眨眼
            return BlinkStatus.NONE
    
    def estimate_gaze_direction(self, face_landmarks) -> Optional[GazeDirection]:
        """
        估计视线方向
        
        Parameters
        ----------
        face_landmarks : MediaPipe face landmarks
            人脸关键点
        
        Returns
        -------
        Optional[GazeDirection]
            视线方向，如果失败返回None
        """
        try:
            landmarks = face_landmarks.landmark
            
            # 获取左眼和右眼的眼眶关键点
            left_eye_landmarks = self.get_eye_landmarks(face_landmarks, is_left_eye=True)
            right_eye_landmarks = self.get_eye_landmarks(face_landmarks, is_left_eye=False)
            
            if left_eye_landmarks is None or right_eye_landmarks is None:
                return None

            # ===== 眨眼阶段屏蔽视线方向（逻辑3） =====
            # 使用与眨眼检测相同的 EAR / 高度阈值，判断是否处于闭眼或接近闭眼阶段。
            # 一旦处于该阶段，直接返回居中方向，避免闭眼导致的 UP/DOWN 误判。
            left_top_y = np.min(left_eye_landmarks[:, 1])
            left_bottom_y = np.max(left_eye_landmarks[:, 1])
            right_top_y = np.min(right_eye_landmarks[:, 1])
            right_bottom_y = np.max(right_eye_landmarks[:, 1])

            left_height = abs(left_bottom_y - left_top_y)
            right_height = abs(right_bottom_y - right_top_y)

            left_ear = self.calculate_ear(left_eye_landmarks)
            right_ear = self.calculate_ear(right_eye_landmarks)

            is_closing = False
            # 使用 EAR 阈值判断（左右眼分别使用对应的阈值）
            if left_ear < self.left_ear_threshold or right_ear < self.right_ear_threshold:
                is_closing = True
            
            # 使用高度判断（优先使用闭眼比例方法）
            left_center_h = float(getattr(self, "left_center_eye_height", 0.0))
            right_center_h = float(getattr(self, "right_center_eye_height", 0.0))
            center_h = float(getattr(self, "center_eye_height", 0.0))
            left_blink_ratio = float(getattr(self, "left_blink_eye_height_ratio", 0.0))
            right_blink_ratio = float(getattr(self, "right_blink_eye_height_ratio", 0.0))
            
            # 如果没有左右眼分别的中心眼高，使用兼容属性
            if left_center_h <= 1e-6:
                left_center_h = center_h
            if right_center_h <= 1e-6:
                right_center_h = center_h
            # 如果没有左右眼分别的比率，使用兼容属性
            if left_blink_ratio <= 1e-6:
                left_blink_ratio = float(getattr(self, "blink_eye_height_ratio", 0.0))
            if right_blink_ratio <= 1e-6:
                right_blink_ratio = float(getattr(self, "blink_eye_height_ratio", 0.0))
            
            if (left_center_h > 1e-6 or right_center_h > 1e-6) and (left_blink_ratio > 1e-6 or right_blink_ratio > 1e-6):
                # 使用闭眼比例方法：计算左右眼高度相对于各自中心眼高的比例
                left_height_ratio = left_height / left_center_h if left_center_h > 1e-6 else 1.0
                right_height_ratio = right_height / right_center_h if right_center_h > 1e-6 else 1.0
                # 容差设置为闭眼比例的10%
                left_tolerance = left_blink_ratio * 0.1 if left_blink_ratio > 1e-6 else 0.0
                right_tolerance = right_blink_ratio * 0.1 if right_blink_ratio > 1e-6 else 0.0
                # 如果任一眼睛的高度比例 <= 对应眼的闭眼比例（或接近），则判定为闭眼
                if (left_blink_ratio > 1e-6 and left_height_ratio <= (left_blink_ratio + left_tolerance)) or \
                   (right_blink_ratio > 1e-6 and right_height_ratio <= (right_blink_ratio + right_tolerance)):
                    is_closing = True
            else:
                # 如果没有闭眼比例信息，退化为原来的固定阈值方法
                if self.eye_height_threshold is not None:
                    if left_height <= self.eye_height_threshold or right_height <= self.eye_height_threshold:
                        is_closing = True

            if is_closing:
                # 眨眼或即将闭眼阶段：不根据瞳孔偏移估计视线方向，直接视为居中
                return GazeDirection.CENTER

            # ===== 正常视线方向估计 =====
            # 获取左眼和右眼的瞳孔位置
            left_pupil = np.array([
                landmarks[self.LEFT_EYE_PUPIL_INDEX].x * self.image_width,
                landmarks[self.LEFT_EYE_PUPIL_INDEX].y * self.image_height
            ])
            
            right_pupil = np.array([
                landmarks[self.RIGHT_EYE_PUPIL_INDEX].x * self.image_width,
                landmarks[self.RIGHT_EYE_PUPIL_INDEX].y * self.image_height
            ])
            
            # 计算眼眶中心
            left_eye_center = np.mean(left_eye_landmarks, axis=0)
            right_eye_center = np.mean(right_eye_landmarks, axis=0)
            
            # 计算瞳孔相对于眼眶中心的偏移
            left_offset = left_pupil - left_eye_center
            right_offset = right_pupil - right_eye_center
            
            # 使用双眼的平均偏移
            avg_offset = (left_offset + right_offset) / 2.0
            
            # 计算眼眶大小（用于归一化）
            left_eye_size = np.max(left_eye_landmarks, axis=0) - np.min(left_eye_landmarks, axis=0)
            right_eye_size = np.max(right_eye_landmarks, axis=0) - np.min(right_eye_landmarks, axis=0)
            avg_eye_size = (left_eye_size + right_eye_size) / 2.0
            
            # 归一化偏移（相对于眼眶大小）
            normalized_offset = avg_offset / (avg_eye_size + 1e-6)

            # 应用用户校准得到的中心补偿
            # compensated_offset = 原始归一化偏移 - center_offset
            compensated_offset = normalized_offset - self.center_offset
            
            # 判断视线方向
            horizontal_ratio = compensated_offset[0]  # X方向（左右）
            vertical_ratio = compensated_offset[1]    # Y方向（上下）

            # 使用非对称的上下阈值
            up_th = float(self.vertical_threshold_up)
            down_th = float(self.vertical_threshold_down)
            # 水平方向支持左右不同阈值；如果不存在则退化为统一阈值
            left_th = float(getattr(self, "horizontal_threshold_left", self.horizontal_threshold))
            right_th = float(getattr(self, "horizontal_threshold_right", self.horizontal_threshold))

            # 当前眼高（左右平均），用于形状辅助判定
            eye_height = (left_height + right_height) / 2.0
            # 使用左右眼分别的中心眼高计算高度比例
            left_center_h = float(getattr(self, "left_center_eye_height", 0.0))
            right_center_h = float(getattr(self, "right_center_eye_height", 0.0))
            center_h = float(getattr(self, "center_eye_height", 0.0))
            
            # 如果没有左右眼分别的中心眼高，使用兼容属性
            if left_center_h <= 1e-6:
                left_center_h = center_h
            if right_center_h <= 1e-6:
                right_center_h = center_h
            
            # 计算左右眼分别的高度比例，然后取平均值
            left_height_ratio = left_height / left_center_h if left_center_h > 1e-6 else 1.0
            right_height_ratio = right_height / right_center_h if right_center_h > 1e-6 else 1.0
            height_ratio = (left_height_ratio + right_height_ratio) / 2.0

            # 形状参考比例及容差
            r_up = float(getattr(self, "vertical_shape_ratio_up", 1.0))
            r_down = float(getattr(self, "vertical_shape_ratio_down", 1.0))
            tol_up = float(getattr(self, "vertical_shape_tolerance_up", 0.25))
            tol_down = float(getattr(self, "vertical_shape_tolerance_down", 0.1))

            # 判断主要方向
            abs_horizontal = abs(horizontal_ratio)
            abs_vertical = abs(vertical_ratio)

            # 如果在水平方向和垂直方向上偏移都很小，则认为是居中
            # 垂直方向使用 [-up_th, down_th] 作为"中心带"
            # if (
            #     abs_horizontal < self.horizontal_threshold and
            #     -up_th < vertical_ratio < down_th
            # ):
            #     return GazeDirection.CENTER

            # 判断主要方向（水平或垂直）
            if abs_horizontal > abs_vertical:
                # 水平方向为主
                if horizontal_ratio > right_th:
                    return GazeDirection.RIGHT
                elif horizontal_ratio < -left_th:
                    return GazeDirection.LEFT
            else:
                # 垂直方向为主，使用新的判断逻辑
                # 获取闭眼眼眶大小比例（用于区分闭眼和向下看）
                # 使用左右眼闭眼比例的最大值（更保守，避免误判）
                left_blink_ratio = float(getattr(self, "left_blink_eye_height_ratio", 0.0))
                right_blink_ratio = float(getattr(self, "right_blink_eye_height_ratio", 0.0))
                # 如果没有左右眼分别的比率，使用兼容属性
                if left_blink_ratio <= 1e-6:
                    left_blink_ratio = float(getattr(self, "blink_eye_height_ratio", 0.0))
                if right_blink_ratio <= 1e-6:
                    right_blink_ratio = float(getattr(self, "blink_eye_height_ratio", 0.0))
                # 使用左右眼闭眼比例的最大值（更保守，避免误判）
                blink_ratio = max(left_blink_ratio, right_blink_ratio) if (left_blink_ratio > 1e-6 or right_blink_ratio > 1e-6) else 0.0
                
                # 向下看：只使用眼眶大小比例判断，不用瞳孔相对位置
                # 需要满足：1) 高度比例接近 r_down；2) 高度比例大于闭眼比例（避免误判为闭眼）
                if left_center_h > 1e-6 or right_center_h > 1e-6:
                    # if height_ratio <= r_down * (1 + tol_down):
                    #     return GazeDirection.DOWN
                    if height_ratio <= r_down * (1 + tol_down):
                        # 高度比例符合向下看的特征
                        if blink_ratio > 1e-6:
                            # 如果已记录闭眼比例，需要确保当前高度比例大于闭眼比例

                            if height_ratio > blink_ratio:
                                return GazeDirection.DOWN
                            else:
                                # 高度比例接近或小于闭眼比例，可能是闭眼，返回闭眼
                                return GazeDirection.DOWN
                        else:
                            # 没有闭眼比例信息，直接判定为向下看
                            return GazeDirection.DOWN
                
                # 向上看：使用眼眶大小比例 + 瞳孔相对位置判断
                # 需要满足：1) 高度比例接近 r_up；2) 瞳孔相对位置 vertical_ratio < -up_th
                if center_h > 1e-6:
                    # if abs(height_ratio - r_up) <= tol_up and vertical_ratio < -up_th:
                    if height_ratio >= r_up - tol_up and vertical_ratio < - up_th:
                        return GazeDirection.UP
                
                # 如果没有中心高度信息，退化为仅用偏移判定
                if center_h <= 1e-6:
                    if vertical_ratio > down_th:
                        return GazeDirection.DOWN
                    elif vertical_ratio < -up_th:
                        return GazeDirection.UP

            # 其他情况（例如垂直偏移落在中心带内但略大于水平），保守认为居中
            return GazeDirection.CENTER
            
        except Exception as e:
            print(f"估计视线方向失败: {e}")
            return None
    
    def estimate(self, face_landmarks) -> Tuple[Optional[GazeDirection], BlinkStatus]:
        """
        估计视线方向和眨眼状态
        
        Parameters
        ----------
        face_landmarks : MediaPipe face landmarks
            人脸关键点
        
        Returns
        -------
        Tuple[Optional[GazeDirection], BlinkStatus]
            (视线方向, 眨眼状态)
        """
        # 如果使用ML模型且模型已加载
        if self.use_ml_model and self.ml_classifier is not None and self.ml_classifier.is_trained():
            try:
                # 获取详细信息
                detailed_info = self.get_detailed_info(face_landmarks)
                
                # 提取特征
                if self.feature_extractor is None:
                    from .feature_extractor import create_default_extractor
                    self.feature_extractor = create_default_extractor()
                
                features = self.feature_extractor.extract(
                    face_landmarks, 
                    self.image_width, 
                    self.image_height,
                    center_offset=self.center_offset  # 应用中心补偿
                )
                if features is not None and self.feature_extractor.validate_features(features):
                    # 使用ML模型预测
                    gaze_direction, blink_status, pred_info = self.ml_classifier.predict(features)
                    # 保存概率信息供外部访问
                    self._last_prediction_info = pred_info
                    return gaze_direction, blink_status
            except Exception as e:
                # ML预测失败，回退到规则方法
                print(f"ML预测失败，使用规则方法: {e}")
        
        # 使用规则方法（原有逻辑）
        gaze_direction = self.estimate_gaze_direction(face_landmarks)
        blink_status = self.detect_blinks(face_landmarks)
        
        return gaze_direction, blink_status
    
    def set_ml_classifier(self, classifier):
        """
        设置ML分类器
        
        Parameters
        ----------
        classifier : GazeClassifier
            ML分类器实例
        """
        self.ml_classifier = classifier
        self.use_ml_model = True
        print("ML分类器已设置，将使用ML模型进行预测")
    
    def get_detailed_info(self, face_landmarks) -> dict:
        """
        获取详细的视线和眨眼信息
        
        Parameters
        ----------
        face_landmarks : MediaPipe face landmarks
            人脸关键点
        
        Returns
        -------
        dict
            包含以下键的字典：
            - gaze_direction: GazeDirection 或 None
            - blink_status: BlinkStatus
            - left_ear: float (左眼EAR值)
            - right_ear: float (右眼EAR值)
            - left_eye_height: float (左眼高度，像素)
            - right_eye_height: float (右眼高度，像素)
            - normalized_offset: npt.NDArray (归一化的瞳孔偏移)
        """
        result = {
            'gaze_direction': None,
            'blink_status': BlinkStatus.NONE,
            'left_ear': 0.0,
            'right_ear': 0.0,
            'left_eye_height': 0.0,
            'right_eye_height': 0.0,
            # 原始归一化偏移（未减去中心补偿）
            'normalized_offset_raw': None,
            # 应用中心补偿后的偏移（与最终判定逻辑一致）
            'normalized_offset': None,
            # 实时形状辅助判定相关信息（便于调试）
            'eye_height': 0.0,
            'center_eye_height': getattr(self, "center_eye_height", 0.0),
            'height_ratio': 1.0,
            'vertical_shape_ratio_up': getattr(self, "vertical_shape_ratio_up", 1.0),
            'vertical_shape_ratio_down': getattr(self, "vertical_shape_ratio_down", 1.0),
        }
        
        try:
            # 视线方向
            result['gaze_direction'] = self.estimate_gaze_direction(face_landmarks)
            
            # 眨眼状态
            result['blink_status'] = self.detect_blinks(face_landmarks)
            
            # 获取眼睛关键点
            left_eye_landmarks = self.get_eye_landmarks(face_landmarks, is_left_eye=True)
            right_eye_landmarks = self.get_eye_landmarks(face_landmarks, is_left_eye=False)
            
            if left_eye_landmarks is not None:
                result['left_ear'] = self.calculate_ear(left_eye_landmarks)
                result['left_eye_height'] = np.max(left_eye_landmarks[:, 1]) - np.min(left_eye_landmarks[:, 1])
            
            if right_eye_landmarks is not None:
                result['right_ear'] = self.calculate_ear(right_eye_landmarks)
                result['right_eye_height'] = np.max(right_eye_landmarks[:, 1]) - np.min(right_eye_landmarks[:, 1])

            # 汇总当前眼高和比例信息
            lh = result['left_eye_height']
            rh = result['right_eye_height']
            if lh > 0.0 and rh > 0.0:
                eye_h = (lh + rh) / 2.0
                result['eye_height'] = eye_h
                c_h = result['center_eye_height']
                if c_h > 1e-6:
                    result['height_ratio'] = eye_h / c_h
            
            # 计算归一化偏移（并应用中心补偿，以便调试时看到的是补偿后的值）
            landmarks = face_landmarks.landmark
            
            left_pupil = np.array([
                landmarks[self.LEFT_EYE_PUPIL_INDEX].x * self.image_width,
                landmarks[self.LEFT_EYE_PUPIL_INDEX].y * self.image_height
            ])
            
            right_pupil = np.array([
                landmarks[self.RIGHT_EYE_PUPIL_INDEX].x * self.image_width,
                landmarks[self.RIGHT_EYE_PUPIL_INDEX].y * self.image_height
            ])
            
            if left_eye_landmarks is not None and right_eye_landmarks is not None:
                left_eye_center = np.mean(left_eye_landmarks, axis=0)
                right_eye_center = np.mean(right_eye_landmarks, axis=0)
                
                left_offset = left_pupil - left_eye_center
                right_offset = right_pupil - right_eye_center
                avg_offset = (left_offset + right_offset) / 2.0
                
                left_eye_size = np.max(left_eye_landmarks, axis=0) - np.min(left_eye_landmarks, axis=0)
                right_eye_size = np.max(right_eye_landmarks, axis=0) - np.min(right_eye_landmarks, axis=0)
                avg_eye_size = (left_eye_size + right_eye_size) / 2.0

                normalized_offset = avg_offset / (avg_eye_size + 1e-6)
                # 保存原始与补偿后的偏移，便于调试和日志打印
                result['normalized_offset_raw'] = normalized_offset
                result['normalized_offset'] = normalized_offset - self.center_offset
        
        except Exception as e:
            print(f"获取详细信息失败: {e}")
        
        return result
    
    def set_blink_thresholds(
        self, 
        ear_threshold: float = None, 
        eye_height_threshold: float = None,
        left_ear_threshold: float = None,
        right_ear_threshold: float = None
    ):
        """
        设置眨眼检测阈值
        
        Parameters
        ----------
        ear_threshold : float, optional
            EAR阈值，低于此值认为眨眼（如果设置了 left_ear_threshold 或 right_ear_threshold，此参数将被忽略）
        eye_height_threshold : float, optional
            眼睛高度阈值（像素），低于此值认为眨眼
        left_ear_threshold : float, optional
            左眼EAR阈值，低于此值认为眨眼
        right_ear_threshold : float, optional
            右眼EAR阈值，低于此值认为眨眼
        
        Examples
        --------
        >>> estimator = GazeDirectionEstimator()
        >>> # 设置左右眼不同的阈值
        >>> estimator.set_blink_thresholds(left_ear_threshold=0.20, right_ear_threshold=0.25)
        >>> # 或者使用统一的阈值（向后兼容）
        >>> estimator.set_blink_thresholds(ear_threshold=0.25)
        """
        # 优先使用左右眼分别的阈值
        if left_ear_threshold is not None:
            self.left_ear_threshold = float(left_ear_threshold)
        if right_ear_threshold is not None:
            self.right_ear_threshold = float(right_ear_threshold)
        # 如果只设置了统一的阈值，则同时设置左右眼
        if ear_threshold is not None and left_ear_threshold is None and right_ear_threshold is None:
            self.left_ear_threshold = float(ear_threshold)
            self.right_ear_threshold = float(ear_threshold)
        # 更新兼容属性为左右眼阈值的平均值
        self.ear_threshold = (self.left_ear_threshold + self.right_ear_threshold) / 2.0
        
        if eye_height_threshold is not None:
            self.eye_height_threshold = float(eye_height_threshold)
    
    def get_blink_thresholds(self) -> dict:
        """
        获取当前眨眼检测阈值
        
        Returns
        -------
        dict
            包含 ear_threshold、left_ear_threshold、right_ear_threshold 和 eye_height_threshold 的字典
        """
        return {
            'ear_threshold': self.ear_threshold,  # 兼容属性（左右眼平均值）
            'left_ear_threshold': self.left_ear_threshold,
            'right_ear_threshold': self.right_ear_threshold,
            'eye_height_threshold': self.eye_height_threshold
        }

