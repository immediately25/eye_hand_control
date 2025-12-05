"""
眼部特征提取器
==============

直接从 MediaPipe 关键点提取用于机器学习模型的特征。

当前提取的特征：
1. left_ear, right_ear (2维)
2. left_eye_height, right_eye_height (2维)
3. normalized_offset_x, normalized_offset_y (2维)
4. 派生特征（可选）：
   - ear_diff, height_diff, offset_magnitude (3维)
   - eyebrow_to_pupil_height (眉骨到瞳孔的平均高度) (1维)
   - pupil_to_nose_distance (瞳孔到鼻尖的距离) (1维)
"""

import numpy as np
from typing import Dict, Any, Optional, List, Union

# 导入常量
try:
    from ..core.constants import (
        LEFT_EYE_PUPIL_INDEX,
        RIGHT_EYE_PUPIL_INDEX,
        LEFT_EYE_LANDMARKS,
        RIGHT_EYE_LANDMARKS,
        LEFT_EYEBROW_LANDMARKS,
        RIGHT_EYEBROW_LANDMARKS,
        NOSE_TIP_INDEX,
    )
except ImportError:
    # 如果导入失败，使用默认值
    LEFT_EYE_PUPIL_INDEX = 473
    RIGHT_EYE_PUPIL_INDEX = 468
    LEFT_EYE_LANDMARKS = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
    RIGHT_EYE_LANDMARKS = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
    LEFT_EYEBROW_LANDMARKS = [107, 55, 65, 52, 53, 46]
    RIGHT_EYEBROW_LANDMARKS = [336, 285, 295, 282, 283, 276]
    NOSE_TIP_INDEX = 1


class EyeFeatureExtractor:
    """眼部特征提取器"""
    
    # 基础特征名称列表
    BASE_FEATURE_NAMES = [
        'left_ear',
        'right_ear',
        'left_eye_height',
        'right_eye_height',
        'normalized_offset_x',
        'normalized_offset_y',
    ]
    
    # 派生特征名称列表
    DERIVED_FEATURE_NAMES = [
        'ear_diff',                    # left_ear - right_ear
        'height_diff',                 # left_eye_height - right_eye_height
        'offset_magnitude',            # sqrt(offset_x^2 + offset_y^2)
        'eyebrow_to_pupil_height',     # 眉骨到瞳孔的平均高度
        'pupil_to_nose_distance',      # 瞳孔到鼻尖的距离
    ]
    
    def __init__(self, include_derived_features: bool = True):
        """
        初始化特征提取器
        
        Parameters
        ----------
        include_derived_features : bool, default=True
            是否包含派生特征（ear_diff, height_diff, offset_magnitude, eyebrow_to_pupil_height, pupil_to_nose_distance）
        """
        self.include_derived_features = include_derived_features
        
        # 构建特征名称列表
        self.feature_names = list(self.BASE_FEATURE_NAMES)
        
        if include_derived_features:
            self.feature_names.extend(self.DERIVED_FEATURE_NAMES)
    
    @property
    def num_features(self) -> int:
        """返回特征数量"""
        return len(self.feature_names)
    
    def calculate_ear(self, eye_landmarks: np.ndarray) -> float:
        """
        计算眼睛纵横比 (Eye Aspect Ratio, EAR)
        
        Parameters
        ----------
        eye_landmarks : np.ndarray
            眼睛关键点坐标，shape为(n, 2)
            
        Returns
        -------
        float
            EAR值
        """
        if eye_landmarks.shape[0] < 6:
            return 1.0
        
        top_y = np.min(eye_landmarks[:, 1])
        bottom_y = np.max(eye_landmarks[:, 1])
        vertical_dist = abs(bottom_y - top_y)
        
        left_x = np.min(eye_landmarks[:, 0])
        right_x = np.max(eye_landmarks[:, 0])
        horizontal_dist = abs(right_x - left_x)
        
        if horizontal_dist < 1e-6:
            return 0.0
        
        ear = vertical_dist / horizontal_dist
        return ear
    
    def extract(self, face_landmarks, image_width: int, image_height: int, 
                center_offset: Optional[np.ndarray] = None) -> Optional[np.ndarray]:
        """
        直接从 MediaPipe 关键点提取特征向量
        
        Parameters
        ----------
        face_landmarks : MediaPipe face landmarks
            人脸关键点对象
        image_width : int
            图像宽度（像素）
        image_height : int
            图像高度（像素）
        center_offset : np.ndarray, optional
            中心补偿偏移量，如果提供则应用到 normalized_offset 特征上
            形状为 (2,)，包含 [offset_x, offset_y]
            
        Returns
        -------
        np.ndarray or None
            特征向量，如果提取失败返回 None
        """
        if face_landmarks is None:
            return None
        
        try:
            landmarks = face_landmarks.landmark
            features = []
            
            # 1. 获取眼睛关键点并计算EAR和眼高
            left_eye_landmarks = np.array([
                [landmarks[idx].x * image_width, landmarks[idx].y * image_height]
                for idx in LEFT_EYE_LANDMARKS
            ], dtype=np.float64)
            
            right_eye_landmarks = np.array([
                [landmarks[idx].x * image_width, landmarks[idx].y * image_height]
                for idx in RIGHT_EYE_LANDMARKS
            ], dtype=np.float64)
            
            # 计算EAR
            left_ear = self.calculate_ear(left_eye_landmarks)
            right_ear = self.calculate_ear(right_eye_landmarks)
            features.append(left_ear)
            features.append(right_ear)
            
            # 计算眼高
            left_eye_height = np.max(left_eye_landmarks[:, 1]) - np.min(left_eye_landmarks[:, 1])
            right_eye_height = np.max(right_eye_landmarks[:, 1]) - np.min(right_eye_landmarks[:, 1])
            features.append(left_eye_height)
            features.append(right_eye_height)
            
            # 2. 计算归一化偏移
            left_pupil = np.array([
                landmarks[LEFT_EYE_PUPIL_INDEX].x * image_width,
                landmarks[LEFT_EYE_PUPIL_INDEX].y * image_height
            ])
            
            right_pupil = np.array([
                landmarks[RIGHT_EYE_PUPIL_INDEX].x * image_width,
                landmarks[RIGHT_EYE_PUPIL_INDEX].y * image_height
            ])
            
            left_eye_center = np.mean(left_eye_landmarks, axis=0)
            right_eye_center = np.mean(right_eye_landmarks, axis=0)
            
            left_offset = left_pupil - left_eye_center
            right_offset = right_pupil - right_eye_center
            avg_offset = (left_offset + right_offset) / 2.0
            
            left_eye_size = np.max(left_eye_landmarks, axis=0) - np.min(left_eye_landmarks, axis=0)
            right_eye_size = np.max(right_eye_landmarks, axis=0) - np.min(right_eye_landmarks, axis=0)
            avg_eye_size = (left_eye_size + right_eye_size) / 2.0
            
            normalized_offset = avg_offset / (avg_eye_size + 1e-6)
            
            # 应用中心补偿（如果提供）
            if center_offset is not None:
                if isinstance(center_offset, (list, tuple, np.ndarray)):
                    center_offset = np.array(center_offset, dtype=np.float64)
                    if center_offset.shape == (2,):
                        normalized_offset = normalized_offset - center_offset
                else:
                    # 如果格式不正确，忽略补偿
                    pass
            
            features.append(float(normalized_offset[0]))
            features.append(float(normalized_offset[1]))
            
            # 3. 派生特征（可选）
            if self.include_derived_features:
                # EAR差值
                ear_diff = left_ear - right_ear
                features.append(ear_diff)
                
                # 眼高差值
                height_diff = left_eye_height - right_eye_height
                features.append(height_diff)
                
                # 偏移幅度（基于补偿后的normalized_offset计算）
                offset_magnitude = np.sqrt(normalized_offset[0] ** 2 + normalized_offset[1] ** 2)
                features.append(offset_magnitude)
                
                # 眉骨到瞳孔的平均高度（计算眉骨中心用于派生特征）
                left_eyebrow_points = np.array([
                    [landmarks[idx].x * image_width, landmarks[idx].y * image_height]
                    for idx in LEFT_EYEBROW_LANDMARKS
                ], dtype=np.float64)
                left_eyebrow_center = np.mean(left_eyebrow_points, axis=0)
                
                right_eyebrow_points = np.array([
                    [landmarks[idx].x * image_width, landmarks[idx].y * image_height]
                    for idx in RIGHT_EYEBROW_LANDMARKS
                ], dtype=np.float64)
                right_eyebrow_center = np.mean(right_eyebrow_points, axis=0)
                
                left_eyebrow_to_pupil = abs(left_eyebrow_center[1] - left_pupil[1])
                right_eyebrow_to_pupil = abs(right_eyebrow_center[1] - right_pupil[1])
                eyebrow_to_pupil_height = (left_eyebrow_to_pupil + right_eyebrow_to_pupil) / 2.0
                features.append(eyebrow_to_pupil_height)
                
                # 瞳孔到鼻尖的距离（使用平均瞳孔位置）
                nose_tip = np.array([
                    landmarks[NOSE_TIP_INDEX].x * image_width,
                    landmarks[NOSE_TIP_INDEX].y * image_height
                ])
                avg_pupil = (left_pupil + right_pupil) / 2.0
                pupil_to_nose_distance = np.sqrt(
                    (avg_pupil[0] - nose_tip[0]) ** 2 + (avg_pupil[1] - nose_tip[1]) ** 2
                )
                features.append(pupil_to_nose_distance)
            
            # 转换为numpy数组
            feature_vector = np.array(features, dtype=np.float32)
            return feature_vector
            
        except Exception as e:
            print(f"特征提取失败: {e}")
            return None
    
    def extract_to_list(self, face_landmarks, image_width: int, image_height: int,
                       center_offset: Optional[np.ndarray] = None) -> Optional[List[float]]:
        """
        提取特征并返回Python列表（用于JSON序列化等场景）
        
        Parameters
        ----------
        face_landmarks : MediaPipe face landmarks
            人脸关键点对象
        image_width : int
            图像宽度（像素）
        image_height : int
            图像高度（像素）
        center_offset : np.ndarray, optional
            中心补偿偏移量
            
        Returns
        -------
        list or None
            特征列表，如果提取失败返回 None
        """
        feature_vector = self.extract(face_landmarks, image_width, image_height, center_offset)
        if feature_vector is None:
            return None
        return feature_vector.tolist()
    
    def extract_to_dict(self, face_landmarks, image_width: int, image_height: int,
                        center_offset: Optional[np.ndarray] = None) -> Optional[Dict[str, float]]:
        """
        提取特征并返回字典（键为特征名，值为特征值）
        
        Parameters
        ----------
        face_landmarks : MediaPipe face landmarks
            人脸关键点对象
        image_width : int
            图像宽度（像素）
        image_height : int
            图像高度（像素）
        center_offset : np.ndarray, optional
            中心补偿偏移量
            
        Returns
        -------
        dict or None
            特征字典，如果提取失败返回 None
        """
        feature_vector = self.extract(face_landmarks, image_width, image_height, center_offset)
        if feature_vector is None:
            return None
        
        return dict(zip(self.feature_names, feature_vector))
    
    def validate_features(self, feature_vector: Union[np.ndarray, List[float]]) -> bool:
        """
        验证特征向量是否有效
        
        Parameters
        ----------
        feature_vector : np.ndarray or list
            特征向量
            
        Returns
        -------
        bool
            如果特征向量有效返回 True
        """
        if feature_vector is None:
            return False
        
        # 转换为numpy数组
        if isinstance(feature_vector, list):
            feature_vector = np.array(feature_vector)
        
        # 检查维度
        if len(feature_vector) != self.num_features:
            return False
        
        # 检查是否包含NaN或Inf
        if np.any(np.isnan(feature_vector)) or np.any(np.isinf(feature_vector)):
            return False
        
        return True
    
    def get_feature_names(self) -> List[str]:
        """
        获取特征名称列表
        
        Returns
        -------
        list
            特征名称列表
        """
        return self.feature_names.copy()
    
    def print_feature_info(self, feature_vector: Union[np.ndarray, List[float]]):
        """
        打印特征信息（用于调试）
        
        Parameters
        ----------
        feature_vector : np.ndarray or list
            特征向量
        """
        if feature_vector is None:
            print("特征向量为 None")
            return
        
        if isinstance(feature_vector, list):
            feature_vector = np.array(feature_vector)
        
        print(f"特征数量: {len(feature_vector)}")
        print("特征详情:")
        for i, (name, value) in enumerate(zip(self.feature_names, feature_vector)):
            print(f"  {i+1}. {name}: {value:.6f}")


# 便捷函数：创建默认特征提取器
def create_default_extractor(include_derived_features: bool = True) -> EyeFeatureExtractor:
    """
    创建默认的特征提取器
    
    Parameters
    ----------
    include_derived_features : bool, default=True
        是否包含派生特征
        
    Returns
    -------
    EyeFeatureExtractor
        特征提取器实例
    """
    return EyeFeatureExtractor(
        include_derived_features=include_derived_features
    )


# 示例用法
if __name__ == "__main__":
    # 创建特征提取器
    extractor = create_default_extractor()
    
    print(f"特征维度: {extractor.num_features}")
    print(f"特征名称: {extractor.get_feature_names()}")
    print("\n注意：此示例需要实际的 MediaPipe face_landmarks 对象才能运行")

