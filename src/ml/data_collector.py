"""
数据收集器
==========

在校准过程中收集特征数据和标签，用于训练机器学习模型。
"""

import json
import numpy as np
from pathlib import Path
from typing import List, Dict, Any, Optional
from datetime import datetime
from collections import defaultdict

from ..eye.feature_extractor import EyeFeatureExtractor
from ..core.types import GazeDirection, BlinkStatus


class DataCollector:
    """数据收集器"""
    
    def __init__(self, output_dir: str = "data/training", feature_extractor: Optional[EyeFeatureExtractor] = None):
        """
        初始化数据收集器
        
        Parameters
        ----------
        output_dir : str
            数据保存目录
        feature_extractor : EyeFeatureExtractor, optional
            特征提取器，如果为None则创建默认提取器
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # 特征提取器
        if feature_extractor is None:
            from ..eye.feature_extractor import create_default_extractor
            self.feature_extractor = create_default_extractor()
        else:
            self.feature_extractor = feature_extractor
        
        # 数据缓存（统一标签系统）
        self.features_buffer: List[np.ndarray] = []
        self.unified_labels_buffer: List[str] = []  # 统一标签：UP, DOWN, LEFT, RIGHT, CENTER, LEFT_BLINK, RIGHT_BLINK
        
        # 统计信息
        self.stats = defaultdict(int)
    
    def collect_unified_sample(self, face_landmarks, image_width: int, image_height: int, 
                               unified_label: str, center_offset: Optional[np.ndarray] = None):
        """
        收集一个样本（使用统一标签）
        
        Parameters
        ----------
        face_landmarks : MediaPipe face landmarks
            人脸关键点对象
        image_width : int
            图像宽度（像素）
        image_height : int
            图像高度（像素）
        unified_label : str
            统一标签：UP, DOWN, LEFT, RIGHT, CENTER, LEFT_BLINK, RIGHT_BLINK
        center_offset : np.ndarray, optional
            中心补偿偏移量，如果提供则应用到特征提取中
        """
        # 提取特征（应用中心补偿）
        features = self.feature_extractor.extract(face_landmarks, image_width, image_height, center_offset)
        if features is None:
            return False
        
        # 验证特征
        if not self.feature_extractor.validate_features(features):
            return False
        
        # 添加到缓冲区
        self.features_buffer.append(features)
        self.unified_labels_buffer.append(unified_label)
        
        # 更新统计
        self.stats[unified_label] += 1
        
        return True
    
    def collect_from_calibration_step(self, face_landmarks, image_width: int, image_height: int, 
                                     step: int, center_offset: Optional[np.ndarray] = None):
        """
        根据校准步骤自动确定标签并收集数据
        
        使用统一的标签系统（合并视线方向和眨眼）：
        - UP, DOWN, LEFT, RIGHT, CENTER: 视线方向
        - LEFT_BLINK, RIGHT_BLINK: 眨眼状态
        - 去掉 NONE 标签（眨眼状态）
        
        Parameters
        ----------
        face_landmarks : MediaPipe face landmarks
            人脸关键点对象
        image_width : int
            图像宽度（像素）
        image_height : int
            图像高度（像素）
        step : int
            校准步骤编号：
            1=中心, 2=向上看, 3=向下看, 4=向左看, 5=向右看, 
            6=闭左睁右, 7=闭右睁左
        center_offset : np.ndarray, optional
            中心补偿偏移量，如果提供则应用到特征提取中
        """
        # 根据步骤确定统一标签
        unified_label = None
        
        if step == 1:
            unified_label = "CENTER"
        elif step == 2:
            unified_label = "UP"
        elif step == 3:
            unified_label = "DOWN"
        elif step == 4:
            unified_label = "LEFT"
        elif step == 5:
            unified_label = "RIGHT"
        elif step == 6:
            unified_label = "LEFT_BLINK"
        elif step == 7:
            unified_label = "RIGHT_BLINK"
        
        if unified_label is None:
            return False
        
        # 使用统一的标签收集数据（应用中心补偿）
        return self.collect_unified_sample(face_landmarks, image_width, image_height, unified_label, center_offset)
    
    def get_dataset(self) -> Dict[str, Any]:
        """
        获取当前收集的数据集
        
        Returns
        -------
        dict
            包含以下键的字典：
            - features: np.ndarray, 特征矩阵 (n_samples, n_features)
            - unified_labels: list, 统一标签列表（UP, DOWN, LEFT, RIGHT, CENTER, LEFT_BLINK, RIGHT_BLINK）
            - stats: dict, 统计信息
        """
        if len(self.features_buffer) == 0:
            return {
                'features': np.array([]),
                'unified_labels': [],
                'stats': dict(self.stats)
            }
        
        # 转换为numpy数组
        features_array = np.array(self.features_buffer)
        
        return {
            'features': features_array,
            'unified_labels': self.unified_labels_buffer.copy(),
            'stats': dict(self.stats)
        }
    
    def save_dataset(self, filename: Optional[str] = None, format: str = 'json'):
        """
        保存数据集到文件
        
        Parameters
        ----------
        filename : str, optional
            文件名，如果为None则自动生成
        format : str
            保存格式：'json' 或 'npz'
        """
        dataset = self.get_dataset()
        
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"training_data_{timestamp}"
        
        filepath = self.output_dir / filename
        
        if format == 'json':
            # 保存为JSON格式（特征转换为列表）
            data = {
                'features': dataset['features'].tolist(),
                'unified_labels': dataset['unified_labels'],
                'stats': dataset['stats'],
                'feature_names': self.feature_extractor.get_feature_names(),
                'num_features': self.feature_extractor.num_features,
                'num_samples': len(dataset['unified_labels'])
            }
            filepath = filepath.with_suffix('.json')
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
        
        elif format == 'npz':
            # 保存为NPZ格式（numpy压缩格式）
            filepath = filepath.with_suffix('.npz')
            np.savez_compressed(
                filepath,
                features=dataset['features'],
                unified_labels=np.array(dataset['unified_labels'], dtype=object),
                stats=dataset['stats']
            )
        
        print(f"数据集已保存到: {filepath}")
        print(f"样本数量: {len(dataset['unified_labels'])}")
        print(f"统计信息: {dataset['stats']}")
        
        return str(filepath)
    
    def load_dataset(self, filepath: str) -> Dict[str, Any]:
        """
        从文件加载数据集
        
        Parameters
        ----------
        filepath : str
            文件路径
            
        Returns
        -------
        dict
            数据集字典
        """
        filepath = Path(filepath)
        
        if filepath.suffix == '.json':
            with open(filepath, 'r', encoding='utf-8') as f:
                data = json.load(f)
            # 转换特征为numpy数组
            data['features'] = np.array(data['features'])
        
        elif filepath.suffix == '.npz':
            data = np.load(filepath, allow_pickle=True)
            dataset = {
                'features': data['features'],
                'unified_labels': data['unified_labels'].tolist(),
                'stats': data['stats'].item() if 'stats' in data else {}
            }
            data.close()
            return dataset
        
        return data
    
    def clear(self):
        """清空数据缓冲区"""
        self.features_buffer.clear()
        self.unified_labels_buffer.clear()
        self.stats.clear()
    
    def get_stats(self) -> Dict[str, int]:
        """获取统计信息"""
        return dict(self.stats)
    
    def print_stats(self):
        """打印统计信息"""
        print("=== 数据收集统计 ===")
        print(f"总样本数: {len(self.features_buffer)}")
        print(f"特征维度: {self.feature_extractor.num_features}")
        print("\n统一标签分布:")
        for label, count in sorted(self.stats.items()):
            print(f"  {label}: {count}")

