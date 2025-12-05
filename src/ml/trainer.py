"""
模型训练器
==========

整合数据收集和模型训练的完整流程。
"""

import numpy as np
from pathlib import Path
from typing import Optional, Dict, Any
from datetime import datetime

from .data_collector import DataCollector
from .gaze_classifier import GazeClassifier
from ..eye.feature_extractor import EyeFeatureExtractor, create_default_extractor


class ModelTrainer:
    """模型训练器"""
    
    def __init__(self, 
                 feature_extractor: Optional[EyeFeatureExtractor] = None,
                 data_dir: str = "data/training",
                 model_dir: str = "models"):
        """
        初始化训练器
        
        Parameters
        ----------
        feature_extractor : EyeFeatureExtractor, optional
            特征提取器
        data_dir : str
            数据保存目录
        model_dir : str
            模型保存目录
        """
        if feature_extractor is None:
            self.feature_extractor = create_default_extractor()
        else:
            self.feature_extractor = feature_extractor
        
        self.data_collector = DataCollector(
            output_dir=data_dir,
            feature_extractor=self.feature_extractor
        )
        
        self.classifier = GazeClassifier()
        self.classifier.feature_names = self.feature_extractor.get_feature_names()
        
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(parents=True, exist_ok=True)
    
    def train_from_collector(self,
                            test_size: float = 0.2,
                            random_state: int = 42,
                            C: float = 1.0,
                            max_iter: int = 1000,
                            save_model: bool = True,
                            save_data: bool = True) -> Dict[str, Any]:
        """
        从数据收集器训练模型
        
        Parameters
        ----------
        test_size : float
            测试集比例
        random_state : int
            随机种子
        C : float
            正则化强度
        max_iter : int
            最大迭代次数
        save_model : bool
            是否保存模型
        save_data : bool
            是否保存数据集
            
        Returns
        -------
        dict
            训练结果
        """
        # 获取数据集
        dataset = self.data_collector.get_dataset()
        
        if len(dataset['features']) == 0:
            raise ValueError("数据收集器中没有数据，请先收集数据")
        
        print(f"\n=== 开始训练模型 ===")
        print(f"总样本数: {len(dataset['features'])}")
        print(f"特征维度: {dataset['features'].shape[1]}")
        self.data_collector.print_stats()
        
        # 训练统一分类器
        print("\n--- 训练统一分类器（合并视线方向和眨眼） ---")
        training_result = self.classifier.train(
            dataset['features'],
            dataset['unified_labels'],
            test_size=test_size,
            random_state=random_state,
            C=C,
            max_iter=max_iter
        )
        
        print(f"训练准确率: {training_result['train_accuracy']:.4f}")
        print(f"测试准确率: {training_result['test_accuracy']:.4f}")
        print("\n测试集分类报告:")
        print(training_result['test_report'])
        print(f"\n类别: {training_result['classes']}")
        
        # 保存模型
        if save_model:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            model_filename = f"gaze_classifier_{timestamp}.pkl"
            model_path = self.model_dir / model_filename
            self.classifier.save_model(str(model_path))
        else:
            model_path = None
        
        # 保存数据集
        if save_data:
            self.data_collector.save_dataset()
        
        result = {
            'training_result': training_result,
            'model_path': str(model_path) if save_model else None,
            'dataset_stats': dataset['stats']
        }
        
        return result
    
    def train_from_file(self, data_file: str,
                       test_size: float = 0.2,
                       random_state: int = 42,
                       C: float = 1.0,
                       max_iter: int = 1000,
                       save_model: bool = True) -> Dict[str, Any]:
        """
        从文件加载数据并训练模型
        
        Parameters
        ----------
        data_file : str
            数据文件路径
        test_size : float
            测试集比例
        random_state : int
            随机种子
        C : float
            正则化强度
        max_iter : int
            最大迭代次数
        save_model : bool
            是否保存模型
            
        Returns
        -------
        dict
            训练结果
        """
        # 加载数据集
        dataset = self.data_collector.load_dataset(data_file)
        
        if len(dataset['features']) == 0:
            raise ValueError("数据集为空")
        
        print(f"\n=== 从文件加载数据训练模型 ===")
        print(f"数据文件: {data_file}")
        print(f"总样本数: {len(dataset['features'])}")
        print(f"特征维度: {dataset['features'].shape[1]}")
        
        # 训练统一分类器
        print("\n--- 训练统一分类器（合并视线方向和眨眼） ---")
        training_result = self.classifier.train(
            dataset['features'],
            dataset['unified_labels'],
            test_size=test_size,
            random_state=random_state,
            C=C,
            max_iter=max_iter
        )
        
        print(f"训练准确率: {training_result['train_accuracy']:.4f}")
        print(f"测试准确率: {training_result['test_accuracy']:.4f}")
        print("\n测试集分类报告:")
        print(training_result['test_report'])
        
        # 保存模型
        if save_model:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            model_filename = f"gaze_classifier_{timestamp}.pkl"
            model_path = self.model_dir / model_filename
            self.classifier.save_model(str(model_path))
        else:
            model_path = None
        
        result = {
            'training_result': training_result,
            'model_path': str(model_path) if save_model else None
        }
        
        return result
    
    def get_data_collector(self) -> DataCollector:
        """获取数据收集器（用于在校准过程中收集数据）"""
        return self.data_collector
    
    def get_classifier(self) -> GazeClassifier:
        """获取训练好的分类器"""
        return self.classifier
    
    def load_model(self, model_path: str) -> GazeClassifier:
        """
        加载已训练的模型
        
        Parameters
        ----------
        model_path : str
            模型文件路径
            
        Returns
        -------
        GazeClassifier
            加载的分类器
        """
        self.classifier.load_model(model_path)
        return self.classifier

