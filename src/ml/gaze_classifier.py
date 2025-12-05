"""
视线和眨眼分类器
================

基于逻辑回归的视线方向和眨眼状态分类器。
"""

import numpy as np
import pickle
from pathlib import Path
from typing import Optional, Dict, Any, Tuple, List
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from ..core.types import GazeDirection, BlinkStatus


class GazeClassifier:
    """基于逻辑回归的统一分类器（合并视线方向和眨眼）"""
    
    def __init__(self):
        """初始化分类器"""
        # 统一分类器（处理所有标签：UP, DOWN, LEFT, RIGHT, CENTER, LEFT_BLINK, RIGHT_BLINK）
        self.model: Optional[LogisticRegression] = None
        self.scaler: Optional[StandardScaler] = None
        self.label_encoder: Optional[LabelEncoder] = None
        
        # 特征名称（用于调试）
        self.feature_names: Optional[List[str]] = None
        
        # 模型元数据
        self.metadata: Dict[str, Any] = {}
    
    def train(self, X: np.ndarray, y: List[str], 
              test_size: float = 0.2, 
              random_state: int = 42,
              C: float = 1.0,
              max_iter: int = 1000) -> Dict[str, Any]:
        """
        训练统一分类器
        
        Parameters
        ----------
        X : np.ndarray
            特征矩阵 (n_samples, n_features)
        y : list
            统一标签列表（UP, DOWN, LEFT, RIGHT, CENTER, LEFT_BLINK, RIGHT_BLINK）
        test_size : float
            测试集比例
        random_state : int
            随机种子
        C : float
            正则化强度（越小正则化越强）
        max_iter : int
            最大迭代次数
            
        Returns
        -------
        dict
            训练结果，包含准确率、分类报告等
        """
        # 数据预处理
        X = np.array(X)
        y = np.array(y)
        
        # 过滤掉None标签
        valid_mask = y != None
        X = X[valid_mask]
        y = y[valid_mask]
        
        if len(X) == 0:
            raise ValueError("没有有效的训练数据")
        
        # 划分训练集和测试集
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        # 特征标准化
        self.scaler = StandardScaler()
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # 标签编码
        self.label_encoder = LabelEncoder()
        y_train_encoded = self.label_encoder.fit_transform(y_train)
        y_test_encoded = self.label_encoder.transform(y_test)
        
        # 训练模型
        self.model = LogisticRegression(
            multi_class='multinomial',
            solver='lbfgs',
            max_iter=max_iter,
            C=C,
            random_state=random_state
        )
        
        self.model.fit(X_train_scaled, y_train_encoded)
        
        # 评估
        y_train_pred = self.model.predict(X_train_scaled)
        y_test_pred = self.model.predict(X_test_scaled)
        
        train_accuracy = accuracy_score(y_train_encoded, y_train_pred)
        test_accuracy = accuracy_score(y_test_encoded, y_test_pred)
        
        # 保存元数据
        self.metadata = {
            'train_accuracy': float(train_accuracy),
            'test_accuracy': float(test_accuracy),
            'n_classes': len(self.label_encoder.classes_),
            'classes': self.label_encoder.classes_.tolist(),
            'n_features': X.shape[1],
            'n_train_samples': len(X_train),
            'n_test_samples': len(X_test),
        }
        
        result = {
            'train_accuracy': train_accuracy,
            'test_accuracy': test_accuracy,
            'train_report': classification_report(y_train_encoded, y_train_pred, 
                                                 target_names=self.label_encoder.classes_),
            'test_report': classification_report(y_test_encoded, y_test_pred,
                                                target_names=self.label_encoder.classes_),
            'confusion_matrix': confusion_matrix(y_test_encoded, y_test_pred).tolist(),
            'classes': self.label_encoder.classes_.tolist()
        }
        
        return result
    
    
    
    def predict(self, features: np.ndarray) -> Tuple[Optional[GazeDirection], Optional[BlinkStatus], Dict[str, float]]:
        """
        预测统一标签并转换为视线方向和眨眼状态
        
        Parameters
        ----------
        features : np.ndarray
            特征向量 (n_features,)
            
        Returns
        -------
        Tuple[Optional[GazeDirection], Optional[BlinkStatus], Dict[str, float]]
            (视线方向, 眨眼状态, 置信度字典)
        """
        if self.model is None or self.scaler is None:
            return None, None, {'confidence': 0.0}
        
        # 特征标准化
        features_scaled = self.scaler.transform(features.reshape(1, -1))
        
        # 预测统一标签
        prediction_encoded = self.model.predict(features_scaled)[0]
        unified_label = self.label_encoder.inverse_transform([prediction_encoded])[0]
        
        # 获取概率
        probabilities = self.model.predict_proba(features_scaled)[0]
        confidence = float(np.max(probabilities))
        
        # 获取所有类别的概率（类别名 -> 概率）
        class_names = self.label_encoder.classes_
        class_probabilities = {class_name: float(prob) for class_name, prob in zip(class_names, probabilities)}
        
        # 将统一标签转换为视线方向和眨眼状态
        gaze_direction = None
        blink_status = BlinkStatus.NONE
        
        if unified_label == "LEFT_BLINK":
            blink_status = BlinkStatus.LEFT
            gaze_direction = GazeDirection.CENTER  # 眨眼时视线方向设为CENTER
        elif unified_label == "RIGHT_BLINK":
            blink_status = BlinkStatus.RIGHT
            gaze_direction = GazeDirection.CENTER  # 眨眼时视线方向设为CENTER
        elif unified_label in ["UP", "DOWN", "LEFT", "RIGHT", "CENTER"]:
            try:
                gaze_direction = GazeDirection(unified_label.lower())
            except ValueError:
                pass
            blink_status = BlinkStatus.NONE
        
        return gaze_direction, blink_status, {
            'confidence': confidence,
            'class_probabilities': class_probabilities
        }
    
    def is_trained(self) -> bool:
        """检查模型是否已训练"""
        return (self.model is not None and 
                self.scaler is not None and
                self.label_encoder is not None)
    
    def save_model(self, model_path: str):
        """
        保存模型到文件
        
        Parameters
        ----------
        model_path : str
            模型保存路径
        """
        model_path = Path(model_path)
        model_path.parent.mkdir(parents=True, exist_ok=True)
        
        model_data = {
            'model': self.model,
            'scaler': self.scaler,
            'label_encoder': self.label_encoder,
            'feature_names': self.feature_names,
            'metadata': self.metadata
        }
        
        with open(model_path, 'wb') as f:
            pickle.dump(model_data, f)
        
        print(f"模型已保存到: {model_path}")
    
    def load_model(self, model_path: str):
        """
        从文件加载模型
        
        Parameters
        ----------
        model_path : str
            模型文件路径
        """
        model_path = Path(model_path)
        
        if not model_path.exists():
            raise FileNotFoundError(f"模型文件不存在: {model_path}")
        
        with open(model_path, 'rb') as f:
            model_data = pickle.load(f)
        
        self.model = model_data['model']
        self.scaler = model_data['scaler']
        self.label_encoder = model_data['label_encoder']
        self.feature_names = model_data.get('feature_names')
        self.metadata = model_data.get('metadata', {})
        
        print(f"模型已从 {model_path} 加载")

