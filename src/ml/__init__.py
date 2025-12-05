"""
机器学习模块
============

包含数据收集、模型训练和分类器。
"""

from .data_collector import DataCollector
from .gaze_classifier import GazeClassifier
from .trainer import ModelTrainer

__all__ = [
    'DataCollector',
    'GazeClassifier',
    'ModelTrainer',
]

