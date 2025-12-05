# LightGBM 眼部分类方案

## 📊 可行性分析

### ✅ 可行性评估：**高度可行**

使用 LightGBM 进行眼部视线和眨眼分类是完全可行的，原因如下：

1. **特征丰富**：当前系统已提取了13个眼部特征，特征维度充足
2. **特征质量好**：特征都是经过工程化处理的（归一化、补偿等），适合机器学习
3. **分类任务明确**：
   - 眨眼检测：二分类（眨眼/不眨眼）+ 多分类（左/右/无）
   - 视线方向：多分类（UP/DOWN/LEFT/RIGHT/CENTER）
4. **LightGBM 优势**：
   - 处理数值特征效果好
   - 可以学习特征间的非线性关系
   - 训练和推理速度快
   - 支持多分类任务

---

## 🎯 实现方案

### 方案概述

1. **数据收集模块**：收集特征数据和标签
2. **模型训练模块**：训练 LightGBM 模型
3. **模型推理模块**：替换现有规则判断逻辑
4. **模型管理模块**：保存、加载、更新模型

---

## 📋 需要提取的特征列表

### 基础特征（从 MediaPipe 直接提取）

1. **瞳孔位置**（2维）
   - `left_pupil_x`, `left_pupil_y`
   - `right_pupil_x`, `right_pupil_y`

2. **眼眶轮廓关键点**（32维，左右眼各16个点）
   - `left_eye_landmarks_x[0-15]`, `left_eye_landmarks_y[0-15]`
   - `right_eye_landmarks_x[0-15]`, `right_eye_landmarks_y[0-15]`

3. **眉毛关键点**（12维，左右眉毛各6个点）
   - `left_eyebrow_x[0-5]`, `left_eyebrow_y[0-5]`
   - `right_eyebrow_x[0-5]`, `right_eyebrow_y[0-5]`

4. **鼻尖位置**（2维）
   - `nose_tip_x`, `nose_tip_y`

### 工程特征（从现有代码计算）

5. **眼睛几何特征**（8维）
   - `left_eye_height`：左眼高度（像素）
   - `right_eye_height`：右眼高度（像素）
   - `left_eye_width`：左眼宽度（像素）
   - `right_eye_width`：右眼宽度（像素）
   - `left_ear`：左眼 EAR 值
   - `right_ear`：右眼 EAR 值
   - `avg_eye_height`：平均眼高
   - `avg_eye_width`：平均眼宽

6. **瞳孔偏移特征**（6维）
   - `left_pupil_offset_x`：左眼瞳孔X偏移（相对于眼眶中心）
   - `left_pupil_offset_y`：左眼瞳孔Y偏移
   - `right_pupil_offset_x`：右眼瞳孔X偏移
   - `right_pupil_offset_y`：右眼瞳孔Y偏移
   - `avg_pupil_offset_x`：平均X偏移
   - `avg_pupil_offset_y`：平均Y偏移

7. **归一化特征**（6维）
   - `left_eye_size_x`：左眼眶宽度
   - `left_eye_size_y`：左眼眶高度
   - `right_eye_size_x`：右眼眶宽度
   - `right_eye_size_y`：右眼眶高度
   - `normalized_offset_x`：归一化X偏移
   - `normalized_offset_y`：归一化Y偏移

8. **眉毛特征**（3维）
   - `left_eyebrow_to_nose_height`：左眉毛到鼻尖高度
   - `right_eyebrow_to_nose_height`：右眉毛到鼻尖高度
   - `eyebrow_height_diff`：左右眉毛高度差

9. **比例特征**（4维）
   - `left_eye_height_ratio`：左眼高度比例（相对于中心眼高）
   - `right_eye_height_ratio`：右眼高度比例
   - `avg_eye_height_ratio`：平均高度比例
   - `pupil_offset_magnitude`：瞳孔偏移幅度

**总计：约 70+ 维特征**

---

## 🔧 需要做的改动

### 1. 创建特征提取器模块

**文件**：`src/eye/feature_extractor.py`

```python
"""
特征提取器
从 MediaPipe 关键点提取用于 LightGBM 的特征
"""
import numpy as np
from typing import Dict, Any, Optional
from ..core.constants import (
    LEFT_EYE_PUPIL_INDEX, RIGHT_EYE_PUPIL_INDEX,
    LEFT_EYE_LANDMARKS, RIGHT_EYE_LANDMARKS,
    LEFT_EYEBROW_LANDMARKS, RIGHT_EYEBROW_LANDMARKS,
    NOSE_TIP_INDEX
)

class EyeFeatureExtractor:
    """眼部特征提取器"""
    
    def __init__(self, image_width: int = 640, image_height: int = 480):
        self.image_width = image_width
        self.image_height = image_height
    
    def extract_features(self, face_landmarks) -> Optional[Dict[str, float]]:
        """
        提取所有特征
        
        Returns:
            Dict[str, float]: 特征字典，键为特征名，值为特征值
        """
        # 实现特征提取逻辑
        pass
```

### 2. 创建数据收集模块

**文件**：`src/ml/data_collector.py`

```python
"""
数据收集器
收集特征数据和标签，用于训练 LightGBM 模型
"""
import json
import csv
from pathlib import Path
from typing import List, Dict, Any
from datetime import datetime

class DataCollector:
    """数据收集器"""
    
    def __init__(self, output_dir: str = "data/training"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.features_buffer: List[Dict] = []
        self.labels_buffer: List[str] = []
    
    def collect_sample(self, features: Dict[str, float], label: str):
        """收集一个样本"""
        self.features_buffer.append(features)
        self.labels_buffer.append(label)
    
    def save_dataset(self, filename: str = None):
        """保存数据集"""
        # 保存为 CSV 或 JSON
        pass
```

### 3. 创建模型训练模块

**文件**：`src/ml/gaze_classifier.py`

```python
"""
LightGBM 视线和眨眼分类器
"""
import lightgbm as lgb
import numpy as np
from typing import Optional, Dict, Any
from pathlib import Path

class GazeClassifier:
    """基于 LightGBM 的视线分类器"""
    
    def __init__(self):
        self.gaze_model: Optional[lgb.Booster] = None
        self.blink_model: Optional[lgb.Booster] = None
        self.feature_names: List[str] = []
    
    def train(self, X_train, y_train, task: str = "gaze"):
        """训练模型"""
        # task: "gaze" 或 "blink"
        pass
    
    def predict(self, features: Dict[str, float]) -> Dict[str, Any]:
        """预测"""
        pass
    
    def save_model(self, model_path: str):
        """保存模型"""
        pass
    
    def load_model(self, model_path: str):
        """加载模型"""
        pass
```

### 4. 修改 GazeDirectionEstimator

在 `gaze_direction_estimator.py` 中添加：

```python
class GazeDirectionEstimator:
    def __init__(self, ..., use_ml_model: bool = False, model_path: str = None):
        # ... 现有代码 ...
        
        # ML 模型支持
        self.use_ml_model = use_ml_model
        if use_ml_model:
            from ..ml.gaze_classifier import GazeClassifier
            self.ml_classifier = GazeClassifier()
            if model_path:
                self.ml_classifier.load_model(model_path)
        else:
            self.ml_classifier = None
    
    def estimate_gaze_direction(self, face_landmarks):
        """估计视线方向"""
        if self.use_ml_model and self.ml_classifier:
            # 使用 ML 模型
            features = self.feature_extractor.extract_features(face_landmarks)
            result = self.ml_classifier.predict_gaze(features)
            return result
        else:
            # 使用原有规则方法
            return self._estimate_gaze_direction_rule_based(face_landmarks)
    
    def detect_blinks(self, face_landmarks):
        """检测眨眼"""
        if self.use_ml_model and self.ml_classifier:
            # 使用 ML 模型
            features = self.feature_extractor.extract_features(face_landmarks)
            result = self.ml_classifier.predict_blink(features)
            return result
        else:
            # 使用原有规则方法
            return self._detect_blinks_rule_based(face_landmarks)
```

### 5. 创建数据标注工具

**文件**：`tools/annotate_data.py`

```python
"""
数据标注工具
用于收集和标注训练数据
"""
import cv2
from src.eye import EyeSignalInterface, GazeDirection, BlinkStatus

class DataAnnotator:
    """数据标注器"""
    
    def __init__(self):
        self.eye_interface = EyeSignalInterface()
        self.data_collector = DataCollector()
        self.current_label = None
    
    def run_annotation(self):
        """运行标注流程"""
        # 显示实时画面
        # 用户按键标注当前状态
        # 收集特征和标签
        pass
```

---

## 📝 实现步骤

### 阶段1：特征提取（1-2天）

1. ✅ 创建 `feature_extractor.py`
2. ✅ 实现所有特征提取方法
3. ✅ 测试特征提取的正确性

### 阶段2：数据收集（3-5天）

1. ✅ 创建 `data_collector.py`
2. ✅ 创建数据标注工具
3. ✅ 收集训练数据（建议每个类别至少1000个样本）
   - 视线方向：UP/DOWN/LEFT/RIGHT/CENTER（各1000+）
   - 眨眼状态：LEFT/RIGHT/NONE（各1000+）

### 阶段3：模型训练（2-3天）

1. ✅ 创建 `gaze_classifier.py`
2. ✅ 实现数据预处理
3. ✅ 实现模型训练
4. ✅ 模型评估和调优

### 阶段4：集成（2-3天）

1. ✅ 修改 `GazeDirectionEstimator` 支持 ML 模式
2. ✅ 添加模型加载逻辑
3. ✅ 测试 ML 模型效果
4. ✅ 对比规则方法和 ML 方法

### 阶段5：优化（持续）

1. ✅ 特征工程优化
2. ✅ 模型超参数调优
3. ✅ 数据增强
4. ✅ 模型融合（可选）

---

## 🎓 训练数据需求

### 最小数据集规模

- **视线方向分类**：
  - UP: 500+ 样本
  - DOWN: 500+ 样本
  - LEFT: 500+ 样本
  - RIGHT: 500+ 样本
  - CENTER: 1000+ 样本（最常见）
  - **总计：约 3000+ 样本**

- **眨眼分类**：
  - LEFT: 500+ 样本
  - RIGHT: 500+ 样本
  - NONE: 1000+ 样本
  - **总计：约 2000+ 样本**

### 推荐数据集规模

- **视线方向**：每个类别 2000+ 样本（总计 10000+）
- **眨眼**：每个类别 1000+ 样本（总计 3000+）

---

## 💡 优势与挑战

### ✅ 优势

1. **准确率提升**：可以学习复杂的特征关系
2. **自适应**：可以通过数据适应不同用户
3. **可扩展**：容易添加新特征
4. **鲁棒性**：对噪声和异常值更鲁棒

### ⚠️ 挑战

1. **数据收集**：需要大量标注数据
2. **实时性**：需要确保推理速度（LightGBM 通常很快）
3. **模型管理**：需要版本控制和更新机制
4. **可解释性**：相比规则方法，可解释性降低

---

## 🔄 混合方案（推荐）

可以同时保留规则方法和 ML 方法：

1. **默认使用规则方法**：稳定、可解释
2. **可选使用 ML 方法**：更高准确率
3. **模型融合**：结合两种方法的预测结果

---

## 📦 依赖项

需要安装：
```bash
pip install lightgbm numpy pandas scikit-learn
```

---

## 🚀 快速开始

1. **安装依赖**：`pip install lightgbm`
2. **创建特征提取器**：实现 `feature_extractor.py`
3. **收集数据**：使用标注工具收集训练数据
4. **训练模型**：使用收集的数据训练 LightGBM
5. **集成测试**：在现有系统中测试 ML 模型

---

## 📊 预期效果

- **准确率提升**：预计比规则方法提升 5-15%
- **推理速度**：LightGBM 推理速度 < 1ms（单次预测）
- **内存占用**：模型文件大小 < 10MB

