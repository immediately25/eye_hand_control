"""
类型定义模块
============

包含所有枚举类型和类型别名。
"""

from enum import Enum
from typing import Optional, Tuple, Literal

# ==================== 视线方向枚举 ====================

class GazeDirection(Enum):
    """视线方向枚举"""
    UP = "up"
    DOWN = "down"
    LEFT = "left"
    RIGHT = "right"
    CENTER = "center"  # 居中/正前方
    CLOSE = "close"    # 闭眼

# ==================== 眨眼状态枚举 ====================

class BlinkStatus(Enum):
    """眨眼状态枚举"""
    NONE = "none"      # 无眨眼
    LEFT = "left"      # 左眼眨眼
    RIGHT = "right"    # 右眼眨眼
    BOTH = "both"      # 双眼眨眼

# ==================== 控制阶段枚举 ====================

class ControlStage(Enum):
    """控制阶段枚举"""
    STAGE1_TARGET_SELECTION = 1  # 阶段1：目标选定
    STAGE2_ACTION_CONTROL = 2    # 阶段2：动作控制
    STAGE3_OUTPUT = 3            # 阶段3：输出控制

# ==================== 类型别名 ====================

# 视频输入源类型（兼容 Python 3.8）
from typing import Union
VideoSource = Union[int, str]

# 回调函数类型
from typing import Callable
SignalCallback = Callable[[str], None]
OutputCallback = Callable[[str], None]

