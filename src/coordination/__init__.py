"""
协同控制模块
============

包含手眼协同控制器和控制输出器。
"""

from .coordinator import HandEyeCoordinator
from .controller import Controller

# 从核心模块导入类型（向后兼容）
from ..core.types import ControlStage

__all__ = ['HandEyeCoordinator', 'Controller', 'ControlStage']

