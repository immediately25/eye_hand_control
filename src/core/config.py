"""
配置管理模块
============

提供统一的配置加载、验证和保存功能。
"""

import json
from pathlib import Path
from typing import Dict, Any, Optional
from .constants import *


class Config:
    """配置管理类"""
    
    def __init__(self, config_file: Optional[str] = None):
        """
        初始化配置
        
        Parameters
        ----------
        config_file : str, optional
            配置文件路径，如果为None则使用默认配置
        """
        self.config_file = config_file
        self._config: Dict[str, Any] = {}
        
        if config_file and Path(config_file).exists():
            self.load(config_file)
        else:
            self._load_defaults()
    
    def _load_defaults(self):
        """加载默认配置"""
        self._config = {
            # 摄像头配置
            'camera': {
                'index': 1,
                'width': 640,
                'height': 480,
                'api_preference': 'msmf'
            },
            # 手部控制配置
            'hand': {
                'port': 'COM6',
                'baudrate': 9600
            },
            # 眼部控制配置
            'eye': {
                'ear_threshold': DEFAULT_EAR_THRESHOLD,
                'eye_height_threshold': DEFAULT_EYE_HEIGHT_THRESHOLD,
                'blink_confirm_frames': DEFAULT_BLINK_CONFIRM_FRAMES,
                'blink_cooldown_frames': DEFAULT_BLINK_COOLDOWN_FRAMES,
                'gaze_cooldown_frames': DEFAULT_GAZE_COOLDOWN_FRAMES,
                'blink_mode': 'frame',
                'auto_calibrate': False
            },
            # HTTP客户端配置
            'http': {
                'base_url': 'http://10.181.117.4:9911',
                'timeout': 2.0
            },
            # 显示配置
            'display': {
                'show_camera': True,
                'show_debug': False
            }
        }
    
    def load(self, config_file: str):
        """
        从文件加载配置
        
        Parameters
        ----------
        config_file : str
            配置文件路径
        """
        try:
            with open(config_file, 'r', encoding='utf-8') as f:
                loaded_config = json.load(f)
                # 合并到默认配置
                self._merge_config(self._config, loaded_config)
                self.config_file = config_file
        except Exception as e:
            print(f"加载配置文件失败: {e}，使用默认配置")
            self._load_defaults()
    
    def save(self, config_file: Optional[str] = None):
        """
        保存配置到文件
        
        Parameters
        ----------
        config_file : str, optional
            配置文件路径，如果为None则使用初始化时的路径
        """
        save_path = config_file or self.config_file
        if not save_path:
            print("未指定配置文件路径，无法保存")
            return
        
        try:
            with open(save_path, 'w', encoding='utf-8') as f:
                json.dump(self._config, f, indent=2, ensure_ascii=False)
        except Exception as e:
            print(f"保存配置文件失败: {e}")
    
    def _merge_config(self, base: Dict, update: Dict):
        """递归合并配置字典"""
        for key, value in update.items():
            if key in base and isinstance(base[key], dict) and isinstance(value, dict):
                self._merge_config(base[key], value)
            else:
                base[key] = value
    
    def get(self, key: str, default: Any = None) -> Any:
        """
        获取配置值（支持点号分隔的嵌套键）
        
        Parameters
        ----------
        key : str
            配置键，支持 'camera.index' 这样的嵌套键
        default : Any
            默认值
        
        Returns
        -------
        Any
            配置值
        """
        keys = key.split('.')
        value = self._config
        for k in keys:
            if isinstance(value, dict) and k in value:
                value = value[k]
            else:
                return default
        return value
    
    def set(self, key: str, value: Any):
        """
        设置配置值（支持点号分隔的嵌套键）
        
        Parameters
        ----------
        key : str
            配置键，支持 'camera.index' 这样的嵌套键
        value : Any
            配置值
        """
        keys = key.split('.')
        config = self._config
        for k in keys[:-1]:
            if k not in config:
                config[k] = {}
            config = config[k]
        config[keys[-1]] = value
    
    def to_dict(self) -> Dict[str, Any]:
        """获取完整配置字典"""
        return self._config.copy()

