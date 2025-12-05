#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hand-Eye Coordination Controller
================================

A real-time hand-eye coordination control system that integrates eye tracking 
and hand gesture recognition for multi-stage control operations.

Features:
- Three-stage control logic (target selection → action control → output)
- Eye tracking with blink detection
- Hand gesture recognition via data glove
- Automatic state transitions and signal quality control
- Support for multiple control sequences including special 4-signal sequence

Author: [Your Name]
License: MIT
Version: 1.0.0
"""

import argparse
import time
import sys
from typing import Optional

# 使用新模块结构（优先），向后兼容旧路径
try:
    from src.coordination import HandEyeCoordinator, ControlStage
    from src.utils import send_control
    from src.eye import EyeSignalInterface
    from src.hand import HandSignalInterface
except ImportError:
    # 向后兼容：尝试从旧路径导入
    from coordinator import HandEyeCoordinator, ControlStage
    from http_client import send_control
    from eye_interface import EyeSignalInterface
    from hand_interface import HandSignalInterface


class HandEyeControlSystem:
    """手眼协同控制系统主类"""
    
    def __init__(self, camera_index: int = 1, hand_port: str = 'COM5', show_camera: bool = True, skip_eye_calibration: bool = False):
        self.camera_index = camera_index
        self.hand_port = hand_port
        self.show_camera = show_camera
        self.skip_eye_calibration = skip_eye_calibration  # 是否跳过眼部用户初始化
        
        # 初始化组件
        self.coordinator = HandEyeCoordinator()
        self.eye_interface = EyeSignalInterface(camera_index=camera_index, show_display=show_camera)
        self.hand_interface = HandSignalInterface(port=hand_port)
        
        # 运行状态
        self.is_running = False
        
        # 输出统计
        self.output_count = 0
        self.start_time = None
        
        # 映射规则
        self.target_to_formation = {
            1: 1, 2: 2, 3: 3, 4: 4, 5: 5
        }
        
        self.gesture_to_command = {
            "FIST": ("模式切换", "APPROACH"),
            "FIVE": ("模式切换", "ESCAPE"),
            "GOOD": ("速度切换", None),  # 速度等级根据目标编号确定
            "ROCK": ("模式切换", "TURN_AWAY_FROM_CENTER"),
            "GUN": ("发射命令", None),
            "F_CK": ("模式切换", "TURN_TOWARD_CENTER"),
        }
        
        # 静默初始化
    
    def start(self) -> bool:
        """启动系统"""
        print("=== 启动手眼协同控制系统 ===")
        
        # 步骤1：等待手部控制校准完成
        print("\n=== 等待手部控制校准 ===")
        if not self.hand_interface.start():
            print("错误：手部信号接口启动失败")
            return False
        
        # 等待手部控制校准完成
        while not self.hand_interface.get_status()['calibration_completed']:
            time.sleep(0.1)
        print("手部控制校准完成")
        
        # 步骤2：运行眼部用户初始化流程（如果未跳过）
        if not self.skip_eye_calibration:
            print("\n=== 开始眼部用户初始化流程 ===")
            print("说明：")
            print("  - 请按照窗口提示完成8个步骤的校准")
            print("  - 每一步请根据窗口左上角的提示调整姿势")
            print("  - 调整好后，在窗口中按 's' 键开始采集当前步骤的数据")
            print("  - 任何时候按 'q' 可以中止校准流程\n")
            
            try:
                # 运行用户校准流程（会打开校准窗口）
                self.eye_interface.run_user_calibration(frames_per_step=30)
                print("\n=== 眼部用户初始化完成 ===")
            except KeyboardInterrupt:
                print("\n用户中断校准流程")
                return False
            except Exception as e:
                print(f"\n校准流程出错: {e}")
                import traceback
                traceback.print_exc()
                return False
        else:
            print("\n跳过眼部用户初始化流程（使用已有模型或默认参数）")
            # 即使跳过校准，也需要初始化组件
            if not self.eye_interface.initialize():
                print("错误：眼部信号接口初始化失败")
                return False
        
        # 步骤3：设置回调函数
        self.coordinator.set_output_callback(self._handle_output)
        self.eye_interface.set_signal_callback(self._handle_eye_signal)
        self.hand_interface.set_signal_callback(self._handle_hand_signal)
        
        # 步骤4：启动实时检测
        print("\n=== 启动实时检测 ===")
        print("说明：")
        print("  1. 使用眼部信号选定目标（LEFT+LEFT_EYE_CLOSED=目标1, 等等）")
        print("  2. 使用手部动作进行控制（FIST, FIVE, GOOD, ROCK, GUN, F_CK）")
        print("  3. 按 'r' 键可以开始/停止录制视频")
        print("  4. 系统会按照API文档格式打印处理结果并发送HTTP控制消息\n")
        
        # 启动眼部接口（实时检测）
        if not self.eye_interface.start():
            print("错误：眼部信号接口启动失败")
            return False
        
        print("进入阶段1：等待眼部信号选定目标...")
        
        # 设置运行状态
        self.is_running = True
        self.start_time = time.time()
        
        return True
    
    def stop(self):
        """停止系统"""
        self.is_running = False
        
        # 停止各个接口
        self.eye_interface.stop()
        self.hand_interface.stop()
    
    def _handle_eye_signal(self, signal: str):
        """处理眼部信号"""
        processed = self.coordinator.process_eye_signal(signal)
        if processed:
            # 只在阶段1输出眼部信号
            if self.coordinator.current_stage.value == 1:
                print(f"[眼部信号] {signal}")
            elif self.coordinator.current_stage.value == 2:
                state = self.coordinator.get_current_state()
                print(f"[目标选定] 目标 {state['selected_target']} 已选定，等待手部信号...")
    
    def _handle_hand_signal(self, signal: str):
        """处理手部信号"""
        processed = self.coordinator.process_hand_signal(signal)
        if processed:
            # 只在阶段2输出手部信号
            if self.coordinator.current_stage.value == 2:
                print(f"[手部信号] {signal}")
    
    def _map_target_to_formation(self, target_num: int) -> int:
        """将目标编号映射到编队号"""
        return self.target_to_formation.get(target_num, 1)  # 默认编队1
    
    def _map_gesture_to_command(self, gesture: str, target_num: int) -> tuple:
        """将手部动作映射到API命令类型和信息"""
        command_type, command_info = self.gesture_to_command.get(gesture, (None, None))
        
        # 特殊处理：GOOD手势的速度等级根据目标编号确定
        if command_type == "速度切换" and command_info is None:
            command_info = min(target_num, 5)  # 速度等级 = 目标编号，最大5
        
        return command_type, command_info
    
    def _print_signal(self, formation_id: int, command_type: str, command_info):
        """按照API文档格式打印信号信息"""
        print("\n" + "="*60)
        print("[信号处理结果]")
        print("="*60)
        print(f"编队号: {formation_id}")
        print(f"命令类型: {command_type}")
        
        if command_type == "模式切换":
            print(f"命令信息: {command_info}")
            print(f"\n[PyQt6信号] formation_mode_changed.emit({formation_id}, \"{command_info}\")")
        
        elif command_type == "速度切换":
            print(f"命令信息: {command_info} (速度等级)")
            print(f"\n[PyQt6信号] formation_speed_changed.emit({formation_id}, {command_info})")
        
        elif command_type == "发射命令":
            print(f"命令信息: 无需")
            print(f"\n[PyQt6信号] formation_fire_triggered.emit({formation_id})")
        
        else:
            print(f"[错误] 未知的命令类型: {command_type}")
        
        print("="*60 + "\n")
    
    def _handle_output(self, output: str):
        """处理最终输出（按照API文档格式打印并发送HTTP控制消息）"""
        self.output_count += 1
        
        try:
            # output format: "<target> <gesture>"
            parts = (output or "").split()
            if len(parts) != 2:
                print(f"[错误] 输出格式不正确: {output}")
                return
            
            target_num = int(parts[0])  # 目标编号 1-5
            gesture = parts[1]          # 手部动作
            
            # 目标编号 → 编队号映射
            formation_id = self._map_target_to_formation(target_num)
            
            # 手部动作 → API命令映射
            command_type, command_info = self._map_gesture_to_command(gesture, target_num)
            
            if command_type is None:
                print(f"[错误] 无法映射手部动作: {gesture}")
                return
            
            # 格式化输出（按照API文档格式打印）
            self._print_signal(formation_id, command_type, command_info)
            
            # 发送 HTTP 控制消息
            send_control(base="http://10.181.117.4:9911", group_number=target_num, gesture=gesture)
            
        except Exception as e:
            print(f"[错误] 处理输出时出错: {e}")
            import traceback
            traceback.print_exc()
    
    def get_system_status(self) -> dict:
        """获取系统状态"""
        return {
            "is_running": self.is_running,
            "coordinator_state": self.coordinator.get_current_state(),
            "eye_status": self.eye_interface.get_status(),
            "hand_status": self.hand_interface.get_status(),
            "output_count": self.output_count,
            "runtime": time.time() - self.start_time if self.start_time else 0
        }


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description="手眼协同控制器")
    parser.add_argument("--camera", type=int, default=0, help="摄像头索引 (默认: 0)")
    parser.add_argument("--hand-port", type=str, default="COM5", help="手部控制串口 (默认: COM5)")
    parser.add_argument("--hide-camera", action="store_true", help="隐藏摄像头实时识别窗口")
    parser.add_argument("--skip-eye-calibration", action="store_true", help="跳过眼部用户初始化流程（使用已有模型或默认参数）")
    parser.add_argument("--test", action="store_true", help="运行测试模式")
    return parser.parse_args()


def test_mode():
    """测试模式"""
    print("=== 测试模式 ===")
    
    # 测试协同控制器
    print("\n1. 测试协同控制器...")
    try:
        from src.coordination.coordinator import test_coordinator
        test_coordinator()
    except ImportError:
        from coordinator import test_coordinator
        test_coordinator()
    
    # 测试眼部接口（需要摄像头）
    print("\n2. 测试眼部接口...")
    try:
        try:
            from src.eye.eye_interface import test_eye_interface
        except ImportError:
            # 向后兼容：尝试从旧路径导入（已迁移，此分支不再需要）
            try:
                from src.eye import EyeSignalInterface
                # 如果导入成功，说明文件已迁移，直接使用
                print("注意：eye_interface.py 已迁移到 src/eye/eye_interface.py")
                print("请使用 'python -m src.eye.eye_interface' 来运行测试")
                return
            except ImportError:
                print("错误：无法找到 eye_interface 模块")
                return
        test_eye_interface()
    except Exception as e:
        print(f"眼部接口测试失败: {e}")
    
    # 测试手部接口（需要串口连接）
    print("\n3. 测试手部接口...")
    try:
        try:
            from src.hand.hand_interface import test_hand_interface
        except ImportError:
            from hand_interface import test_hand_interface
        test_hand_interface()
    except Exception as e:
        print(f"手部接口测试失败: {e}")


def main():
    """主函数"""
    args = parse_args()
    
    if args.test:
        test_mode()
        return
    
    # 创建系统
    system = HandEyeControlSystem(
        camera_index=args.camera,
        hand_port=args.hand_port,
        show_camera=not args.hide_camera,
        skip_eye_calibration=args.skip_eye_calibration
    )
    
    try:
        # 启动系统
        if system.start():
            # 主循环
            while True:
                time.sleep(1)
        else:
            print("系统启动失败")
            return 1
            
    except KeyboardInterrupt:
        print("\n用户中断")
    except Exception as e:
        print(f"系统错误: {e}")
        return 1
    finally:
        system.stop()
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
