# 手眼控制模块 API 文档

## 📋 概述

本文档定义了手眼控制模块与 HCI 空战仿真系统之间的接口规范。手眼控制模块通过标准化的 **PyQt6 信号（Signal）** 机制向 HCI 系统发送控制指令，实现对编队的飞行模式、速度等级和导弹发射的控制。

---

## 🎯 核心设计：信号三部分结构

每个控制指令由以下**三部分**组成：

| 组成部分 | 说明 | 取值范围 |
|---------|------|---------|
| **1. 编队号** | 指定控制的编队 | `1` 或 `2` |
| **2. 命令类型** | 指定控制指令的类型 | `模式切换` / `速度切换` / `发射命令` |
| **3. 命令信息** | 具体的控制参数 | 模式名称 / 速度等级（发射指令无需此部分） |

### 📊 信号结构示意

```txt
┌─────────────┬──────────────┬──────────────┐
│  编队号      │  命令类型     │  命令信息     │
│  (1 或 2)   │  (模式/速度/发射) │  (模式名/速度等级) │
└─────────────┴──────────────┴──────────────┘
```

## 未接入眼动控制时的简易版方案

可以在合适的时机直接发送"2-模式切换-AUTO" 其余所有控制指令默认对编队1执行。

---

## 🔌 接口要求

### 1. 技术实现

手眼控制模块需要通过 **PyQt6 信号（Signal）** 机制与 HCI 系统通信：

- ✅ 手眼控制模块应继承自 `QObject` 或包含 `QObject` 实例
- ✅ 定义 `pyqtSignal` 类型的信号，用于发送控制指令
- ✅ HCI 系统通过 `connect` 方法连接信号槽，接收控制指令

### 2. 信号定义

手眼控制模块需要提供以下信号：

```python
from PyQt6.QtCore import QObject, pyqtSignal

class HandEyeControlModule(QObject):
    """手眼控制模块接口"""
    
    # 编队模式切换信号：编队号 + 命令类型(模式切换) + 命令信息(模式名称)
    formation_mode_changed = pyqtSignal(int, str)  # (formation_id, mode_name)
    
    # 编队速度等级切换信号：编队号 + 命令类型(速度切换) + 命令信息(速度等级)
    formation_speed_changed = pyqtSignal(int, int)  # (formation_id, speed_level)
    
    # 编队发射指令信号：编队号 + 命令类型(发射命令) [无需命令信息]
    formation_fire_triggered = pyqtSignal(int)  # (formation_id)
    
    # 编队选择信号（可选，用于在GUI中显示当前选中的编队）
    formation_selected = pyqtSignal(int)  # (formation_id)
```

---

## 📝 信号详细说明

### 信号 1：编队模式切换 (`formation_mode_changed`)

**信号签名**: `formation_mode_changed(int, str)`

**三部分结构**:

- **编队号** (int): `1` 或 `2`
- **命令类型**: `模式切换`
- **命令信息** (str): 模式名称

#### 参数说明

| 参数 | 类型 | 取值范围 | 说明 |
|------|------|---------|------|
| `formation_id` | int | `1` 或 `2` | 编队ID - `1` = 编队1（red_01-04 或 blue_01-04）- `2` = 编队2（red_05-08 或 blue_05-08） |
| `mode_name` | str | 见下表 | 飞行模式名称 |

#### 可用模式名称

| 模式名称 | 说明 |
|---------|------|
| `"APPROACH"` | 逼近模式：战斗机朝向目标飞行 |
| `"TURN_AWAY_FROM_CENTER"` | 背向组中心转向模式：向远离组中心的方向水平转动90度 |
| `"TURN_TOWARD_CENTER"` | 朝向组中心转向模式：向朝向组中心的方向水平转动90度 |
| `"ESCAPE"` | 逃逸模式：战斗机朝向背离目标的方向飞行，具有高度保护 |
| `"AUTO"` | 自动模式：由强化学习模型控制 |

#### 使用示例

```python
# 示例 1: 将编队1切换为逼近模式
# 编队号=1, 命令类型=模式切换, 命令信息="APPROACH"
hand_eye_module.formation_mode_changed.emit(1, "APPROACH")

# 示例 2: 将编队2切换为逃逸模式
# 编队号=2, 命令类型=模式切换, 命令信息="ESCAPE"
hand_eye_module.formation_mode_changed.emit(2, "ESCAPE")

# 示例 3: 将编队1切换为背向组中心转向模式
hand_eye_module.formation_mode_changed.emit(1, "TURN_AWAY_FROM_CENTER")
```

---

### 信号 2：编队速度等级切换 (`formation_speed_changed`)

**信号签名**: `formation_speed_changed(int, int)`

**三部分结构**:

- **编队号** (int): `1` 或 `2`
- **命令类型**: `速度切换`
- **命令信息** (int): 速度等级

#### 参数说明

| 参数 | 类型 | 取值范围 | 说明 |
|------|------|---------|------|
| `formation_id` | int | `1` 或 `2` | 编队ID |
| `speed_level` | int | `1` ~ `5` | 速度等级，对应速度如下表 |

#### 速度等级对照表

| 速度等级 | 对应速度 | 说明 |
|---------|---------|------|
| `1` | 0.2 km/s | 最低速度 |
| `2` | 0.28 km/s | 低速 |
| `3` | 0.36 km/s | 中速（默认） |
| `4` | 0.44 km/s | 高速 |
| `5` | 0.52 km/s | 最高速度 |

#### 使用示例

```python
# 示例 1: 将编队1的速度设置为等级3（中速）
# 编队号=1, 命令类型=速度切换, 命令信息=3
hand_eye_module.formation_speed_changed.emit(1, 3)

# 示例 2: 将编队2的速度设置为等级5（最大速度）
# 编队号=2, 命令类型=速度切换, 命令信息=5
hand_eye_module.formation_speed_changed.emit(2, 5)

# 示例 3: 将编队1的速度设置为等级1（最低速度）
hand_eye_module.formation_speed_changed.emit(1, 1)
```

---

### 信号 3：编队发射指令 (`formation_fire_triggered`)

**信号签名**: `formation_fire_triggered(int)`

**三部分结构**:

- **编队号** (int): `1` 或 `2`
- **命令类型**: `发射命令`
- **命令信息**: ❌ **无需**（发射指令不需要额外参数）

#### 参数说明

| 参数 | 类型 | 取值范围 | 说明 |
|------|------|---------|------|
| `formation_id` | int | `1` 或 `2` | 编队ID |

#### 重要说明

- ⚠️ **单次触发**：该信号为单次触发信号，每次发射指令只触发一次
- 🎯 **自动选择**：HCI 系统会在收到信号后，在编队内**自动选择最合适的飞机**进行发射
  - 优先选择：剩余导弹数多、距离目标近的飞机
- ✅ **发射条件**：系统会自动检查以下条件，只有满足时才会实际发射
  - `target_ATA < 30度`（目标天线训练角小于30度）
  - `target_dist < 40km`（目标距离小于40公里）
  - `remain_missile > 0`（剩余导弹数大于0）

#### 使用示例

```python
# 示例 1: 编队1发射导弹
# 编队号=1, 命令类型=发射命令, 命令信息=无需
hand_eye_module.formation_fire_triggered.emit(1)

# 示例 2: 编队2发射导弹
# 编队号=2, 命令类型=发射命令, 命令信息=无需
hand_eye_module.formation_fire_triggered.emit(2)
```

---

## 🔗 集成方式

### Server 端集成

在 `hci_server_main.py` 中，当控制方式切换为"手眼控制"时，需要：

1. ✅ 创建手眼控制模块实例
2. ✅ 连接信号到 HCI 控制器的相应方法
3. ✅ 在控制方式切换回"键盘控制"时，断开信号连接

#### 示例代码

```python
# 在 HCIServerSimulation 类中
def setup_hand_eye_control(self):
    """设置手眼控制"""
    from hand_eye_module import HandEyeControlModule  # 假设模块名
    
    self.hand_eye_module = HandEyeControlModule()
    
    # 连接信号到红方 HCI 控制器
    # 模式切换：编队号 + 命令类型(模式切换) + 命令信息(模式名称)
    self.hand_eye_module.formation_mode_changed.connect(
        lambda fid, mode: self.red_hci_controller.set_formation_mode(
            fid, getattr(HCIMode, mode)
        )
    )
    
    # 速度切换：编队号 + 命令类型(速度切换) + 命令信息(速度等级)
    self.hand_eye_module.formation_speed_changed.connect(
        self.red_hci_controller.set_formation_speed
    )
    
    # 发射命令：编队号 + 命令类型(发射命令) [无需命令信息]
    self.hand_eye_module.formation_fire_triggered.connect(
        lambda fid: self.red_hci_controller.set_formation_fire(fid, True)
    )
    
    # 可选：连接编队选择信号
    if hasattr(self.hand_eye_module, 'formation_selected'):
        self.hand_eye_module.formation_selected.connect(
            lambda fid: self.visualization_interface.info_panel.update_formation_selection(fid)
        )
```

### Client 端集成

在 `hci_client_main.py` 中，当控制方式切换为"手眼控制"时，需要：

1. ✅ 创建手眼控制模块实例
2. ✅ 连接信号到网络发送方法，将指令转发给 Server
3. ✅ 在控制方式切换回"键盘控制"时，断开信号连接

#### 示例代码

```python
# 在 HCIClientWindow 类中
def setup_hand_eye_control(self):
    """设置手眼控制"""
    from hand_eye_module import HandEyeControlModule  # 假设模块名
    
    self.hand_eye_module = HandEyeControlModule()
    
    # 连接信号到网络发送方法
    # 模式切换：编队号 + 命令类型(模式切换) + 命令信息(模式名称)
    self.hand_eye_module.formation_mode_changed.connect(
        lambda fid, mode: self.visualizer._send_mode_command(
            fid, getattr(HCIMode, mode)
        )
    )
    
    # 速度切换：编队号 + 命令类型(速度切换) + 命令信息(速度等级)
    self.hand_eye_module.formation_speed_changed.connect(
        self.visualizer._send_speed_command
    )
    
    # 发射命令：编队号 + 命令类型(发射命令) [无需命令信息]
    self.hand_eye_module.formation_fire_triggered.connect(
        lambda fid: self.visualizer._send_fire_command(fid)
    )
```

---

## 📋 控制指令映射表

| 手眼控制信号 | 三部分结构 | HCI 控制器方法 | 说明 |
|------------|-----------|--------------|------|
| `formation_mode_changed(1, "APPROACH")` | 编队1 + 模式切换 + APPROACH | `set_formation_mode(1, HCIMode.APPROACH)` | 编队1切换到逼近模式 |
| `formation_mode_changed(1, "TURN_AWAY_FROM_CENTER")` | 编队1 + 模式切换 + TURN_AWAY_FROM_CENTER | `set_formation_mode(1, HCIMode.TURN_AWAY_FROM_CENTER)` | 编队1切换到背向组中心转向模式 |
| `formation_mode_changed(1, "TURN_TOWARD_CENTER")` | 编队1 + 模式切换 + TURN_TOWARD_CENTER | `set_formation_mode(1, HCIMode.TURN_TOWARD_CENTER)` | 编队1切换到朝向组中心转向模式 |
| `formation_mode_changed(1, "ESCAPE")` | 编队1 + 模式切换 + ESCAPE | `set_formation_mode(1, HCIMode.ESCAPE)` | 编队1切换到逃逸模式 |
| `formation_mode_changed(1, "AUTO")` | 编队1 + 模式切换 + AUTO | `set_formation_mode(1, HCIMode.AUTO)` | 编队1切换到自动模式 |
| `formation_speed_changed(1, 3)` | 编队1 + 速度切换 + 3 | `set_formation_speed(1, 3)` | 编队1速度设置为等级3 |
| `formation_fire_triggered(1)` | 编队1 + 发射命令 | `set_formation_fire(1, True)` | 编队1发射导弹 |

---

## ⚠️ 注意事项

### 1. 信号线程安全

✅ **PyQt6 信号机制是线程安全的**，手眼控制模块可以在其他线程中运行，直接跨线程发送信号。

### 2. 信号频率控制

⚠️ 建议控制信号的发送频率不要过高，避免对系统造成负担：

- **模式切换**：仅在模式实际改变时发送
- **速度切换**：仅在速度等级实际改变时发送
- **发射指令**：单次触发，不要重复发送

### 3. 参数有效性检查

✅ 手眼控制模块应确保发送的参数值在有效范围内：

- ✅ `formation_id` 必须是 `1` 或 `2`
- ✅ `mode_name` 必须是有效的模式名称（见上表）
- ✅ `speed_level` 必须是 `1-5` 之间的整数

### 4. 初始化时机

⏰ 手眼控制模块应在 HCI 系统初始化完成后才能开始发送信号，建议在 `on_control_method_changed` 回调中初始化。

### 5. 资源清理

🧹 当控制方式切换回"键盘控制"时，应：

- 断开信号连接
- 停止手眼控制模块的运行
- 清理相关资源

---

## 💡 实现示例

以下是一个简单的手眼控制模块实现示例：

```python
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
手眼控制模块示例实现
"""

from PyQt6.QtCore import QObject, pyqtSignal, QTimer
import random

class HandEyeControlModule(QObject):
    """手眼控制模块示例"""
    
    # 定义信号
    formation_mode_changed = pyqtSignal(int, str)      # 编队号 + 模式切换 + 模式名称
    formation_speed_changed = pyqtSignal(int, int)     # 编队号 + 速度切换 + 速度等级
    formation_fire_triggered = pyqtSignal(int)         # 编队号 + 发射命令
    formation_selected = pyqtSignal(int)                # 编队号（可选）
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.is_active = False
        self.timer = QTimer()
        self.timer.timeout.connect(self._simulate_control)
    
    def start(self):
        """启动手眼控制模块"""
        self.is_active = True
        # 这里应该启动实际的手眼识别和控制逻辑
        # 示例：使用定时器模拟控制信号
        self.timer.start(1000)  # 每秒发送一次信号（仅用于演示）
    
    def stop(self):
        """停止手眼控制模块"""
        self.is_active = False
        self.timer.stop()
    
    def _simulate_control(self):
        """模拟控制信号（仅用于演示，实际实现应基于真实的手眼识别）"""
        if not self.is_active:
            return
        
        # 示例：随机发送一些控制信号
        formation_id = random.choice([1, 2])
        
        # 模式切换：编队号 + 模式切换 + 模式名称
        mode = random.choice(["APPROACH", "ESCAPE", "TURN_AWAY_FROM_CENTER"])
        self.formation_mode_changed.emit(formation_id, mode)
        
        # 速度切换：编队号 + 速度切换 + 速度等级
        speed_level = random.choice([1, 2, 3, 4, 5])
        self.formation_speed_changed.emit(formation_id, speed_level)
    
    def trigger_fire(self, formation_id: int):
        """手动触发发射（示例方法）"""
        # 发射命令：编队号 + 发射命令 [无需命令信息]
        self.formation_fire_triggered.emit(formation_id)
```

---

## 📚 快速参考

### 信号速查表

| 信号 | 编队号 | 命令类型 | 命令信息 | 示例 |
|------|--------|---------|---------|------|
| `formation_mode_changed` | `1` 或 `2` | 模式切换 | `"APPROACH"` 等 | `emit(1, "APPROACH")` |
| `formation_speed_changed` | `1` 或 `2` | 速度切换 | `1` ~ `5` | `emit(2, 5)` |
| `formation_fire_triggered` | `1` 或 `2` | 发射命令 | ❌ 无需 | `emit(1)` |

### 模式名称速查

- `"APPROACH"` - 逼近模式
- `"TURN_AWAY_FROM_CENTER"` - 背向组中心转向模式
- `"TURN_TOWARD_CENTER"` - 朝向组中心转向模式
- `"ESCAPE"` - 逃逸模式
- `"AUTO"` - 自动模式

### 速度等级速查

- `1` → 0.2 km/s
- `2` → 0.28 km/s
- `3` → 0.36 km/s
- `4` → 0.44 km/s
- `5` → 0.52 km/s

---

## 📄 版本信息

- **版本**: 2.0
- **创建日期**: 2025年1月
- **最后更新**: 2025年1月
- **主要更新**:
  - ✅ 明确信号的三部分结构（编队号 + 命令类型 + 命令信息）
  - ✅ 增强文档可读性，使用表格和视觉化元素
  - ✅ 添加快速参考部分
