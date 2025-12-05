"""
常量定义模块
============

包含所有 MediaPipe 关键点索引、默认阈值等常量。
"""

# ==================== MediaPipe Face Mesh 关键点索引 ====================

# 瞳孔索引
LEFT_EYE_PUPIL_INDEX = 473
RIGHT_EYE_PUPIL_INDEX = 468

# 左眼关键点索引（眼眶轮廓）
LEFT_EYE_INNER_CORNER = 33
LEFT_EYE_OUTER_CORNER = 133
LEFT_EYE_TOP = 159    # 左眼上边缘（近似）
LEFT_EYE_BOTTOM = 145 # 左眼下边缘（近似）
# 左眼轮廓的更多关键点（用于EAR计算）
LEFT_EYE_LANDMARKS = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]

# 右眼关键点索引（眼眶轮廓）
RIGHT_EYE_INNER_CORNER = 362
RIGHT_EYE_OUTER_CORNER = 263
RIGHT_EYE_TOP = 386   # 右眼上边缘（近似）
RIGHT_EYE_BOTTOM = 374 # 右眼下边缘（近似）
# 右眼轮廓的更多关键点（用于EAR计算）
RIGHT_EYE_LANDMARKS = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]

# 眉毛和鼻尖关键点索引（用于基于眉毛高度差的眨眼检测）
LEFT_EYEBROW_LANDMARKS = [107, 55, 65, 52, 53, 46]  # 左眉毛
RIGHT_EYEBROW_LANDMARKS = [336, 285, 295, 282, 283, 276]  # 右眉毛
NOSE_TIP_INDEX = 1  # 鼻尖

# ==================== 默认阈值 ====================

# 眨眼检测阈值（默认值）
DEFAULT_EAR_THRESHOLD = 0.25  # Eye Aspect Ratio 阈值，低于此值认为眨眼
DEFAULT_EYE_HEIGHT_THRESHOLD = 3  # 眼睛高度阈值（像素），低于此值认为眨眼

# 视线方向判断的阈值（相对于眼眶大小的比例）
DEFAULT_HORIZONTAL_THRESHOLD_LEFT = 0.15   # 向左看的阈值（|X|，默认15%）
DEFAULT_HORIZONTAL_THRESHOLD_RIGHT = 0.15  # 向右看的阈值（|X|，默认15%）
DEFAULT_VERTICAL_THRESHOLD_UP = 0.15     # 向上看的阈值（负方向使用）
DEFAULT_VERTICAL_THRESHOLD_DOWN = 0.15   # 向下看的阈值（正方向使用）

# 眉毛高度差判断眨眼的阈值（像素）
DEFAULT_EYEBROW_HEIGHT_DIFF_THRESHOLD = 5.0

# ==================== 其他常量 ====================

# 眨眼过滤配置
DEFAULT_BLINK_CONFIRM_FRAMES = 10  # 眨眼确认需要的连续帧数
DEFAULT_BLINK_COOLDOWN_FRAMES = 20  # 眨眼信号输出后的冷却期帧数
DEFAULT_GAZE_COOLDOWN_FRAMES = 15  # 眨眼后视线方向识别的冷却期帧数

# 视频录制配置
DEFAULT_RECORDING_FPS = 30.0  # 录制帧率

# 向下看多帧验证配置
DEFAULT_DOWN_VERIFICATION_HISTORY_SIZE = 5  # 验证窗口大小（帧数）
DEFAULT_DOWN_VERIFICATION_MIN_FRAMES = 3  # 最少需要连续N帧满足条件才确认向下看

