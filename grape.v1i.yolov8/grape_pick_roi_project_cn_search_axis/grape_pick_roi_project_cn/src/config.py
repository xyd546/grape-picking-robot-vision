"""
项目配置文件。

你最先要改的地方就是这里：
- MODEL_PATH：你的 YOLOv8-seg 权重路径
- OFFLINE_IMAGE_DIR：你的 test/images 路径

其他参数先不用全懂，先跑起来再慢慢调。
"""

from pathlib import Path

# ============================================================
# 1. 路径配置（先改这里）
# ============================================================
# 你的 YOLOv8-seg 最优权重
MODEL_PATH = r"D:/YOLO_Projects/grape_dataset/grape.v1i.yolov8/runs/segment/train/weights/best.pt"

# 你的离线测试图片目录
OFFLINE_IMAGE_DIR = r"D:/YOLO_Projects/grape_dataset/grape.v1i.yolov8/test/images"

# 当前工程根目录（不用改）
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# 输出目录：离线图和实时保存图都会放这里
OUTPUT_OFFLINE_DIR = PROJECT_ROOT / "outputs" / "offline"
OUTPUT_REALTIME_DIR = PROJECT_ROOT / "outputs" / "realtime"

# ============================================================
# 2. YOLO 推理参数
# ============================================================
YOLO_CONF = 0.45
YOLO_IOU = 0.50

# 如果你只有 1 类葡萄，就保持 None
# 如果你后面扩展成多类别，可以在这里指定目标类别 id
TARGET_CLASS_ID = None

# ============================================================
# 3. RealSense 参数
# ============================================================
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
FRAME_FPS = 30

# 深度合法范围：太近、太远都直接视为无效
DEPTH_MIN_M = 0.15
DEPTH_MAX_M = 1.50

# ============================================================
# 4. 果梗粗 ROI 的经验参数（第一版先用稳一点的经验值）
# ============================================================
# 果梗粗中心：相对“果穗上端点”再沿主轴反方向偏移多少毫米
# 你可以理解成：先从果穗最上端往“果梗更可能出现”的方向推一点
STEM_OFFSET_MM = 25.0

# 果梗粗 ROI 的真实物理尺寸（毫米）
# 如果有深度，就尽量按真实尺度换成像素
STEM_ROI_WIDTH_MM = 80.0
STEM_ROI_HEIGHT_MM = 70.0

# 没有深度时的退化方案：按 bbox / 主轴长度的比例来估计 ROI
ROI_WIDTH_SCALE_BY_BBOX = 0.45
ROI_HEIGHT_SCALE_BY_AXIS = 0.35

# ============================================================
# 5. ROI 内果梗提取参数
# ============================================================
# 是否启用深度门限：只保留和果穗深度接近的区域
USE_DEPTH_GATE = True

# 深度门限宽度（单位：毫米）
# 比如果穗中值深度是 0.60m，那么只保留大概 0.52m~0.68m 这一层附近的结构
DEPTH_GATE_MM = 80.0

# ============================================================
# 6. 可视化颜色（OpenCV 默认 BGR）
# ============================================================
COLOR_MASK = (0, 255, 0)
COLOR_BBOX = (255, 0, 0)
COLOR_CENTROID = (0, 0, 255)
COLOR_AXIS = (255, 255, 0)
COLOR_TOP = (255, 0, 255)
COLOR_COARSE = (0, 165, 255)
COLOR_ROI = (0, 255, 255)
COLOR_LINE = (0, 0, 255)
COLOR_CUT = (255, 255, 255)
