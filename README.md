# 🍇 Grape Picking Robot - Vision System

> 基于 YOLOv8-Seg 和 Intel RealSense D435i 的葡萄采摘机器人视觉子系统

## 📌 项目简介

本项目是**葡萄采摘机器人**的视觉感知部分，实现了从葡萄检测、果穗分割到果梗精确定位的完整算法流水线。

### 核心挑战

- **多目标选择**：场景中可能存在多串葡萄，需要根据距离或面积选择最优目标
- **果梗遮挡**：果梗被果穗遮挡，难以直接从外部观察
- **RGB-D 融合**：结合彩色图像和深度信息提高定位精度

---

## 🚀 核心功能

| 功能模块 | 描述 |
|---------|------|
| **YOLOv8 实例分割** | 使用 YOLOv8-Seg 模型对葡萄果穗进行实例分割 |
| **多目标智能选择** | 有深度时选最近目标，无深度时选面积最大目标 |
| **果穗几何分析** | 从分割 mask 提取果穗中心线、顶点、包围盒等几何特征 |
| **果梗粗 ROI 定位** | 基于"可剪切搜索轴"生成果梗可搜索区域 |
| **ROI 内果梗提取** | 在粗 ROI 内使用轻量方法提取果梗结构 |
| **深度门限过滤** | 利用深度信息过滤非目标区域，提高鲁棒性 |

---

## 🏗️ 项目结构

```
grape_dataset/
├── .gitignore              # Git 忽略规则（大文件、二进制等）
├── README.md               # 项目说明文档
├── LICENSE                 # 开源许可证
│
├── grape.v1i.yolov8/
│   ├── data.yaml           # YOLO 数据集配置
│   ├── train/              # 训练集图片
│   ├── valid/              # 验证集图片
│   └── test/               # 测试集图片（离线验证用）
│
└── grape.v1i.yolov8/
    └── grape_pick_roi_project_cn_V4.0/     # 🌟 当前主要开发版本
        ├── run_offline.py                  # 离线验证入口
        ├── run_realsense.py                # 实时推理入口
        ├── run_realsense_capture_and_coarse_v4.py  # RGB-D 抓拍+粗定位
        ├── step_by_step_stem_debugger_v4.py         # 精定位逐步调试器
        ├── requirements.txt                # Python 依赖
        └── src/
            ├── config.py                   # 配置文件
            ├── pipeline/
            │   └── grape_pipeline.py      # 核心处理流水线
            ├── vision/
            │   ├── yolo_seg.py            # YOLO 推理封装
            │   ├── mask_geometry.py       # 果穗几何分析
            │   ├── stem_extract.py        # 果梗提取
            │   ├── stem_tuner.py          # 参数调优
            │   └── viz.py                 # 可视化工具
            └── io/
                └── realsense_stream.py    # RealSense 相机驱动
```

---

## 🛠️ 运行环境

### 基础环境

- **Python**: 3.8+
- **操作系统**: Windows 10/11 或 Linux (Ubuntu 20.04+)

### 依赖库

```
ultralytics      # YOLOv8 官方库
opencv-python    # 图像处理
numpy            # 数值计算
pyrealsense2     # Intel RealSense SDK Python 绑定
```

### 安装依赖

```bash
pip install -r grape_pick_roi_project_cn_V4.0/grape_pick_roi_project_cn_V4.0/requirements.txt
```

### 硬件

- **Intel RealSense D435i** 深度相机（可选，用于 RGB-D 模式）
- **GPU**（推荐，用于 YOLOv8 推理加速）

---

## 📖 使用说明

### 1. 离线验证（无需相机）

```bash
cd grape_pick_roi_project_cn_V4.0/grape_pick_roi_project_cn_V4.0
python run_offline.py
```

> 会在 `outputs/offline/` 目录生成三类结果图

### 2. 实时推理（连接 RealSense）

```bash
python run_realsense.py
```

> 实时显示检测和分割结果，按 `q` 退出

### 3. RGB-D 抓拍 + 粗定位

```bash
python run_realsense_capture_and_coarse_v4.py
```

- 按 `c` 抓拍一帧 RGB-D 并自动运行粗定位
- 原始数据保存到 `outputs/realsense_capture_v4/raw/`
- 粗定位结果保存到 `outputs/realsense_capture_v4/coarse_results/`

### 4. 精定位逐步调试

```python
# 先修改 step_by_step_stem_debugger_v4.py 中的 NPZ_PATH
NPZ_PATH = "outputs/realsense_capture_v4/coarse_results/xxx_04_tuning_pack.npz"
```

```bash
python step_by_step_stem_debugger_v4.py
```

> 提供滑块界面逐步调节参数，保存调试快照到 `stem_debug_snapshots_v4/`

---

## 📊 数据集

- **来源**: Roboflow 公开数据集
- **类别数**: 7 类（按形状 × 颜色组合）
  - Conical_shape_black / purplish_red / red
  - Cylindrical_shape_black / grean / purplish_red / red
- **格式**: YOLO 分割格式（.jpg + .txt）

---

## 📄 许可证

本项目采用 **MIT 许可证**，详见 [LICENSE](LICENSE) 文件。

---

## 🙏 致谢

- [Ultralytics](https://github.com/ultralytics/ultralytics) - YOLOv8
- [Intel RealSense](https://www.intel.com/content/www/us/en/developer/articles/technology/real-sense-sdk.html) - D435i 深度相机
- [Roboflow](https://roboflow.com) - 葡萄数据集