# 葡萄采摘点验证小工程（中文注释版）

这是一套给你当前阶段用的小工程，目标不是一步到位做完整采摘机器人，
而是把你现在已经有的这几个基础：

- YOLOv8-seg 葡萄分割模型（已跑通）
- D435i 深度和彩色对齐（已跑通）
- Python 实时读取中心点深度（已跑通）

继续往前推进到下面这一步：

> **从葡萄 mask 自动生成“果梗粗 ROI”，并在 ROI 内做第一版轻量果梗提取。**

---

## 1. 这套工程现在能做什么

当前已经做好的事情：

1. **读取 YOLOv8-seg 的分割结果**
2. **从 mask 里计算果穗几何信息**
   - bbox
   - 中心点
   - 主轴
   - 上端点 / 下端点
   - mask 中值深度
   - 估计真实长度
3. **自动生成果梗粗 ROI**
4. **在 ROI 内做第一版轻量果梗提取**
   - 黑帽增强
   - 二值化
   - 深度门限（可选）
   - HoughLinesP 线段检测
5. **输出三类调试图**
   - 果穗几何图
   - 果梗粗 ROI 图
   - ROI 内果梗提取图

---

## 2. 工程目录

```text
grape_pick_roi_project_cn/
├── README.md
├── requirements.txt
├── run_offline.py                # 先离线跑 test/images
├── run_realsense.py              # 再接 D435i 实时跑
├── outputs/
│   ├── offline/                  # 离线输出结果
│   └── realtime/                 # 实时保存结果
└── src/
    ├── __init__.py
    ├── config.py                 # 参数和路径都在这里改
    ├── io/
    │   ├── __init__.py
    │   └── realsense_stream.py   # D435i 数据流封装
    ├── pipeline/
    │   ├── __init__.py
    │   └── grape_pipeline.py     # 总流水线
    └── vision/
        ├── __init__.py
        ├── yolo_seg.py           # YOLOv8-seg 封装
        ├── mask_geometry.py      # 从 mask 提几何信息
        ├── stem_extract.py       # ROI 内轻量果梗提取
        └── viz.py                # 画图和保存结果
```

---

## 3. 你最先要改哪里

先打开：

```python
src/config.py
```

重点确认这两个路径：

```python
MODEL_PATH = r"D:/YOLO_Projects/grape_dataset/grape.v1i.yolov8/runs/segment/train/weights/best.pt"
OFFLINE_IMAGE_DIR = r"D:/YOLO_Projects/grape_dataset/grape.v1i.yolov8/test/images"
```

如果你本机路径不一样，就改成你自己的。

---

## 4. 先怎么跑

### 第一步：先离线跑

建议你先跑这个：

```bash
python run_offline.py
```

输出会保存在：

```text
outputs/offline/
```

你先检查这三类图：

1. `*_01_geometry.jpg`
2. `*_02_stem_coarse_roi.jpg`
3. `*_03_stem_extract_panel.jpg`

---

### 第二步：再接 D435i 实时跑

```bash
python run_realsense.py
```

按键说明：

- `q`：退出
- `s`：保存当前帧三类结果图到 `outputs/realtime/`

---

## 5. 三类图怎么看

### 1）果穗几何图 `01_geometry`
你主要看这些：

- mask 有没有分对
- 主轴方向是不是大体合理
- 上端点是不是确实落在果穗上方
- 中值深度是不是看起来正常

如果这一步就不稳，后面果梗 ROI 肯定也不稳。

---

### 2）果梗粗 ROI 图 `02_stem_coarse_roi`
这是最关键的一张图。

你重点看一句话：

> **这个 ROI 有没有大概率把果梗罩进去？**

只要大多数图能罩进去，这条路线就对了。

---

### 3）ROI 内果梗提取图 `03_stem_extract_panel`
这张图是 2x2 拼图：

- 左上：ROI RGB
- 右上：ROI Depth
- 左下：Binary
- 右下：Best Line

你重点不是看它有没有 100% 找准，
而是看：

> **ROI 缩小以后，果梗是不是已经比全图明显容易看出来了？**

如果答案是“是”，那你后面不管走几何法还是小网络，都有基础了。

---

## 6. 当前算法思路（通俗版）

这套代码现在做的事情，可以理解成：

### 第一步：先找到一串葡萄
用你训练好的 `YOLOv8-seg` 做果穗分割。

### 第二步：从 mask 里把形状信息榨出来
比如：
- 中心点
- 主轴
- 上端点
- 大概长度

### 第三步：围着“果穗上端点”往上找果梗
不是直接找最终剪切点，
而是先生成一个“果梗大概就在这附近”的粗搜索区域。

### 第四步：只在这个小区域里找果梗
这样比在整张图里找要容易很多。

---

## 7. 这套代码里，哪些是“先验证思路”，不是最终版

### 现在是第一版 baseline 的部分

1. **多目标筛选很简单**
   - 有深度就选最近的
   - 没深度就选面积最大的

2. **真实长度还是粗估**
   - 用主轴像素长度 + 中值深度

3. **果梗粗 ROI 还是经验参数**
   - 偏移 25mm
   - ROI 宽高先用经验值

4. **ROI 内果梗提取还是轻量版**
   - 黑帽 + 二值化 + HoughLinesP

这些都不是坏事，反而很适合你现在这个阶段。
因为你现在最重要的是：

> **先验证“mask -> 果梗粗 ROI”这条链是不是能跑通。**

---

## 8. 你后面最自然的升级方向

等你把这版跑顺了，后面可以继续往前加：

### 升级 1：近端果穗筛选更稳
不只是“最近”，还可以加：
- 太小不要
- 太靠边不要
- 遮挡太重不要

### 升级 2：果梗粗 ROI 更准
可以把：
- ROI 偏移量
- ROI 尺寸
- 与夹剪一体末端尺寸
结合起来一起调。

### 升级 3：ROI 内果梗精定位
如果几何法不够稳，再补：
- MobileNetV3-Small 小网络
- Keypoint head
- 果梗线 / 端点 / 热图输出

### 升级 4：最终剪切点
把夹剪一体末端的：
- 导入口宽度
- 刀口位置
- 安全偏移
真正算进来。

---

## 9. 安装依赖

建议你先在现有环境里安装：

```bash
pip install -r requirements.txt
```

如果你已经有：
- ultralytics
- opencv-python
- numpy
- pyrealsense2

那基本就能跑。

---

## 10. 你现在最该关注什么

别先急着改网络结构，
你现在最值钱的是先看两件事：

### 第一件
`02_stem_coarse_roi` 里，果梗粗 ROI 能不能大概率罩住果梗区域。

### 第二件
`03_stem_extract_panel` 里，缩小到 ROI 后，果梗是不是已经更容易提取了。

只要这两件事开始成立，说明你这条路线是通的。

---

## 11. 最后提醒

这版工程不是“最终葡萄采摘系统”，
而是一个非常重要的中间验证台：

> **验证从果穗分割结果，能不能稳定地走到果梗粗 ROI。**

这一步一旦做通，后面你再做：
- 果梗精定位
- 剪切点生成
- 机械臂闭环

都会顺很多。
