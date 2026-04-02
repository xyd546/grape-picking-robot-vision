# 葡萄采摘点验证小工程（中文注释版，搜索轴更新版）

这是一套给你当前阶段用的小工程，目标不是一步到位做完整采摘机器人，
而是把你现在已经有的基础：

- YOLOv8-seg 葡萄分割模型（已跑通）
- D435i 深度和彩色对齐（已跑通）
- Python 实时读取葡萄中心深度（已跑通）

继续往前推进到下面这一步：

> **从葡萄 mask 自动生成“可剪切搜索轴”和“果梗粗 ROI”，并在 ROI 内做第一版轻量果梗提取。**

---

## 1. 这次和上一版相比，改了什么

这次最核心的改动不是换架构，而是：

### 把旧版 `PCA 主轴` 改成了新版 `可剪切搜索轴`

旧版问题：
- PCA 算的是“统计形状轴”
- 它不一定等于你真正想要的“果梗搜索方向”
- 葡萄有肩部、鼓包、遮挡时，PCA 很容易偏

新版思路：
- 不再问“葡萄的几何主轴是什么”
- 而是问“从果穗主体往哪个上部方向搜，更有希望找到可剪切果梗段”

所以现在 `mask_geometry.py` 做的事情变成了：
1. 用距离变换找更稳的 **主体中心（core center）**
2. 在果穗上部轮廓带里提很多 **候选搜索点**
3. 对每个候选点构造一条 **搜索轴**
4. 按评分函数选最优轴
5. 再沿这条轴生成 **果梗粗 ROI**

为了尽量少改你已经熟悉的代码结构：
- 文件结构基本没动
- `pipeline/` 没重构
- `run_offline.py / run_realsense.py` 的用法不变
- `stem_extract.py` 也尽量少改
- 只是把 `mask_geometry.py` 的核心逻辑换成了新版搜索轴思路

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
    │   └── grape_pipeline.py     # 总流水线（基本没大改）
    └── vision/
        ├── __init__.py
        ├── yolo_seg.py           # YOLOv8-seg 封装（没大改）
        ├── mask_geometry.py      # 这次主要修改的核心文件
        ├── stem_extract.py       # ROI 内轻量果梗提取（只做了少量注释调整）
        └── viz.py                # 可视化（文本说明同步更新）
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

建议先跑：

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
重点看：
- mask 有没有分对
- body center（主体中心）是不是比以前更稳
- search point q*（最佳搜索点）是不是落在果穗上部合理区域
- 搜索轴方向看起来是不是比 PCA 更像“任务方向”
- `sym / neck / free / grav` 这几个分数大概合不合理

---

### 2）果梗粗 ROI 图 `02_stem_coarse_roi`
这是最关键的一张图。

重点只看一句话：

> **这个 ROI 有没有大概率罩住“可搜索、可接近、可剪切”的果梗区域？**

注意这里不是要求它精确罩住真正果梗起点，
而是先要求它把“值得搜的区域”罩住。

---

### 3）ROI 内果梗提取图 `03_stem_extract_panel`
这张图是 2x2 拼图：
- 左上：ROI RGB
- 右上：ROI Depth
- 左下：Binary(blackhat+th)
- 右下：Best Line(Hough)

你重点不是看它有没有 100% 找准，
而是看：

> **ROI 缩小以后，果梗是不是已经比全图明显更容易看出来了？**

---

## 6. 当前核心算法（通俗版）

### 第一步：YOLOv8-seg 先把葡萄分出来
这一步没变。

### 第二步：不再直接用 PCA 求主轴
而是：
- 先做距离变换
- 找果穗内核区域
- 求更稳的主体中心

### 第三步：在果穗上部轮廓带里取候选点
不是单个最高点，而是一串候选点。

### 第四步：对每个候选点生成候选搜索轴
轴 = 主体中心 -> 候选点。

### 第五步：给每条候选轴打分
当前实现的是这几项：
- `sym`：左右对称程度
- `neck`：候选点是否更像“颈缩/过渡区”
- `free`：外侧是否更容易让末端进入
- `grav`：是否大致符合下垂方向（弱约束）

### 第六步：选分最高的一条轴
然后围绕它生成果梗粗 ROI。

---

## 7. 你需要知道的一个现实点

这版代码虽然已经换成“搜索轴思路”，
但它仍然是一个 **baseline**，不是最终版。

也就是说：
- 现在的 `stem_extract.py` 仍然是轻量方法
- `S_stem`（真实果梗证据项）还没有在 geometry 这一层真正用上
- 后面你如果加 ROI 小网络、深度局部分析、果梗热图，这条线还会继续变强

所以你当前最该看的不是“某张图有没有完美找到剪切点”，
而是：

> **搜索轴比旧版 PCA 有没有更合理，粗 ROI 有没有更稳定。**

---

## 8. 建议你接下来怎么用这版代码

### 先做离线对比
你可以直接用同一批 test/images，比较：
- 旧版 PCA 主轴结果
- 新版搜索轴结果

你会更容易判断：
- body center 有没有更稳
- search point 有没有更合理
- ROI 有没有更少跑偏

### 再上 D435i
如果离线版方向对了，再去看实时：
- 深度中值是不是更稳
- 真机视角变化时搜索轴会不会乱跳
- 真实场景里的果梗粗 ROI 能不能更好地罩住上部搜索区

---

## 9. 这次主要改了哪些文件

### 重点修改
- `src/vision/mask_geometry.py`
  - 从 PCA 主轴改成了“可剪切搜索轴”
  - 增加了主体中心 / 候选点 / 搜索轴评分
  - 增加了更多中文注释

### 少量修改
- `src/vision/viz.py`
  - 文字说明更新成搜索轴语义
- `run_offline.py`
  - 注释更详细，便于你按入口理解
- `README.md`
  - 同步说明新版思路

### 尽量没动 / 只少量动
- `src/pipeline/grape_pipeline.py`
- `src/vision/stem_extract.py`
- `src/vision/yolo_seg.py`
- `src/io/realsense_stream.py`

这样你不用重新把整个架构理解一遍，
只要重点盯住：

```text
src/vision/mask_geometry.py
```

就行。

---

## 10. 你现在最值得盯的变量

如果你接下来要自己单步调试，最值得看的就是这些：

- `center`：主体中心
- `search_point`：最佳候选搜索点 q*
- `axis_vector_down`：搜索轴方向
- `search_axis_score`
- `symmetry_score`
- `neck_score`
- `free_score`
- `grav_score`
- `coarse_stem_center`
- `stem_roi_xyxy`

这些量基本就决定了：
- 搜索轴合不合理
- 粗 ROI 会不会跑偏

---

## 11. 你后面最自然的升级方向

等你把这版跑顺了，后面可以继续往前加：

### 升级 1：把真实果梗证据 `S_stem` 真正引入搜索轴评分
比如：
- ROI 内细线响应
- 深度跳变
- 小网络热图

### 升级 2：把重力项从 2D 弱约束升级成 3D 重力约束
如果你后面引入相机姿态 / 机械臂姿态，这一步会更强。

### 升级 3：最终剪切点计算
不是停在“粗 ROI”，而是继续往下走到：
- 候选果梗线
- 候选可剪切段
- 最终剪切点

---

如果你现在只是想先读懂代码，建议优先顺序就是：

1. `run_offline.py`
2. `src/pipeline/grape_pipeline.py`
3. `src/vision/mask_geometry.py`
4. `src/vision/viz.py`
5. `src/vision/stem_extract.py`

这样最顺。


---

## 新增：第 4 张图 + 滑块调参脚本

这版新增了两部分：

### 1）每张测试图现在会多输出一个“第 4 张图”
文件名：
- `xxx_04_tuning_pack.jpg`
- `xxx_04_tuning_pack.npz`

说明：
- `jpg`：给你肉眼看，主要包含 ROI RGB、ROI Depth、Gray Eq、BlackHat
- `npz`：给新的滑块调参脚本用，里面存了 ROI 彩色图、ROI 深度图、搜索轴方向、粗中心等数据

### 2）新增滑块调参脚本
运行：
```bash
python run_stem_tuner.py
```
或者指定两张样本：
```bash
python run_stem_tuner.py   outputs/offline/001_xxx_04_tuning_pack.npz   outputs/offline/002_xxx_04_tuning_pack.npz
```

功能：
- 一次加载两张样本
- 用滑块实时调 ROI 内精定位参数
- 不需要改完代码再重新跑全部离线图片
- 按 `s` 保存当前调参结果，按 `q` 退出
