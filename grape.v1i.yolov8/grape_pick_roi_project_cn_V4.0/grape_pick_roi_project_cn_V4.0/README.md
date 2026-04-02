# grape_pick_roi_project_cn_V4.0

这是在你现有工程基础上整理出来的 **V4.0 版本**。

## 这次新增了两个脚本

### 1. `run_realsense_capture_and_coarse_v4.py`
作用：
- 连接 D435i
- 按 `c` 抓拍一帧真实 RGB-D
- 原始 RGB/深度保存到：
  - `outputs/realsense_capture_v4/raw`
- 同时自动跑你当前已经固定好的 **初定位 / 粗定位** 流程（不改原算法）
- 粗定位输出保存到：
  - `outputs/realsense_capture_v4/coarse_results`

按键：
- `c`：抓拍并自动跑粗定位
- `q` / `ESC`：退出

---

### 2. `step_by_step_stem_debugger_v4.py`
作用：
- 读取一个 `*_04_tuning_pack.npz`
- 逐步显示 ROI 内精定位各步骤结果
- 所有参数都保留滑块调节
- 滑块名字带中文说明
- 另外有一个 **参数说明窗口**，集中解释每类参数的意义

特点：
- 输入路径写在脚本最上面：`NPZ_PATH`
- 当前默认保持你之前那张离线样本路径不变
- 当前没有深度时，深度项会给中性分；等你后面换成真实 D435i 导出的 npz，深度项就会真正生效

按键：
- `q` / `ESC`：退出
- `s`：保存当前全部步骤图

保存目录：
- `stem_debug_snapshots_v4`

---

## 工程原有主流程没有改动
- 你现在已经调顺的 **粗定位 / 初定位** 主逻辑保留
- 本次新增脚本只是：
  1. 帮你采真实 RGB-D 并自动跑粗定位
  2. 给你一个更符合当前思路的 **V4.0 精定位逐步调参器**

---

## 推荐使用顺序

### A. 先拍真实带深度的数据
在工程根目录运行：

```bash
python run_realsense_capture_and_coarse_v4.py
```

### B. 再调精定位
先把 `step_by_step_stem_debugger_v4.py` 顶部的 `NPZ_PATH` 改成某个真实抓拍得到的：

```text
outputs/realsense_capture_v4/coarse_results/xxx_04_tuning_pack.npz
```

然后运行：

```bash
python step_by_step_stem_debugger_v4.py
```

