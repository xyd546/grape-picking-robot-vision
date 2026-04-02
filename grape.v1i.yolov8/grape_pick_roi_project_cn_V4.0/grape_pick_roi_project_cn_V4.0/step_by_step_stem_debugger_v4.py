
from __future__ import annotations
"""
V4.0 新增脚本 2：ROI 内果梗精定位逐步调参器（单文件版）。

特点：
1. 顶部只有一个 NPZ_PATH，你改它就能换样本
2. 保留“每一步都能看到结果”的优点
3. 所有参数仍然可以用滑块调
4. 滑块名字不只有参数名，还带中文说明
5. 新版评分函数已经按当前思路改成 5 项：
   - 位置项 S_pos
   - 几何项 S_geom
   - 连接项 S_conn
   - 颜色项 S_color
   - 深度项 S_depth
6. 5 个权重滑块是原始值，代码里自动归一化，总和始终等于 1

说明：
- 当前默认 NPZ 路径仍然保持你之前那张离线样本不变
- 这张样本当前没有深度，所以深度项会显示中性分 0.5
- 等你后面用 D435i 拍到真实带深度的 tuning_pack，再把顶部路径改掉即可

按键：
- q / ESC：退出
- s：保存当前所有步骤图
"""

import os
from dataclasses import dataclass
from typing import Optional, Tuple, Dict, Any, List

import cv2
import numpy as np

# ============================================================
# 你只需要先改这里：把 npz 绝对路径换成你想调的那一个文件
# ============================================================
NPZ_PATH = r"D:\YOLO_Projects\grape_dataset\grape.v1i.yolov8\grape_pick_roi_project_cn_tuner_merged_from_yours\grape_pick_roi_project_cn\outputs\offline\004_Conical_shape_black52_jpg.rf.1ad434ff10d8901154a8b37a1727e4d2_04_tuning_pack.npz"

# SNAPSHOT_DIR = "stem_debug_snapshots_v4"
# CTRL_WIN = "V4.0 参数滑块"
# HELP_WIN = "V4.0 参数说明"
SNAPSHOT_DIR = "stem_debug_snapshots_v4"
CTRL_WIN = "V4.0 Controls"
HELP_WIN = "V4.0 Help"

# 颜色阈值：果梗通常偏黄绿/浅绿，这里只做一个很粗的颜色辅助项
GREEN_H_LOW = 18
GREEN_H_HIGH = 95
GREEN_S_MIN = 20
GREEN_V_MIN = 35


# ---------------------------
# 数据结构
# ---------------------------
@dataclass
class PreparedROI:
    roi_color: np.ndarray
    roi_depth_m: Optional[np.ndarray]
    axis_down: np.ndarray
    coarse_center_roi: np.ndarray
    search_point_roi: np.ndarray
    center_depth_m: Optional[float]
    roi_xyxy: Optional[Tuple[int, int, int, int]] = None


# ---------------------------
# 通用工具
# ---------------------------
def nothing(_=None):
    pass


def make_odd(v: int, min_v: int = 1) -> int:
    v = max(min_v, int(v))
    if v % 2 == 0:
        v += 1
    return v


def safe_unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32).reshape(-1)
    n = float(np.linalg.norm(v))
    if n < 1e-8:
        return np.array([0.0, 1.0], dtype=np.float32)
    return v / n


def resize_keep(img: np.ndarray, max_w: int = 1000, max_h: int = 780) -> np.ndarray:
    h, w = img.shape[:2]
    scale = min(max_w / max(1, w), max_h / max(1, h), 1.0)
    if scale >= 0.999:
        return img
    return cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)


def put_title(img: np.ndarray, title: str) -> np.ndarray:
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 34), (20, 20, 20), -1)
    cv2.putText(out, title, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2)
    return out


def to_bgr(gray: np.ndarray) -> np.ndarray:
    if gray.ndim == 2:
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    return gray.copy()


def depth_to_colormap(depth_roi_m: Optional[np.ndarray]) -> np.ndarray:
    if depth_roi_m is None or depth_roi_m.size == 0:
        return np.zeros((240, 320, 3), dtype=np.uint8)

    vis = depth_roi_m.copy().astype(np.float32)
    valid = np.isfinite(vis) & (vis > 0)
    if valid.sum() == 0:
        return np.zeros((vis.shape[0], vis.shape[1], 3), dtype=np.uint8)

    vmin = float(np.percentile(vis[valid], 5))
    vmax = float(np.percentile(vis[valid], 95))
    if vmax <= vmin:
        vmax = vmin + 1e-3

    vis = np.clip((vis - vmin) / (vmax - vmin), 0, 1)
    vis = (vis * 255).astype(np.uint8)
    vis = cv2.applyColorMap(vis, cv2.COLORMAP_JET)
    vis[~valid] = 0
    return vis


def load_prepared_roi(npz_path: str) -> PreparedROI:
    if not os.path.exists(npz_path):
        raise FileNotFoundError(f"找不到 npz 文件：{npz_path}")

    data = np.load(npz_path, allow_pickle=True)
    keys = set(data.files)

    def fetch(*names, default=None):
        for n in names:
            if n in keys:
                return data[n]
        return default

    roi_color = fetch("roi_color", "color_roi", "rgb_roi")
    if roi_color is None:
        raise KeyError(f"npz 中没有 roi_color，当前键有：{sorted(keys)}")

    roi_depth_m = fetch("roi_depth_m", "depth_roi_m", "roi_depth")
    if roi_depth_m is not None and getattr(roi_depth_m, "shape", ()) == ():
        roi_depth_m = None
    if roi_depth_m is not None and roi_depth_m.size == 0:
        roi_depth_m = None

    axis_down = fetch("axis_down", "axis_vector_down", default=np.array([0, 1], dtype=np.float32))
    coarse_center_roi = fetch("coarse_center_roi", "coarse_stem_center_roi", default=np.array([roi_color.shape[1] / 2, roi_color.shape[0] / 2], dtype=np.float32))
    search_point_roi = fetch("search_point_roi", "top_point_roi", default=np.array([roi_color.shape[1] / 2, roi_color.shape[0] * 0.2], dtype=np.float32))
    center_depth_m = fetch("center_depth_m", "median_depth_m", default=None)
    roi_xyxy = fetch("roi_xyxy", default=None)

    axis_down = safe_unit(np.asarray(axis_down, dtype=np.float32).reshape(-1)[:2])
    coarse_center_roi = np.asarray(coarse_center_roi, dtype=np.float32).reshape(-1)[:2]
    search_point_roi = np.asarray(search_point_roi, dtype=np.float32).reshape(-1)[:2]

    if center_depth_m is not None:
        try:
            center_depth_m = float(np.asarray(center_depth_m).reshape(()))
            if center_depth_m < 0:
                center_depth_m = None
        except Exception:
            center_depth_m = None

    if roi_xyxy is not None:
        roi_xyxy = tuple(map(int, np.asarray(roi_xyxy).reshape(-1)[:4]))

    return PreparedROI(
        roi_color=roi_color,
        roi_depth_m=roi_depth_m,
        axis_down=axis_down,
        coarse_center_roi=coarse_center_roi,
        search_point_roi=search_point_roi,
        center_depth_m=center_depth_m,
        roi_xyxy=roi_xyxy,
    )


def build_step0_input(prep: PreparedROI) -> np.ndarray:
    rgb = prep.roi_color.copy()
    depth = depth_to_colormap(prep.roi_depth_m)
    if depth.shape[:2] != rgb.shape[:2]:
        depth = cv2.resize(depth, (rgb.shape[1], rgb.shape[0]))

    p_search = tuple(np.round(prep.search_point_roi).astype(int))
    p_coarse = tuple(np.round(prep.coarse_center_roi).astype(int))
    cv2.circle(rgb, p_search, 4, (255, 0, 255), -1)
    cv2.circle(rgb, p_coarse, 4, (0, 255, 255), -1)
    cv2.line(rgb, p_search, p_coarse, (255, 255, 0), 2)
    cv2.putText(rgb, "search point q*", (p_search[0] + 6, p_search[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 0, 255), 1)
    cv2.putText(rgb, "coarse stem center", (p_coarse[0] + 6, p_coarse[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)

    panel = np.hstack([
        # put_title(rgb, "Step0 输入: ROI RGB + 搜索点/粗中心/搜索轴"),
        # put_title(depth, "Step0 输入: ROI Depth 深度伪彩色"),
        put_title(rgb, "Step0 Input: ROI RGB + search/coarse/axis"),
        put_title(depth, "Step0 Input: ROI Depth"),
    ])
    return panel


# ---------------------------
# 轨道条名称（带中文说明）
# ---------------------------
# TB = {
#     "clahe_clip": "01_CLAHE强度x10  局部对比增强(大=细节↑噪声↑)",
#     "clahe_grid": "01_CLAHE网格   局部增强块大小(小=更局部 大=更平滑)",
#     "blackhat_k": "02_黑帽核大小  强调细暗结构(大=更粗暗结构也会出来)",
#     "blur_k": "03_高斯核大小  平滑去噪(大=更平滑 细线也可能变弱)",
#     "th_mode": "03_阈值模式    0=Otsu自动 1=手动阈值",
#     "manual_th": "03_手动阈值    仅手动模式生效(大=更严格)",
#     "morph_k": "04_形态学核    开闭运算强度(大=去噪/连通更强)",
#     "open_iter": "04_开运算次数  去小噪声(大=更干净 也可能伤细线)",
#     "close_iter": "04_闭运算次数  补断裂(大=更连通 也可能粘噪声)",
#     "use_depth": "04_是否用深度门限  0=不用 1=用",
#     "depth_gate": "04_深度门限mm  与参考深度允许差(大=更宽松)",
#     "hough_th": "05_Hough阈值   大=更严格 候选线更少",
#     "min_line": "05_最短线长    大=更偏长线 小=短线也保留",
#     "max_gap": "05_最大断裂gap 大=更容易拼线",
#     "w_pos": "06_权重原始值-位置项  越大越偏好合理位置",
#     "w_geom": "06_权重原始值-几何项  越大越偏好细长对齐线",
#     "w_conn": "06_权重原始值-连接项  越大越偏好连接关系",
#     "w_color": "06_权重原始值-颜色项  越大越偏好黄绿果梗色",
#     "w_depth": "06_权重原始值-深度项  越大越偏好深度一致",
#     "cut_mode": "06_候选点模式   0中点 1上端点 2外侧端点",
# }
TB = {
    "clahe_clip": "01_CLAHE_clip_x10",
    "clahe_grid": "01_CLAHE_grid",
    "blackhat_k": "02_BlackHat_kernel",
    "blur_k": "03_Blur_kernel",
    "th_mode": "03_Threshold_mode_0Otsu1Manual",
    "manual_th": "03_Manual_threshold",
    "morph_k": "04_Morph_kernel",
    "open_iter": "04_Open_iterations",
    "close_iter": "04_Close_iterations",
    "use_depth": "04_Use_depth_gate_0No1Yes",
    "depth_gate": "04_Depth_gate_mm",
    "hough_th": "05_Hough_threshold",
    "min_line": "05_Min_line_length",
    "max_gap": "05_Max_line_gap",
    "w_pos": "06_W_pos_raw",
    "w_geom": "06_W_geom_raw",
    "w_conn": "06_W_conn_raw",
    "w_color": "06_W_color_raw",
    "w_depth": "06_W_depth_raw",
    "cut_mode": "06_Cut_mode_0mid1up2out",
}


def create_trackbars():
    cv2.namedWindow(CTRL_WIN, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(CTRL_WIN, 900, 900)

    # Step1: CLAHE
    cv2.createTrackbar(TB["clahe_clip"], CTRL_WIN, 37, 100, nothing)   # 37 -> 3.7
    cv2.createTrackbar(TB["clahe_grid"], CTRL_WIN, 2, 32, nothing)

    # Step2: BlackHat
    cv2.createTrackbar(TB["blackhat_k"], CTRL_WIN, 5, 41, nothing)

    # Step3: Blur + Threshold
    cv2.createTrackbar(TB["blur_k"], CTRL_WIN, 2, 31, nothing)
    cv2.createTrackbar(TB["th_mode"], CTRL_WIN, 0, 1, nothing)
    cv2.createTrackbar(TB["manual_th"], CTRL_WIN, 46, 255, nothing)

    # Step4: Morph + Depth
    cv2.createTrackbar(TB["morph_k"], CTRL_WIN, 0, 21, nothing)
    cv2.createTrackbar(TB["open_iter"], CTRL_WIN, 0, 10, nothing)
    cv2.createTrackbar(TB["close_iter"], CTRL_WIN, 0, 10, nothing)
    cv2.createTrackbar(TB["use_depth"], CTRL_WIN, 0, 1, nothing)
    cv2.createTrackbar(TB["depth_gate"], CTRL_WIN, 126, 300, nothing)

    # Step5: Hough
    cv2.createTrackbar(TB["hough_th"], CTRL_WIN, 9, 100, nothing)
    cv2.createTrackbar(TB["min_line"], CTRL_WIN, 21, 200, nothing)
    cv2.createTrackbar(TB["max_gap"], CTRL_WIN, 8, 100, nothing)

    # Step6: 5项评分权重（原始值，代码里会自动归一化，总和=1）
    cv2.createTrackbar(TB["w_pos"], CTRL_WIN, 17, 100, nothing)
    cv2.createTrackbar(TB["w_geom"], CTRL_WIN, 63, 100, nothing)
    cv2.createTrackbar(TB["w_conn"], CTRL_WIN, 38, 100, nothing)
    cv2.createTrackbar(TB["w_color"], CTRL_WIN, 0, 100, nothing)
    cv2.createTrackbar(TB["w_depth"], CTRL_WIN, 0, 100, nothing)

    # cut mode: 0=midpoint, 1=upper_endpoint, 2=outer_endpoint
    cv2.createTrackbar(TB["cut_mode"], CTRL_WIN, 0, 2, nothing)


def get_params() -> Dict[str, Any]:
    p = {}
    p["clahe_clip_limit"] = cv2.getTrackbarPos(TB["clahe_clip"], CTRL_WIN) / 10.0
    p["clahe_grid_size"] = max(1, cv2.getTrackbarPos(TB["clahe_grid"], CTRL_WIN))
    p["blackhat_kernel_size"] = make_odd(cv2.getTrackbarPos(TB["blackhat_k"], CTRL_WIN), 3)
    p["blur_kernel_size"] = make_odd(cv2.getTrackbarPos(TB["blur_k"], CTRL_WIN), 3)
    p["threshold_mode"] = cv2.getTrackbarPos(TB["th_mode"], CTRL_WIN)
    p["manual_thresh"] = cv2.getTrackbarPos(TB["manual_th"], CTRL_WIN)
    p["morph_kernel_size"] = make_odd(cv2.getTrackbarPos(TB["morph_k"], CTRL_WIN), 1)
    p["open_iter"] = max(0, cv2.getTrackbarPos(TB["open_iter"], CTRL_WIN))
    p["close_iter"] = max(0, cv2.getTrackbarPos(TB["close_iter"], CTRL_WIN))
    p["use_depth_gate"] = bool(cv2.getTrackbarPos(TB["use_depth"], CTRL_WIN))
    p["depth_gate_mm"] = float(cv2.getTrackbarPos(TB["depth_gate"], CTRL_WIN))
    p["hough_threshold"] = max(1, cv2.getTrackbarPos(TB["hough_th"], CTRL_WIN))
    p["hough_min_line_length"] = max(1, cv2.getTrackbarPos(TB["min_line"], CTRL_WIN))
    p["hough_max_line_gap"] = max(0, cv2.getTrackbarPos(TB["max_gap"], CTRL_WIN))

    raw = np.array([
        cv2.getTrackbarPos(TB["w_pos"], CTRL_WIN),
        cv2.getTrackbarPos(TB["w_geom"], CTRL_WIN),
        cv2.getTrackbarPos(TB["w_conn"], CTRL_WIN),
        cv2.getTrackbarPos(TB["w_color"], CTRL_WIN),
        cv2.getTrackbarPos(TB["w_depth"], CTRL_WIN),
    ], dtype=np.float32)
    s = float(np.sum(raw))
    if s < 1e-6:
        raw[:] = 1.0
        s = float(np.sum(raw))
    raw = raw / s

    p["w_pos"] = float(raw[0])
    p["w_geom"] = float(raw[1])
    p["w_conn"] = float(raw[2])
    p["w_color"] = float(raw[3])
    p["w_depth"] = float(raw[4])

    cm = cv2.getTrackbarPos(TB["cut_mode"], CTRL_WIN)
    p["cut_mode"] = {0: "midpoint", 1: "upper_endpoint", 2: "outer_endpoint"}.get(cm, "upper_endpoint")
    return p


# def build_help_panel(p: Dict[str, Any]) -> np.ndarray:
#     """单独做一个中文说明窗口，便于你边看边调。"""
#     h, w = 760, 980
#     panel = np.full((h, w, 3), 28, dtype=np.uint8)
#     y = 30
#     line_h = 28

#     title = "V4.0 参数说明：滑块名字 + 中文解释 + 当前归一化权重"
#     cv2.putText(panel, title, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
#     y += 36

#     lines = [
#         "Step1 CLAHE：局部对比增强。大=暗细结构更明显，但噪声也更明显。",
#         "Step2 BlackHat：突出比周围更暗且更细的结构。核越大，越容易把更粗暗结构也提出来。",
#         "Step3 Threshold：0=Otsu 自动阈值；1=手动阈值。手动阈值越大，前景越少。",
#         "Step4 Morph+Depth：开运算去小噪声；闭运算补断裂；深度门限用于裁掉明显不在同一层的背景。",
#         "Step5 Hough：从二值图里找线段候选。阈值越大越严格；最短线长越大越偏好长线。",
#         "Step6 评分：不是直接把黑帽结果当果梗，而是把所有候选线段做多证据评分。",
#         "位置项 S_pos：靠近搜索点 / 粗中心 / ROI上方，更加分。",
#         "几何项 S_geom：方向更像搜索轴、长度更合理，更加分。",
#         "连接项 S_conn：更像“从搜索区进入果穗主体”的线段，更加分。",
#         "颜色项 S_color：更偏黄绿/浅绿的线段，更加分。",
#         "深度项 S_depth：与参考深度接近且沿线更平滑，更加分；没有深度时为中性分。",
#         f"当前归一化权重：pos={p['w_pos']:.2f}  geom={p['w_geom']:.2f}  conn={p['w_conn']:.2f}  color={p['w_color']:.2f}  depth={p['w_depth']:.2f}",
#         f"当前 cut_mode={p['cut_mode']}",
#         "按 s 可保存当前全部步骤图；按 q / ESC 退出。",
#     ]
#     for t in lines:
#         cv2.putText(panel, t, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (220, 220, 220), 1)
#         y += line_h
#     return panel
def build_help_panel(p: Dict[str, Any]) -> np.ndarray:
    panel = np.full((220, 900, 3), 28, dtype=np.uint8)
    lines = [
        "V4.0 Help",
        f"weights: pos={p['w_pos']:.2f}  geom={p['w_geom']:.2f}  conn={p['w_conn']:.2f}  color={p['w_color']:.2f}  depth={p['w_depth']:.2f}",
        f"cut_mode={p['cut_mode']}",
        "Keys: s=save  q/ESC=quit",
    ]
    y = 35
    for t in lines:
        cv2.putText(panel, t, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (220, 220, 220), 1)
        y += 42
    return panel


# ---------------------------
# 各步骤：输入、增强、阈值、形态学、深度、Hough、评分
# ---------------------------
def step1_gray_clahe(roi_color: np.ndarray, clahe_clip_limit: float, clahe_grid_size: int):
    gray = cv2.cvtColor(roi_color, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(
        clipLimit=max(0.1, clahe_clip_limit),
        tileGridSize=(max(1, clahe_grid_size), max(1, clahe_grid_size)),
    )
    gray_eq = clahe.apply(gray)
    return gray, gray_eq


def step2_blackhat(gray_eq: np.ndarray, blackhat_kernel_size: int):
    k = make_odd(blackhat_kernel_size, 3)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    blackhat = cv2.morphologyEx(gray_eq, cv2.MORPH_BLACKHAT, kernel)
    return blackhat


def step3_threshold(blackhat: np.ndarray, blur_kernel_size: int, threshold_mode: int, manual_thresh: int):
    bk = make_odd(blur_kernel_size, 3)
    blur = cv2.GaussianBlur(blackhat, (bk, bk), 0)
    if int(threshold_mode) == 0:
        _, binary = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:
        _, binary = cv2.threshold(blur, int(manual_thresh), 255, cv2.THRESH_BINARY)
    return blur, binary


def step4_morph(binary_raw: np.ndarray, morph_kernel_size: int, open_iter: int, close_iter: int):
    mk = make_odd(morph_kernel_size, 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (mk, mk))
    out = binary_raw.copy()
    if open_iter > 0:
        out = cv2.morphologyEx(out, cv2.MORPH_OPEN, kernel, iterations=int(open_iter))
    if close_iter > 0:
        out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, kernel, iterations=int(close_iter))
    return out


def step5_depth_gate(binary_img: np.ndarray, roi_depth_m: Optional[np.ndarray], center_depth_m: Optional[float], use_depth_gate: bool, depth_gate_mm: float):
    if (not use_depth_gate) or roi_depth_m is None or center_depth_m is None:
        return binary_img.copy()

    low = center_depth_m - depth_gate_mm / 1000.0
    high = center_depth_m + depth_gate_mm / 1000.0
    depth_mask = np.isfinite(roi_depth_m) & (roi_depth_m > low) & (roi_depth_m < high)

    out = binary_img.copy()
    out[~depth_mask] = 0
    return out


def sample_points_on_line(x1: int, y1: int, x2: int, y2: int, n: int = 30) -> np.ndarray:
    xs = np.linspace(x1, x2, n)
    ys = np.linspace(y1, y2, n)
    pts = np.stack([xs, ys], axis=1)
    return np.round(pts).astype(np.int32)


def line_color_score(roi_color: np.ndarray, line: Tuple[int, int, int, int]) -> float:
    x1, y1, x2, y2 = line
    pts = sample_points_on_line(x1, y1, x2, y2, n=30)
    h, w = roi_color.shape[:2]
    pts[:, 0] = np.clip(pts[:, 0], 0, w - 1)
    pts[:, 1] = np.clip(pts[:, 1], 0, h - 1)

    hsv = cv2.cvtColor(roi_color, cv2.COLOR_BGR2HSV)
    pix = hsv[pts[:, 1], pts[:, 0]]
    H = pix[:, 0]
    S = pix[:, 1]
    V = pix[:, 2]

    mask_green = (
        (H >= GREEN_H_LOW) & (H <= GREEN_H_HIGH) &
        (S >= GREEN_S_MIN) &
        (V >= GREEN_V_MIN)
    )
    return float(np.mean(mask_green.astype(np.float32)))


def line_depth_score(roi_depth_m: Optional[np.ndarray], line: Tuple[int, int, int, int], ref_depth_m: Optional[float], gate_mm: float) -> float:
    if roi_depth_m is None or ref_depth_m is None:
        return 0.5

    x1, y1, x2, y2 = line
    pts = sample_points_on_line(x1, y1, x2, y2, n=30)
    h, w = roi_depth_m.shape[:2]
    pts[:, 0] = np.clip(pts[:, 0], 0, w - 1)
    pts[:, 1] = np.clip(pts[:, 1], 0, h - 1)

    d = roi_depth_m[pts[:, 1], pts[:, 0]]
    valid = np.isfinite(d) & (d > 0)
    valid_ratio = float(np.mean(valid.astype(np.float32)))
    if valid.sum() < 3:
        return 0.3 * valid_ratio

    dv = d[valid]
    gate_m = max(0.01, gate_mm / 1000.0)
    diff = float(np.median(np.abs(dv - ref_depth_m)))
    s_ref = 1.0 - min(diff / gate_m, 1.0)
    std = float(np.std(dv))
    s_smooth = 1.0 - min(std / max(0.01, gate_m), 1.0)
    score = 0.4 * valid_ratio + 0.4 * s_ref + 0.2 * s_smooth
    return float(np.clip(score, 0.0, 1.0))


def line_connection_score(line: Tuple[int, int, int, int], coarse_center_roi: np.ndarray, search_point_roi: np.ndarray, roi_shape: Tuple[int, int]) -> float:
    x1, y1, x2, y2 = line
    p1 = np.array([x1, y1], dtype=np.float32)
    p2 = np.array([x2, y2], dtype=np.float32)
    if y1 <= y2:
        p_up, p_down = p1, p2
    else:
        p_up, p_down = p2, p1

    roi_h, roi_w = roi_shape[:2]
    roi_diag = float(np.hypot(roi_w, roi_h))
    ref = max(8.0, 0.35 * roi_diag)

    d_up = float(np.linalg.norm(p_up - search_point_roi))
    d_down = float(np.linalg.norm(p_down - coarse_center_roi))
    s_up = 1.0 - min(d_up / ref, 1.0)
    s_down = 1.0 - min(d_down / ref, 1.0)
    return 0.5 * s_up + 0.5 * s_down


def score_line(line: Tuple[int, int, int, int], prep: PreparedROI, p: Dict[str, Any]) -> Tuple[float, Dict[str, float]]:
    """
    新版精定位评分：

    S_fine(l) =
        w_pos   * S_pos(l)
      + w_geom  * S_geom(l)
      + w_conn  * S_conn(l)
      + w_color * S_color(l)
      + w_depth * S_depth(l)
    """
    lx1, ly1, lx2, ly2 = map(int, line)
    roi_h, roi_w = prep.roi_color.shape[:2]
    roi_diag = float(np.hypot(roi_w, roi_h))
    close_ref_px = max(8.0, 0.35 * roi_diag)

    vec = np.array([lx2 - lx1, ly2 - ly1], dtype=np.float32)
    length = float(np.linalg.norm(vec))
    if length < 1.0:
        return -1e9, {}

    vec_unit = vec / length
    axis_down = safe_unit(prep.axis_down)

    # 1) 位置项
    mid = np.array([(lx1 + lx2) / 2.0, (ly1 + ly2) / 2.0], dtype=np.float32)
    dist_to_coarse = float(np.linalg.norm(mid - prep.coarse_center_roi))
    s_mid = 1.0 - min(dist_to_coarse / close_ref_px, 1.0)

    p1 = np.array([lx1, ly1], dtype=np.float32)
    p2 = np.array([lx2, ly2], dtype=np.float32)
    p_up = p1 if ly1 <= ly2 else p2
    dist_up_search = float(np.linalg.norm(p_up - prep.search_point_roi))
    s_up = 1.0 - min(dist_up_search / close_ref_px, 1.0)

    top_y = min(ly1, ly2)
    s_top = 1.0 - min(top_y / max(1.0, roi_h), 1.0)
    s_pos = 0.45 * s_mid + 0.35 * s_up + 0.20 * s_top

    # 2) 几何项
    s_align = abs(float(np.dot(vec_unit, axis_down)))
    s_len = min(length / max(10.0, 0.35 * roi_diag), 1.0)
    s_geom = 0.70 * s_align + 0.30 * s_len

    # 3) 连接项
    s_conn = line_connection_score(
        line,
        coarse_center_roi=prep.coarse_center_roi,
        search_point_roi=prep.search_point_roi,
        roi_shape=prep.roi_color.shape[:2],
    )

    # 4) 颜色项
    s_color = line_color_score(prep.roi_color, line)

    # 5) 深度项
    s_depth = line_depth_score(
        prep.roi_depth_m,
        line,
        ref_depth_m=prep.center_depth_m,
        gate_mm=p["depth_gate_mm"],
    )

    score = (
        p["w_pos"] * s_pos
        + p["w_geom"] * s_geom
        + p["w_conn"] * s_conn
        + p["w_color"] * s_color
        + p["w_depth"] * s_depth
    )

    parts = {
        "s_pos": s_pos,
        "s_geom": s_geom,
        "s_conn": s_conn,
        "s_color": s_color,
        "s_depth": s_depth,
        "length": length,
        "score": score,
    }
    return score, parts


def step6_hough_and_pick(binary_after_gate: np.ndarray, prep: PreparedROI, p: Dict[str, Any]):
    lines = cv2.HoughLinesP(
        binary_after_gate,
        1,
        np.pi / 180,
        threshold=max(1, p["hough_threshold"]),
        minLineLength=max(1, p["hough_min_line_length"]),
        maxLineGap=max(0, p["hough_max_line_gap"]),
    )

    best_line = None
    best_score = -1e9
    best_parts = None

    if lines is not None:
        for line in lines[:, 0, :]:
            line = tuple(map(int, line.tolist()))
            score, parts = score_line(line, prep, p)
            if score > best_score:
                best_score = score
                best_line = line
                best_parts = parts

    candidate_cut_point = None
    if best_line is not None:
        lx1, ly1, lx2, ly2 = best_line
        if p["cut_mode"] == "midpoint":
            px = int((lx1 + lx2) / 2)
            py = int((ly1 + ly2) / 2)
        elif p["cut_mode"] == "upper_endpoint":
            if ly1 <= ly2:
                px, py = lx1, ly1
            else:
                px, py = lx2, ly2
        elif p["cut_mode"] == "outer_endpoint":
            p1 = np.array([lx1, ly1], dtype=np.float32)
            p2 = np.array([lx2, ly2], dtype=np.float32)
            if np.linalg.norm(p1 - prep.search_point_roi) <= np.linalg.norm(p2 - prep.search_point_roi):
                px, py = lx1, ly1
            else:
                px, py = lx2, ly2
        else:
            px = int((lx1 + lx2) / 2)
            py = int((ly1 + ly2) / 2)
        candidate_cut_point = (int(px), int(py))

    return lines, best_line, candidate_cut_point, best_parts


# ---------------------------
# 可视化面板
# ---------------------------
def draw_step1(gray: np.ndarray, gray_eq: np.ndarray) -> np.ndarray:
    panel = np.hstack([
        # put_title(to_bgr(gray), "Step1 左: 原始灰度"),
        # put_title(to_bgr(gray_eq), "Step1 右: CLAHE局部对比增强后"),
        put_title(to_bgr(gray), "Step1 Left: Gray"),
        put_title(to_bgr(gray_eq), "Step1 Right: CLAHE"),
    ])
    return panel


def draw_step2(gray_eq: np.ndarray, blackhat: np.ndarray) -> np.ndarray:
    panel = np.hstack([
        # put_title(to_bgr(gray_eq), "Step2 左: GrayEq"),
        # put_title(to_bgr(blackhat), "Step2 右: BlackHat黑帽结果"),
        put_title(to_bgr(gray_eq), "Step2 Left: GrayEq"),
        put_title(to_bgr(blackhat), "Step2 Right: BlackHat"),
    ])
    return panel


def draw_step3(blur: np.ndarray, binary_raw: np.ndarray) -> np.ndarray:
    panel = np.hstack([
        # put_title(to_bgr(blur), "Step3 左: Blur平滑后"),
        # put_title(to_bgr(binary_raw), "Step3 右: Threshold二值图"),
        put_title(to_bgr(blur), "Step3 左: Blur平滑后"),
        put_title(to_bgr(binary_raw), "Step3 右: Threshold二值图"),
    ])
    return panel


def draw_step4(binary_morph: np.ndarray, binary_gate: np.ndarray, depth_vis: np.ndarray) -> np.ndarray:
    left = np.hstack([
        # put_title(to_bgr(binary_morph), "Step4 左: Morph开闭运算后"),
        # put_title(to_bgr(binary_gate), "Step4 中: 叠加深度门限后"),
        put_title(to_bgr(binary_morph), "Step4 Left: Morph"),
        put_title(to_bgr(binary_gate), "Step4 Mid: AfterDepthGate"),

    ])
    # right = put_title(depth_vis, "Step4 右: ROI Depth深度伪彩色")
    right = put_title(depth_vis, "Step4 Right: ROI Depth")
    target_h = left.shape[0]
    if right.shape[0] != target_h:
        right = cv2.resize(right, (int(right.shape[1] * target_h / right.shape[0]), target_h))
    return np.hstack([left, right])


def draw_step5(roi_color: np.ndarray, lines) -> np.ndarray:
    vis = roi_color.copy()
    if lines is not None:
        for line in lines[:, 0, :]:
            lx1, ly1, lx2, ly2 = map(int, line.tolist())
            cv2.line(vis, (lx1, ly1), (lx2, ly2), (0, 255, 0), 1)
    # return put_title(vis, "Step5: Hough候选线段（绿色）")
    return put_title(vis, "Step5: Hough Candidates (Green)")


def draw_step6(roi_color: np.ndarray, best_line, candidate_cut_point, best_parts, prep: PreparedROI, p: Dict[str, Any]) -> np.ndarray:
    vis = roi_color.copy()

    sp = tuple(np.round(prep.search_point_roi).astype(int))
    cc = tuple(np.round(prep.coarse_center_roi).astype(int))
    cv2.circle(vis, sp, 4, (255, 0, 255), -1)
    cv2.circle(vis, cc, 4, (0, 255, 255), -1)

    if best_line is not None:
        lx1, ly1, lx2, ly2 = best_line
        cv2.line(vis, (lx1, ly1), (lx2, ly2), (0, 0, 255), 2)
    if candidate_cut_point is not None:
        cv2.circle(vis, candidate_cut_point, 5, (255, 255, 255), -1)

    # lines = ["Step6: 最优线段(红) + 候选切点(白)"]
    lines = ["Step6: Best line (red) + candidate cut point (white)"]
    if best_parts is not None:
        lines.extend([
            f"score={best_parts['score']:.3f}",
            f"pos={best_parts['s_pos']:.3f}  geom={best_parts['s_geom']:.3f}",
            f"conn={best_parts['s_conn']:.3f} color={best_parts['s_color']:.3f} depth={best_parts['s_depth']:.3f}",
            f"w: pos={p['w_pos']:.2f} geom={p['w_geom']:.2f} conn={p['w_conn']:.2f} color={p['w_color']:.2f} depth={p['w_depth']:.2f}",
            f"cut_mode={p['cut_mode']}",
        ])

    y = 24
    for t in lines:
        cv2.putText(vis, t, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        y += 24
    return vis


def save_all_panels(step0, step1, step2, step3, step4, step5, step6):
    os.makedirs(SNAPSHOT_DIR, exist_ok=True)
    cv2.imwrite(os.path.join(SNAPSHOT_DIR, "step0_input.jpg"), step0)
    cv2.imwrite(os.path.join(SNAPSHOT_DIR, "step1_gray_clahe.jpg"), step1)
    cv2.imwrite(os.path.join(SNAPSHOT_DIR, "step2_blackhat.jpg"), step2)
    cv2.imwrite(os.path.join(SNAPSHOT_DIR, "step3_threshold.jpg"), step3)
    cv2.imwrite(os.path.join(SNAPSHOT_DIR, "step4_morph_depth.jpg"), step4)
    cv2.imwrite(os.path.join(SNAPSHOT_DIR, "step5_hough_candidates.jpg"), step5)
    cv2.imwrite(os.path.join(SNAPSHOT_DIR, "step6_best_line_result.jpg"), step6)
    print(f"已保存所有步骤图到：{SNAPSHOT_DIR}")


def main():
    prep = load_prepared_roi(NPZ_PATH)
    create_trackbars()

    cv2.namedWindow(HELP_WIN, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(HELP_WIN, 980, 760)
    cv2.namedWindow("Step0_Input", cv2.WINDOW_NORMAL)
    cv2.namedWindow("Step1_Gray_CLAHE", cv2.WINDOW_NORMAL)
    cv2.namedWindow("Step2_BlackHat", cv2.WINDOW_NORMAL)
    cv2.namedWindow("Step3_Threshold", cv2.WINDOW_NORMAL)
    cv2.namedWindow("Step4_Morph_DepthGate", cv2.WINDOW_NORMAL)
    cv2.namedWindow("Step5_Hough_Candidates", cv2.WINDOW_NORMAL)
    cv2.namedWindow("Step6_Best_Result", cv2.WINDOW_NORMAL)

    last_signature = None
    last_panels = None

    while True:
        p = get_params()
        signature = tuple(sorted(p.items()))

        if signature != last_signature or last_panels is None:
            # Step0
            step0 = build_step0_input(prep)

            # Step1
            gray, gray_eq = step1_gray_clahe(prep.roi_color, p["clahe_clip_limit"], p["clahe_grid_size"])
            panel1 = draw_step1(gray, gray_eq)

            # Step2
            blackhat = step2_blackhat(gray_eq, p["blackhat_kernel_size"])
            panel2 = draw_step2(gray_eq, blackhat)

            # Step3
            blur, binary_raw = step3_threshold(blackhat, p["blur_kernel_size"], p["threshold_mode"], p["manual_thresh"])
            panel3 = draw_step3(blur, binary_raw)

            # Step4
            binary_morph = step4_morph(binary_raw, p["morph_kernel_size"] , p["open_iter"], p["close_iter"])
            binary_gate = step5_depth_gate(binary_morph, prep.roi_depth_m, prep.center_depth_m, p["use_depth_gate"], p["depth_gate_mm"])
            depth_vis = depth_to_colormap(prep.roi_depth_m)
            if depth_vis.shape[:2] != prep.roi_color.shape[:2]:
                depth_vis = cv2.resize(depth_vis, (prep.roi_color.shape[1], prep.roi_color.shape[0]))
            panel4 = draw_step4(binary_morph, binary_gate, depth_vis)

            # Step5 & Step6
            lines, best_line, candidate_cut_point, best_parts = step6_hough_and_pick(binary_gate, prep, p)
            panel5 = draw_step5(prep.roi_color, lines)
            panel6 = draw_step6(prep.roi_color, best_line, candidate_cut_point, best_parts, prep, p)
            help_panel = build_help_panel(p)

            last_panels = (step0, panel1, panel2, panel3, panel4, panel5, panel6, help_panel)
            last_signature = signature

        step0, panel1, panel2, panel3, panel4, panel5, panel6, help_panel = last_panels

        cv2.imshow(HELP_WIN, resize_keep(help_panel, 980, 760))
        cv2.imshow("Step0_Input", resize_keep(step0))
        cv2.imshow("Step1_Gray_CLAHE", resize_keep(panel1))
        cv2.imshow("Step2_BlackHat", resize_keep(panel2))
        cv2.imshow("Step3_Threshold", resize_keep(panel3))
        cv2.imshow("Step4_Morph_DepthGate", resize_keep(panel4, 1300, 780))
        cv2.imshow("Step5_Hough_Candidates", resize_keep(panel5))
        cv2.imshow("Step6_Best_Result", resize_keep(panel6))

        key = cv2.waitKey(30) & 0xFF
        if key in (27, ord('q')):
            break
        elif key == ord('s'):
            save_all_panels(step0, panel1, panel2, panel3, panel4, panel5, panel6)

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
