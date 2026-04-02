import os
import math
from dataclasses import dataclass
from typing import Optional, Tuple, Dict, Any

import cv2
import numpy as np

# ============================================================
# 你只需要先改这里：把 npz 绝对路径换成你想调的那一个文件
# ============================================================
NPZ_PATH = r"D:\YOLO_Projects\grape_dataset\grape.v1i.yolov8\grape_pick_roi_project_cn_tuner_merged_from_yours\grape_pick_roi_project_cn\outputs\offline\001_Conical_shape_black13_jpg.rf.cc70d17dcccb77c22cfac29f2a05ee19_04_tuning_pack.npz"

# 保存调试截图的目录（默认存在于脚本同目录下）
SNAPSHOT_DIR = "stem_debug_snapshots"

# 控制窗口名字
CTRL_WIN = "Controls"


# ============================================================
# 数据结构：统一管理 roi 输入
# ============================================================
@dataclass
class PreparedROI:
    roi_color: np.ndarray
    roi_depth_m: Optional[np.ndarray]
    axis_down: np.ndarray          # 搜索轴方向（单位向量，向下/向主体内部）
    coarse_center_roi: np.ndarray  # 粗中心，在 ROI 内坐标
    search_point_roi: np.ndarray   # 搜索点 q*，在 ROI 内坐标
    center_depth_m: Optional[float]
    roi_xyxy: Optional[Tuple[int, int, int, int]] = None


# ============================================================
# 工具函数
# ============================================================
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


def resize_keep(img: np.ndarray, max_w: int = 900, max_h: int = 700) -> np.ndarray:
    h, w = img.shape[:2]
    scale = min(max_w / max(1, w), max_h / max(1, h), 1.0)
    if scale >= 0.999:
        return img
    return cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)


def put_title(img: np.ndarray, title: str) -> np.ndarray:
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 32), (20, 20, 20), -1)
    cv2.putText(out, title, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    return out


def to_bgr(gray: np.ndarray) -> np.ndarray:
    if gray.ndim == 2:
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    return gray.copy()


def depth_to_colormap(depth_roi_m: Optional[np.ndarray]) -> np.ndarray:
    """把深度图转成伪彩色，方便看深度结构。没有深度就返回黑图。"""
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

    # 画搜索点、粗中心、搜索轴
    p_search = tuple(np.round(prep.search_point_roi).astype(int))
    p_coarse = tuple(np.round(prep.coarse_center_roi).astype(int))
    cv2.circle(rgb, p_search, 4, (255, 0, 255), -1)
    cv2.circle(rgb, p_coarse, 4, (0, 255, 255), -1)
    cv2.line(rgb, p_search, p_coarse, (255, 255, 0), 2)
    cv2.putText(rgb, "search point", (p_search[0] + 6, p_search[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 0, 255), 1)
    cv2.putText(rgb, "coarse center", (p_coarse[0] + 6, p_coarse[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)

    panel = np.hstack([put_title(rgb, "Step0 ROI RGB"), put_title(depth, "Step0 ROI Depth")])
    return panel


# ============================================================
# 参数读取：所有滑块都集中在 Controls 窗口里
# ============================================================
def create_trackbars():
    cv2.namedWindow(CTRL_WIN, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(CTRL_WIN, 520, 900)

    # Step1: CLAHE
    cv2.createTrackbar("clahe_clip_x10", CTRL_WIN, 20, 100, nothing)   # /10
    cv2.createTrackbar("clahe_grid", CTRL_WIN, 8, 32, nothing)

    # Step2: BlackHat
    cv2.createTrackbar("blackhat_k", CTRL_WIN, 9, 41, nothing)

    # Step3: Blur + Threshold
    cv2.createTrackbar("blur_k", CTRL_WIN, 5, 31, nothing)
    cv2.createTrackbar("threshold_mode 0otsu1manual", CTRL_WIN, 0, 1, nothing)
    cv2.createTrackbar("manual_thresh", CTRL_WIN, 80, 255, nothing)

    # Step4: Morph
    cv2.createTrackbar("morph_k", CTRL_WIN, 3, 21, nothing)
    cv2.createTrackbar("open_iter", CTRL_WIN, 1, 5, nothing)
    cv2.createTrackbar("close_iter", CTRL_WIN, 1, 5, nothing)

    # Step5: Depth gate
    cv2.createTrackbar("use_depth_gate 0/1", CTRL_WIN, 1, 1, nothing)
    cv2.createTrackbar("depth_gate_mm", CTRL_WIN, 80, 300, nothing)

    # Step6: Hough + scoring
    cv2.createTrackbar("hough_th", CTRL_WIN, 18, 100, nothing)
    cv2.createTrackbar("min_line_len", CTRL_WIN, 12, 200, nothing)
    cv2.createTrackbar("max_line_gap", CTRL_WIN, 8, 100, nothing)

    cv2.createTrackbar("w_align", CTRL_WIN, 45, 100, nothing)   # /100
    cv2.createTrackbar("w_close", CTRL_WIN, 30, 100, nothing)   # /100
    cv2.createTrackbar("w_top", CTRL_WIN, 15, 100, nothing)     # /100
    cv2.createTrackbar("w_len", CTRL_WIN, 10, 100, nothing)     # /100
    cv2.createTrackbar("close_ref_x100", CTRL_WIN, 35, 200, nothing)  # /100
    cv2.createTrackbar("cut_mode 0mid1up2out", CTRL_WIN, 1, 2, nothing)


def get_params() -> Dict[str, Any]:
    p = {}
    p["clahe_clip_limit"] = cv2.getTrackbarPos("clahe_clip_x10", CTRL_WIN) / 10.0
    p["clahe_grid_size"] = max(1, cv2.getTrackbarPos("clahe_grid", CTRL_WIN))
    p["blackhat_kernel_size"] = make_odd(cv2.getTrackbarPos("blackhat_k", CTRL_WIN), 3)
    p["blur_kernel_size"] = make_odd(cv2.getTrackbarPos("blur_k", CTRL_WIN), 3)
    p["threshold_mode"] = cv2.getTrackbarPos("threshold_mode 0otsu1manual", CTRL_WIN)
    p["manual_thresh"] = cv2.getTrackbarPos("manual_thresh", CTRL_WIN)
    p["morph_kernel_size"] = make_odd(cv2.getTrackbarPos("morph_k", CTRL_WIN), 1)
    p["open_iter"] = max(0, cv2.getTrackbarPos("open_iter", CTRL_WIN))
    p["close_iter"] = max(0, cv2.getTrackbarPos("close_iter", CTRL_WIN))
    p["use_depth_gate"] = bool(cv2.getTrackbarPos("use_depth_gate 0/1", CTRL_WIN))
    p["depth_gate_mm"] = float(cv2.getTrackbarPos("depth_gate_mm", CTRL_WIN))
    p["hough_threshold"] = max(1, cv2.getTrackbarPos("hough_th", CTRL_WIN))
    p["hough_min_line_length"] = max(1, cv2.getTrackbarPos("min_line_len", CTRL_WIN))
    p["hough_max_line_gap"] = max(0, cv2.getTrackbarPos("max_line_gap", CTRL_WIN))
    p["w_align"] = cv2.getTrackbarPos("w_align", CTRL_WIN) / 100.0
    p["w_close"] = cv2.getTrackbarPos("w_close", CTRL_WIN) / 100.0
    p["w_top"] = cv2.getTrackbarPos("w_top", CTRL_WIN) / 100.0
    p["w_len"] = cv2.getTrackbarPos("w_len", CTRL_WIN) / 100.0
    p["close_ref_ratio"] = cv2.getTrackbarPos("close_ref_x100", CTRL_WIN) / 100.0
    cm = cv2.getTrackbarPos("cut_mode 0mid1up2out", CTRL_WIN)
    p["cut_mode"] = {0: "midpoint", 1: "upper_endpoint", 2: "outer_endpoint"}.get(cm, "upper_endpoint")
    return p


# ============================================================
# 每一步的算法实现
# ============================================================
def step1_gray_clahe(roi_color: np.ndarray, clahe_clip_limit: float, clahe_grid_size: int):
    """
    Step1：灰度 + CLAHE

    作用：
    1. 先把彩色图变成灰度图，只保留亮暗信息。
    2. 用 CLAHE 做局部对比度增强，让暗细结构（可能的果梗）更明显。

    参数：
    - clahe_clip_limit：越大，局部对比增强越强，暗细结构更明显，但噪声也会更明显。
    - clahe_grid_size：局部增强块的大小。越小越局部，越大越平滑。
    """
    gray = cv2.cvtColor(roi_color, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=clahe_clip_limit, tileGridSize=(clahe_grid_size, clahe_grid_size))
    gray_eq = clahe.apply(gray)
    return gray, gray_eq


def step2_blackhat(gray_eq: np.ndarray, blackhat_kernel_size: int):
    """
    Step2：黑帽变换

    公式：
        BlackHat(I) = Closing(I) - I

    含义：
    - Closing(I) 会把图里的小黑缝、小暗线先“填平”。
    - 再减去原图，就能把那些原本比周围更暗、而且比较细的结构突出出来。

    为什么对果梗有用：
    - 果梗常常比周围葡萄表面更细、更暗，所以黑帽有机会把它拉出来。

    参数：
    - blackhat_kernel_size：核越大，看的暗结构尺度越大；
      太大容易把阴影、果粒缝也一并突出；太小则可能提不出果梗。
    """
    k = make_odd(blackhat_kernel_size, 3)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    blackhat = cv2.morphologyEx(gray_eq, cv2.MORPH_BLACKHAT, kernel)
    return blackhat


def step3_blur_threshold(blackhat: np.ndarray, blur_kernel_size: int, threshold_mode: int, manual_thresh: int):
    """
    Step3：平滑 + 二值化

    作用：
    1. 先做高斯平滑，减少椒盐噪声和局部小波动。
    2. 再二值化，把“可能是果梗的亮细结构”变成白色前景。

    两种阈值模式：
    - Otsu：自动找阈值，适合先快速看效果。
    - Manual：手动阈值，更适合你精细调试。

    参数：
    - blur_kernel_size：越大越平滑，但细线也更容易被抹掉。
    - manual_thresh：手动阈值。调大 => 更严格，只留更亮结构；调小 => 更宽松，噪声更多。
    """
    k = make_odd(blur_kernel_size, 3)
    blur = cv2.GaussianBlur(blackhat, (k, k), 0)

    if threshold_mode == 0:
        _, binary = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        thr_text = "Otsu"
    else:
        _, binary = cv2.threshold(blur, int(manual_thresh), 255, cv2.THRESH_BINARY)
        thr_text = f"Manual={manual_thresh}"

    return blur, binary, thr_text


def step4_morph(binary: np.ndarray, morph_kernel_size: int, open_iter: int, close_iter: int):
    """
    Step4：形态学开闭运算

    作用：
    - 开运算：去掉小白噪声。
    - 闭运算：把断裂的小线条尽量连起来。

    参数：
    - morph_kernel_size：核越大，去噪和连接越强，但细果梗也可能被破坏。
    - open_iter：开运算次数，越大越容易去掉小噪声。
    - close_iter：闭运算次数，越大越容易连通断裂线段。
    """
    k = make_odd(morph_kernel_size, 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    out = binary.copy()
    if open_iter > 0:
        out = cv2.morphologyEx(out, cv2.MORPH_OPEN, kernel, iterations=open_iter)
    if close_iter > 0:
        out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, kernel, iterations=close_iter)
    return out


def step5_depth_gate(binary: np.ndarray, roi_depth_m: Optional[np.ndarray], center_depth_m: Optional[float], use_depth_gate: bool, depth_gate_mm: float):
    """
    Step5：深度门限（当前图片没深度时会自动跳过）

    作用：
    只保留“和当前果穗中心深度接近”的区域，去掉明显更远或更近的干扰结构。

    深度门限区间：
        [center_depth_m - gate, center_depth_m + gate]
    其中 gate = depth_gate_mm / 1000

    参数：
    - use_depth_gate：是否启用深度门限
    - depth_gate_mm：允许的深度误差范围。大 => 更宽松；小 => 更严格。
    """
    if (not use_depth_gate) or roi_depth_m is None or center_depth_m is None:
        return binary.copy(), "Depth gate skipped"

    low = center_depth_m - depth_gate_mm / 1000.0
    high = center_depth_m + depth_gate_mm / 1000.0
    depth_mask = np.isfinite(roi_depth_m) & (roi_depth_m > low) & (roi_depth_m < high)
    out = binary.copy()
    out[~depth_mask] = 0
    return out, f"depth in [{low:.3f}, {high:.3f}] m"


def score_line(
    line: Tuple[int, int, int, int],
    axis_down: np.ndarray,
    coarse_center_roi: np.ndarray,
    search_point_roi: np.ndarray,
    roi_shape: Tuple[int, int],
    w_align: float,
    w_close: float,
    w_top: float,
    w_len: float,
    close_ref_ratio: float,
) -> Tuple[float, Dict[str, float]]:
    """
    对 ROI 中的一条候选线段打分。

    当前评分由 4 项组成：

    1) 方向一致项 s_align
       s_align = | line_unit · axis_down |
       线段方向和搜索轴越一致越好。

    2) 靠近粗中心项 s_close
       线段中点越靠近粗中心，分数越高。

    3) 靠上项 s_top
       果梗一般更偏上，所以越靠 ROI 上方越好。

    4) 长度项 s_len
       过短的线段通常不稳定，所以适当奖励更长的线。
    """
    lx1, ly1, lx2, ly2 = map(int, line)
    roi_h, roi_w = roi_shape[:2]
    roi_diag = float(np.hypot(roi_w, roi_h))
    close_ref_px = max(8.0, close_ref_ratio * roi_diag)

    vec = np.array([lx2 - lx1, ly2 - ly1], dtype=np.float32)
    length = float(np.linalg.norm(vec))
    if length < 1.0:
        return -1e9, {}

    vec_unit = vec / length
    axis_down = safe_unit(axis_down)

    s_align = abs(float(np.dot(vec_unit, axis_down)))

    mid = np.array([(lx1 + lx2) / 2.0, (ly1 + ly2) / 2.0], dtype=np.float32)
    dist_to_coarse = float(np.linalg.norm(mid - coarse_center_roi))
    s_close = 1.0 - min(dist_to_coarse / close_ref_px, 1.0)

    top_y = min(ly1, ly2)
    s_top = 1.0 - min(top_y / max(1.0, roi_h), 1.0)

    s_len = min(length / max(10.0, 0.35 * roi_diag), 1.0)

    score = (
        w_align * s_align
        + w_close * s_close
        + w_top * s_top
        + w_len * s_len
    )

    parts = {
        "s_align": s_align,
        "s_close": s_close,
        "s_top": s_top,
        "s_len": s_len,
        "length": length,
        "score": score,
    }
    return score, parts


def step6_hough_and_pick(
    binary_after_gate: np.ndarray,
    prep: PreparedROI,
    hough_threshold: int,
    hough_min_line_length: int,
    hough_max_line_gap: int,
    w_align: float,
    w_close: float,
    w_top: float,
    w_len: float,
    close_ref_ratio: float,
    cut_mode: str,
):
    """
    Step6：Hough 找线 + 线段评分 + 候选点选择

    这一步是真正把“二值细结构”变成“候选果梗线”。

    流程：
    1. HoughLinesP 在二值图里找所有可能的线段。
    2. 每条线段按方向、靠近粗中心、靠上、长度打分。
    3. 选总分最高的线段作为 best_line。
    4. 再从这条线段上取一个候选切点：
       - midpoint：中点
       - upper_endpoint：更靠上的端点
       - outer_endpoint：更靠搜索点的端点
    """
    lines = cv2.HoughLinesP(
        binary_after_gate,
        1,
        np.pi / 180,
        threshold=max(1, hough_threshold),
        minLineLength=max(1, hough_min_line_length),
        maxLineGap=max(0, hough_max_line_gap),
    )

    best_line = None
    best_score = -1e9
    best_parts = None

    if lines is not None:
        for line in lines[:, 0, :]:
            line = tuple(map(int, line.tolist()))
            score, parts = score_line(
                line,
                axis_down=prep.axis_down,
                coarse_center_roi=prep.coarse_center_roi,
                search_point_roi=prep.search_point_roi,
                roi_shape=prep.roi_color.shape[:2],
                w_align=w_align,
                w_close=w_close,
                w_top=w_top,
                w_len=w_len,
                close_ref_ratio=close_ref_ratio,
            )
            if score > best_score:
                best_score = score
                best_line = line
                best_parts = parts

    candidate_cut_point = None
    if best_line is not None:
        lx1, ly1, lx2, ly2 = best_line

        if cut_mode == "midpoint":
            px = int((lx1 + lx2) / 2)
            py = int((ly1 + ly2) / 2)
        elif cut_mode == "upper_endpoint":
            if ly1 <= ly2:
                px, py = lx1, ly1
            else:
                px, py = lx2, ly2
        elif cut_mode == "outer_endpoint":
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


# ============================================================
# 可视化
# ============================================================
def draw_all_lines(binary_img: np.ndarray, lines) -> np.ndarray:
    vis = to_bgr(binary_img)
    if lines is not None:
        for line in lines[:, 0, :]:
            x1, y1, x2, y2 = map(int, line.tolist())
            cv2.line(vis, (x1, y1), (x2, y2), (80, 180, 255), 1)
    return vis


def draw_best_result(prep: PreparedROI, binary_img: np.ndarray, best_line, candidate_cut_point, best_parts: Optional[Dict[str, float]]) -> np.ndarray:
    vis = prep.roi_color.copy()
    p_search = tuple(np.round(prep.search_point_roi).astype(int))
    p_coarse = tuple(np.round(prep.coarse_center_roi).astype(int))
    cv2.circle(vis, p_search, 4, (255, 0, 255), -1)
    cv2.circle(vis, p_coarse, 4, (0, 255, 255), -1)
    cv2.line(vis, p_search, p_coarse, (255, 255, 0), 2)

    overlay = to_bgr(binary_img)
    overlay = cv2.addWeighted(vis, 0.75, overlay, 0.35, 0)

    if best_line is not None:
        x1, y1, x2, y2 = best_line
        cv2.line(overlay, (x1, y1), (x2, y2), (0, 0, 255), 2)
    if candidate_cut_point is not None:
        cv2.circle(overlay, tuple(map(int, candidate_cut_point)), 5, (255, 255, 255), -1)
        cv2.circle(overlay, tuple(map(int, candidate_cut_point)), 8, (0, 0, 255), 2)

    y = 22
    if best_parts is not None:
        texts = [
            f"score={best_parts['score']:.3f}",
            f"align={best_parts['s_align']:.3f}",
            f"close={best_parts['s_close']:.3f}",
            f"top={best_parts['s_top']:.3f}",
            f"len={best_parts['s_len']:.3f}",
        ]
        for t in texts:
            cv2.putText(overlay, t, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
            y += 24

    return overlay


def stack2(a: np.ndarray, b: np.ndarray, title_a: str, title_b: str) -> np.ndarray:
    h = max(a.shape[0], b.shape[0])
    def pad(img):
        if img.shape[0] == h:
            return img
        top = 0
        bottom = h - img.shape[0]
        return cv2.copyMakeBorder(img, top, bottom, 0, 0, cv2.BORDER_CONSTANT, value=(0,0,0))
    a2 = pad(put_title(a, title_a))
    b2 = pad(put_title(b, title_b))
    return np.hstack([a2, b2])


def save_snapshot(base_name: str, imgs: Dict[str, np.ndarray]):
    os.makedirs(SNAPSHOT_DIR, exist_ok=True)
    for k, img in imgs.items():
        cv2.imwrite(os.path.join(SNAPSHOT_DIR, f"{base_name}_{k}.jpg"), img)


# ============================================================
# 主循环
# ============================================================
def main():
    prep = load_prepared_roi(NPZ_PATH)
    create_trackbars()

    cv2.namedWindow("Step0_Input", cv2.WINDOW_NORMAL)
    cv2.namedWindow("Step1_Gray_CLAHE", cv2.WINDOW_NORMAL)
    cv2.namedWindow("Step2_BlackHat", cv2.WINDOW_NORMAL)
    cv2.namedWindow("Step3_Threshold", cv2.WINDOW_NORMAL)
    cv2.namedWindow("Step4_Morph_DepthGate", cv2.WINDOW_NORMAL)
    cv2.namedWindow("Step5_Hough_Result", cv2.WINDOW_NORMAL)

    base_name = os.path.splitext(os.path.basename(NPZ_PATH))[0]

    while True:
        p = get_params()

        # Step0
        step0 = build_step0_input(prep)

        # Step1
        gray, gray_eq = step1_gray_clahe(
            prep.roi_color,
            clahe_clip_limit=p["clahe_clip_limit"],
            clahe_grid_size=p["clahe_grid_size"],
        )
        step1 = stack2(to_bgr(gray), to_bgr(gray_eq), "Step1 Gray", "Step1 CLAHE")

        # Step2
        blackhat = step2_blackhat(gray_eq, p["blackhat_kernel_size"])
        step2 = stack2(to_bgr(gray_eq), to_bgr(blackhat), "Step2 GrayEq", "Step2 BlackHat")

        # Step3
        blur, binary_raw, thr_text = step3_blur_threshold(
            blackhat,
            p["blur_kernel_size"],
            p["threshold_mode"],
            p["manual_thresh"],
        )
        step3 = stack2(to_bgr(blur), to_bgr(binary_raw), "Step3 Blur", f"Step3 Binary ({thr_text})")

        # Step4
        binary_morph = step4_morph(binary_raw, p["morph_kernel_size"], p["open_iter"], p["close_iter"])
        binary_gate, depth_text = step5_depth_gate(
            binary_morph,
            prep.roi_depth_m,
            prep.center_depth_m,
            p["use_depth_gate"],
            p["depth_gate_mm"],
        )
        depth_vis = depth_to_colormap(prep.roi_depth_m)
        if depth_vis.shape[:2] != prep.roi_color.shape[:2]:
            depth_vis = cv2.resize(depth_vis, (prep.roi_color.shape[1], prep.roi_color.shape[0]))
        depth_vis = put_title(depth_vis, f"Depth {depth_text}")
        morph_vis = put_title(to_bgr(binary_gate), "Step4 Morph + DepthGate")
        h = max(depth_vis.shape[0], morph_vis.shape[0])
        step4 = np.hstack([
            cv2.copyMakeBorder(morph_vis, 0, h - morph_vis.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(0,0,0)),
            cv2.copyMakeBorder(depth_vis, 0, h - depth_vis.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(0,0,0)),
        ])

        # Step5
        lines, best_line, candidate_cut_point, best_parts = step6_hough_and_pick(
            binary_gate,
            prep,
            hough_threshold=p["hough_threshold"],
            hough_min_line_length=p["hough_min_line_length"],
            hough_max_line_gap=p["hough_max_line_gap"],
            w_align=p["w_align"],
            w_close=p["w_close"],
            w_top=p["w_top"],
            w_len=p["w_len"],
            close_ref_ratio=p["close_ref_ratio"],
            cut_mode=p["cut_mode"],
        )
        all_lines_vis = draw_all_lines(binary_gate, lines)
        best_vis = draw_best_result(prep, binary_gate, best_line, candidate_cut_point, best_parts)
        step5 = stack2(all_lines_vis, best_vis, "Step5 All Hough Lines", f"Step5 Best Line / cut={p['cut_mode']}")

        cv2.imshow("Step0_Input", resize_keep(step0))
        cv2.imshow("Step1_Gray_CLAHE", resize_keep(step1))
        cv2.imshow("Step2_BlackHat", resize_keep(step2))
        cv2.imshow("Step3_Threshold", resize_keep(step3))
        cv2.imshow("Step4_Morph_DepthGate", resize_keep(step4))
        cv2.imshow("Step5_Hough_Result", resize_keep(step5))

        key = cv2.waitKey(30) & 0xFF
        if key in (27, ord('q')):
            break
        elif key == ord('s'):
            save_snapshot(base_name, {
                "step0_input": step0,
                "step1_gray_clahe": step1,
                "step2_blackhat": step2,
                "step3_threshold": step3,
                "step4_morph_depth": step4,
                "step5_hough_result": step5,
            })
            print(f"已保存当前参数结果到：{SNAPSHOT_DIR}")

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
