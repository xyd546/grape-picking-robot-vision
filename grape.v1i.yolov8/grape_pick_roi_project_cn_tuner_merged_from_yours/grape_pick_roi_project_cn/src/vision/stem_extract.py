from __future__ import annotations
"""
ROI 内的第一版轻量果梗提取。

这不是最终版果梗识别网络，
而是一个很重要的 baseline：
先看看“把搜索范围缩小到 ROI 以后，果梗是不是明显更好找了”。

当前做法比较轻：
1. 取果梗粗 ROI
2. 做灰度增强
3. 用黑帽突出细暗结构
4. 二值化
5. （可选）叠加深度门限
6. HoughLinesP 找线
7. 选一条最像果梗的线

这次保留两类能力：
A. 主流程正常输出第 3 张调试图
B. 额外导出第 4 张“调参输入图”和 .npz sidecar 数据，
   方便新的滑块调参脚本直接复用，不需要每次重新跑整个离线流程。
"""

from dataclasses import dataclass
from typing import Dict, Any, Optional, Tuple
import cv2
import numpy as np
from .mask_geometry import GrapeGeometry


@dataclass
class StemTuningParams:
    """
    ROI 内精定位的可调参数。

    说明：
    - 这些参数既供主流程默认调用，也供滑块调参脚本实时修改
    - 这样你后面调参时，不需要来回改代码再重新跑整个工程
    """
    use_depth_gate: bool = True
    depth_gate_mm: float = 80.0

    clahe_clip_limit: float = 2.0
    clahe_grid_size: int = 8
    blackhat_kernel_size: int = 9
    blur_kernel_size: int = 5
    morph_kernel_size: int = 3

    hough_threshold: int = 18
    hough_min_line_length: int = 12
    hough_max_line_gap: int = 8

    score_w_align: float = 0.45
    score_w_close: float = 0.30
    score_w_top: float = 0.15
    score_w_len: float = 0.10
    close_ref_ratio: float = 0.35

    cut_point_mode: str = "upper_endpoint"


def _ensure_odd(k: int, min_val: int = 1) -> int:
    """把卷积核/形态学核修正为合法奇数。"""
    k = max(min_val, int(k))
    if k % 2 == 0:
        k += 1
    return k


def depth_to_colormap(depth_roi_m: Optional[np.ndarray]) -> Optional[np.ndarray]:
    """
    把深度 ROI 转成伪彩色图，方便你肉眼查看。
    """
    if depth_roi_m is None or depth_roi_m.size == 0:
        return None

    vis = depth_roi_m.copy()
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


def _apply_depth_gate(
    binary_img: np.ndarray,
    depth_roi_m: Optional[np.ndarray],
    center_depth_m: Optional[float],
    gate_mm: float,
) -> np.ndarray:
    """
    深度门限：只保留和果穗中值深度接近的区域。

    作用：
    - 去掉明显更远的背景枝条
    - 去掉明显更近的无关物体
    - 降低二值图里的干扰
    """
    if depth_roi_m is None or center_depth_m is None:
        return binary_img

    low = center_depth_m - gate_mm / 1000.0
    high = center_depth_m + gate_mm / 1000.0
    depth_mask = np.isfinite(depth_roi_m) & (depth_roi_m > low) & (depth_roi_m < high)

    binary = binary_img.copy()
    binary[~depth_mask] = 0
    return binary


def _prepare_roi_geometry(geom: GrapeGeometry, roi_xyxy: Tuple[int, int, int, int]) -> Dict[str, np.ndarray]:
    """
    把全图坐标下的关键几何点，转换成 ROI 局部坐标。

    这样主流程和调参脚本都可以复用：
    - 搜索轴方向 axis_down
    - 粗中心 coarse_center_roi
    - 搜索点 search_point_roi
    """
    x1, y1, _, _ = roi_xyxy
    axis_down = geom.axis_vector_down.astype(np.float32)
    axis_down = axis_down / (np.linalg.norm(axis_down) + 1e-8)

    coarse_center_roi = np.array([geom.coarse_stem_center[0] - x1, geom.coarse_stem_center[1] - y1], dtype=np.float32)
    search_point_roi = np.array([geom.top_point[0] - x1, geom.top_point[1] - y1], dtype=np.float32)
    return {
        "axis_down": axis_down,
        "coarse_center_roi": coarse_center_roi,
        "search_point_roi": search_point_roi,
    }


def run_stem_extract_on_prepared_roi(
    roi_color: np.ndarray,
    roi_depth_m: Optional[np.ndarray],
    axis_down: np.ndarray,
    coarse_center_roi: np.ndarray,
    search_point_roi: np.ndarray,
    center_depth_m: Optional[float],
    params: StemTuningParams,
) -> Dict[str, Any]:
    """
    在“已经裁好的 ROI”上执行果梗精定位 baseline。

    这是核心复用函数：
    - 主流程 extract_stem_in_roi() 调它
    - 滑块调参脚本也调它

    输入：
    - roi_color：ROI 彩色图
    - roi_depth_m：ROI 深度图（单位 m，可为 None）
    - axis_down：搜索轴方向（ROI 坐标系）
    - coarse_center_roi：粗中心（ROI 坐标系）
    - search_point_roi：搜索点 q*（ROI 坐标系）
    - center_depth_m：果穗中值深度
    - params：一整组可调参数

    输出：
    - gray_eq / blackhat / binary：中间图
    - best_line：最佳线段
    - candidate_cut_point_roi：ROI 坐标系下的候选剪切点
    - debug_panel：2x2 调试拼图
    """
    if roi_color is None or roi_color.size == 0:
        return {
            "gray_eq": None,
            "blackhat": None,
            "binary": None,
            "best_line": None,
            "candidate_cut_point_roi": None,
            "debug_panel": None,
        }

    # 1) 灰度化 + CLAHE，对暗部细结构更友好
    gray = cv2.cvtColor(roi_color, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(
        clipLimit=float(max(0.1, params.clahe_clip_limit)),
        tileGridSize=(max(2, int(params.clahe_grid_size)), max(2, int(params.clahe_grid_size))),
    )
    gray_eq = clahe.apply(gray)

    # 2) 黑帽变换：突出比周围更暗、且比较细的结构
    blackhat_kernel_size = _ensure_odd(params.blackhat_kernel_size, min_val=3)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (blackhat_kernel_size, blackhat_kernel_size))
    blackhat = cv2.morphologyEx(gray_eq, cv2.MORPH_BLACKHAT, kernel)

    # 3) 平滑 + Otsu 自动阈值
    blur_kernel_size = _ensure_odd(params.blur_kernel_size, min_val=3)
    blur = cv2.GaussianBlur(blackhat, (blur_kernel_size, blur_kernel_size), 0)
    _, binary = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # 4) 去一点小噪声
    morph_kernel_size = _ensure_odd(params.morph_kernel_size, min_val=1)
    kernel2 = cv2.getStructuringElement(cv2.MORPH_RECT, (morph_kernel_size, morph_kernel_size))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel2, iterations=1)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel2, iterations=1)

    # 5) 叠加深度门限（如果有深度）
    if params.use_depth_gate:
        binary = _apply_depth_gate(binary, roi_depth_m, center_depth_m, params.depth_gate_mm)

    # 6) ROI 内找线段候选
    lines = cv2.HoughLinesP(
        binary,
        1,
        np.pi / 180,
        threshold=max(1, int(params.hough_threshold)),
        minLineLength=max(1, int(params.hough_min_line_length)),
        maxLineGap=max(0, int(params.hough_max_line_gap)),
    )

    best_line = None
    best_score = -1.0

    axis_down = axis_down.astype(np.float32)
    axis_down = axis_down / (np.linalg.norm(axis_down) + 1e-8)

    roi_h, roi_w = roi_color.shape[:2]
    roi_diag = float(np.hypot(roi_w, roi_h))
    close_ref_px = max(8.0, float(params.close_ref_ratio) * roi_diag)

    if lines is not None:
        for line in lines[:, 0, :]:
            lx1, ly1, lx2, ly2 = map(int, line.tolist())
            vec = np.array([lx2 - lx1, ly2 - ly1], dtype=np.float32)
            length = float(np.linalg.norm(vec))
            if length < 1:
                continue

            vec_unit = vec / length

            # 1) 和搜索轴方向越一致越好
            s_align = abs(float(np.dot(vec_unit, axis_down)))

            # 2) 线段中点越靠近粗中心越好
            mid = np.array([(lx1 + lx2) / 2.0, (ly1 + ly2) / 2.0], dtype=np.float32)
            dist_to_coarse = float(np.linalg.norm(mid - coarse_center_roi))
            s_close = 1.0 - min(dist_to_coarse / close_ref_px, 1.0)

            # 3) 越靠 ROI 上方越好（因为果梗通常更偏上）
            top_y = min(ly1, ly2)
            s_top = 1.0 - min(top_y / max(1.0, roi_h), 1.0)

            # 4) 长度项：过短的线不可信，但也不希望长度项一家独大
            s_len = min(length / max(10.0, 0.35 * roi_diag), 1.0)

            score = (
                float(params.score_w_align) * s_align
                + float(params.score_w_close) * s_close
                + float(params.score_w_top) * s_top
                + float(params.score_w_len) * s_len
            )

            if score > best_score:
                best_score = score
                best_line = (lx1, ly1, lx2, ly2)

    # 候选剪切点：支持三种模式
    candidate_cut_point_roi = None
    if best_line is not None:
        lx1, ly1, lx2, ly2 = best_line

        if params.cut_point_mode == "midpoint":
            px = int((lx1 + lx2) / 2)
            py = int((ly1 + ly2) / 2)

        elif params.cut_point_mode == "upper_endpoint":
            if ly1 <= ly2:
                px, py = lx1, ly1
            else:
                px, py = lx2, ly2

        elif params.cut_point_mode == "outer_endpoint":
            p1 = np.array([lx1, ly1], dtype=np.float32)
            p2 = np.array([lx2, ly2], dtype=np.float32)
            if np.linalg.norm(p1 - search_point_roi) <= np.linalg.norm(p2 - search_point_roi):
                px, py = lx1, ly1
            else:
                px, py = lx2, ly2
        else:
            px = int((lx1 + lx2) / 2)
            py = int((ly1 + ly2) / 2)

        candidate_cut_point_roi = (int(px), int(py))

    panel = _build_debug_panel(roi_color, roi_depth_m, binary, best_line, candidate_cut_point_roi)

    return {
        "gray_eq": gray_eq,
        "blackhat": blackhat,
        "binary": binary,
        "best_line": best_line,
        "candidate_cut_point_roi": candidate_cut_point_roi,
        "debug_panel": panel,
    }


def build_tuning_pack_view(
    roi_color: np.ndarray,
    roi_depth_m: Optional[np.ndarray],
    gray_eq: np.ndarray,
    blackhat: np.ndarray,
    search_point_roi: np.ndarray,
    coarse_center_roi: np.ndarray,
    axis_down: np.ndarray,
) -> np.ndarray:
    """
    生成“第 4 张图”：调参输入图。

    这张图的目标不是直接看最终结果，
    而是把“精定位真正用到的输入和关键中间量”集中给你看。

    布局：
    - 左上：ROI RGB（叠加搜索点 / 粗中心 / 搜索轴）
    - 右上：ROI Depth
    - 左下：Gray Eq
    - 右下：BlackHat
    """
    h, w = roi_color.shape[:2]

    rgb_vis = roi_color.copy()
    sp = tuple(np.round(search_point_roi).astype(int))
    cc = tuple(np.round(coarse_center_roi).astype(int))
    axis_down = axis_down.astype(np.float32)
    axis_down = axis_down / (np.linalg.norm(axis_down) + 1e-8)
    axis_len = int(max(20, min(h, w) * 0.35))
    p2 = (int(sp[0] + axis_down[0] * axis_len), int(sp[1] + axis_down[1] * axis_len))
    cv2.circle(rgb_vis, sp, 4, (255, 0, 255), -1)
    cv2.circle(rgb_vis, cc, 4, (0, 165, 255), -1)
    cv2.line(rgb_vis, sp, p2, (255, 255, 0), 2)

    depth_vis = depth_to_colormap(roi_depth_m)
    if depth_vis is None:
        depth_vis = np.zeros_like(rgb_vis)

    gray_eq_bgr = cv2.cvtColor(gray_eq, cv2.COLOR_GRAY2BGR)
    blackhat_bgr = cv2.cvtColor(blackhat, cv2.COLOR_GRAY2BGR)

    top_row = np.hstack([rgb_vis, depth_vis])
    bottom_row = np.hstack([gray_eq_bgr, blackhat_bgr])
    panel = np.vstack([top_row, bottom_row])

    cv2.putText(panel, "ROI RGB + search axis", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(panel, "ROI Depth", (w + 10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(panel, "Gray Eq", (10, h + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(panel, "BlackHat", (w + 10, h + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return panel


def build_tuning_pack_data(
    roi_color: np.ndarray,
    roi_depth_m: Optional[np.ndarray],
    geom: GrapeGeometry,
) -> Dict[str, Any]:
    """
    生成调参 sidecar 数据。

    这份数据会保存成 .npz，供新的滑块调参脚本直接读取。
    这样你就不用每次改参数都重新跑整个离线流程。
    """
    roi_xyxy = geom.stem_roi_xyxy
    roi_geom = _prepare_roi_geometry(geom, roi_xyxy)
    return {
        "roi_color": roi_color,
        "roi_depth_m": roi_depth_m if roi_depth_m is not None else np.empty((0, 0), dtype=np.float32),
        "has_depth": np.array([roi_depth_m is not None], dtype=np.uint8),
        "axis_down": roi_geom["axis_down"],
        "coarse_center_roi": roi_geom["coarse_center_roi"],
        "search_point_roi": roi_geom["search_point_roi"],
        "center_depth_m": np.array([geom.median_depth_m if geom.median_depth_m is not None else -1.0], dtype=np.float32),
        "roi_xyxy": np.array(roi_xyxy, dtype=np.int32),
    }


def extract_stem_in_roi(
    color_bgr: np.ndarray,
    depth_m: Optional[np.ndarray],
    geom: GrapeGeometry,
    use_depth_gate: bool = True,
    depth_gate_mm: float = 80.0,
    clahe_clip_limit: float = 2.0,
    clahe_grid_size: int = 8,
    blackhat_kernel_size: int = 9,
    blur_kernel_size: int = 5,
    morph_kernel_size: int = 3,
    hough_threshold: int = 18,
    hough_min_line_length: int = 12,
    hough_max_line_gap: int = 8,
    score_w_align: float = 0.45,
    score_w_close: float = 0.30,
    score_w_top: float = 0.15,
    score_w_len: float = 0.10,
    close_ref_ratio: float = 0.35,
    cut_point_mode: str = "upper_endpoint",
) -> Dict[str, Any]:
    """
    在果梗粗 ROI 内做第一版轻量提取。

    这是主流程会调用的封装函数。
    为了尽量不影响现在的架构，它仍然保留原来的函数名和主要返回字段。

    新增返回：
    - tuning_pack_view：第 4 张图
    - tuning_pack_data：第 4 张图对应的 .npz sidecar 数据
    """
    x1, y1, x2, y2 = geom.stem_roi_xyxy
    roi_color = color_bgr[y1:y2, x1:x2].copy()
    roi_depth = None if depth_m is None else depth_m[y1:y2, x1:x2].copy()

    if roi_color.size == 0:
        return {
            "roi_color": roi_color,
            "roi_depth": roi_depth,
            "roi_depth_vis": None,
            "gray_eq": None,
            "blackhat": None,
            "binary": None,
            "best_line": None,
            "candidate_cut_point": None,
            "debug_panel": None,
            "tuning_pack_view": None,
            "tuning_pack_data": None,
        }

    roi_geom = _prepare_roi_geometry(geom, geom.stem_roi_xyxy)
    params = StemTuningParams(
        use_depth_gate=use_depth_gate,
        depth_gate_mm=depth_gate_mm,
        clahe_clip_limit=clahe_clip_limit,
        clahe_grid_size=clahe_grid_size,
        blackhat_kernel_size=blackhat_kernel_size,
        blur_kernel_size=blur_kernel_size,
        morph_kernel_size=morph_kernel_size,
        hough_threshold=hough_threshold,
        hough_min_line_length=hough_min_line_length,
        hough_max_line_gap=hough_max_line_gap,
        score_w_align=score_w_align,
        score_w_close=score_w_close,
        score_w_top=score_w_top,
        score_w_len=score_w_len,
        close_ref_ratio=close_ref_ratio,
        cut_point_mode=cut_point_mode,
    )

    core = run_stem_extract_on_prepared_roi(
        roi_color=roi_color,
        roi_depth_m=roi_depth,
        axis_down=roi_geom["axis_down"],
        coarse_center_roi=roi_geom["coarse_center_roi"],
        search_point_roi=roi_geom["search_point_roi"],
        center_depth_m=geom.median_depth_m,
        params=params,
    )

    candidate_cut_point = None
    if core["candidate_cut_point_roi"] is not None:
        px, py = core["candidate_cut_point_roi"]
        candidate_cut_point = (x1 + int(px), y1 + int(py))

    tuning_pack_view = build_tuning_pack_view(
        roi_color=roi_color,
        roi_depth_m=roi_depth,
        gray_eq=core["gray_eq"],
        blackhat=core["blackhat"],
        search_point_roi=roi_geom["search_point_roi"],
        coarse_center_roi=roi_geom["coarse_center_roi"],
        axis_down=roi_geom["axis_down"],
    )

    tuning_pack_data = build_tuning_pack_data(roi_color, roi_depth, geom)

    return {
        "roi_color": roi_color,
        "roi_depth": roi_depth,
        "roi_depth_vis": depth_to_colormap(roi_depth),
        "gray_eq": core["gray_eq"],
        "blackhat": core["blackhat"],
        "binary": core["binary"],
        "best_line": core["best_line"],
        "candidate_cut_point": candidate_cut_point,
        "debug_panel": core["debug_panel"],
        "tuning_pack_view": tuning_pack_view,
        "tuning_pack_data": tuning_pack_data,
    }


def _build_debug_panel(
    roi_color: np.ndarray,
    roi_depth_m: Optional[np.ndarray],
    binary: np.ndarray,
    best_line: Optional[Tuple[int, int, int, int]],
    candidate_cut_point_roi: Optional[Tuple[int, int]],
) -> np.ndarray:
    """
    拼一个 2x2 调试图：
    - 左上：ROI RGB
    - 右上：ROI Depth
    - 左下：Binary(blackhat+th)
    - 右下：Best Line(Hough)
    """
    h, w = roi_color.shape[:2]
    depth_vis = depth_to_colormap(roi_depth_m)
    if depth_vis is None:
        depth_vis = np.zeros_like(roi_color)

    binary_bgr = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)

    line_vis = roi_color.copy()
    if best_line is not None:
        lx1, ly1, lx2, ly2 = best_line
        cv2.line(line_vis, (lx1, ly1), (lx2, ly2), (0, 0, 255), 2)
    if candidate_cut_point_roi is not None:
        cv2.circle(line_vis, candidate_cut_point_roi, 4, (255, 255, 255), -1)

    top_row = np.hstack([roi_color, depth_vis])
    bottom_row = np.hstack([binary_bgr, line_vis])
    panel = np.vstack([top_row, bottom_row])

    cv2.putText(panel, "ROI RGB", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(panel, "ROI Depth", (w + 10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(panel, "Binary(blackhat+th)", (10, h + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(panel, "Best Line(Hough)", (w + 10, h + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return panel
