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
"""

from typing import Dict, Any, Optional, Tuple
import cv2
import numpy as np
from .mask_geometry import GrapeGeometry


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

    # 用 5%-95% 分位拉伸，避免极端值把色彩范围拉坏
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

# def extract_stem_in_roi(
#     color_bgr: np.ndarray,
#     depth_m: Optional[np.ndarray],
#     geom: GrapeGeometry,
#     use_depth_gate: bool = True,
#     depth_gate_mm: float = 80.0,
# ) -> Dict[str, Any]:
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

    输出：
    - roi_color：ROI 原图
    - roi_depth_vis：ROI 深度伪彩色图
    - binary：二值图
    - best_line：最像果梗的线
    - candidate_cut_point：候选剪切点（第一版先取线段中点）
    - debug_panel：调试拼图
    """
    x1, y1, x2, y2 = geom.stem_roi_xyxy
    roi_color = color_bgr[y1:y2, x1:x2].copy()
    roi_depth = None if depth_m is None else depth_m[y1:y2, x1:x2].copy()

    if roi_color.size == 0:
        return {
            "roi_color": roi_color,
            "roi_depth_vis": None,
            "binary": None,
            "best_line": None,
            "candidate_cut_point": None,
            "debug_panel": None,
        }

    # 1) 灰度化 + CLAHE，对暗部细结构更友好
    gray = cv2.cvtColor(roi_color, cv2.COLOR_BGR2GRAY)
    # clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    clahe = cv2.createCLAHE(
    clipLimit=clahe_clip_limit,
    tileGridSize=(clahe_grid_size, clahe_grid_size),)
    gray_eq = clahe.apply(gray)

    # 2) 黑帽变换：突出比周围更暗、且比较细的结构
    #    果梗经常属于这种结构
    # kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    blackhat_kernel_size = max(3, int(blackhat_kernel_size))
    if blackhat_kernel_size % 2 == 0:
        blackhat_kernel_size += 1
    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (blackhat_kernel_size, blackhat_kernel_size),
    )
    blackhat = cv2.morphologyEx(gray_eq, cv2.MORPH_BLACKHAT, kernel)

    # 3) 平滑 + Otsu 自动阈值
    # blur = cv2.GaussianBlur(blackhat, (5, 5), 0)
    blur_kernel_size = max(3, int(blur_kernel_size))
    if blur_kernel_size % 2 == 0:
        blur_kernel_size += 1
    blur = cv2.GaussianBlur(blackhat, (blur_kernel_size, blur_kernel_size), 0)
    _, binary = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # 4) 去一点小噪声
    # kernel2 = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    morph_kernel_size = max(1, int(morph_kernel_size))
    if morph_kernel_size % 2 == 0:
        morph_kernel_size += 1
    kernel2 = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (morph_kernel_size, morph_kernel_size),
    )
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel2, iterations=1)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel2, iterations=1)

    # 5) 叠加深度门限（如果有深度）
    if use_depth_gate:
        binary = _apply_depth_gate(binary, roi_depth, geom.median_depth_m, depth_gate_mm)

    # 6) ROI 内找线段候选
    # lines = cv2.HoughLinesP(
    #     binary,
    #     1,
    #     np.pi / 180,
    #     threshold=18,
    #     minLineLength=12,
    #     maxLineGap=8,
    # )
    lines = cv2.HoughLinesP(
        binary,
        1,
        np.pi / 180,
        threshold=hough_threshold,
        minLineLength=hough_min_line_length,
        maxLineGap=hough_max_line_gap,
    )

    best_line = None
    best_score = -1.0

    # 用“可剪切搜索轴”方向作为参考：
    # 现在不再参考旧版 PCA 主轴，而是参考新版搜索轴
    axis_down = geom.axis_vector_down / (np.linalg.norm(geom.axis_vector_down) + 1e-8)

    roi_h, roi_w = roi_color.shape[:2]
    roi_diag = float(np.hypot(roi_w, roi_h))
    close_ref_px = max(8.0, close_ref_ratio * roi_diag)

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
            coarse = np.array(
                [geom.coarse_stem_center[0] - x1, geom.coarse_stem_center[1] - y1],
                dtype=np.float32
            )
            dist_to_coarse = float(np.linalg.norm(mid - coarse))
            s_close = 1.0 - min(dist_to_coarse / close_ref_px, 1.0)

            # 3) 越靠 ROI 上方越好（因为果梗通常更偏上）
            top_y = min(ly1, ly2)
            s_top = 1.0 - min(top_y / max(1.0, roi_h), 1.0)

            # 4) 长度项：过短的线不可信，但也不希望长度项一家独大
            s_len = min(length / max(10.0, 0.35 * roi_diag), 1.0)

            score = (
                score_w_align * s_align
                + score_w_close * s_close
                + score_w_top * s_top
                + score_w_len * s_len
            )

            if score > best_score:
                best_score = score
                best_line = (lx1, ly1, lx2, ly2)

    # 第一版候选剪切点：先简单取最佳线段中点
    # 后面你可以把它改成：距离刀口安全位置更合适的点
    candidate_cut_point = None
    if best_line is not None:
        lx1, ly1, lx2, ly2 = best_line

        if cut_point_mode == "midpoint":
            px = int((lx1 + lx2) / 2)
            py = int((ly1 + ly2) / 2)

        elif cut_point_mode == "upper_endpoint":
            # 取 y 更小的那个端点，更靠近上方果梗区域
            if ly1 <= ly2:
                px, py = lx1, ly1
            else:
                px, py = lx2, ly2

        elif cut_point_mode == "outer_endpoint":
            # 取更靠近搜索点方向的那个端点
            search_pt_roi = np.array([geom.top_point[0] - x1, geom.top_point[1] - y1], dtype=np.float32)
            p1 = np.array([lx1, ly1], dtype=np.float32)
            p2 = np.array([lx2, ly2], dtype=np.float32)
            if np.linalg.norm(p1 - search_pt_roi) <= np.linalg.norm(p2 - search_pt_roi):
                px, py = lx1, ly1
            else:
                px, py = lx2, ly2
        else:
            px = int((lx1 + lx2) / 2)
            py = int((ly1 + ly2) / 2)

        candidate_cut_point = (x1 + px, y1 + py)

    panel = _build_debug_panel(roi_color, roi_depth, binary, best_line)

    return {
        "roi_color": roi_color,
        "roi_depth_vis": depth_to_colormap(roi_depth),
        "binary": binary,
        "best_line": best_line,
        "candidate_cut_point": candidate_cut_point,
        "debug_panel": panel,
    }


def _build_debug_panel(
    roi_color: np.ndarray,
    roi_depth_m: Optional[np.ndarray],
    binary: np.ndarray,
    best_line: Optional[Tuple[int, int, int, int]],
) -> np.ndarray:
    """
    拼一个 2x2 调试图：
    - 左上：ROI RGB
    - 右上：ROI Depth
    - 左下：Binary(blackhat+th)
    - 右下：Best Line(Hough)

    你后面肉眼调参数时，这个图会非常有用。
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
        cv2.circle(line_vis, (int((lx1 + lx2) / 2), int((ly1 + ly2) / 2)), 4, (255, 255, 255), -1)

    top_row = np.hstack([roi_color, depth_vis])
    bottom_row = np.hstack([binary_bgr, line_vis])
    panel = np.vstack([top_row, bottom_row])

    cv2.putText(panel, "ROI RGB", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(panel, "ROI Depth", (w + 10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(panel, "Binary(blackhat+th)", (10, h + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(panel, "Best Line(Hough)", (w + 10, h + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return panel
