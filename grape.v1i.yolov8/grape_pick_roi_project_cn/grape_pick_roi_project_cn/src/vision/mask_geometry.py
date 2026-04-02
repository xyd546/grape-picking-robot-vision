from __future__ import annotations
"""
从葡萄 mask 里提几何信息。

这是整个项目非常关键的一层，因为后面很多事情都依赖它：
- 果穗中心
- mask 中值深度
- 主轴方向
- 上端点 / 下端点
- 估计真实长度
- 果梗粗 ROI

你可以把这里理解成：
“把一团二值掩膜，变成机器人能理解的几何描述”。
"""

from dataclasses import dataclass
from typing import Optional, Tuple, Dict, Any
import numpy as np


@dataclass
class CameraIntrinsics:
    """相机内参，只保留当前需要的 4 个参数。"""
    fx: float
    fy: float
    cx: float
    cy: float


@dataclass
class GrapeGeometry:
    """保存一串葡萄的关键几何信息。"""
    bbox: Tuple[int, int, int, int]
    centroid: Tuple[int, int]
    median_depth_m: Optional[float]
    axis_vector_down: np.ndarray      # 主轴从上往下的单位方向向量，shape=(2,)
    axis_length_px: float             # 主轴长度（像素）
    top_point: Tuple[int, int]        # 果穗主轴上端点
    bottom_point: Tuple[int, int]     # 果穗主轴下端点
    coarse_stem_center: Tuple[int, int]   # 估计的果梗粗中心
    stem_roi_xyxy: Tuple[int, int, int, int]  # 果梗粗 ROI
    estimated_length_m: Optional[float]      # 估计真实长度（米）
    mask: np.ndarray
    score: float


def compute_mask_centroid(mask: np.ndarray) -> Tuple[int, int]:
    """
    计算 mask 的稳健中心点。

    这里没有直接用轮廓矩，而是用中位数中心：
    - 对遮挡更稳一点
    - 不容易被边缘噪声拖偏
    """
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return (0, 0)
    return int(np.median(xs)), int(np.median(ys))


def compute_mask_median_depth(depth_m: Optional[np.ndarray], mask: np.ndarray) -> Optional[float]:
    """
    计算 mask 区域内的中值深度。

    为什么不用中心点深度？
    因为中心点可能刚好落在：
    - 深度空洞
    - 反光区域
    - 背景缝隙

    用整片 mask 的中值深度会稳很多。
    """
    if depth_m is None:
        return None

    vals = depth_m[mask]
    vals = vals[np.isfinite(vals)]
    vals = vals[(vals > 0.0)]
    if vals.size == 0:
        return None
    return float(np.median(vals))


def compute_major_axis(mask: np.ndarray) -> Dict[str, Any]:
    """
    用 PCA 估计果穗主轴。

    返回：
    - axis_vector_down：从上往下的主轴方向
    - axis_length_px：主轴长度
    - top_point：主轴上端点
    - bottom_point：主轴下端点

    为什么这样做？
    因为葡萄不一定在图像里严格竖直，
    用 PCA 比“默认按 y 轴往上找”更稳。
    """
    ys, xs = np.where(mask)
    pts = np.column_stack([xs, ys]).astype(np.float32)

    # 点太少，说明 mask 很差，给一个兜底结果
    if len(pts) < 5:
        return {
            "axis_vector_down": np.array([0.0, 1.0], dtype=np.float32),
            "axis_length_px": 1.0,
            "top_point": (0, 0),
            "bottom_point": (0, 0),
        }

    center = pts.mean(axis=0)
    pts_centered = pts - center

    # PCA：找最大方差方向，也就是果穗“最长的方向”
    cov = np.cov(pts_centered.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    v = eigvecs[:, np.argmax(eigvals)]
    v = v / (np.linalg.norm(v) + 1e-8)

    # 把所有点投影到主轴上，投影最小和最大的点就是两端
    projections = pts_centered @ v
    idx_min = int(np.argmin(projections))
    idx_max = int(np.argmax(projections))
    p1 = pts[idx_min]
    p2 = pts[idx_max]

    # 统一约定：axis_vector_down 必须是“从上往下”的方向
    if p1[1] <= p2[1]:
        top = p1
        bottom = p2
        axis_down = (bottom - top).astype(np.float32)
    else:
        top = p2
        bottom = p1
        axis_down = (bottom - top).astype(np.float32)

    axis_length_px = float(np.linalg.norm(axis_down))
    axis_down = axis_down / (axis_length_px + 1e-8)

    return {
        "axis_vector_down": axis_down,
        "axis_length_px": axis_length_px,
        "top_point": (int(top[0]), int(top[1])),
        "bottom_point": (int(bottom[0]), int(bottom[1])),
    }


def pixel_to_3d(u: float, v: float, z_m: float, intr: CameraIntrinsics) -> np.ndarray:
    """
    像素点 + 深度 -> 相机坐标系下的 3D 点。

    这份代码目前没有大量用到它，
    但后面你做真实 3D 剪切点时一定会经常用。
    """
    x = (u - intr.cx) * z_m / intr.fx
    y = (v - intr.cy) * z_m / intr.fy
    return np.array([x, y, z_m], dtype=np.float32)


def estimate_real_length_m(
    axis_length_px: float,
    z_m: Optional[float],
    intr: Optional[CameraIntrinsics],
) -> Optional[float]:
    """
    用主轴像素长度 + 中值深度，粗估葡萄真实长度。

    公式本质上还是你前面提到的相似三角形：
        H_real ≈ (H_pixel * Z) / f_y

    这里只不过把 bbox 高度，换成了更稳的“主轴长度”。
    """
    if z_m is None or intr is None:
        return None
    return float(axis_length_px * z_m / intr.fy)


def mm_to_px(mm: float, z_m: Optional[float], fy: Optional[float]) -> Optional[float]:
    """
    真实尺寸（毫米） -> 当前深度下的像素尺寸。

    例如：
    - 25mm 的偏移，在 0.5m 深度时大概对应多少像素
    - 80mm 宽的 ROI，在当前图像里应该画多宽
    """
    if z_m is None or fy is None or z_m <= 0:
        return None
    return float((mm / 1000.0) * fy / z_m)


def build_grape_geometry(
    image_shape: Tuple[int, int, int],
    instance: Dict[str, Any],
    depth_m: Optional[np.ndarray],
    intr: Optional[CameraIntrinsics],
    stem_offset_mm: float,
    roi_w_mm: float,
    roi_h_mm: float,
    roi_w_scale_by_bbox: float,
    roi_h_scale_by_axis: float,
) -> Optional[GrapeGeometry]:
    """
    把“YOLO 实例结果”加工成“果穗几何描述”。

    这是从 mask 到果梗粗 ROI 的核心步骤。
    """
    h, w = image_shape[:2]
    mask = instance.get("mask", None)
    if mask is None:
        return None

    x1, y1, x2, y2 = map(int, instance["bbox"])

    # 1) 计算中心点和中值深度
    cx, cy = compute_mask_centroid(mask)
    median_depth_m = compute_mask_median_depth(depth_m, mask)

    # 2) 估主轴、上端点、下端点
    axis_info = compute_major_axis(mask)
    axis_down = axis_info["axis_vector_down"]
    axis_length_px = axis_info["axis_length_px"]
    top_pt = axis_info["top_point"]
    bottom_pt = axis_info["bottom_point"]

    # 3) 用主轴长度粗估真实物理长度
    est_len_m = estimate_real_length_m(axis_length_px, median_depth_m, intr)

    # 4) 从“果穗上端点”沿主轴反方向偏一点，作为果梗粗中心
    #    有深度时尽量按真实毫米换算成像素；没深度就退化成经验值
    offset_px = None
    if intr is not None:
        offset_px = mm_to_px(stem_offset_mm, median_depth_m, intr.fy)
    if offset_px is None:
        offset_px = max(18.0, axis_length_px * 0.08)

    top_arr = np.array(top_pt, dtype=np.float32)
    coarse_center = top_arr - axis_down * float(offset_px)
    # 打印数值
    print(f"--- 调试信息 ---")
    print(f"axis_length_px: {axis_length_px}")
    print(f"offset_px: {offset_px}")
    print(f"axis_down: {axis_down}")
    print(f"top_arr: {top_arr}")
    print(f"coarse_center: {coarse_center}")
    print(f"----------------")
    ccx, ccy = int(round(coarse_center[0])), int(round(coarse_center[1]))

    # 5) 计算果梗粗 ROI 尺寸
    roi_w_px = None
    roi_h_px = None
    if intr is not None:
        roi_w_px = mm_to_px(roi_w_mm, median_depth_m, intr.fy)
        roi_h_px = mm_to_px(roi_h_mm, median_depth_m, intr.fy)

    bbox_w = max(1, x2 - x1)
    if roi_w_px is None:
        roi_w_px = max(60.0, bbox_w * roi_w_scale_by_bbox)
    if roi_h_px is None:
        roi_h_px = max(60.0, axis_length_px * roi_h_scale_by_axis)

    half_w = int(round(roi_w_px / 2.0))
    half_h = int(round(roi_h_px / 2.0))

    # 6) 裁到图像边界内
    rx1 = max(0, ccx - half_w)
    ry1 = max(0, ccy - half_h)
    rx2 = min(w - 1, ccx + half_w)
    ry2 = min(h - 1, ccy + half_h)

    return GrapeGeometry(
        bbox=(x1, y1, x2, y2),
        centroid=(cx, cy),
        median_depth_m=median_depth_m,
        axis_vector_down=axis_down,
        axis_length_px=axis_length_px,
        top_point=top_pt,
        bottom_point=bottom_pt,
        coarse_stem_center=(ccx, ccy),
        stem_roi_xyxy=(rx1, ry1, rx2, ry2),
        estimated_length_m=est_len_m,
        mask=mask,
        score=float(instance.get("score", 0.0)),
    )
