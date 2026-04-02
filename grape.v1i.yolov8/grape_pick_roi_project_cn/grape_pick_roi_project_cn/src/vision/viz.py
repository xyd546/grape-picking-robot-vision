from __future__ import annotations
"""
可视化工具。

这里专门负责“把算法中间结果画出来”，
这样主流程文件就不会混着太多画图代码。
"""

from typing import Optional
from pathlib import Path
import cv2
import numpy as np
from .mask_geometry import GrapeGeometry
from .. import config


def overlay_mask(image: np.ndarray, mask: np.ndarray, color=(0, 255, 0), alpha=0.35) -> np.ndarray:
    """把 mask 半透明叠到原图上。"""
    out = image.copy()
    color_layer = np.zeros_like(out)
    color_layer[mask] = color
    out = cv2.addWeighted(out, 1.0, color_layer, alpha, 0)
    return out


def draw_geometry_view(image: np.ndarray, geom: GrapeGeometry, title: str = "Grape Geometry") -> np.ndarray:
    """
    生成“果穗几何图”。

    图里会画：
    - mask
    - bbox
    - 中心点
    - 主轴线
    - 上端点 / 下端点
    - 中值深度 / 主轴长度 / 估计真实长度
    """
    vis = overlay_mask(image, geom.mask, config.COLOR_MASK, alpha=0.35)
    x1, y1, x2, y2 = geom.bbox
    cv2.rectangle(vis, (x1, y1), (x2, y2), config.COLOR_BBOX, 2)

    cx, cy = geom.centroid
    cv2.circle(vis, (cx, cy), 5, config.COLOR_CENTROID, -1)

    top = np.array(geom.top_point, dtype=np.float32)
    bottom = np.array(geom.bottom_point, dtype=np.float32)
    cv2.line(vis, tuple(top.astype(int)), tuple(bottom.astype(int)), config.COLOR_AXIS, 2)
    cv2.circle(vis, tuple(top.astype(int)), 6, config.COLOR_TOP, -1)
    cv2.circle(vis, tuple(bottom.astype(int)), 6, (200, 200, 0), -1)

    text1 = f"score={geom.score:.2f}"
    text2 = f"depth_med={geom.median_depth_m:.3f}m" if geom.median_depth_m is not None else "depth_med=N/A"
    text3 = f"axis_len={geom.axis_length_px:.1f}px"
    text4 = f"real_len={geom.estimated_length_m:.3f}m" if geom.estimated_length_m is not None else "real_len=N/A"

    y = 24
    for t in [title, text1, text2, text3, text4]:
        cv2.putText(vis, t, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        y += 28
    return vis


def draw_stem_roi_view(
    image: np.ndarray,
    geom: GrapeGeometry,
    candidate_cut_point: Optional[tuple[int, int]] = None,
    title: str = "Stem Coarse ROI",
) -> np.ndarray:
    """
    生成“果梗粗 ROI 图”。

    图里会画：
    - 果穗几何信息
    - 粗中心点
    - 果梗粗 ROI 框
    - 候选剪切点（如果找到了）
    """
    vis = draw_geometry_view(image, geom, title=title)
    ccx, ccy = geom.coarse_stem_center
    cv2.circle(vis, (ccx, ccy), 6, config.COLOR_COARSE, -1)

    x1, y1, x2, y2 = geom.stem_roi_xyxy
    cv2.rectangle(vis, (x1, y1), (x2, y2), config.COLOR_ROI, 2)
    cv2.putText(vis, "coarse stem center", (ccx + 8, ccy - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, config.COLOR_COARSE, 2)
    cv2.putText(vis, "stem coarse ROI", (x1 + 5, max(15, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, config.COLOR_ROI, 2)

    if candidate_cut_point is not None:
        cv2.circle(vis, candidate_cut_point, 5, config.COLOR_CUT, -1)
        cv2.putText(
            vis,
            "candidate cut point",
            (candidate_cut_point[0] + 8, candidate_cut_point[1] - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            config.COLOR_CUT,
            2,
        )
    return vis


def save_result_triplet(
    save_dir: Path,
    frame_name: str,
    geometry_view: np.ndarray,
    stem_roi_view: np.ndarray,
    stem_debug_panel: Optional[np.ndarray],
) -> None:
    """
    把三类结果图保存下来。

    文件命名方式：
    - 001_xxx_01_geometry.jpg
    - 001_xxx_02_stem_coarse_roi.jpg
    - 001_xxx_03_stem_extract_panel.jpg
    """
    save_dir.mkdir(parents=True, exist_ok=True)

    cv2.imwrite(str(save_dir / f"{frame_name}_01_geometry.jpg"), geometry_view)
    cv2.imwrite(str(save_dir / f"{frame_name}_02_stem_coarse_roi.jpg"), stem_roi_view)
    if stem_debug_panel is not None:
        cv2.imwrite(str(save_dir / f"{frame_name}_03_stem_extract_panel.jpg"), stem_debug_panel)
