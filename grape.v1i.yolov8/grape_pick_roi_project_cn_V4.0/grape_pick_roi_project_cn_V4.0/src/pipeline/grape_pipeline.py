from __future__ import annotations
"""
整条“葡萄 -> 果梗粗 ROI -> ROI 内轻量果梗提取”流水线。

你可以把它理解成总调度：
1. 先让 YOLOv8-seg 找葡萄
2. 多目标时挑最值得处理的一串
3. 从 mask 里提果穗几何信息
4. 算出果梗粗 ROI
5. 在粗 ROI 里做第一版轻量果梗提取
6. 生成三类结果图
"""

from typing import Optional, Dict, Any, List
from pathlib import Path
import cv2
import numpy as np

from .. import config
from ..vision.yolo_seg import YoloSegWrapper
from ..vision.mask_geometry import CameraIntrinsics, build_grape_geometry
from ..vision.stem_extract import extract_stem_in_roi
from ..vision.viz import draw_geometry_view, draw_stem_roi_view, save_result_triplet


class GrapePipeline:
    def __init__(self, model_path: str):
        # 统一把模型封装起来，后面你想切模型，只改这里就行
        self.detector = YoloSegWrapper(model_path, conf=config.YOLO_CONF, iou=config.YOLO_IOU)

    def select_target(
        self,
        instances: List[Dict[str, Any]],
        depth_m: Optional[np.ndarray],
    ) -> Optional[Dict[str, Any]]:
        """
        多目标情况下，挑出“当前最优先处理”的那一串葡萄。

        当前策略很简单：
        - 有深度：优先选最近的
        - 没深度：优先选面积最大的

        这一步的目的不是做到完美，而是先避免多目标时系统发懵。
        """
        if not instances:
            return None

        best = None
        best_score = None

        for inst in instances:
            mask = inst.get("mask", None)
            if mask is None:
                continue

            area = float(mask.sum())

            if depth_m is not None:
                vals = depth_m[mask]
                vals = vals[np.isfinite(vals) & (vals > 0.0)]

                if vals.size > 0:
                    med_z = float(np.median(vals))
                    # 分数越小越好：最近优先，面积只做轻微辅助
                    score = med_z - 0.0003 * area
                else:
                    # 没有有效深度，就给一个很差的分数
                    score = 999.0 - 0.0003 * area
            else:
                # 离线模式没有深度：面积越大，优先级越高
                score = -area

            if best is None or score < best_score:
                best = inst
                best_score = score

        return best

    def process_frame(
        self,
        color_bgr: np.ndarray,
        depth_m: Optional[np.ndarray] = None,
        intr: Optional[CameraIntrinsics] = None,
        frame_name: str = "frame",
        save_dir: Optional[Path] = None,
    ) -> Dict[str, Any]:
        """
        处理单帧图像。

        输入：
        - color_bgr：彩色图
        - depth_m：深度图（单位：米），离线时可以传 None
        - intr：相机内参，离线时可以传 None
        - frame_name：当前帧名字，用于保存输出图
        - save_dir：如果不为 None，就保存结果图
        """
        instances = self.detector.predict(color_bgr)
        target = self.select_target(instances, depth_m)

        # 先准备一个默认返回值，避免中途报错时主程序直接崩
        result: Dict[str, Any] = {
            "ok": False,
            "message": "no target",
            "geometry_view": color_bgr.copy(),
            "stem_roi_view": color_bgr.copy(),
            "stem_debug_panel": None,
            "geometry": None,
            "stem_info": None,
            "stem_tuning_pack_view": None,
        }

        if target is None:
            cv2.putText(
                result["geometry_view"],
                "No grape target found",
                (20, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2,
            )
            return result

        # 1) 从目标 mask 里提果穗几何信息
        geom = build_grape_geometry(
            image_shape=color_bgr.shape,
            instance=target,
            depth_m=depth_m,
            intr=intr,
            stem_offset_mm=config.STEM_OFFSET_MM,
            roi_w_mm=config.STEM_ROI_WIDTH_MM,
            roi_h_mm=config.STEM_ROI_HEIGHT_MM,
            roi_w_scale_by_bbox=config.ROI_WIDTH_SCALE_BY_BBOX,
            roi_h_scale_by_axis=config.ROI_HEIGHT_SCALE_BY_AXIS,
        )
        if geom is None:
            result["message"] = "geometry build failed"
            return result

        # 2) 在“果梗粗 ROI”里做第一版轻量果梗提取
        stem_info = extract_stem_in_roi(
            color_bgr,
            depth_m,
            geom,
            use_depth_gate=config.USE_DEPTH_GATE,
            depth_gate_mm=config.DEPTH_GATE_MM,
        )

        # 3) 生成三类可视化结果图
        geometry_view = draw_geometry_view(color_bgr, geom, title="1) Grape Geometry View")
        stem_roi_view = draw_stem_roi_view(
            color_bgr,
            geom,
            stem_info.get("candidate_cut_point"),
            title="2) Stem Coarse ROI View",
        )
        stem_debug_panel = stem_info.get("debug_panel", None)
        stem_tuning_pack_view = stem_info.get("tuning_pack_view", None)
        stem_tuning_pack_data = stem_info.get("tuning_pack_data", None)

        result.update(
            {
                "ok": True,
                "message": "success",
                "geometry_view": geometry_view,
                "stem_roi_view": stem_roi_view,
                "stem_debug_panel": stem_debug_panel,
                "stem_tuning_pack_view": stem_tuning_pack_view,
                "geometry": geom,
                "stem_info": stem_info,
            }
        )

        # 4) 如果给了保存目录，就把结果图全部保存
        if save_dir is not None:
            save_result_triplet(
                save_dir,
                frame_name,
                geometry_view,
                stem_roi_view,
                stem_debug_panel,
                stem_tuning_pack_view,
                stem_tuning_pack_data,
            )

        return result
