from __future__ import annotations
"""
V4.0 新增脚本 1：D435i 拍照 + 保存原始 RGB/深度 + 直接跑初定位。

你当前的粗定位（初定位）主流程完全不改，仍然复用现有：
- src.io.realsense_stream.RealSenseStream
- src.pipeline.grape_pipeline.GrapePipeline

这个脚本只负责做两件事：
1. 用 D435i 采一张“真实带深度”的图片并保存到 outputs/realsense_capture_v4/raw
2. 立刻把这张图送进现有初定位流程，输出和离线模式一样的一组粗定位结果，
   保存到 outputs/realsense_capture_v4/coarse_results

按键：
- c：抓拍当前帧，并自动保存原始数据 + 粗定位结果
- q / ESC：退出
"""

from datetime import datetime
from pathlib import Path
import cv2
import numpy as np

from src.io.realsense_stream import RealSenseStream
from src.pipeline.grape_pipeline import GrapePipeline
from src import config
from src.vision.stem_extract import depth_to_colormap


def ensure_dirs(root: Path):
    raw_dir = root / "outputs" / "realsense_capture_v4" / "raw"
    coarse_dir = root / "outputs" / "realsense_capture_v4" / "coarse_results"
    raw_dir.mkdir(parents=True, exist_ok=True)
    coarse_dir.mkdir(parents=True, exist_ok=True)
    return raw_dir, coarse_dir


def save_raw_capture(raw_dir: Path, frame_name: str, color_bgr: np.ndarray, depth_m: np.ndarray):
    """保存一帧真实 RGB-D 原始数据。"""
    color_path = raw_dir / f"{frame_name}_color.jpg"
    depth_vis_path = raw_dir / f"{frame_name}_depth_vis.jpg"
    depth_npy_path = raw_dir / f"{frame_name}_depth_m.npy"
    depth_png_path = raw_dir / f"{frame_name}_depth_mm.png"

    cv2.imwrite(str(color_path), color_bgr)

    depth_vis = depth_to_colormap(depth_m)
    if depth_vis is None:
        depth_vis = np.zeros((color_bgr.shape[0], color_bgr.shape[1], 3), dtype=np.uint8)
    cv2.imwrite(str(depth_vis_path), depth_vis)

    np.save(str(depth_npy_path), depth_m.astype(np.float32))

    depth_mm_u16 = np.clip(depth_m * 1000.0, 0, 65535).astype(np.uint16)
    cv2.imwrite(str(depth_png_path), depth_mm_u16)


def draw_preview(color_bgr: np.ndarray, depth_m: np.ndarray) -> np.ndarray:
    """拼一个实时预览图，方便你看当前帧。"""
    depth_vis = depth_to_colormap(depth_m)
    if depth_vis is None:
        depth_vis = np.zeros((color_bgr.shape[0], color_bgr.shape[1], 3), dtype=np.uint8)

    left = color_bgr.copy()
    cv2.putText(left, "RGB Preview", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    # cv2.putText(left, "按 c 抓拍并跑初定位", (10, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
    # cv2.putText(left, "按 q 退出", (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
    cv2.putText(left, "Press c to capture + run coarse", (10, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
    cv2.putText(left, "Press q to quit", (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)

    right = depth_vis.copy()
    cv2.putText(right, "Depth Preview", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    panel = np.hstack([left, right])
    return panel


def main() -> None:
    project_root = Path(__file__).resolve().parent
    raw_dir, coarse_dir = ensure_dirs(project_root)

    pipe = GrapePipeline(config.MODEL_PATH)
    rs_stream = RealSenseStream().start()
    intr = rs_stream.get_intrinsics()

    print("[V4.0] D435i 抓拍 + 初定位 已启动")
    print(f"原始 RGB-D 保存目录：{raw_dir}")
    print(f"粗定位结果保存目录：{coarse_dir}")

    try:
        while True:
            color_bgr, depth_m = rs_stream.read()
            if color_bgr is None or depth_m is None:
                continue

            preview = draw_preview(color_bgr, depth_m)
            cv2.imshow("V4.0 RealSense Capture + Coarse", preview)

            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord('q')):
                break
            elif key == ord('c'):
                frame_name = datetime.now().strftime("%Y%m%d_%H%M%S")

                # 1) 保存原始 RGB-D
                save_raw_capture(raw_dir, frame_name, color_bgr, depth_m)

                # 2) 跑你现有的初定位流程（不改主流程）
                result = pipe.process_frame(
                    color_bgr,
                    depth_m=depth_m,
                    intr=intr,
                    frame_name=frame_name,
                    save_dir=coarse_dir,
                )

                print(f"[抓拍完成] {frame_name} -> {result['message']}")
                print(f"  原始数据：{raw_dir}")
                print(f"  粗定位结果：{coarse_dir}")

    finally:
        rs_stream.stop()
        cv2.destroyAllWindows()
        print("相机已安全关闭。")


if __name__ == "__main__":
    main()
