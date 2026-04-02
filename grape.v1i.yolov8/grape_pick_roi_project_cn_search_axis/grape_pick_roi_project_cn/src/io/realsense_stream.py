from __future__ import annotations
"""
D435i 数据流封装。

为什么单独写一个文件？
因为后面你可能会切换成：
- 真实相机模式
- 录包回放模式
- 假数据模式

把相机读取单独封装后，主流程代码就不会乱。
"""

from typing import Tuple
import numpy as np

try:
    import pyrealsense2 as rs
except Exception:
    rs = None

from .. import config
from ..vision.mask_geometry import CameraIntrinsics


class RealSenseStream:
    def __init__(self):
        if rs is None:
            raise ImportError("未安装 pyrealsense2，无法运行实时模式。")

        self.pipeline = rs.pipeline()

        # 让深度图对齐到彩色图坐标系
        # 这样同一个像素点，颜色和深度就是对得上的
        self.align = rs.align(rs.stream.color)
        self.profile = None

    def start(self):
        """启动 D435i 数据流。"""
        cfg = rs.config()
        cfg.enable_stream(
            rs.stream.depth,
            config.FRAME_WIDTH,
            config.FRAME_HEIGHT,
            rs.format.z16,
            config.FRAME_FPS,
        )
        cfg.enable_stream(
            rs.stream.color,
            config.FRAME_WIDTH,
            config.FRAME_HEIGHT,
            rs.format.bgr8,
            config.FRAME_FPS,
        )
        self.profile = self.pipeline.start(cfg)
        return self

    def get_intrinsics(self) -> CameraIntrinsics:
        """读取彩色相机内参，用来做像素和真实尺寸的换算。"""
        color_stream = self.profile.get_stream(rs.stream.color).as_video_stream_profile()
        intr = color_stream.get_intrinsics()
        return CameraIntrinsics(fx=intr.fx, fy=intr.fy, cx=intr.ppx, cy=intr.ppy)

    def read(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        读取一帧对齐后的彩色图和深度图。

        返回：
        - color：BGR 彩色图
        - depth_m：单位为“米”的深度图
        """
        frames = self.pipeline.wait_for_frames()
        aligned = self.align.process(frames)

        depth_frame = aligned.get_depth_frame()
        color_frame = aligned.get_color_frame()
        if not depth_frame or not color_frame:
            return None, None

        color = np.asanyarray(color_frame.get_data())
        depth = np.asanyarray(depth_frame.get_data()).astype(np.float32)

        # D435i 的 z16 深度值默认是毫米，这里统一转成米
        depth_m = depth * 0.001

        # 去掉明显不合理的深度值，防止后面中值深度被污染
        depth_m[(depth_m < config.DEPTH_MIN_M) | (depth_m > config.DEPTH_MAX_M)] = 0.0
        return color, depth_m

    def stop(self):
        """安全关闭相机。"""
        self.pipeline.stop()
