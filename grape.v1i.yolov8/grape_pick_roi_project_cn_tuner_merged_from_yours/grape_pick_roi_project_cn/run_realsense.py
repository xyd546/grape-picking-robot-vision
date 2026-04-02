"""
实时验证入口：D435i + YOLOv8-seg + 果梗粗 ROI。

按键说明：
- q：退出程序
- s：把当前帧的三类结果图保存到 outputs/realtime/

这份脚本更像你现在已有的 realsense_yolo.py，
只是把逻辑拆到了多个文件里，方便后面继续加：
- 近端目标筛选
- 果梗粗 ROI
- ROI 内果梗精定位
- 最终剪切点计算
"""

from datetime import datetime
import cv2

from src import config
from src.io.realsense_stream import RealSenseStream
from src.pipeline.grape_pipeline import GrapePipeline


def main() -> None:
    """实时主函数。"""
    save_dir = config.OUTPUT_REALTIME_DIR
    save_dir.mkdir(parents=True, exist_ok=True)

    # 1) 初始化算法流水线
    pipe = GrapePipeline(config.MODEL_PATH)

    # 2) 初始化 D435i 数据流
    rs_stream = RealSenseStream().start()
    intr = rs_stream.get_intrinsics()

    print("实时模式已启动：按 q 退出，按 s 保存当前三类结果图。")

    try:
        while True:
            # 3) 同时读彩色图和深度图（深度已经对齐到彩色图坐标系）
            color_bgr, depth_m = rs_stream.read()
            if color_bgr is None:
                continue

            # 4) 跑完整条算法链，但此时先不落盘，只显示窗口
            result = pipe.process_frame(
                color_bgr,
                depth_m=depth_m,
                intr=intr,
                frame_name="realtime_tmp",
                save_dir=None,
            )

            # 5) 取出三类可视化结果
            geom_view = result["geometry_view"]
            roi_view = result["stem_roi_view"]
            panel = result["stem_debug_panel"]

            cv2.imshow("01 - Grape Geometry", geom_view)
            cv2.imshow("02 - Stem Coarse ROI", roi_view)
            if panel is not None:
                cv2.imshow("03 - Stem Extract Panel", panel)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                # 6) 重新跑一遍并保存，保证当前保存的帧名唯一
                frame_name = datetime.now().strftime("%Y%m%d_%H%M%S")
                pipe.process_frame(
                    color_bgr,
                    depth_m=depth_m,
                    intr=intr,
                    frame_name=frame_name,
                    save_dir=save_dir,
                )
                print(f"已保存当前结果到：{save_dir}")

    finally:
        rs_stream.stop()
        cv2.destroyAllWindows()
        print("相机已安全关闭。")


if __name__ == "__main__":
    main()
