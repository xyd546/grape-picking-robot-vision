"""
离线验证入口。

作用：
1. 不接 D435i，相当于先在 test/images 上面验证“后处理链路”是否靠谱。
2. 重点看三类输出图：
   - 果穗几何图
   - 果梗粗 ROI 图
   - ROI 内果梗提取图
3. 因为离线图片没有深度，所以这里会自动退化成“纯 RGB 几何版”。

建议：
先把离线结果看顺，再去跑 D435i 实时版本。
"""

from pathlib import Path
import cv2

from src import config
from src.pipeline.grape_pipeline import GrapePipeline


def main() -> None:
    """离线主函数。"""
    image_dir = Path(config.OFFLINE_IMAGE_DIR)
    save_dir = config.OUTPUT_OFFLINE_DIR
    save_dir.mkdir(parents=True, exist_ok=True)

    # 1) 检查离线图片目录是否存在
    if not image_dir.exists():
        raise FileNotFoundError(f"测试图片目录不存在：{image_dir}")

    # 2) 初始化整条处理流水线
    pipeline = GrapePipeline(config.MODEL_PATH)

    # 3) 只读取常见图片格式
    image_paths = sorted(
        [p for p in image_dir.iterdir() if p.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp"]]
    )

    if not image_paths:
        raise RuntimeError(f"目录里没有图片：{image_dir}")

    # 4) 逐张处理图片并保存结果
    for idx, img_path in enumerate(image_paths, start=1):
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"[跳过] 读图失败：{img_path}")
            continue

        frame_name = f"{idx:03d}_{img_path.stem}"

        # depth_m=None / intr=None 表示：这次先不使用深度相机参数
        result = pipeline.process_frame(
            img,
            depth_m=None,
            intr=None,
            frame_name=frame_name,
            save_dir=save_dir,
        )
        print(f"[{idx}/{len(image_paths)}] {img_path.name}: {result['message']}")

    print(f"离线验证完成，结果已保存到：{save_dir}")


if __name__ == "__main__":
    main()
