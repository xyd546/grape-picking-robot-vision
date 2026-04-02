"""
离线验证入口。

这份脚本的目标很明确：
先不要接 D435i，先在 test/images 上验证“从 mask 到果梗粗 ROI”这条链路。

当前离线模式重点验证的是：
1. YOLOv8-seg 给出的果穗 mask 大体对不对
2. 新版“可剪切搜索轴”是否比旧版 PCA 主轴更合理
3. 由搜索轴生成的果梗粗 ROI，能不能更稳定地罩住上部可搜索区域
4. ROI 缩小以后，果梗是不是更容易被轻量方法提出来

注意：
离线图片没有深度，所以这里会自动退化成“纯 RGB 版粗验证”。
也就是说，这一版离线结果不能完全代表最终 RGB-D 效果，
但它非常适合先验证：
- 搜索轴定义是否合理
- 粗 ROI 是否跑偏
- 哪一步最值得先改
"""

from pathlib import Path
import cv2

from src import config
from src.pipeline.grape_pipeline import GrapePipeline


def main() -> None:
    """
    离线主函数。

    运行顺序很简单：
    1. 找到 test/images
    2. 初始化整条处理流水线
    3. 逐张读图
    4. 调用 process_frame()
    5. 保存三类结果图到 outputs/offline
    """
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

    print(f"\n离线验证完成，结果已保存到：{save_dir}")


if __name__ == "__main__":
    main()
