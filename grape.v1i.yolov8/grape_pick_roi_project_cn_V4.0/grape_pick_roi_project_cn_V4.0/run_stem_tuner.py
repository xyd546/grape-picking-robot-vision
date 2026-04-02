"""
滑块调参入口。

推荐用法：
1. 先运行 run_offline.py 生成 outputs/offline 下的 *_04_tuning_pack.npz
2. 再运行本脚本：
   python run_stem_tuner.py
   或者
   python run_stem_tuner.py pathA.npz pathB.npz
"""
from src.vision.stem_tuner import main

if __name__ == "__main__":
    main()
