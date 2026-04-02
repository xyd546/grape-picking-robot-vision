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
    main([
        r"D:\YOLO_Projects\grape_dataset\grape.v1i.yolov8\grape_pick_roi_project_cn_tuner_merged_from_yours\grape_pick_roi_project_cn\outputs\offline\001_Conical_shape_black13_jpg.rf.cc70d17dcccb77c22cfac29f2a05ee19_04_tuning_pack.npz",
        r"D:\YOLO_Projects\grape_dataset\grape.v1i.yolov8\grape_pick_roi_project_cn_tuner_merged_from_yours\grape_pick_roi_project_cn\outputs\offline\002_Conical_shape_black1_jpg.rf.71b4c840fef03e41a7694016ad9107f6_04_tuning_pack.npz",
    ])
