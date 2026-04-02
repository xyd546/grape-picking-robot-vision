"""
YOLOv8-seg 的简单封装。

目的：
把 Ultralytics 返回的结果，统一整理成你后面更容易使用的格式：
[
    {
        'bbox': [x1, y1, x2, y2],
        'score': 0.95,
        'cls': 0,
        'mask': bool(H, W)
    }
]

这样后面不管你是换成改进版 YOLO，还是换 TensorRT，
只要输出结构尽量保持一致，后面的代码基本不用大改。
"""

from typing import List, Dict, Any
import numpy as np
from ultralytics import YOLO


class YoloSegWrapper:
    def __init__(self, model_path: str, conf: float = 0.45, iou: float = 0.50):
        self.model = YOLO(model_path)
        self.conf = conf
        self.iou = iou

    def predict(self, image_bgr: np.ndarray) -> List[Dict[str, Any]]:
        """
        输入一张 BGR 图像，输出统一的实例列表。
        """
        results = self.model(image_bgr, conf=self.conf, iou=self.iou, verbose=False)
        output: List[Dict[str, Any]] = []

        if not results:
            return output

        r = results[0]
        if r.boxes is None or len(r.boxes) == 0:
            return output

        masks = None
        if r.masks is not None and r.masks.data is not None:
            masks = r.masks.data.detach().cpu().numpy()

        boxes_xyxy = r.boxes.xyxy.detach().cpu().numpy()
        scores = r.boxes.conf.detach().cpu().numpy()
        classes = r.boxes.cls.detach().cpu().numpy().astype(int)

        for i, box in enumerate(boxes_xyxy):
            x1, y1, x2, y2 = box.astype(int).tolist()
            instance = {
                "bbox": [x1, y1, x2, y2],
                "score": float(scores[i]),
                "cls": int(classes[i]),
                "mask": None,
            }

            # r.masks.data 给出的 mask 分辨率一般已经和输入图对齐
            if masks is not None and i < len(masks):
                mask = masks[i] > 0.5
                instance["mask"] = mask.astype(bool)

            output.append(instance)

        return output
