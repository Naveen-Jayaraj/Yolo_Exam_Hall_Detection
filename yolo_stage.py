import os
from typing import List, Dict, Optional, Set

import cv2

# Ensure Ultralytics can write its config in a writable location.
_default_ultra_dir = os.path.join(os.getcwd(), ".ultralytics")
os.environ.setdefault("YOLO_CONFIG_DIR", _default_ultra_dir)
os.makedirs(os.environ["YOLO_CONFIG_DIR"], exist_ok=True)

from ultralytics import YOLO


class YoloStage:
    """Stage-2 YOLO object detector run only on suspicious regions."""

    def __init__(
        self,
        model_path: str,
        device: str = "cpu",
        conf: float = 0.25,
        iou: float = 0.45,
        class_filter: Optional[Set[str]] = None,
    ) -> None:
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"YOLO model not found: {model_path}")
        self.model = YOLO(model_path)
        self.device = device
        self.conf = conf
        self.iou = iou
        self.class_filter = {name.lower() for name in class_filter} if class_filter else None

    def predict(self, image_bgr) -> List[Dict[str, object]]:
        if image_bgr is None or image_bgr.size == 0:
            return []
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        results = self.model.predict(
            source=image_rgb,
            device=self.device,
            conf=self.conf,
            iou=self.iou,
            verbose=False,
        )
        detections = []
        if not results:
            return detections

        result = results[0]
        names = result.names
        if result.boxes is None:
            return detections

        for box in result.boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
            class_name = names.get(cls_id, str(cls_id))
            if self.class_filter and class_name.lower() not in self.class_filter:
                continue
            detections.append(
                {
                    "class": class_name,
                    "confidence": conf,
                    "bbox": [x1, y1, x2, y2],
                }
            )
        return detections
