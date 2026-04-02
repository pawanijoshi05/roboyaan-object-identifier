import time
from typing import List, Tuple

import cv2
from ultralytics import YOLO

from config import Config

# Type alias: list of (bbox_ltwh, confidence, class_name)
Detection = Tuple[List[float], float, str]


class ObjectDetector:
    """
    Wraps a YOLOv8 model for single-frame inference.

    Attributes
    ----------
    class_names : dict[int, str]
        Mapping from YOLO class-id to human-readable label.
    inference_ms : float
        Wall-clock inference time of the last ``detect()`` call (milliseconds).
    """

    def __init__(self) -> None:
        print(f"[Detector] Loading model: {Config.YOLO_MODEL} on {Config.DEVICE}")
        self.model = YOLO(Config.YOLO_MODEL)
        self.model.to(Config.DEVICE)

        # e.g. {0: 'person', 1: 'bicycle', 39: 'bottle', …}
        self.class_names: dict[int, str] = self.model.names
        self.inference_ms: float = 0.0

        print(f"[Detector] Loaded. {len(self.class_names)} classes available.")

    # ── Public API ─────────────────────────────────────────────────────────────

    def detect(self, frame: cv2.Mat) -> List[Detection]:
        """
        Run YOLOv8 on ``frame`` and return all detections.

        Returns
        -------
        list of ([x, y, w, h], conf, class_name)
            Bounding boxes in pixel coordinates, left-top-width-height format.
        """
        t0 = time.perf_counter()

        results = self.model.predict(
            frame,
            conf=Config.CONFIDENCE_THRESHOLD,
            iou=Config.IOU_THRESHOLD,
            device=Config.DEVICE,
            verbose=False,
        )[0]

        self.inference_ms = (time.perf_counter() - t0) * 1000.0

        detections: List[Detection] = []
        for box in results.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            conf     = float(box.conf[0])
            cls_id   = int(box.cls[0])
            cls_name = self.class_names.get(cls_id, "unknown").lower()
            detections.append(([x1, y1, x2 - x1, y2 - y1], conf, cls_name))

        return detections

    def get_available_classes(self) -> List[str]:
        """Return a sorted list of all YOLO class names (lowercase)."""
        return sorted(v.lower() for v in self.class_names.values())

    def classes_in_frame(self, detections: List[Detection]) -> List[str]:
        """Return unique class names present in a set of detections."""
        return sorted({d[2] for d in detections})

