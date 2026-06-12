import numpy as np
from ultralytics import YOLO


class PersonDetector:
    """YOLO person detector with built-in ByteTrack tracking."""

    def __init__(self, model: str = "yolov8n.pt", conf: float = 0.4,
                 tracker: str = "bytetrack.yaml", device: str = "cpu"):
        self.model = YOLO(model)
        self.conf = conf
        self.tracker = tracker
        self.device = device

    def detect(self, frame: np.ndarray) -> list[dict]:
        """
        Detect and track persons in a single frame.

        Returns a list of dicts with:
            track_id, bbox [x1,y1,x2,y2], confidence
        """
        results = self.model.track(
            frame,
            classes=[0],
            conf=self.conf,
            tracker=self.tracker,
            device=self.device,
            persist=True,
            verbose=False,
        )
        detections = []
        for r in results:
            if r.boxes.id is None:
                continue
            for box, track_id, conf in zip(
                r.boxes.xyxy.cpu().numpy(),
                r.boxes.id.cpu().numpy().astype(int),
                r.boxes.conf.cpu().numpy(),
            ):
                x1, y1, x2, y2 = box.astype(int)
                # clip to frame bounds
                h, w = frame.shape[:2]
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)
                if x2 - x1 < 10 or y2 - y1 < 10:
                    continue
                detections.append({
                    "track_id": int(track_id),
                    "bbox": [x1, y1, x2, y2],
                    "confidence": float(conf),
                })
        return detections
