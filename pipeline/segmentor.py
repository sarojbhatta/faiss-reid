import numpy as np
import torch


class PersonSegmentor:
    """
    SAM2 image predictor used per-frame, prompted by YOLO bounding boxes.
    Falls back to a simple GrabCut segmentor if SAM2 is not installed.
    """

    def __init__(self, checkpoint: str, config: str, device: str = "cpu"):
        self.device = device
        self._predictor = self._load_sam2(checkpoint, config)

    def _load_sam2(self, checkpoint: str, config: str):
        try:
            from sam2.build_sam import build_sam2
            from sam2.sam2_image_predictor import SAM2ImagePredictor
            sam2 = build_sam2(config, checkpoint, device=self.device)
            predictor = SAM2ImagePredictor(sam2)
            print("SAM2 loaded.")
            return predictor
        except ImportError:
            print("SAM2 not installed — using GrabCut fallback.")
            return None

    def segment(self, frame: np.ndarray, bbox: list[int]) -> np.ndarray | None:
        """
        Returns a binary mask (H, W) for the person inside bbox,
        or None if segmentation fails.
        """
        if self._predictor is not None:
            return self._sam2_segment(frame, bbox)
        return self._grabcut_segment(frame, bbox)

    def _sam2_segment(self, frame: np.ndarray, bbox: list[int]) -> np.ndarray | None:
        import torch
        x1, y1, x2, y2 = bbox
        self._predictor.set_image(frame)
        box = np.array([[x1, y1, x2, y2]])
        with torch.inference_mode():
            masks, scores, _ = self._predictor.predict(
                point_coords=None,
                point_labels=None,
                box=box,
                multimask_output=False,
            )
        if masks is None or len(masks) == 0:
            return None
        return masks[0].astype(np.uint8)  # (H, W) binary

    def _grabcut_segment(self, frame: np.ndarray, bbox: list[int]) -> np.ndarray:
        import cv2
        x1, y1, x2, y2 = bbox
        mask = np.zeros(frame.shape[:2], np.uint8)
        bgd = np.zeros((1, 65), np.float64)
        fgd = np.zeros((1, 65), np.float64)
        rect = (x1, y1, x2 - x1, y2 - y1)
        cv2.grabCut(frame, mask, rect, bgd, fgd, 5, cv2.GC_INIT_WITH_RECT)
        binary = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 1, 0).astype(np.uint8)
        return binary
