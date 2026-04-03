"""
detectors/player_detector.py — RF-DETR detection wrapper.
"""

import numpy as np
import supervision as sv
from inference import get_model

from config import (
    PLAYER_DETECTION_MODEL_ID,
    PLAYER_DETECTION_MODEL_CONFIDENCE,
    PLAYER_DETECTION_MODEL_IOU_THRESHOLD,
    PLAYER_CLASS_IDS,
)


class PlayerDetector:
    """Wraps the Roboflow RF-DETR model for basketball player detection."""

    def __init__(self):
        print("[PlayerDetector] Loading RF-DETR model...")
        self.model = get_model(model_id=PLAYER_DETECTION_MODEL_ID)
        print("[PlayerDetector] Model loaded.")

    def detect_all(self, frame: np.ndarray) -> sv.Detections:
        """Run detection and return ALL classes (players, ball, rim, etc.)."""
        result = self.model.infer(
            frame,
            confidence=PLAYER_DETECTION_MODEL_CONFIDENCE,
            iou_threshold=PLAYER_DETECTION_MODEL_IOU_THRESHOLD,
        )[0]
        return sv.Detections.from_inference(result)

    def detect_players(self, frame: np.ndarray) -> sv.Detections:
        """Run detection and return only player-related detections."""
        detections = self.detect_all(frame)
        return detections[np.isin(detections.class_id, PLAYER_CLASS_IDS)]
