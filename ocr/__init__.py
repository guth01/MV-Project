"""
ocr/__init__.py — Jersey number detection + recognition using SmolVLM2.
"""

from typing import List, Tuple, Optional

import cv2
import numpy as np
import supervision as sv
from inference import get_model

from config import (
    NUMBER_CLASS_ID,
    NUMBER_RECOGNITION_MODEL_ID,
    NUMBER_RECOGNITION_MODEL_PROMPT,
    NUMBER_OCR_INTERVAL,
    NUMBER_CONSECUTIVE_THRESHOLD,
    NUMBER_IOS_THRESHOLD,
)


def coords_above_threshold(
    matrix: np.ndarray, threshold: float, sort_desc: bool = True
) -> List[Tuple[int, int]]:
    """
    Return all (row_index, col_index) where value > threshold.
    Optionally sort by value descending.
    """
    A = np.asarray(matrix)
    rows, cols = np.where(A > threshold)
    pairs = list(zip(rows.tolist(), cols.tolist()))
    if sort_desc:
        pairs.sort(key=lambda rc: A[rc[0], rc[1]], reverse=True)
    return pairs


class JerseyNumberRecognizer:
    """
    Detects jersey numbers in frames and matches them to tracked players.

    Uses:
      - RF-DETR 'number' class detections
      - SmolVLM2 OCR model for digit recognition
      - IoS (Intersection over Smaller) matching to link numbers to players
      - ConsecutiveValueTracker for temporal validation
    """

    def __init__(self, detector):
        """
        Args:
            detector: PlayerDetector instance (shares the RF-DETR model).
        """
        from sports import ConsecutiveValueTracker

        print(f"[JerseyOCR] Loading local jersey model ({NUMBER_RECOGNITION_MODEL_ID})...")
        self.ocr_model = get_model(model_id=NUMBER_RECOGNITION_MODEL_ID)
        self.detector = detector
        self.validator = ConsecutiveValueTracker(n_consecutive=NUMBER_CONSECUTIVE_THRESHOLD)
        print("[JerseyOCR] Local model loaded.")

    def _detect_numbers(self, frame: np.ndarray) -> sv.Detections:
        """Detect 'number' class boxes in a frame."""
        all_dets = self.detector.detect_all(frame)
        return all_dets[all_dets.class_id == NUMBER_CLASS_ID]

    def _recognize_crops(self, frame: np.ndarray, number_detections: sv.Detections) -> List[str]:
        frame_h, frame_w = frame.shape[:2]
        padded_boxes = sv.clip_boxes(
            sv.pad_boxes(xyxy=number_detections.xyxy, px=10, py=10),
            (frame_w, frame_h),
        )

        crops = []
        for xyxy in padded_boxes:
            crop = sv.crop_image(frame, xyxy)
            if crop.size > 0:
                crop = sv.resize_image(crop, resolution_wh=(224, 224))
                # Keep as BGR numpy array — inference library handles conversion internally
                crops.append(crop)

        numbers = []
        for crop in crops:
            try:
                # Use local inference for jersey digit detection
                # This version (v1) returns standard digit bounding boxes (0-9)
                result = self.ocr_model.predict(crop)[0]
                
                # Check for standard detections in the output
                if hasattr(result, "predictions") and len(result.predictions) > 0:
                    # Sort detections by x-coordinate to handle multi-digit numbers (like '23')
                    preds = result.predictions
                    preds.sort(key=lambda p: p.x)
                    
                    # Concat classes (digits)
                    digits = "".join([str(p.class_name) for p in preds])
                    numbers.append(digits.strip())
                else:
                    numbers.append("")
            except Exception as e:
                print(f"[OCR] Local prediction failed: {e}")
                numbers.append("")

        return numbers

    def _match_numbers_to_players(
        self,
        frame: np.ndarray,
        player_detections: sv.Detections,
        number_detections: sv.Detections,
    ) -> List[Tuple[int, int]]:
        """
        Match number detections to player detections using box-based IoS.
        Returns list of (player_idx, number_idx) pairs.
        """
        if len(player_detections) == 0 or len(number_detections) == 0:
            return []

        frame_h, frame_w = frame.shape[:2]

        # Convert bounding boxes to masks for IoS calculation
        player_masks = sv.xyxy_to_mask(
            boxes=player_detections.xyxy, resolution_wh=(frame_w, frame_h)
        )
        number_masks = sv.xyxy_to_mask(
            boxes=number_detections.xyxy, resolution_wh=(frame_w, frame_h)
        )

        iou = sv.mask_iou_batch(
            masks_true=player_masks,
            masks_detection=number_masks,
            overlap_metric=sv.OverlapMetric.IOS,
        )

        return coords_above_threshold(iou, NUMBER_IOS_THRESHOLD)

    def update(
        self,
        frame: np.ndarray,
        frame_index: int,
        player_detections: sv.Detections,
    ):
        """
        Run number detection + OCR at configured intervals,
        match to players, and feed the validator.

        Call this every frame — it only runs OCR every N frames.
        """
        if frame_index % NUMBER_OCR_INTERVAL != 0:
            return

        number_detections = self._detect_numbers(frame)
        if len(number_detections) == 0:
            return

        # Recognize digits
        numbers = self._recognize_crops(frame, number_detections)

        # Match to players
        pairs = self._match_numbers_to_players(frame, player_detections, number_detections)
        if not pairs:
            return

        player_indices, number_indices = zip(*pairs)

        # Map player detection indices to tracker_ids
        if player_detections.tracker_id is None:
            return

        tracker_ids = [int(player_detections.tracker_id[i]) for i in player_indices]
        matched_numbers = [numbers[int(i)] for i in number_indices]

        self.validator.update(tracker_ids=tracker_ids, values=matched_numbers)

    def get_labels(self, tracker_ids: np.ndarray) -> List[str]:
        """
        Get validated jersey numbers for the given tracker IDs.
        Returns a list of strings — empty string if not yet validated.
        """
        if tracker_ids is None:
            return []
        validated = self.validator.get_validated(tracker_ids=tracker_ids)
        return [f"#{v}" if v else "" for v in validated]

    def reset(self):
        """Reset validator state for a new video."""
        from sports import ConsecutiveValueTracker
        self.validator = ConsecutiveValueTracker(n_consecutive=NUMBER_CONSECUTIVE_THRESHOLD)
