"""
ocr/__init__.py — Jersey number recognition using EasyOCR.

Lightweight alternative to SmolVLM2 — runs on CPU without freezing the system.
"""

from typing import List, Tuple

import numpy as np
import cv2
import supervision as sv
import easyocr

from config import (
    NUMBER_CLASS_ID,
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
      - RF-DETR 'number' class detections (local, lightweight)
      - EasyOCR for digit recognition (CPU, lightweight)
      - IoS (Intersection over Smaller) matching to link numbers to players
      - ConsecutiveValueTracker for temporal validation
    """

    def __init__(self, detector):
        """
        Args:
            detector: PlayerDetector instance (shares the RF-DETR model).
        """
        from sports import ConsecutiveValueTracker

        print("[JerseyOCR] Loading EasyOCR reader (digits only, CPU)...")
        self.reader = easyocr.Reader(
            ['en'],
            gpu=False,
            verbose=False,
        )
        self.detector = detector
        self.validator = ConsecutiveValueTracker(n_consecutive=NUMBER_CONSECUTIVE_THRESHOLD)
        print("[JerseyOCR] EasyOCR ready.")

    def _detect_numbers(self, frame: np.ndarray) -> sv.Detections:
        """Detect 'number' class boxes in a frame (runs locally via RF-DETR)."""
        all_dets = self.detector.detect_all(frame)
        return all_dets[all_dets.class_id == NUMBER_CLASS_ID]

    def _recognize_crops(self, frame: np.ndarray, number_detections: sv.Detections) -> List[str]:
        """Run EasyOCR on each number crop to read the jersey digit(s)."""
        frame_h, frame_w = frame.shape[:2]
        padded_boxes = sv.clip_boxes(
            sv.pad_boxes(xyxy=number_detections.xyxy, px=10, py=10),
            (frame_w, frame_h),
        )

        crops = [
            sv.crop_image(frame, xyxy)
            for xyxy in padded_boxes
        ]

        numbers = []
        for crop in crops:
            try:
                # Preprocess for better OCR (especially dark blue jerseys vs white jerseys)
                # 1. Convert to grayscale to remove color dependence
                gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                # 2. Upscale maintaining aspect ratio (prevents distortion)
                gray = cv2.resize(gray, None, fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC)
                # 3. Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
                # This makes light text brighter and dark text darker, normalizing different jerseys
                clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
                gray = clahe.apply(gray)
                # 4. Apply slight blur to reduce pixelation/noise from upscaling
                gray = cv2.GaussianBlur(gray, (3, 3), 0)

                # Read digits only — allowlist speeds up recognition
                results = self.reader.readtext(
                    gray,
                    detail=0,
                    allowlist='0123456789',
                    paragraph=True,
                )
                # Join all detected text fragments
                text = "".join(results).strip() if results else ""
                numbers.append(text)
            except Exception as e:
                print(f"[OCR] EasyOCR failed: {e}")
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

        # Recognize digits via EasyOCR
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
