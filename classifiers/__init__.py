"""
classifiers/__init__.py — Team classification using SigLIP + K-Means.
"""

import pickle
from pathlib import Path
from typing import List, Optional

import numpy as np
import supervision as sv
from tqdm import tqdm

from config import (
    TEAM_CROP_STRIDE,
    TEAM_CROP_SCALE_FACTOR,
    PLAYER_CLASS_IDS,
    PLAYER_DETECTION_MODEL_CONFIDENCE,
    PLAYER_DETECTION_MODEL_IOU_THRESHOLD,
    TEAM_MODEL_PATH,
)


class TeamClassifierWrapper:
    """
    Wraps the `sports.TeamClassifier` (SigLIP + UMAP + K-Means).
    Provides train/predict/save/load functionality.
    """

    def __init__(self, device: str = "cpu"):
        from sports import TeamClassifier
        self.classifier = TeamClassifier(device=device)
        self._fitted = False

    def collect_crops(
        self,
        video_paths: List[Path],
        detector,
        stride: int = TEAM_CROP_STRIDE,
    ) -> List[np.ndarray]:
        """
        Iterate over videos, sample every `stride` frames,
        detect players, and extract center-jersey crops.
        """
        crops = []
        for video_path in video_paths:
            print(f"[TeamClassifier] Collecting crops from: {video_path.name}")
            frame_gen = sv.get_video_frames_generator(
                source_path=str(video_path), stride=stride
            )
            for frame in tqdm(frame_gen, desc=f"  {video_path.stem}"):
                detections = detector.detect_players(frame)
                boxes = sv.scale_boxes(xyxy=detections.xyxy, factor=TEAM_CROP_SCALE_FACTOR)
                for box in boxes:
                    crops.append(sv.crop_image(frame, box))

        print(f"[TeamClassifier] Collected {len(crops)} crops total.")
        return crops

    def fit(self, crops: List[np.ndarray]):
        """Train the SigLIP + K-Means team classifier on collected crops."""
        print("[TeamClassifier] Fitting classifier...")
        self.classifier.fit(crops)
        self._fitted = True
        print("[TeamClassifier] Classifier fitted.")

    def predict(self, crops: List[np.ndarray]) -> np.ndarray:
        """Predict team ID (0 or 1) for a list of crops."""
        if not self._fitted:
            raise RuntimeError("Classifier not fitted. Run fit() or load() first.")
        return np.array(self.classifier.predict(crops))

    def predict_for_detections(
        self, frame: np.ndarray, detections: sv.Detections
    ) -> np.ndarray:
        """Given a frame and player detections, return per-detection team IDs."""
        boxes = sv.scale_boxes(xyxy=detections.xyxy, factor=TEAM_CROP_SCALE_FACTOR)
        crops = [sv.crop_image(frame, box) for box in boxes]
        return self.predict(crops)

    def save(self, path: Optional[Path] = None):
        """Pickle the internal classifier to disk."""
        path = path or TEAM_MODEL_PATH
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self.classifier, f)
        print(f"[TeamClassifier] Saved to {path}")

    def load(self, path: Optional[Path] = None):
        """Load a previously trained classifier from disk."""
        path = path or TEAM_MODEL_PATH
        with open(path, "rb") as f:
            self.classifier = pickle.load(f)
        self._fitted = True
        print(f"[TeamClassifier] Loaded from {path}")
