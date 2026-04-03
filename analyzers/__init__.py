"""
analyzers/__init__.py — Shot event detection (made/miss classification).
"""

import json
from pathlib import Path
from typing import List, Dict, Any, Optional

import numpy as np
import supervision as sv
from sports.basketball import ShotEventTracker

from config import (
    BALL_IN_BASKET_CLASS_ID,
    JUMP_SHOT_CLASS_ID,
    LAYUP_DUNK_CLASS_ID,
    SHOT_RESET_TIME_SECONDS,
    SHOT_MIN_BETWEEN_STARTS_SECONDS,
    SHOT_COOLDOWN_AFTER_MADE_SECONDS,
)


class ShotDetector:
    """
    Detects shot events (made / missed) using class-level signals from
    the RF-DETR model: player-jump-shot, player-layup-dunk, ball-in-basket.
    """

    def __init__(self, fps: int = 30):
        self.fps = fps
        self.tracker = ShotEventTracker(
            reset_time_frames=int(fps * SHOT_RESET_TIME_SECONDS),
            minimum_frames_between_starts=int(fps * SHOT_MIN_BETWEEN_STARTS_SECONDS),
            cooldown_frames_after_made=int(fps * SHOT_COOLDOWN_AFTER_MADE_SECONDS),
        )
        self.events: List[Dict[str, Any]] = []

    def update(self, frame_index: int, detections: sv.Detections) -> Optional[List]:
        """
        Call once per frame with ALL detections (not just player-filtered).
        Returns events if any shot was resolved on this frame, else None.
        """
        has_jump_shot = len(detections[detections.class_id == JUMP_SHOT_CLASS_ID]) > 0
        has_layup_dunk = len(detections[detections.class_id == LAYUP_DUNK_CLASS_ID]) > 0
        has_ball_in_basket = len(detections[detections.class_id == BALL_IN_BASKET_CLASS_ID]) > 0

        events = self.tracker.update(
            frame_index=frame_index,
            has_jump_shot=has_jump_shot,
            has_layup_dunk=has_layup_dunk,
            has_ball_in_basket=has_ball_in_basket,
        )

        if events:
            for event in events:
                record = {
                    "frame_index": frame_index,
                    "time_seconds": round(frame_index / self.fps, 2),
                    "event": str(event),
                }
                self.events.append(record)
                print(f"  [ShotDetector] Frame {frame_index}: {event}")
            return events
        return None

    def save_events(self, path: Path):
        """Save all shot events to a JSON file."""
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.events, f, indent=2)
        print(f"[ShotDetector] Saved {len(self.events)} events to {path}")

    def reset(self):
        """Reset state for a new video."""
        self.events = []
        # Reinitialize the tracker
        self.tracker = ShotEventTracker(
            reset_time_frames=int(self.fps * SHOT_RESET_TIME_SECONDS),
            minimum_frames_between_starts=int(self.fps * SHOT_MIN_BETWEEN_STARTS_SECONDS),
            cooldown_frames_after_made=int(self.fps * SHOT_COOLDOWN_AFTER_MADE_SECONDS),
        )
