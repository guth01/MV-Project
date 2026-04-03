"""
trackers/__init__.py — ByteTrack-based player tracker (CPU-friendly).
"""

import numpy as np
import supervision as sv

from config import (
    TRACKER_ACTIVATION_THRESHOLD,
    TRACKER_LOST_BUFFER,
    TRACKER_MIN_MATCHING_THRESHOLD,
)


class PlayerTracker:
    """
    Wraps supervision's ByteTrack for frame-by-frame player tracking.
    Assigns persistent tracker_id to each detection across frames.
    Works on CPU — no GPU required.
    """

    def __init__(self, frame_rate: int = 30):
        self.byte_tracker = sv.ByteTrack(
            track_activation_threshold=TRACKER_ACTIVATION_THRESHOLD,
            lost_track_buffer=TRACKER_LOST_BUFFER,
            minimum_matching_threshold=TRACKER_MIN_MATCHING_THRESHOLD,
            frame_rate=frame_rate,
        )

    def update(self, detections: sv.Detections) -> sv.Detections:
        """
        Feed player detections for one frame; returns the same detections
        with `tracker_id` populated.
        """
        return self.byte_tracker.update_with_detections(detections)

    def reset(self):
        """Call between videos to clear internal state."""
        self.byte_tracker.reset()
