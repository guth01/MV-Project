"""
annotators/__init__.py — Frame annotation (team-colored bounding boxes + jersey number labels).
"""

from typing import List

import numpy as np
import supervision as sv

from config import TEAM_COLORS, BOX_THICKNESS


def build_team_palette() -> sv.ColorPalette:
    """Build a 2-color palette from the configured team colors."""
    return sv.ColorPalette.from_hex([
        TEAM_COLORS[0],
        TEAM_COLORS[1],
    ])


class FrameAnnotator:
    """
    Draws team-colored bounding boxes and jersey number labels on a frame.
    No masks, no shading — just boxes and text.
    """

    def __init__(self):
        self.palette = build_team_palette()
        self.box_annotator = sv.BoxAnnotator(
            color=self.palette,
            thickness=BOX_THICKNESS,
            color_lookup=sv.ColorLookup.INDEX,
        )
        self.label_annotator = sv.LabelAnnotator(
            color=self.palette,
            text_color=sv.Color.WHITE,
            text_scale=0.6,
            color_lookup=sv.ColorLookup.INDEX,
        )
        self.ball_annotator = sv.BoxAnnotator(
            color=sv.Color.from_hex("#FF6600"),  # Orange color for the ball
            thickness=BOX_THICKNESS,
        )

    def annotate(
        self,
        frame: np.ndarray,
        detections: sv.Detections,
        team_ids: np.ndarray,
        labels: List[str] | None = None,
        ball_detections: sv.Detections | None = None,
    ) -> np.ndarray:
        """
        Draw team-colored bounding boxes (and optional jersey labels) on a
        copy of the frame.

        Args:
            frame: raw video frame (BGR, HWC).
            detections: player detections with tracker_id set.
            team_ids: array of team IDs (0 or 1), one per detection.
            labels: optional list of label strings (e.g. "#7") per detection.

        Returns:
            annotated copy of the frame.
        """
        annotated = frame.copy()
        annotated = self.box_annotator.annotate(
            scene=annotated,
            detections=detections,
            custom_color_lookup=team_ids,
        )
        if labels:
            annotated = self.label_annotator.annotate(
                scene=annotated,
                detections=detections,
                labels=labels,
                custom_color_lookup=team_ids,
            )
        
        if ball_detections is not None and len(ball_detections) > 0:
            annotated = self.ball_annotator.annotate(
                scene=annotated,
                detections=ball_detections,
            )
            
        return annotated
