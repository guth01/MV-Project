"""
pipeline.py — Main basketball AI processing pipeline.

Usage:
    # Process a single video
    python pipeline.py --video ./input/game-clip.mp4

    # Process all videos in a directory
    python pipeline.py --video_dir ./input

    # Skip team classification (just detection + tracking)
    python pipeline.py --video ./input/game-clip.mp4 --no_teams

Prerequisites:
    1. pip install the required packages (see requirements.txt)
    2. Set ROBOFLOW_API_KEY and HF_TOKEN in .env
    3. Train the team classifier first:
       python train_team_classifier.py --input_dir ./input
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import supervision as sv
from tqdm import tqdm
from dotenv import load_dotenv

# ─── Project imports ─────────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import (
    INPUT_DIR, OUTPUT_DIR, TEAM_MODEL_PATH,
    PLAYER_CLASS_IDS,
)
from detectors import PlayerDetector
from trackers import PlayerTracker
from classifiers import TeamClassifierWrapper
from analyzers import ShotDetector
from annotators import FrameAnnotator
from ocr import JerseyNumberRecognizer


def load_env():
    """Load API keys from .env file."""
    dotenv_path = Path(__file__).resolve().parent / ".env"
    if dotenv_path.exists():
        load_dotenv(dotenv_path)
        print("[ENV] Loaded .env")
    else:
        print("[WARN] No .env found, relying on system environment variables.")

    # Map ROBOFLOW key to what the inference library expects
    rf_key = os.environ.get("ROBOFLOW")
    if rf_key and not os.environ.get("ROBOFLOW_API_KEY"):
        os.environ["ROBOFLOW_API_KEY"] = rf_key


def process_video(
    video_path: Path,
    detector: PlayerDetector,
    team_classifier: TeamClassifierWrapper | None,
    output_dir: Path,
):
    """
    Full pipeline for a single video:
      1. Detect players (RF-DETR)
      2. Track with ByteTrack
      3. Classify teams (if classifier is loaded)
      4. Detect shot events
      5. Annotate with team-colored bounding boxes
      6. Write output video + shot events JSON
    """
    video_name = video_path.stem
    output_video_path = output_dir / f"{video_name}-annotated.mp4"
    events_json_path = output_dir / f"{video_name}-shots.json"

    print(f"\n{'='*60}")
    print(f"Processing: {video_path.name}")
    print(f"{'='*60}")

    video_info = sv.VideoInfo.from_video_path(str(video_path))
    fps = video_info.fps

    # Init components
    tracker = PlayerTracker(frame_rate=fps)
    shot_detector = ShotDetector(fps=fps)
    annotator = FrameAnnotator()
    ocr_recognizer = JerseyNumberRecognizer(detector)

    # Frame generator
    frame_gen = sv.get_video_frames_generator(source_path=str(video_path))

    # ── Pass 1: Process all frames ───────────────────────────────────────
    with sv.VideoSink(str(output_video_path), video_info) as sink:
        for frame_index, frame in tqdm(
            enumerate(frame_gen), desc="  Processing frames", total=video_info.total_frames
        ):
            # 1. Detect ALL classes (for shot detection)
            all_detections = detector.detect_all(frame)

            # 2. Filter to player classes only
            player_detections = all_detections[
                np.isin(all_detections.class_id, PLAYER_CLASS_IDS)
            ]

            # 3. Track players (assigns tracker_id)
            player_detections = tracker.update(player_detections)

            # 4. Classify teams
            if team_classifier is not None and len(player_detections) > 0:
                team_ids = team_classifier.predict_for_detections(
                    frame, player_detections
                )
            else:
                # Default: all team 0
                team_ids = np.zeros(len(player_detections), dtype=int)

            # 5. Detect shot events (uses all_detections)
            shot_detector.update(frame_index, all_detections)

            # 6. Update OCR recognizer
            ocr_recognizer.update(frame, frame_index, player_detections)
            labels = ocr_recognizer.get_labels(player_detections.tracker_id)

            # Extract ball detections (classes 0: ball, 1: ball-in-basket)
            ball_detections = all_detections[np.isin(all_detections.class_id, [0, 1])]

            # 7. Annotate frame
            annotated_frame = annotator.annotate(
                frame, player_detections, team_ids, labels=labels, ball_detections=ball_detections
            )

            sink.write_frame(annotated_frame)

    # ── Save shot events ─────────────────────────────────────────────────
    shot_detector.save_events(events_json_path)

    # ── Compress with ffmpeg ─────────────────────────────────────────────
    compressed_path = output_dir / f"{video_name}-annotated-compressed.mp4"
    compress_cmd = (
        f'ffmpeg -y -loglevel error -i "{output_video_path}" '
        f'-vcodec libx264 -crf 28 "{compressed_path}"'
    )
    print(f"  Compressing: {compressed_path.name}")
    os.system(compress_cmd)

    print(f"  ✓ Output: {compressed_path}")
    print(f"  ✓ Events: {events_json_path}")

    # Clean up uncompressed if compressed exists
    if compressed_path.exists():
        output_video_path.unlink(missing_ok=True)

    tracker.reset()
    ocr_recognizer.reset()


def main():
    parser = argparse.ArgumentParser(
        description="Basketball AI Pipeline — Detect, Track, Classify, Detect Shots"
    )
    parser.add_argument(
        "--video", type=str, default=None,
        help="Path to a single input video"
    )
    parser.add_argument(
        "--video_dir", type=str, default=None,
        help="Directory containing input videos (processes all)"
    )
    parser.add_argument(
        "--output_dir", type=str, default=str(OUTPUT_DIR),
        help="Directory for output videos and JSON logs"
    )
    parser.add_argument(
        "--no_teams", action="store_true",
        help="Skip team classification (just detection + tracking)"
    )
    parser.add_argument(
        "--team_model", type=str, default=str(TEAM_MODEL_PATH),
        help="Path to the trained team classifier pickle"
    )
    args = parser.parse_args()

    # Load environment
    load_env()

    # Resolve video paths
    video_paths = []
    if args.video:
        vp = Path(args.video)
        if not vp.exists():
            print(f"[ERROR] Video not found: {vp}")
            sys.exit(1)
        video_paths.append(vp)
    elif args.video_dir:
        vd = Path(args.video_dir)
        video_paths = sorted([
            Path(p)
            for p in sv.list_files_with_extensions(str(vd), extensions=["mp4", "avi", "mov"])
        ])
    else:
        # Default: process all videos in INPUT_DIR
        video_paths = sorted([
            Path(p)
            for p in sv.list_files_with_extensions(str(INPUT_DIR), extensions=["mp4", "avi", "mov"])
        ])

    if not video_paths:
        print("[ERROR] No video files found. Use --video or --video_dir.")
        sys.exit(1)

    print(f"[INFO] Videos to process: {len(video_paths)}")

    # Output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load detector
    detector = PlayerDetector()

    # Load team classifier (if not skipped)
    team_classifier = None
    if not args.no_teams:
        team_model_path = Path(args.team_model)
        if team_model_path.exists():
            team_classifier = TeamClassifierWrapper()
            team_classifier.load(team_model_path)
        else:
            print(f"[WARN] Team model not found at {team_model_path}")
            print("       Run train_team_classifier.py first, or use --no_teams")
            print("       Proceeding without team classification.")

    # Process each video
    for vp in video_paths:
        process_video(vp, detector, team_classifier, output_dir)

    print(f"\n{'='*60}")
    print(f"[DONE] All {len(video_paths)} video(s) processed.")
    print(f"       Output directory: {output_dir}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
