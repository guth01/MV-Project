"""
train_team_classifier.py — Standalone script to train the team classifier.

Usage:
    python train_team_classifier.py --input_dir ./input --device cpu

This script:
  1. Scans all videos in INPUT_DIR
  2. Samples frames at a stride, detects players, crops jersey regions
  3. Fits SigLIP + UMAP + K-Means to cluster into 2 teams
  4. Saves the trained model to models/team_classifier.pkl

You can run this once before processing videos.
"""

import argparse
import sys
from pathlib import Path

import supervision as sv

# Ensure project root is on path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import INPUT_DIR, TEAM_MODEL_PATH, TEAM_CROP_STRIDE
from detectors import PlayerDetector
from classifiers import TeamClassifierWrapper


def main():
    parser = argparse.ArgumentParser(description="Train team classifier on video crops")
    parser.add_argument(
        "--input_dir", type=str, default=str(INPUT_DIR),
        help="Directory containing input .mp4 videos"
    )
    parser.add_argument(
        "--stride", type=int, default=TEAM_CROP_STRIDE,
        help="Sample every Nth frame for training crops"
    )
    parser.add_argument(
        "--device", type=str, default="cpu",
        help="Device for SigLIP embeddings (cpu or cuda)"
    )
    parser.add_argument(
        "--output", type=str, default=str(TEAM_MODEL_PATH),
        help="Where to save the trained classifier"
    )
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    if not input_dir.exists():
        print(f"[ERROR] Input directory not found: {input_dir}")
        sys.exit(1)

    video_paths = list(sv.list_files_with_extensions(
        str(input_dir), extensions=["mp4", "avi", "mov"]
    ))
    if not video_paths:
        print(f"[ERROR] No video files found in {input_dir}")
        sys.exit(1)

    video_paths = [Path(p) for p in video_paths]
    print(f"[INFO] Found {len(video_paths)} video(s) in {input_dir}")

    # 1. Load detector
    detector = PlayerDetector()

    # 2. Collect crops
    classifier = TeamClassifierWrapper(device=args.device)
    crops = classifier.collect_crops(video_paths, detector, stride=args.stride)

    if len(crops) < 10:
        print("[ERROR] Not enough crops collected. Check your videos / model.")
        sys.exit(1)

    # 3. Fit classifier
    classifier.fit(crops)

    # 4. Quick validation — show team split counts
    teams = classifier.predict(crops)
    team_0_count = int((teams == 0).sum())
    team_1_count = int((teams == 1).sum())
    print(f"[INFO] Team split: Team 0 = {team_0_count}, Team 1 = {team_1_count}")

    # 5. Save
    classifier.save(Path(args.output))
    print("[DONE] Team classifier trained and saved.")


if __name__ == "__main__":
    main()
