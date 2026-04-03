"""
config.py — All constants and configuration for the basketball AI pipeline.
"""

from pathlib import Path
import os
from dotenv import load_dotenv

# ─── Load Environment Variables ──────────────────────────────────────────────
dotenv_path = Path(__file__).resolve().parent / ".env"
if dotenv_path.exists():
    load_dotenv(dotenv_path)

rf_key = os.environ.get("ROBOFLOW")
if rf_key and not os.environ.get("ROBOFLOW_API_KEY"):
    os.environ["ROBOFLOW_API_KEY"] = rf_key

# ─── Paths ───────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent
INPUT_DIR = PROJECT_ROOT / "boston-celtics-new-york-knicks-game-1"
OUTPUT_DIR = PROJECT_ROOT / "output"
MODELS_DIR = PROJECT_ROOT / "models"
TEAM_MODEL_PATH = MODELS_DIR / "team_classifier.pkl"

# ─── RF-DETR Player Detection ───────────────────────────────────────────────
PLAYER_DETECTION_MODEL_ID = "basketball-player-detection-3-ycjdo/4"
PLAYER_DETECTION_MODEL_CONFIDENCE = 0.4
PLAYER_DETECTION_MODEL_IOU_THRESHOLD = 0.9

# ─── Class IDs (from the RF-DETR model) ─────────────────────────────────────
# 0: ball
# 1: ball-in-basket
# 2: number
# 3: player
# 4: player-in-possession
# 5: player-jump-shot
# 6: player-layup-dunk
# 7: player-shot-block
# 8: referee
# 9: rim

PLAYER_CLASS_IDS = [3, 4, 5, 6, 7]  # all player-related classes
NUMBER_CLASS_ID = 2                    # jersey number class
BALL_IN_BASKET_CLASS_ID = 1
JUMP_SHOT_CLASS_ID = 5
LAYUP_DUNK_CLASS_ID = 6

# ─── Jersey Number OCR (SmolVLM2) ───────────────────────────────────────────
NUMBER_RECOGNITION_MODEL_ID = "basketball-jersey-numbers-ocr/1"
NUMBER_RECOGNITION_MODEL_PROMPT = "Read the number."
NUMBER_OCR_INTERVAL = 5             # run OCR every Nth frame
NUMBER_CONSECUTIVE_THRESHOLD = 3    # agree N times before locking a number
NUMBER_IOS_THRESHOLD = 0.9          # IoS threshold for matching number→player

# ─── ByteTrack Tracker ──────────────────────────────────────────────────────
TRACKER_ACTIVATION_THRESHOLD = 0.25
TRACKER_LOST_BUFFER = 30
TRACKER_MIN_MATCHING_THRESHOLD = 0.8

# ─── Team Classifier ────────────────────────────────────────────────────────
TEAM_CROP_STRIDE = 30       # sample every Nth frame for training crops
TEAM_CROP_SCALE_FACTOR = 0.4  # center crop scale to isolate jersey

TEAM_COLORS = {
    0: "#007A33",  # team 0 color (green — default mapping)
    1: "#006BB6",  # team 1 color (blue  — default mapping)
}

# ─── Shot Event Tracker ─────────────────────────────────────────────────────
SHOT_RESET_TIME_SECONDS = 1.7
SHOT_MIN_BETWEEN_STARTS_SECONDS = 0.5
SHOT_COOLDOWN_AFTER_MADE_SECONDS = 0.5

# ─── Annotation ─────────────────────────────────────────────────────────────
BOX_THICKNESS = 2
