# 🏀 Basketball AI Pipeline

Detect, track, and classify basketball players from video. Detects shot events (made/missed).

## Features
- **Player Detection** — RF-DETR model detects players, ball, rim, shot actions
- **Player Tracking** — ByteTrack assigns persistent IDs across frames  
- **Team Classification** — SigLIP embeddings + K-Means clusters players into 2 teams
- **Shot Detection** — Classifies made/missed shots from detected events
- **Annotated Output** — Team-colored bounding boxes on the output video

## Project Structure
```
basketbol/
├── config.py                     # All constants & configuration
├── pipeline.py                   # Main pipeline (CLI entry point)
├── train_team_classifier.py      # Standalone team classifier training
├── requirements.txt              # Python dependencies
├── .env                          # API keys (HF_TOKEN, ROBOFLOW)
├── detectors/
│   └── __init__.py               # RF-DETR detection wrapper
├── trackers/
│   └── __init__.py               # ByteTrack player tracker
├── classifiers/
│   └── __init__.py               # SigLIP team classifier
├── analyzers/
│   └── __init__.py               # Shot event detector
├── annotators/
│   └── __init__.py               # Bounding box annotator
├── models/                       # Saved classifier models
├── boston-celtics-.../            # Input videos
└── output/                       # Annotated videos + JSON logs
```

## Setup

### 1. Install dependencies
```bash
pip install -r requirements.txt
pip install git+https://github.com/roboflow/sports.git@feat/basketball
```

### 2. Set API keys
Your `.env` file should contain:
```
HF_TOKEN=hf_your_token_here
ROBOFLOW=your_roboflow_api_key
```

### 3. Install ffmpeg
Make sure `ffmpeg` is on your PATH (for video compression).

## Usage

### Step 1: Train the team classifier
Run this once on your input videos:
```bash
python train_team_classifier.py --input_dir "./boston-celtics-new-york-knicks-game-1"
```

### Step 2: Process videos
```bash
# Process all videos in the input directory
python pipeline.py

# Process a single video
python pipeline.py --video "./boston-celtics-new-york-knicks-game-1/some-clip.mp4"

# Skip team classification
python pipeline.py --no_teams
```

### Output
- `output/<video-name>-annotated-compressed.mp4` — Annotated video with team-colored bounding boxes
- `output/<video-name>-shots.json` — Shot events log (made/missed)

## Shot Events JSON Format
```json
[
  {
    "frame_index": 142,
    "time_seconds": 4.73,
    "event": "ShotEvent(type=MADE, ...)"
  }
]
```
