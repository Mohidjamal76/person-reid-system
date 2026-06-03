# Multi-Camera Multi-Object Tracking with Person Re-Identification

A production-ready real-time system for detecting, tracking, and re-identifying persons
across multiple camera streams. When the same person appears in different cameras,
they are assigned the **same Global ID**.

---

## 🏗️ Architecture

```
Camera Streams → YOLOv8 Detection → DeepSORT Tracking → OSNet ReID → FAISS Matching → Global ID
```

| Module       | Technology         | Purpose                              |
|--------------|--------------------|--------------------------------------|
| Detection    | YOLOv8 (Ultralytics) | Detect persons in each frame       |
| Tracking     | DeepSORT           | Maintain local track IDs per camera  |
| ReID         | OSNet (torchreid)  | Extract 512-D feature embeddings     |
| Matching     | FAISS + Cosine     | Fast cross-camera identity matching  |
| Database     | In-memory (thread-safe) | Global identity management      |

---

## 📁 Project Structure

```
New_MCMT/
├── config/
│   ├── __init__.py
│   └── config.py              # All configurable parameters
├── detection/
│   ├── __init__.py
│   └── detector.py            # YOLOv8 person detection
├── tracking/
│   ├── __init__.py
│   └── tracker.py             # DeepSORT multi-object tracking
├── reid/
│   ├── __init__.py
│   └── extractor.py           # OSNet feature extraction (512-D)
├── matching/
│   ├── __init__.py
│   └── matcher.py             # FAISS-based cross-camera matching
├── database/
│   ├── __init__.py
│   └── identity_db.py         # Global identity database
├── camera/
│   ├── __init__.py
│   └── stream.py              # Threaded multi-camera handler
├── visualization/
│   ├── __init__.py
│   └── display.py             # Bounding box overlay & tiled display
├── main.py                    # 🚀 Entry point — runs the pipeline
├── evaluate.py                # 📊 Metrics: IDF1, MOTA, threshold tuning
├── requirements.txt           # Dependencies
├── test_videos/               # Place test videos here
│   └── README.md
└── README.md                  # This file
```

---

## ⚡ Quick Start

### 1. Install Dependencies

```bash
# Create a virtual environment (recommended)
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Linux/Mac

# Install all dependencies
pip install -r requirements.txt

# If torchreid fails to install via pip, install from GitHub:
pip install git+https://github.com/KaiyangZhou/deep-person-reid.git
```

### 2. Prepare Test Videos

Place two video files in the `test_videos/` folder:
- `test_videos/cam1.mp4` — First camera view
- `test_videos/cam2.mp4` — Second camera view

### 3. Run the System

```bash
# Default: uses test_videos/cam1.mp4 and cam2.mp4
python main.py

# Custom video sources
python main.py --sources path/to/video1.mp4 path/to/video2.mp4

# RTSP camera streams
python main.py --sources rtsp://192.168.1.10/stream rtsp://192.168.1.11/stream

# Webcams (device indices)
python main.py --sources 0 1

# With custom parameters
python main.py --sources cam1.mp4 cam2.mp4 --threshold 0.80 --yolo-conf 0.50
```

### 4. Controls

| Key | Action                      |
|-----|-----------------------------|
| `q` | Quit the application        |
| `s` | Print system statistics     |
| `d` | Toggle detection logging    |
| ESC | Quit the application        |

---

## ⚙️ Configuration

All parameters are in `config/config.py`. Key settings:

| Parameter              | Default   | Description                         |
|------------------------|-----------|-------------------------------------|
| `YOLO_MODEL`           | yolov8n.pt | Detection model (n/s/m/l/x)       |
| `YOLO_CONFIDENCE`      | 0.45      | Detection confidence threshold      |
| `DEEPSORT_MAX_AGE`     | 50        | Frames before track deletion        |
| `REID_MODEL_NAME`      | osnet_x1_0 | ReID model variant                |
| `MATCH_THRESHOLD`      | 0.75      | Cosine similarity threshold (0.7–0.85) |
| `MATCH_TEMPORAL_WINDOW`| 30.0s     | Max time gap for cross-cam matching |
| `MAX_EMBEDDINGS_PER_IDENTITY` | 50 | Rolling buffer size per person     |
| `TARGET_FPS`           | 15        | Max processing FPS per camera       |

---

## 🔁 Pipeline Flow (Per Frame)

```
1. Capture frame from camera
       ↓
2. YOLOv8 detects persons → bounding boxes + confidence
       ↓
3. DeepSORT tracks detections → assigns local track IDs
       ↓
4. Crop each tracked person from the frame
       ↓
5. OSNet extracts 512-D embedding from each crop
       ↓
6. FAISS + DB match embedding ← temporal constraint
       ↓
7. If match found → assign existing Global ID
   If no match   → create new Global ID
       ↓
8. Update identity database (rolling embedding buffer)
       ↓
9. Draw bounding boxes, IDs, and stats on frame
       ↓
10. Display tiled multi-camera view
```

---

## 📊 Output Format

Each detection produces:

```json
{
    "camera_id": 1,
    "track_id": 5,
    "global_id": 2,
    "bbox": [120, 80, 200, 350],
    "match_score": 0.87
}
```

---

## 📈 Evaluation

### Compute Metrics

```bash
# Evaluate with ground truth
python evaluate.py --gt ground_truth.jsonl --pred predictions.jsonl

# Print failure analysis & improvement tips
python evaluate.py --analysis
```

### Metrics Explained

| Metric      | Description                                         |
|-------------|-----------------------------------------------------|
| **IDF1**    | ID F1-score — primary metric for cross-camera ReID  |
| **MOTA**    | Multiple Object Tracking Accuracy                   |
| **ID Switches** | Number of times a GT identity changed predicted ID |
| **Precision** | Fraction of predictions that match ground truth   |
| **Recall**  | Fraction of ground truth detected                   |

### Threshold Tuning

The `MATCH_THRESHOLD` is the most critical parameter:

| Threshold | Effect                                       |
|-----------|----------------------------------------------|
| **0.60**  | Aggressive matching — more merges, risk of wrong matches |
| **0.70**  | Balanced — good for similar camera setups    |
| **0.75**  | Default — good balance of precision/recall   |
| **0.80**  | Conservative — fewer false matches           |
| **0.85+** | Very strict — may fragment identities        |

---

## 🧠 Advanced Features

### Multi-Embedding Buffer
- Stores last 50 embeddings per person (configurable)
- Uses **best-match-in-buffer** strategy for robust matching
- Automatically recomputes average embedding

### Temporal Constraints
- Only matches identities seen within the last 30 seconds (configurable)
- Prevents incorrect matches across long time gaps

### FAISS Vector Search
- Uses **IndexFlatIP** (inner product on L2-normed vectors = cosine similarity)
- GPU acceleration when available
- Periodic index rebuilding to prune stale entries

### Thread Safety
- All camera streams run in independent threads
- Identity database uses locks for concurrent access
- Safe for any number of cameras

---

## 🐛 Troubleshooting

| Issue                        | Solution                                 |
|------------------------------|------------------------------------------|
| `torchreid` import error     | `pip install git+https://github.com/KaiyangZhou/deep-person-reid.git` |
| No GPU detected              | System uses CPU automatically            |
| Video file not found         | Check paths in `config/config.py` or use `--sources` |
| Too many ID switches         | Increase `MATCH_THRESHOLD` to 0.80+      |
| Too many separate Global IDs | Decrease `MATCH_THRESHOLD` to 0.65–0.70  |
| Low FPS                      | Use `yolov8n.pt`, reduce `YOLO_IMG_SIZE` |

---

## 📋 CLI Arguments

```
python main.py --help

Options:
  --sources          Video sources (files, RTSP URLs, device indices)
  --camera-ids       Camera IDs (match number of sources)
  --threshold        Match threshold (default: 0.75)
  --yolo-model       YOLO model variant (default: yolov8n.pt)
  --yolo-conf        YOLO confidence (default: 0.45)
  --max-age          DeepSORT max age (default: 50)
  --temporal-window  Temporal matching window in seconds (default: 30.0)
  --log-detections   Log every detection to console
  --width            Display window width (default: 960)
  --height           Display window height (default: 540)
```
