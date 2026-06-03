"""
Central Configuration for Multi-Camera Multi-Object Tracking with ReID.

All tunable parameters are defined here for easy adjustment.
"""

import torch


class BaseBaseBaseBaseConfig:
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    CAMERA_SOURCES = [
        # "test_videos/cam1.mp4",
        # "test_videos/cam2.mp4",
        # "test_videos/A001_04271606_C167_fast_flip.mp4",
        "test_videos/A001_04271619_E363.mp4",
        "test_videos/A001_04271606_C167_fast_flip.mp4",
        # "test_videos/m_v.mp4",
        "test_videos/blue_K_colthes.mp4",
        # "test_videos/h_v_1.mp4",
        # "test_videos/h_v_2.mp4",
        # "http://192.168.100.8:8080/video"
    ]
    CAMERA_IDS = [1, 2, 3, 4]              # Human-readable camera IDs
    TARGET_FPS = 30                    # Max processing FPS per camera
    FRAME_WIDTH = 640                  # Resize width for processing
    FRAME_HEIGHT = 480                 # Resize height for processing
    YOLO_MODEL = "yolov8n.pt"          # Model variant: n/s/m/l/x
    YOLO_CONFIDENCE = 0.45             # Detection confidence threshold
    YOLO_IOU_THRESHOLD = 0.5           # NMS IoU threshold
    YOLO_PERSON_CLASS_ID = 0           # COCO class ID for "person"
    YOLO_IMG_SIZE = 640                # Inference image size
    DEEPSORT_MAX_AGE = 50              # Frames before a lost track is deleted
    DEEPSORT_N_INIT = 3                # Hits needed to confirm a new track
    DEEPSORT_MAX_IOU_DISTANCE = 0.7    # Max IoU distance for association
    DEEPSORT_MAX_COSINE_DISTANCE = 0.3 # Max cosine distance for appearance
    DEEPSORT_NN_BUDGET = 100           # Gallery size for appearance matching
    REID_MODEL_NAME = "osnet_ain_x1_0"     # OSNet variant
    REID_MODEL_WEIGHTS = "imagenet"    # Pretrained weights
    REID_EMBEDDING_DIM = 512           # Feature embedding dimension
    REID_INPUT_SIZE = (256, 128)       # (height, width) for ReID model
    REID_BATCH_SIZE = 32               # Batch processing size
    MATCH_THRESHOLD_SAME_CAM = 0.70    # Stricter threshold for same-camera tracking
    MATCH_THRESHOLD_DIFF_CAM = 0.50    # Looser threshold for cross-camera ReID
    MATCH_TEMPORAL_WINDOW = 30.0       # Seconds: max time gap for matching
    MATCH_MIN_EMBEDDINGS = 3          # Min embeddings before matching
    MAX_EMBEDDINGS_PER_IDENTITY = 50   # Rolling buffer size per person
    EMBEDDING_UPDATE_INTERVAL = 5      # Frames between embedding updates
    IDENTITY_EXPIRY_TIME = 300.0       # Seconds: expire unused identities
    FAISS_USE_GPU = torch.cuda.is_available()
    FAISS_NPROBE = 10                  # Search accuracy vs speed trade-off
    VIS_SHOW_LOCAL_ID = True           # Show per-camera track ID
    VIS_SHOW_GLOBAL_ID = True          # Show cross-camera global ID
    VIS_BBOX_THICKNESS = 2             # Bounding box line thickness
    VIS_FONT_SCALE = 0.6               # Text font scale
    VIS_WINDOW_WIDTH = 960             # Display window width
    VIS_WINDOW_HEIGHT = 540            # Display window height
    LOG_LEVEL = "INFO"
    LOG_DETECTIONS = False             # Log every detection to console

class BaseBaseBaseConfig(BaseBaseBaseBaseConfig):
    pass

class BaseBaseConfig(BaseBaseBaseConfig):
    pass

class BaseConfig(BaseBaseConfig):
    pass

class Config(BaseConfig):
    """Master configuration class for the MCMT-ReID system."""

    # ──────────────────────────────────────────────
    # Device
    # ──────────────────────────────────────────────
    pass

    # ──────────────────────────────────────────────
    # Camera / Input
    # ──────────────────────────────────────────────
    # List of video sources: file paths, RTSP URLs, or device indices


    # ──────────────────────────────────────────────
    # Detection (YOLOv8)
    # ──────────────────────────────────────────────

    # ──────────────────────────────────────────────
    # Tracking (DeepSORT)
    # ──────────────────────────────────────────────

    # ──────────────────────────────────────────────
    # ReID (OSNet)
    # ──────────────────────────────────────────────

    # ──────────────────────────────────────────────
    # Cross-Camera Matching
    # ──────────────────────────────────────────────

    # ──────────────────────────────────────────────
    # Global Identity Database
    # ──────────────────────────────────────────────

    # ──────────────────────────────────────────────
    # FAISS
    # ──────────────────────────────────────────────

    # ──────────────────────────────────────────────
    # Visualization
    # ──────────────────────────────────────────────

    # ──────────────────────────────────────────────
    # Logging
    # ──────────────────────────────────────────────
