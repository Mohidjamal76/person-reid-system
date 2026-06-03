"""
Visualization Module.

Draws bounding boxes, local track IDs, and global IDs on video frames.
Creates a tiled multi-camera display.
"""

import cv2
import numpy as np
from config.config import Config


# Color palette for global IDs (BGR format, 20 distinct colors)
COLORS = [
    (0, 255, 0),      # Green
    (255, 0, 0),      # Blue
    (0, 0, 255),      # Red
    (255, 255, 0),    # Cyan
    (0, 255, 255),    # Yellow
    (255, 0, 255),    # Magenta
    (128, 255, 0),    # Spring Green
    (255, 128, 0),    # Light Blue
    (0, 128, 255),    # Orange
    (128, 0, 255),    # Purple
    (255, 255, 128),  # Light Cyan
    (128, 255, 255),  # Light Yellow
    (255, 128, 255),  # Pale Magenta
    (0, 200, 100),    # Teal
    (200, 100, 0),    # Steel Blue
    (100, 0, 200),    # Violet
    (200, 200, 0),    # Dark Cyan
    (0, 200, 200),    # Dark Yellow
    (200, 0, 200),    # Dark Magenta
    (100, 200, 100),  # Medium Green
]


def get_color(global_id: int) -> tuple:
    """Get a consistent color for a global ID."""
    return COLORS[global_id % len(COLORS)]


class Visualizer:
    """
    Multi-camera visualization with bounding box overlays.

    Supports tiled multi-camera display with global/local ID annotations.
    """

    def __init__(self):
        """Initialize the visualizer."""
        self.font = cv2.FONT_HERSHEY_SIMPLEX
        self.font_scale = Config.VIS_FONT_SCALE
        self.thickness = Config.VIS_BBOX_THICKNESS
        self.window_width = Config.VIS_WINDOW_WIDTH
        self.window_height = Config.VIS_WINDOW_HEIGHT

    def draw_detections(
        self,
        frame: np.ndarray,
        detections: list[dict],
        camera_id: int,
    ) -> np.ndarray:
        """
        Draw bounding boxes and IDs on a frame.

        Args:
            frame: BGR frame to annotate.
            detections: List of dicts with keys:
                - 'bbox': [x1, y1, x2, y2]
                - 'track_id': local track ID
                - 'global_id': cross-camera global ID
                - 'confidence': detection confidence (optional)
                - 'match_score': ReID match score (optional)
            camera_id: Camera identifier.

        Returns:
            Annotated frame.
        """
        annotated = frame.copy()

        # Draw camera label
        cam_label = f"Camera {camera_id}"
        cv2.putText(
            annotated, cam_label, (10, 30),
            self.font, 0.8, (255, 255, 255), 2, cv2.LINE_AA,
        )

        for det in detections:
            bbox = det["bbox"]
            x1, y1, x2, y2 = bbox
            track_id = det.get("track_id", -1)
            global_id = det.get("global_id", -1)
            match_score = det.get("match_score", 0.0)

            # Color by global ID
            color = get_color(global_id) if global_id > 0 else (200, 200, 200)

            # Draw bounding box
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, self.thickness)

            # Build label text
            label_parts = []
            if Config.VIS_SHOW_GLOBAL_ID and global_id > 0:
                label_parts.append(f"G:{global_id}")
            if Config.VIS_SHOW_LOCAL_ID:
                label_parts.append(f"L:{track_id}")
            if match_score > 0:
                label_parts.append(f"{match_score:.2f}")

            label = " | ".join(label_parts) if label_parts else ""

            if label:
                # Background rectangle for text readability
                (text_w, text_h), baseline = cv2.getTextSize(
                    label, self.font, self.font_scale, 1
                )
                cv2.rectangle(
                    annotated,
                    (x1, y1 - text_h - baseline - 6),
                    (x1 + text_w + 4, y1),
                    color, -1,
                )
                cv2.putText(
                    annotated, label,
                    (x1 + 2, y1 - baseline - 4),
                    self.font, self.font_scale, (0, 0, 0), 1, cv2.LINE_AA,
                )

        return annotated

    def create_tiled_display(
        self,
        frames: dict[int, np.ndarray],
    ) -> np.ndarray:
        """
        Create a tiled display of all camera views.

        Arranges cameras in a grid layout.

        Args:
            frames: Dict mapping camera_id → annotated frame.

        Returns:
            Single combined image.
        """
        if not frames:
            return np.zeros(
                (self.window_height, self.window_width, 3), dtype=np.uint8
            )

        n_cameras = len(frames)

        # Determine grid layout
        if n_cameras <= 1:
            cols, rows = 1, 1
        elif n_cameras <= 2:
            cols, rows = 2, 1
        elif n_cameras <= 4:
            cols, rows = 2, 2
        elif n_cameras <= 6:
            cols, rows = 3, 2
        elif n_cameras <= 9:
            cols, rows = 3, 3
        else:
            cols = int(np.ceil(np.sqrt(n_cameras)))
            rows = int(np.ceil(n_cameras / cols))

        # Calculate tile size
        tile_w = self.window_width // cols
        tile_h = self.window_height // rows

        # Build the grid
        canvas = np.zeros(
            (rows * tile_h, cols * tile_w, 3), dtype=np.uint8
        )

        sorted_ids = sorted(frames.keys())
        for idx, cam_id in enumerate(sorted_ids):
            row = idx // cols
            col = idx % cols

            frame = frames[cam_id]
            resized = cv2.resize(frame, (tile_w, tile_h))

            y_start = row * tile_h
            x_start = col * tile_w
            canvas[y_start:y_start + tile_h, x_start:x_start + tile_w] = resized

        return canvas

    def draw_stats_overlay(
        self,
        frame: np.ndarray,
        stats: dict,
    ) -> np.ndarray:
        """
        Draw performance and database stats on the frame.

        Args:
            frame: Frame to annotate.
            stats: Dict with keys like 'fps', 'total_identities', 'active_tracks'.

        Returns:
            Annotated frame.
        """
        annotated = frame.copy()
        h, w = annotated.shape[:2]

        # Stats panel in bottom-left
        y_offset = h - 20
        line_height = 22

        stats_lines = [
            f"Global IDs: {stats.get('total_identities', 0)}",
            f"Active Tracks: {stats.get('active_tracks', 0)}",
            f"FAISS Index: {stats.get('faiss_size', 0)}",
            f"FPS: {stats.get('fps', 0.0):.1f}",
        ]

        for line in reversed(stats_lines):
            cv2.putText(
                annotated, line,
                (10, y_offset),
                self.font, 0.5, (0, 255, 255), 1, cv2.LINE_AA,
            )
            y_offset -= line_height

        return annotated
