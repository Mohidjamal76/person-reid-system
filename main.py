"""
Multi-Camera Multi-Object Tracking with Person Re-Identification.

Main pipeline that orchestrates:
    1. Multi-camera stream capture (async)
    2. Person detection (YOLOv8)
    3. Multi-object tracking (DeepSORT)
    4. Person crop extraction
    5. ReID embedding generation (OSNet)
    6. Cross-camera matching (FAISS + cosine similarity)
    7. Global ID assignment & management
    8. Real-time visualization

Usage:
    python main.py
    python main.py --sources video1.mp4 video2.mp4
    python main.py --sources rtsp://cam1/stream rtsp://cam2/stream
    python main.py --threshold 0.75 --max-age 50

Press 'q' to quit the application.
"""

import sys
import os
import time
import argparse
import threading
import numpy as np
import cv2
import collections

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config.config import Config
from detection.detector import PersonDetector
from tracking.tracker import MultiObjectTracker
from reid.extractor import ReIDExtractor
from matching.matcher import CrossCameraMatcher
from database.identity_db import GlobalIdentityDatabase
from camera.stream import MultiCameraManager
from visualization.display import Visualizer


class MCMTReIDPipeline:
    """
    Multi-Camera Multi-Target Re-Identification Pipeline.

    This is the central orchestrator that connects all modules:
    detection → tracking → ReID → matching → global ID assignment.
    """

    def __init__(self, sources: list = None, camera_ids: list = None):
        """
        Initialize the full MCMT-ReID pipeline.

        Args:
            sources: List of video sources (file paths, RTSP URLs, device indices).
                     Defaults to Config.CAMERA_SOURCES.
            camera_ids: List of camera IDs. Defaults to Config.CAMERA_IDS.
        """
        self.sources = sources or Config.CAMERA_SOURCES
        self.camera_ids = camera_ids or Config.CAMERA_IDS[:len(self.sources)]

        print("=" * 60)
        print(" Multi-Camera Multi-Object Tracking with Person ReID")
        print("=" * 60)
        print(f"Device: {Config.DEVICE}")
        print(f"Cameras: {len(self.sources)}")
        print(f"Match threshold: {Config.MATCH_THRESHOLD_DIFF_CAM} (cross) / {Config.MATCH_THRESHOLD_SAME_CAM} (same)")
        print("=" * 60)

        # Initialize all modules
        print("\n[Init] Loading modules...")

        self.detector = PersonDetector()
        self.reid = ReIDExtractor()
        self.matcher = CrossCameraMatcher()
        self.db = GlobalIdentityDatabase()
        self.camera_manager = MultiCameraManager()
        self.visualizer = Visualizer()

        # Per-camera trackers
        self.trackers: dict[int, MultiObjectTracker] = {}
        for cam_id in self.camera_ids:
            self.trackers[cam_id] = MultiObjectTracker(cam_id)

        # Frame counter for periodic tasks
        self._frame_counter = 0
        self._prune_interval = 300  # Prune every 300 frames
        self._rebuild_interval = 500  # Rebuild FAISS every 500 frames
        self._start_time = time.time()
        self._fps = 0.0
        self._running = False

        # Per-camera: track_id → frame_count since last embedding update
        self._embedding_update_counters: dict[tuple, int] = {}
        
        # Track-level embedding smoothing buffer
        self._track_embeddings_buffer: dict[tuple, collections.deque] = {}

        print("[Init] All modules loaded successfully!\n")

    def start_cameras(self) -> bool:
        """
        Start all camera streams.

        Returns:
            True if at least one camera was started successfully.
        """
        print("[Pipeline] Starting camera streams...")
        success_count = 0

        for source, cam_id in zip(self.sources, self.camera_ids):
            if self.camera_manager.add_camera(source, cam_id):
                success_count += 1
            else:
                print(f"[Pipeline] WARNING: Could not start camera {cam_id}: {source}")

        if success_count == 0:
            print("[Pipeline] ERROR: No cameras could be started!")
            return False

        # Wait for first frames
        time.sleep(1.0)
        print(f"[Pipeline] {success_count}/{len(self.sources)} cameras active\n")
        return True

    def process_camera(
        self,
        camera_id: int,
        frame: np.ndarray,
    ) -> tuple[np.ndarray, list[dict]]:
        """
        Run the full detection → tracking → ReID → matching pipeline
        for a single camera frame.

        Args:
            camera_id: Camera identifier.
            frame: BGR frame from this camera.

        Returns:
            (annotated_frame, detections_with_global_ids)
        """
        # ─── Step 1: Detect persons ────────────────────────────
        raw_detections = self.detector.detect(frame)

        # ─── Step 2: Track detections (DeepSORT) ───────────────
        tracker = self.trackers[camera_id]
        tracks = tracker.update(raw_detections, frame)

        # ─── Step 3: Extract crops & embeddings ────────────────
        results = []
        crops = []
        track_infos = []

        for track in tracks:
            bbox = track["bbox"]
            track_id = track["track_id"]

            # Crop the person from the frame
            crop = self.reid.crop_person(frame, bbox)
            if crop is not None:
                crops.append(crop)
                track_infos.append(track)

        # Batch extract embeddings for efficiency
        embeddings = self.reid.extract_batch(crops) if crops else []

        # ─── Step 4: Match & assign global IDs ─────────────────
        for i, (track_info, embedding) in enumerate(zip(track_infos, embeddings)):
            if embedding is None:
                continue

            track_id = track_info["track_id"]
            bbox = track_info["bbox"]
            key = (camera_id, track_id)

            # --- TRACK-LEVEL SMOOTHING ---
            # Buffer the raw embeddings to calculate a smoothed stable representation
            if key not in self._track_embeddings_buffer:
                self._track_embeddings_buffer[key] = collections.deque(maxlen=10)
            self._track_embeddings_buffer[key].append(embedding)

            # Compute running average of embeddings for this track
            smoothed_embedding = np.mean(list(self._track_embeddings_buffer[key]), axis=0)
            
            # Re-normalize the smoothed embedding to maintain unit length
            norm = np.linalg.norm(smoothed_embedding)
            if norm > 0:
                smoothed_embedding /= norm
            else:
                smoothed_embedding = embedding # fallback
            # ------------------------------

            # Check if this track already has a global ID
            existing_gid = self.db.get_global_id_for_track(camera_id, track_id)

            if existing_gid is not None:
                # Already assigned — update embedding periodically
                key = (camera_id, track_id)
                counter = self._embedding_update_counters.get(key, 0)

                if counter % Config.EMBEDDING_UPDATE_INTERVAL == 0:
                    self.db.update_identity(existing_gid, smoothed_embedding, camera_id, track_id)
                    self.matcher.add_embedding(smoothed_embedding, existing_gid, camera_id)

                self._embedding_update_counters[key] = counter + 1

                results.append({
                    "camera_id": camera_id,
                    "track_id": track_id,
                    "global_id": existing_gid,
                    "bbox": bbox,
                    "match_score": 1.0,
                })
            else:
                # New track — try to match globally using the smoothed representation
                global_id, match_score = self._match_globally(
                    smoothed_embedding, camera_id
                )

                if global_id is not None:
                    # Match found — assign existing global ID
                    print(f"[Match] Cam {camera_id} Track {track_id} -> Global {global_id} (Score: {match_score:.3f})")
                    self.db.update_identity(global_id, smoothed_embedding, camera_id, track_id)
                    self.matcher.add_embedding(smoothed_embedding, global_id, camera_id)
                else:
                    # No match — create new global identity
                    global_id = self.db.register_new_identity(
                        smoothed_embedding, camera_id, track_id
                    )
                    print(f"[New ID] Cam {camera_id} Track {track_id} -> Global {global_id} (Score: {match_score:.3f})")
                    self.matcher.add_embedding(smoothed_embedding, global_id, camera_id)
                    match_score = 0.0

                results.append({
                    "camera_id": camera_id,
                    "track_id": track_id,
                    "global_id": global_id,
                    "bbox": bbox,
                    "match_score": match_score,
                })

        # ─── Step 5: Draw visualization ────────────────────────
        annotated = self.visualizer.draw_detections(frame, results, camera_id)

        return annotated, results

    def _match_globally(
        self,
        embedding: np.ndarray,
        camera_id: int,
    ) -> tuple[int | None, float]:
        """
        Try to match an embedding against all known identities.

        Uses both FAISS (fast approximate) and direct DB comparison (robust).

        Args:
            embedding: L2-normalized 512-D feature vector.
            camera_id: Source camera ID.

        Returns:
            (global_id, similarity_score) or (None, 0.0).
        """
        # Strategy 1: FAISS fast search
        faiss_gid, faiss_score = self.matcher.query(embedding, camera_id)

        # Strategy 2: Direct DB comparison (best-match-in-buffer)
        db_gid, db_score = self.db.find_match(embedding, camera_id)

        # Take the best result from either strategy
        if faiss_score >= db_score and faiss_gid is not None:
            return faiss_gid, faiss_score
        elif db_gid is not None:
            return db_gid, db_score

        return None, max(faiss_score, db_score)

    def _periodic_maintenance(self):
        """Run periodic tasks: pruning, FAISS rebuild, stats logging."""
        self._frame_counter += 1

        # Prune expired identities
        if self._frame_counter % self._prune_interval == 0:
            self.db.prune_expired()

        # Rebuild FAISS index for accuracy
        if self._frame_counter % self._rebuild_interval == 0:
            identities = self.db.get_all_identities()
            identity_data = {}
            for gid, record in identities.items():
                identity_data[gid] = {
                    "embedding_buffer": list(record.embedding_buffer),
                }
            self.matcher.rebuild_index(identity_data)

    def run(self):
        """
        Main processing loop.

        Captures frames from all cameras, processes them through the pipeline,
        and displays the results in a tiled window.

        Frame pacing: targets Config.TARGET_FPS by sleeping after processing.
        If processing exceeds the frame budget, the frame is simply late —
        no burst catch-up is attempted to keep timing smooth.

        Press 'q' to quit.
        """
        if not self.start_cameras():
            return

        self._running = True
        print("[Pipeline] Starting main loop... Press 'q' to quit.\n")

        target_interval = 1.0 / Config.TARGET_FPS if Config.TARGET_FPS > 0 else 0
        self._fps = float(Config.TARGET_FPS)  # seed EMA with target

        try:
            while self._running:
                loop_start = time.time()

                # Get frames from all cameras
                frames = self.camera_manager.get_all_frames()

                if not frames:
                    time.sleep(0.01)
                    continue

                # Process each camera
                annotated_frames = {}
                all_detections = []

                for cam_id, frame in frames.items():
                    annotated, detections = self.process_camera(cam_id, frame)
                    annotated_frames[cam_id] = annotated
                    all_detections.extend(detections)

                # Periodic maintenance
                self._periodic_maintenance()

                # Create tiled display
                display = self.visualizer.create_tiled_display(annotated_frames)

                # Draw stats overlay
                stats = self.db.get_stats()
                stats["fps"] = self._fps
                stats["faiss_size"] = self.matcher.get_index_size()
                display = self.visualizer.draw_stats_overlay(display, stats)

                # Show the display
                cv2.imshow("MCMT-ReID System", display)

                # Log detections (optional)
                if Config.LOG_DETECTIONS and all_detections:
                    for det in all_detections:
                        print(f"  Cam:{det['camera_id']} "
                              f"Track:{det['track_id']} "
                              f"Global:{det['global_id']} "
                              f"BBox:{det['bbox']} "
                              f"Score:{det['match_score']:.3f}")

                # Handle key presses
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q') or key == 27:  # 'q' or ESC
                    print("\n[Pipeline] Quit signal received")
                    break
                elif key == ord('s'):
                    # Print stats on 's' key
                    self._print_stats()
                elif key == ord('d'):
                    # Toggle detection logging
                    Config.LOG_DETECTIONS = not Config.LOG_DETECTIONS
                    print(f"[Pipeline] Detection logging: {'ON' if Config.LOG_DETECTIONS else 'OFF'}")

                # ─── Frame pacing ──────────────────────────────────
                # Sleep for the remaining time to hit TARGET_FPS.
                # If processing already exceeded the budget, skip sleep
                # but do NOT try to catch up — just proceed normally.
                processing_time = time.time() - loop_start
                sleep_time = target_interval - processing_time
                if sleep_time > 0:
                    time.sleep(sleep_time)

                # ─── Smooth FPS (exponential moving average) ───────
                # EMA gives a stable readout instead of jumpy per-second resets.
                frame_time = time.time() - loop_start
                instant_fps = 1.0 / max(frame_time, 0.001)
                self._fps = 0.9 * self._fps + 0.1 * instant_fps

        except KeyboardInterrupt:
            print("\n[Pipeline] Interrupted by user")
        finally:
            self.shutdown()

    def _print_stats(self):
        """Print detailed system statistics."""
        stats = self.db.get_stats()
        runtime = time.time() - self._start_time

        print("\n" + "=" * 50)
        print(" MCMT-ReID System Statistics")
        print("=" * 50)
        print(f"  Runtime:           {runtime:.1f}s")
        print(f"  Pipeline FPS:      {self._fps:.1f}")
        print(f"  Total Global IDs:  {stats['total_identities']}")
        print(f"  Active Tracks:     {stats['active_tracks']}")
        print(f"  FAISS Index Size:  {self.matcher.get_index_size()}")
        print(f"  Frames Processed:  {self._frame_counter}")
        print(f"  Match Threshold:   {Config.MATCH_THRESHOLD_DIFF_CAM} (cross) / {Config.MATCH_THRESHOLD_SAME_CAM} (same)")
        print("=" * 50)

        # Print per-identity details
        identities = self.db.get_all_identities()
        for gid, record in identities.items():
            info = record.to_dict()
            print(f"  ID {gid}: seen in cams {info['cameras_seen']}, "
                  f"sightings={info['total_sightings']}, "
                  f"embeddings={info['embedding_count']}")
        print()

    def shutdown(self):
        """Clean shutdown of all resources."""
        self._running = False
        self.camera_manager.stop_all()
        cv2.destroyAllWindows()
        print("[Pipeline] Shutdown complete")


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Multi-Camera Multi-Object Tracking with Person ReID"
    )
    parser.add_argument(
        "--sources", nargs="+",
        default=None,
        help="Video sources (file paths, RTSP URLs, or device indices)"
    )
    parser.add_argument(
        "--camera-ids", nargs="+", type=int,
        default=None,
        help="Camera IDs (must match number of sources)"
    )
    parser.add_argument(
        "--threshold", type=float,
        default=None,
        help=f"Match threshold (default: {Config.MATCH_THRESHOLD_DIFF_CAM})"
    )
    parser.add_argument(
        "--yolo-model", type=str,
        default=None,
        help=f"YOLO model variant (default: {Config.YOLO_MODEL})"
    )
    parser.add_argument(
        "--yolo-conf", type=float,
        default=None,
        help=f"YOLO confidence threshold (default: {Config.YOLO_CONFIDENCE})"
    )
    parser.add_argument(
        "--max-age", type=int,
        default=None,
        help=f"DeepSORT max age (default: {Config.DEEPSORT_MAX_AGE})"
    )
    parser.add_argument(
        "--temporal-window", type=float,
        default=None,
        help=f"Temporal matching window in seconds (default: {Config.MATCH_TEMPORAL_WINDOW})"
    )
    parser.add_argument(
        "--log-detections", action="store_true",
        help="Log every detection to console"
    )
    parser.add_argument(
        "--width", type=int, default=None,
        help=f"Display window width (default: {Config.VIS_WINDOW_WIDTH})"
    )
    parser.add_argument(
        "--height", type=int, default=None,
        help=f"Display window height (default: {Config.VIS_WINDOW_HEIGHT})"
    )

    return parser.parse_args()


def main():
    """Entry point."""
    args = parse_args()

    # Override config with CLI arguments
    if args.threshold is not None:
        Config.MATCH_THRESHOLD_DIFF_CAM = args.threshold
    if args.yolo_model is not None:
        Config.YOLO_MODEL = args.yolo_model
    if args.yolo_conf is not None:
        Config.YOLO_CONFIDENCE = args.yolo_conf
    if args.max_age is not None:
        Config.DEEPSORT_MAX_AGE = args.max_age
    if args.temporal_window is not None:
        Config.MATCH_TEMPORAL_WINDOW = args.temporal_window
    if args.log_detections:
        Config.LOG_DETECTIONS = True
    if args.width is not None:
        Config.VIS_WINDOW_WIDTH = args.width
    if args.height is not None:
        Config.VIS_WINDOW_HEIGHT = args.height

    # Determine sources
    sources = args.sources
    camera_ids = args.camera_ids

    if sources is not None:
        # Convert numeric strings to integers (device indices)
        processed = []
        for s in sources:
            try:
                processed.append(int(s))
            except ValueError:
                processed.append(s)
        sources = processed

    # Create and run the pipeline
    pipeline = MCMTReIDPipeline(sources=sources, camera_ids=camera_ids)
    pipeline.run()


if __name__ == "__main__":
    main()
