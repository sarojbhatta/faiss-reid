"""
recognize.py  —  recognition mode

Reads a video, identifies every person against the database, draws their
silhouette in a unique color and their name as a label, and writes an
annotated output video.

Usage:
    python scripts/recognize.py --video data/videos/clip2_2m04s.mp4
    python scripts/recognize.py --video data/videos/clip2_2m04s.mp4 --out data/output/annotated.mp4
"""

import argparse
import sys
import os
os.environ["GLOG_minloglevel"] = "3"
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import cv2
import numpy as np
import yaml
from collections import defaultdict

from pipeline.detector import PersonDetector
from pipeline.segmentor import PersonSegmentor
from pipeline.pose import PoseEstimator
from pipeline.features import FeatureExtractor
from pipeline.gait import GaitEncoder
from pipeline.embedder import AppearanceEmbedder
from pipeline.database import IdentityDatabase


# Distinct BGR colors — one per identity slot
PALETTE = [
    (0, 200, 255),   # yellow
    (0, 128, 255),   # orange
    (255, 80, 80),   # blue
    (80, 255, 80),   # green
    (255, 80, 255),  # magenta
    (80, 255, 255),  # cyan
    (200, 200, 0),   # teal
    (0, 80, 255),    # red-orange
]
UNKNOWN_COLOR = (140, 140, 140)
RESOLVE_AFTER  = 5   # appearance samples before first identity query
RECHECK_EVERY  = 20  # re-query every N heavy frames to improve confidence over time
HEAVY_SKIP     = 4   # run SAM2 + pose + embed every Nth frame; reuse cache otherwise


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def project_mask(mask_crop: np.ndarray, bbox: list[int],
                 frame_h: int, frame_w: int) -> np.ndarray:
    """Stretch a cached mask crop to a (possibly different) bbox and place on full frame."""
    x1, y1, x2, y2 = bbox
    h, w = max(y2 - y1, 1), max(x2 - x1, 1)
    resized = cv2.resize(mask_crop, (w, h), interpolation=cv2.INTER_NEAREST)
    full = np.zeros((frame_h, frame_w), dtype=np.uint8)
    full[y1:y2, x1:x2] = resized
    return full


def draw_silhouette(frame: np.ndarray, mask: np.ndarray, color: tuple, alpha: float = 0.45):
    overlay = frame.copy()
    overlay[mask > 0] = color
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)


def draw_label(frame: np.ndarray, text: str, bbox: list[int], color: tuple):
    x1, y1 = bbox[0], bbox[1]
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale, thick = 0.65, 2
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thick)
    pad = 4
    top = max(y1 - th - 2 * pad, 0)
    cv2.rectangle(frame, (x1, top), (x1 + tw + 2 * pad, top + th + 2 * pad), color, -1)
    cv2.putText(frame, text, (x1 + pad, top + th + pad), font, scale, (255, 255, 255), thick, cv2.LINE_AA)


def recognize_video(video_path: str, output_path: str, cfg: dict):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open: {video_path}")

    fps    = cap.get(cv2.CAP_PROP_FPS) or 30
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Write to a temp AVI (MJPG always works with OpenCV),
    # then re-encode to MP4 with ffmpeg at the end.
    tmp_path = output_path.rsplit(".", 1)[0] + "_tmp.avi"
    writer = cv2.VideoWriter(tmp_path, cv2.VideoWriter_fourcc(*"MJPG"), fps, (width, height))

    # ── Pipeline ───────────────────────────────────────────────────────────────
    det_cfg = cfg["detection"]
    detector = PersonDetector(det_cfg["model"], det_cfg["confidence"],
                              det_cfg["tracker"], det_cfg["device"])

    seg_cfg = cfg["segmentation"]
    segmentor = PersonSegmentor(seg_cfg["checkpoint"], seg_cfg["config"], seg_cfg["device"])

    pose_cfg = cfg["pose"]
    pose_estimator = PoseEstimator(pose_cfg["model_complexity"],
                                   pose_cfg["min_detection_confidence"],
                                   pose_cfg["min_tracking_confidence"])

    feat_cfg = cfg["features"]
    extractor    = FeatureExtractor(feat_cfg["min_visibility"])
    gait_encoder = GaitEncoder()

    emb_cfg = cfg["embedding"]
    embedder = AppearanceEmbedder(emb_cfg["model"], emb_cfg.get("weights"),
                                  emb_cfg["device"], emb_cfg.get("fallback_torchvision", True))

    db_cfg = cfg["database"]
    db = IdentityDatabase(db_cfg["path"], db_cfg["faiss_index"],
                          match_threshold=db_cfg["match_threshold"],
                          appearance_weight=db_cfg["appearance_weight"],
                          skeletal_weight=db_cfg["skeletal_weight"],
                          gait_weight=db_cfg["gait_weight"])

    # ── Per-track state ────────────────────────────────────────────────────────
    track_app_vecs:      dict[int, list[np.ndarray]] = defaultdict(list)
    track_skel_vecs:     dict[int, list[np.ndarray]] = defaultdict(list)
    track_landmark_seqs: dict[int, list]             = defaultdict(list)
    track_identity:      dict[int, tuple[str, tuple]] = {}
    track_best_sim:      dict[int, float] = {}          # best sim seen per track so far
    track_heavy_count:   dict[int, int]   = defaultdict(int)  # heavy frames processed per track
    # Store mask as a crop so it can be stretched to the current bbox on skipped frames
    track_last_mask:     dict[int, tuple[np.ndarray, list[int]] | None] = {}  # (mask_crop, bbox)
    identity_colors:     dict[str, tuple] = {}
    color_idx = 0

    def resolve(tid: int):
        nonlocal color_idx
        if not track_app_vecs[tid]:
            return
        app_vec  = np.mean(track_app_vecs[tid],  axis=0).astype(np.float32)
        skel_vec = np.mean(track_skel_vecs[tid],  axis=0).astype(np.float32) \
                   if track_skel_vecs[tid] else np.zeros(7, np.float32)
        gait_vec = gait_encoder.encode(track_landmark_seqs[tid])

        hits_raw = db.query(app_vec, skel_vec, gait=gait_vec, top_k=1, ignore_threshold=True)
        hits     = db.query(app_vec, skel_vec, gait=gait_vec, top_k=1)

        if hits_raw:
            _, raw_name, raw_sim = hits_raw[0]
            prev_best = track_best_sim.get(tid, -1)
            if raw_sim > prev_best:
                track_best_sim[tid] = raw_sim
                print(f"  Track {tid}: '{raw_name}' sim={raw_sim:.4f} "
                      f"({'MATCHED' if hits else f'below threshold {db.threshold}'})"
                      f"{' ↑ improved' if prev_best >= 0 else ''}")
        else:
            print(f"  Track {tid}: no entries in DB")
            return

        if hits:
            _, name, sim = hits[0]
            label = f"{name} ({sim:.2f})"
        else:
            name, label = "unknown", f"? ({hits_raw[0][2]:.2f})"  # show raw sim even if below threshold

        if name not in identity_colors:
            identity_colors[name] = PALETTE[color_idx % len(PALETTE)] if name != "unknown" else UNKNOWN_COLOR
            if name != "unknown":
                color_idx += 1
        track_identity[tid] = (label, identity_colors[name])

    # ── Main loop ──────────────────────────────────────────────────────────────
    frame_idx = 0
    print(f"\nRecognizing: {video_path}  →  {output_path}")

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1
        annotated = frame.copy()

        detections = detector.detect(frame)
        frame_h = frame.shape[0]

        run_heavy = (frame_idx % HEAVY_SKIP == 0)
        fh, fw = frame.shape[:2]

        for det in detections:
            tid  = det["track_id"]
            bbox = det["bbox"]

            if run_heavy:
                # ── Always accumulate features on heavy frames ─────────────────
                raw_mask = segmentor.segment(frame, bbox)
                if raw_mask is not None:
                    x1, y1, x2, y2 = bbox
                    track_last_mask[tid] = (raw_mask[y1:y2, x1:x2].copy(), bbox)

                app_vec = embedder.embed(frame, bbox, mask=raw_mask)
                if app_vec is not None:
                    track_app_vecs[tid].append(app_vec)

                landmarks = pose_estimator.estimate(frame, bbox)
                track_landmark_seqs[tid].append(landmarks)
                feats = extractor.extract(landmarks, frame_h)
                if feats is not None:
                    track_skel_vecs[tid].append(extractor.to_vector(feats))

                track_heavy_count[tid] += 1
                n = track_heavy_count[tid]

                # Re-query: first time after RESOLVE_AFTER, then every RECHECK_EVERY frames
                if n == RESOLVE_AFTER or (n > RESOLVE_AFTER and (n - RESOLVE_AFTER) % RECHECK_EVERY == 0):
                    resolve(tid)

            # Reconstruct mask at current bbox — follows the person on skipped frames
            label, color = track_identity.get(tid, ("...", UNKNOWN_COLOR))
            cached = track_last_mask.get(tid)
            if cached is not None:
                mask_crop, _ = cached
                mask = project_mask(mask_crop, bbox, fh, fw)
            else:
                mask = None
            if mask is not None:
                draw_silhouette(annotated, mask, color)
            else:
                # Fallback: just shade the bounding box
                x1, y1, x2, y2 = bbox
                roi = annotated[y1:y2, x1:x2]
                overlay = roi.copy()
                overlay[:] = color
                cv2.addWeighted(overlay, 0.3, roi, 0.7, 0, roi)

            draw_label(annotated, label, bbox, color)

        writer.write(annotated)
        pct = frame_idx / total * 100
        print(f"\r  {pct:5.1f}%  frame {frame_idx}/{total}", end="", flush=True)

    print()
    cap.release()
    writer.release()
    pose_estimator.close()
    db.close()

    # Re-encode AVI → MP4 with ffmpeg for native macOS playback
    import subprocess, shutil
    if shutil.which("ffmpeg"):
        subprocess.run(
            ["ffmpeg", "-y", "-i", tmp_path, "-vcodec", "libx264",
             "-crf", "23", "-preset", "fast", output_path],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        os.remove(tmp_path)
    else:
        os.rename(tmp_path, output_path.rsplit(".", 1)[0] + ".avi")
        output_path = output_path.rsplit(".", 1)[0] + ".avi"

    print(f"Saved → {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Recognize persons in a video and annotate it.")
    parser.add_argument("--video",  required=True, help="Input video path")
    parser.add_argument("--out",    default=None,  help="Output video path (default: data/output/<input_name>)")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    if args.out is None:
        base = os.path.splitext(os.path.basename(args.video))[0]
        args.out = f"data/output/{base}_recognized.mp4"

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    cfg = load_config(args.config)
    recognize_video(args.video, args.out, cfg)


if __name__ == "__main__":
    main()
