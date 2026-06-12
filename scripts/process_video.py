"""
process_video.py  —  main ingestion pipeline

For each video:
  1. Detect + track persons (YOLO + ByteTrack)
  2. Segment each person (SAM2 or GrabCut fallback)
  3. Estimate pose (MediaPipe)
  4. Accumulate skeletal features + silhouettes per track
  5. After video ends, show a thumbnail strip for each new person
     and prompt for a name interactively.

Usage:
    python scripts/process_video.py --video data/videos/clip.mp4
    python scripts/process_video.py --video data/videos/clip.mp4 --no-display
"""

import argparse
import sys
import os
os.environ["GLOG_minloglevel"] = "3"       # suppress MediaPipe/glog telemetry noise
os.environ["MEDIAPIPE_DISABLE_GPU"] = "0"
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import cv2
import numpy as np
import yaml
from tqdm import tqdm
from collections import defaultdict

from pipeline.detector import PersonDetector
from pipeline.segmentor import PersonSegmentor
from pipeline.pose import PoseEstimator
from pipeline.features import FeatureExtractor
from pipeline.gait import GaitEncoder
from pipeline.embedder import AppearanceEmbedder
from pipeline.database import IdentityDatabase

THUMB_H = 256   # height of each thumbnail in the strip
THUMB_W = 128   # width
MAX_THUMBS = 6  # max crops shown per person


def load_config(path: str = "config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def make_strip(crops: list[np.ndarray]) -> np.ndarray:
    """Resize crops to fixed size and lay them side-by-side."""
    thumbs = [cv2.resize(c, (THUMB_W, THUMB_H)) for c in crops[:MAX_THUMBS]]
    # Pad to MAX_THUMBS with grey placeholders so strip width is constant
    placeholder = np.full((THUMB_H, THUMB_W, 3), 60, dtype=np.uint8)
    while len(thumbs) < MAX_THUMBS:
        thumbs.append(placeholder)
    return np.hstack(thumbs)


def prompt_name(tid: int, strip: np.ndarray | None, display: bool) -> str:
    """Show the strip (if display=True) and ask for a name in the terminal."""
    win = f"Track {tid}  —  press any key after entering name"
    if display and strip is not None:
        cv2.imshow(win, strip)
        cv2.waitKey(1)   # render without blocking

    raw = input(f"\n  Name for person in track {tid} (Enter to skip): ").strip()

    if display:
        cv2.destroyWindow(win)

    return raw if raw else f"person_{tid}"


def merge_tracks(
    track_appearance_vecs: dict[int, list[np.ndarray]],
    track_skeletal_vecs: dict[int, list[np.ndarray]],
    threshold: float,
) -> dict[int, list[int]]:
    """
    Cluster track IDs by appearance similarity.
    Uses all tracks that have ANY data (skeletal or appearance) as source of truth,
    so tracks without appearance vectors still appear as their own group.
    Returns {representative_tid: [tid, tid, ...]} groupings.
    """
    tids = list(set(track_appearance_vecs.keys()) | set(track_skeletal_vecs.keys()))
    mean_vecs: dict[int, np.ndarray] = {}
    for tid in tids:
        vecs = track_appearance_vecs[tid]
        if vecs:
            v = np.mean(vecs, axis=0).astype(np.float32)
            mean_vecs[tid] = v / (np.linalg.norm(v) + 1e-6)

    # Union-Find
    parent = {tid: tid for tid in tids}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, ti in enumerate(tids):
        for tj in tids[i + 1:]:
            if ti not in mean_vecs or tj not in mean_vecs:
                continue
            sim = float(np.dot(mean_vecs[ti], mean_vecs[tj]))
            if sim >= threshold:
                parent[find(ti)] = find(tj)

    groups: dict[int, list[int]] = {}
    for tid in tids:
        root = find(tid)
        groups.setdefault(root, []).append(tid)
    return groups


def process_video(video_path: str, cfg: dict, display: bool = True):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_skip = cfg["video"]["frame_skip"]
    max_frames = cfg["video"].get("max_frames") or total_frames

    # ── Build pipeline ─────────────────────────────────────────────────────────
    det_cfg = cfg["detection"]
    detector = PersonDetector(
        model=det_cfg["model"],
        conf=det_cfg["confidence"],
        tracker=det_cfg["tracker"],
        device=det_cfg["device"],
    )

    seg_cfg = cfg["segmentation"]
    segmentor = PersonSegmentor(
        checkpoint=seg_cfg["checkpoint"],
        config=seg_cfg["config"],
        device=seg_cfg["device"],
    )

    pose_cfg = cfg["pose"]
    pose_estimator = PoseEstimator(
        model_complexity=pose_cfg["model_complexity"],
        min_detection_confidence=pose_cfg["min_detection_confidence"],
        min_tracking_confidence=pose_cfg["min_tracking_confidence"],
    )

    feat_cfg = cfg["features"]
    extractor = FeatureExtractor(min_visibility=feat_cfg["min_visibility"])
    gait_encoder = GaitEncoder()

    emb_cfg = cfg["embedding"]
    embedder = AppearanceEmbedder(
        model_name=emb_cfg["model"],
        weights=emb_cfg.get("weights"),
        device=emb_cfg["device"],
        fallback_torchvision=emb_cfg.get("fallback_torchvision", True),
    )

    db_cfg = cfg["database"]
    db = IdentityDatabase(
        db_path=db_cfg["path"],
        faiss_index_path=db_cfg["faiss_index"],
        match_threshold=db_cfg["match_threshold"],
        appearance_weight=db_cfg["appearance_weight"],
        skeletal_weight=db_cfg["skeletal_weight"],
        gait_weight=db_cfg["gait_weight"],
    )

    # ── Per-track accumulators ─────────────────────────────────────────────────
    track_landmark_seqs:   dict[int, list] = defaultdict(list)
    track_skeletal_vecs:   dict[int, list[np.ndarray]] = defaultdict(list)
    track_appearance_vecs: dict[int, list[np.ndarray]] = defaultdict(list)
    track_sample_crops:    dict[int, list[np.ndarray]] = defaultdict(list)

    frame_idx = 0
    processed = 0

    print(f"\nProcessing: {video_path}")
    with tqdm(total=min(total_frames, max_frames)) as pbar:
        while True:
            ret, frame = cap.read()
            if not ret or frame_idx >= max_frames:
                break
            pbar.update(1)
            frame_idx += 1

            if frame_idx % frame_skip != 0:
                continue
            processed += 1

            frame_h = frame.shape[0]
            detections = detector.detect(frame)

            for det in detections:
                tid = det["track_id"]
                bbox = det["bbox"]
                x1, y1, x2, y2 = bbox

                # Segmentation — used for masked appearance embedding
                mask = segmentor.segment(frame, bbox)

                # Appearance embedding with background masked out
                app_vec = embedder.embed(frame, bbox, mask=mask)
                if app_vec is not None:
                    track_appearance_vecs[tid].append(app_vec)
                    if len(track_sample_crops[tid]) < MAX_THUMBS:
                        track_sample_crops[tid].append(frame[y1:y2, x1:x2].copy())

                # Pose — used for both skeletal features and gait sequence
                landmarks = pose_estimator.estimate(frame, bbox)
                track_landmark_seqs[tid].append(landmarks)

                feats = extractor.extract(landmarks, frame_h)
                if feats is not None:
                    track_skeletal_vecs[tid].append(extractor.to_vector(feats))

    cap.release()
    pose_estimator.close()
    print(f"\nTracked {len(track_skeletal_vecs)} raw track(s) across {processed} frames.")

    # ── Merge fragmented tracks (same person, new track ID after occlusion) ───
    merge_threshold = cfg["video"].get("track_merge_threshold", 0.82)
    groups = merge_tracks(track_appearance_vecs, track_skeletal_vecs, merge_threshold)
    print(f"After merging: {len(groups)} unique person(s).\n")

    # ── Aggregate features per merged group ───────────────────────────────────
    matched: list[tuple[str, str, float]] = []        # (label, name, sim)
    pending_matches: dict[str, tuple] = {}            # label → (id, name, sim, vecs, crops)
    new_tracks: dict[str, tuple] = {}                 # label → (app_vec, skel_vec, gait_vec, crops)

    for rep_tid, member_tids in groups.items():
        label = "+".join(str(t) for t in sorted(member_tids))

        skel_frames    = []
        app_frames     = []
        landmark_seqs  = []
        crops          = []
        for tid in member_tids:
            skel_frames   += track_skeletal_vecs.get(tid, [])
            app_frames    += track_appearance_vecs.get(tid, [])
            landmark_seqs += track_landmark_seqs.get(tid, [])
            crops         += track_sample_crops.get(tid, [])

        if len(skel_frames) < 3 or len(app_frames) == 0:
            print(f"  Group [{label}]: skipped (insufficient data)")
            continue

        skel_vec = np.mean(skel_frames, axis=0).astype(np.float32)
        app_vec  = np.mean(app_frames,  axis=0).astype(np.float32)
        gait_vec = gait_encoder.encode(landmark_seqs)

        hits = db.query(app_vec, skel_vec, gait_vec)
        if hits:
            best_id, best_name, sim = hits[0]
            pending_matches[label] = (best_id, best_name, sim, app_vec, skel_vec, gait_vec, crops[:MAX_THUMBS])
        else:
            new_tracks[label] = (app_vec, skel_vec, gait_vec, crops[:MAX_THUMBS])

    known = {r["name"]: r["id"] for r in db.get_all()}

    # ── Confirm / update matched persons ──────────────────────────────────────
    if pending_matches:
        print(f"\n{len(pending_matches)} person(s) matched existing identities.\n")

    for label, (best_id, best_name, sim, app_vec, skel_vec, gait_vec, crops) in pending_matches.items():
        strip = make_strip(crops) if crops else None
        if display and strip is not None:
            cv2.imshow(f"Tracks [{label}]", strip)
            cv2.waitKey(1)

        print(f"  Tracks [{label}]  →  looks like '{best_name}' (sim={sim:.3f})")
        raw = input(f"  [U]pdate '{best_name}' / Enter new name / Enter to skip: ").strip()

        if display:
            cv2.destroyAllWindows()

        if not raw or raw.lower() == "u":
            if not raw or raw.lower() == "u":
                db.update(best_id, app_vec, skel_vec, gait_vec)
                matched.append((label, best_name, sim))
                print(f"  → '{best_name}' profile updated")
        else:
            # Treat as new name or link to existing
            existing = known.get(raw)
            if existing:
                db.update(existing, app_vec, skel_vec, gait_vec)
                matched.append((label, raw, sim))
                print(f"  → merged into existing '{raw}'")
            else:
                new_id = db.add(name=raw, appearance=app_vec, skeletal=skel_vec, gait=gait_vec)
                matched.append((label, raw, 1.0))
                print(f"  → saved as new identity '{raw}' (id={new_id})")

    # ── Interactive naming for unknown persons ────────────────────────────────
    if new_tracks:
        known = {r["name"]: r["id"] for r in db.get_all()}   # refresh after updates
        known_list = ", ".join(known.keys()) if known else "none yet"
        print(f"\n{len(new_tracks)} new person(s) found.")
        print(f"  Known people: {known_list}")
        print("  Type a name to save, an existing name to link, or Enter to skip.\n")

    skipped = []
    for label, (app_vec, skel_vec, gait_vec, crops) in new_tracks.items():
        strip = make_strip(crops) if crops else None
        if display and strip is not None:
            cv2.imshow(f"Tracks [{label}]", strip)
            cv2.waitKey(1)

        raw = input(f"  Name for person shown (tracks [{label}]): ").strip()

        if display:
            cv2.destroyAllWindows()

        if not raw:
            skipped.append(label)
            print(f"  → skipped")
            continue

        existing = known.get(raw)
        if existing:
            db.update(existing, app_vec, skel_vec, gait_vec)
            print(f"  → merged into existing '{raw}'")
        else:
            new_id = db.add(name=raw, appearance=app_vec, skeletal=skel_vec, gait=gait_vec)
            print(f"  → '{raw}' saved (id={new_id})")

    if display:
        cv2.destroyAllWindows()

    db.close()

    print("\n── Summary ──────────────────────────────────────────")
    for label, name, sim in matched:
        action = "updated" if sim < 1.0 else "saved"
        print(f"  Tracks [{label}]  →  '{name}'  ({action}, sim={sim:.3f})")
    for label in skipped:
        print(f"  Tracks [{label}]  →  skipped")
    print()


def main():
    parser = argparse.ArgumentParser(description="Ingest a video into the identity database.")
    parser.add_argument("--video", required=True, help="Path to input video")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--no-display", action="store_true",
                        help="Skip thumbnail windows (headless mode)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    process_video(args.video, cfg, display=not args.no_display)


if __name__ == "__main__":
    main()
