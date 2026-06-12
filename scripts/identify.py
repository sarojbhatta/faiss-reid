"""
identify.py  —  query the identity database from a still image or short clip.

Usage:
    # From an image (single crop of one person)
    python scripts/identify.py --image path/to/person.jpg

    # From a short video clip (best-match identity for each detected person)
    python scripts/identify.py --video path/to/clip.mp4

    # List all known identities
    python scripts/identify.py --list

    # Rename an identity
    python scripts/identify.py --rename <id> "New Name"
"""

import argparse
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import cv2
import numpy as np
import yaml

from pipeline.detector import PersonDetector
from pipeline.segmentor import PersonSegmentor
from pipeline.pose import PoseEstimator
from pipeline.features import FeatureExtractor
from pipeline.gait import GaitEncoder
from pipeline.embedder import AppearanceEmbedder
from pipeline.database import IdentityDatabase


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def build_pipeline(cfg: dict):
    det_cfg = cfg["detection"]
    seg_cfg = cfg["segmentation"]
    pose_cfg = cfg["pose"]
    feat_cfg = cfg["features"]
    emb_cfg = cfg["embedding"]

    return dict(
        detector=PersonDetector(det_cfg["model"], det_cfg["confidence"],
                                det_cfg["tracker"], det_cfg["device"]),
        segmentor=PersonSegmentor(seg_cfg["checkpoint"], seg_cfg["config"], seg_cfg["device"]),
        pose=PoseEstimator(pose_cfg["model_complexity"],
                           pose_cfg["min_detection_confidence"],
                           pose_cfg["min_tracking_confidence"]),
        extractor=FeatureExtractor(feat_cfg["min_visibility"]),
        gait_encoder=GaitEncoder(feat_cfg["gei_size"]),
        embedder=AppearanceEmbedder(emb_cfg["model"], emb_cfg.get("weights"),
                                    emb_cfg["device"], emb_cfg.get("fallback_torchvision", True)),
    )


def identify_from_image(image_path: str, cfg: dict):
    frame = cv2.imread(image_path)
    if frame is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")

    pipe = build_pipeline(cfg)
    db_cfg = cfg["database"]
    db = IdentityDatabase(db_cfg["path"], db_cfg["faiss_index"],
                          match_threshold=db_cfg["match_threshold"])

    frame_h = frame.shape[0]
    detections = pipe["detector"].detect(frame)
    if not detections:
        print("No persons detected.")
        return

    for det in detections:
        bbox = det["bbox"]
        app_vec = pipe["embedder"].embed(frame, bbox)
        landmarks = pipe["pose"].estimate(frame, bbox)
        feats = pipe["extractor"].extract(landmarks, frame_h)

        if app_vec is None or feats is None:
            print(f"  bbox {bbox}: insufficient features, skipping.")
            continue

        skel_vec = pipe["extractor"].to_vector(feats)
        matches = db.query(app_vec, skel_vec, gait=None)

        x1, y1, x2, y2 = bbox
        if matches:
            best_id, best_name, sim = matches[0]
            print(f"  bbox [{x1},{y1},{x2},{y2}] → '{best_name}' (id={best_id}, sim={sim:.3f})")
        else:
            print(f"  bbox [{x1},{y1},{x2},{y2}] → unknown person")

    pipe["pose"].close()
    db.close()


def list_identities(cfg: dict):
    db_cfg = cfg["database"]
    db = IdentityDatabase(db_cfg["path"], db_cfg["faiss_index"])
    rows = db.get_all()
    if not rows:
        print("Database is empty.")
    else:
        print(f"{'ID':>4}  {'Name':<30}  {'Added'}")
        print("-" * 60)
        for r in rows:
            print(f"{r['id']:>4}  {r['name']:<30}  {r['created_at'][:19]}")
    db.close()


def rename_identity(identity_id: int, new_name: str, cfg: dict):
    db_cfg = cfg["database"]
    db = IdentityDatabase(db_cfg["path"], db_cfg["faiss_index"])
    db.rename(identity_id, new_name)
    print(f"Identity {identity_id} renamed to '{new_name}'.")
    db.close()


def main():
    parser = argparse.ArgumentParser(description="Query the identity database.")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--image", help="Image path to identify")
    parser.add_argument("--video", help="Video path to identify persons in")
    parser.add_argument("--list", action="store_true", help="List all known identities")
    parser.add_argument("--rename", nargs=2, metavar=("ID", "NAME"),
                        help="Rename identity: --rename <id> 'New Name'")
    args = parser.parse_args()

    cfg = load_config(args.config)

    if args.list:
        list_identities(cfg)
    elif args.rename:
        rename_identity(int(args.rename[0]), args.rename[1], cfg)
    elif args.image:
        identify_from_image(args.image, cfg)
    elif args.video:
        # Reuse process_video with no-write mode (just print matches)
        print("For video identification, run process_video.py — it handles matching automatically.")
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
