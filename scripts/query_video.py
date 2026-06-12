"""
query_video.py — one-shot identity query, no video output.

Scans a video, accumulates all three feature streams, queries the database,
and prints the ranked matches with similarity scores.

Usage:
    python scripts/query_video.py --video path/to/video.mp4 --gt Alice
"""

import argparse, sys, os
os.environ["GLOG_minloglevel"] = "3"
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import cv2, numpy as np, yaml
from collections import defaultdict

from pipeline.detector import PersonDetector
from pipeline.segmentor import PersonSegmentor
from pipeline.pose import PoseEstimator
from pipeline.features import FeatureExtractor
from pipeline.gait import GaitEncoder
from pipeline.embedder import AppearanceEmbedder
from pipeline.database import IdentityDatabase


def load_config(path="config.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)


def run(video_path, gt_name, cfg, max_frames=400, sample_every=3):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    det_cfg = cfg["detection"]
    detector = PersonDetector(det_cfg["model"], det_cfg["confidence"],
                              det_cfg["tracker"], det_cfg["device"])

    seg_cfg = cfg["segmentation"]
    segmentor = PersonSegmentor(seg_cfg["checkpoint"], seg_cfg["config"],
                                seg_cfg["device"])

    pose_cfg = cfg["pose"]
    pose_estimator = PoseEstimator(pose_cfg["model_complexity"],
                                   pose_cfg["min_detection_confidence"],
                                   pose_cfg["min_tracking_confidence"])

    feat_cfg = cfg["features"]
    extractor = FeatureExtractor(feat_cfg["min_visibility"])
    gait_encoder = GaitEncoder()

    emb_cfg = cfg["embedding"]
    embedder = AppearanceEmbedder(emb_cfg["model"], emb_cfg.get("weights"),
                                  emb_cfg["device"],
                                  emb_cfg.get("fallback_torchvision", True))

    db_cfg = cfg["database"]
    db = IdentityDatabase(db_cfg["path"], db_cfg["faiss_index"],
                          match_threshold=db_cfg["match_threshold"],
                          appearance_weight=db_cfg["appearance_weight"],
                          skeletal_weight=db_cfg["skeletal_weight"],
                          gait_weight=db_cfg["gait_weight"])

    app_vecs, skel_vecs, landmark_seqs = [], [], []
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret or frame_idx >= max_frames:
            break
        frame_idx += 1
        if frame_idx % sample_every != 0:
            continue

        dets = detector.detect(frame)
        if not dets:
            continue
        det = max(dets, key=lambda d: (d["bbox"][2]-d["bbox"][0]) *
                                       (d["bbox"][3]-d["bbox"][1]))
        bbox = det["bbox"]
        frame_h = frame.shape[0]

        mask = segmentor.segment(frame, bbox)

        app_vec = embedder.embed(frame, bbox, mask=mask)
        if app_vec is not None:
            app_vecs.append(app_vec)

        lms = pose_estimator.estimate(frame, bbox)
        landmark_seqs.append(lms)
        if lms is not None:
            feats = extractor.extract(lms, frame_h)
            if feats is not None:
                skel_vecs.append(extractor.to_vector(feats))

    cap.release()
    pose_estimator.close()

    if not app_vecs:
        print("  No detections — cannot query.")
        db.close()
        return None

    app_vec  = np.mean(app_vecs,  axis=0).astype(np.float32)
    skel_vec = np.mean(skel_vecs, axis=0).astype(np.float32) \
               if skel_vecs else np.zeros(7, np.float32)
    gait_vec = gait_encoder.encode(landmark_seqs)

    # Get all identities ranked (ignore threshold to see full ranking)
    all_hits = db.query(app_vec, skel_vec, gait=gait_vec,
                        top_k=10, ignore_threshold=True)
    hits      = db.query(app_vec, skel_vec, gait=gait_vec, top_k=1)
    db.close()

    top_name = all_hits[0][1] if all_hits else "—"
    top_sim  = all_hits[0][2] if all_hits else 0.0
    matched  = bool(hits)
    rank1_ok = (top_name == gt_name) if gt_name else None

    print(f"\n  Video : {os.path.basename(video_path)}")
    print(f"  GT    : {gt_name or '(not specified)'}")
    tau = db_cfg["match_threshold"]
    match_str = "MATCHED" if matched else f"below tau={tau}"
    print(f"  Top-1 : {top_name}  sim={top_sim:.4f}  {match_str}")
    if rank1_ok is not None:
        print(f"  Rank-1: {'✓ correct' if rank1_ok else '✗ wrong'}")
    print(f"  All   : " + "  ".join(f"{n}={s:.4f}" for _,n,s in all_hits))

    # Return dict for programmatic use
    return {
        "video":    os.path.basename(video_path),
        "gt":       gt_name,
        "top_name": top_name,
        "top_sim":  round(top_sim, 4),
        "matched":  matched,
        "rank1_ok": rank1_ok,
        "all_hits": {n: round(s, 4) for _, n, s in all_hits},
        "gait_frames": sum(1 for l in landmark_seqs if l is not None),
        "app_frames":  len(app_vecs),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video",  required=True)
    parser.add_argument("--gt",     default=None, help="Ground-truth identity name")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    run(args.video, args.gt, cfg)


if __name__ == "__main__":
    main()
