"""
visualize_pipeline.py  —  pipeline step visualizations

Scans a video once, picks the best-visibility frame, runs every pipeline
stage, and saves annotated PNG images for each step.

Usage:
    python scripts/visualize_pipeline.py --video data/videos/person_1/P1_E1T1_90.mp4
    python scripts/visualize_pipeline.py --video ... --out data/viz/
"""

import argparse
import sys
import os
os.environ["GLOG_minloglevel"] = "3"
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import cv2
import numpy as np
import yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from pipeline.detector import PersonDetector
from pipeline.segmentor import PersonSegmentor
from pipeline.pose import PoseEstimator, Landmark
from pipeline.features import FeatureExtractor
from pipeline.gait import GaitEncoder
from pipeline.embedder import AppearanceEmbedder


# ── Skeleton connectivity (subset of 33 MediaPipe landmarks) ──────────────────
SKELETON_LINES = [
    (Landmark.NOSE,           Landmark.LEFT_SHOULDER),
    (Landmark.NOSE,           Landmark.RIGHT_SHOULDER),
    (Landmark.LEFT_SHOULDER,  Landmark.RIGHT_SHOULDER),
    (Landmark.LEFT_SHOULDER,  Landmark.LEFT_HIP),
    (Landmark.RIGHT_SHOULDER, Landmark.RIGHT_HIP),
    (Landmark.LEFT_HIP,       Landmark.RIGHT_HIP),
    (Landmark.LEFT_SHOULDER,  Landmark.LEFT_ELBOW),
    (Landmark.LEFT_ELBOW,     Landmark.LEFT_WRIST),
    (Landmark.RIGHT_SHOULDER, Landmark.RIGHT_ELBOW),
    (Landmark.RIGHT_ELBOW,    Landmark.RIGHT_WRIST),
    (Landmark.LEFT_HIP,       Landmark.LEFT_KNEE),
    (Landmark.LEFT_KNEE,      Landmark.LEFT_ANKLE),
    (Landmark.RIGHT_HIP,      Landmark.RIGHT_KNEE),
    (Landmark.RIGHT_KNEE,     Landmark.RIGHT_ANKLE),
    (Landmark.LEFT_ANKLE,     Landmark.LEFT_FOOT_INDEX),
    (Landmark.RIGHT_ANKLE,    Landmark.RIGHT_FOOT_INDEX),
]

KEY_LANDMARK_IDXS = [
    Landmark.NOSE,
    Landmark.LEFT_SHOULDER,  Landmark.RIGHT_SHOULDER,
    Landmark.LEFT_HIP,       Landmark.RIGHT_HIP,
    Landmark.LEFT_KNEE,      Landmark.RIGHT_KNEE,
    Landmark.LEFT_ANKLE,     Landmark.RIGHT_ANKLE,
]

# ── Visual style ──────────────────────────────────────────────────────────────
BG_DARK  = "#1a1a2e"
BG_PANEL = "#0d0d1a"
TEXT_CLR = "white"
GRID_CLR = "#333355"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size":   10,
})


# ── Helpers ───────────────────────────────────────────────────────────────────

def load_config(path="config.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)


def lm_xy(landmarks, idx):
    """Return (x, y) pixel tuple for landmark idx."""
    return landmarks[idx]["x"], landmarks[idx]["y"]


def lm_vis(landmarks, idx):
    return landmarks[idx]["visibility"]


def lm_pt(landmarks, idx):
    return np.array([landmarks[idx]["x"], landmarks[idx]["y"]], dtype=float)


def save_fig(fig, path, dpi=150):
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  Saved → {path}")


def _base_ax(frame, title, figsize=(10, 7)):
    """Create figure + axis with the frame as background."""
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    fig, ax = plt.subplots(figsize=figsize, facecolor=BG_DARK)
    ax.imshow(rgb)
    ax.set_title(title, color=TEXT_CLR, fontsize=12, fontweight="bold", pad=8)
    ax.axis("off")
    return fig, ax, rgb


def draw_angle_arc(ax, pt_joint, pt_a, pt_c, radius=28, color="yellow", lw=2.5):
    """
    Draw a smooth arc at pt_joint between the directions to pt_a and pt_c.
    Uses linear interpolation + renormalization (slerp-like) so it works in
    image coordinates regardless of axis orientation.
    """
    jx, jy = pt_joint
    v1 = np.array([pt_a[0] - jx, pt_a[1] - jy], dtype=float)
    v2 = np.array([pt_c[0] - jx, pt_c[1] - jy], dtype=float)
    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if n1 < 1 or n2 < 1:
        return
    v1 /= n1
    v2 /= n2
    xs, ys = [], []
    for t in np.linspace(0, 1, 32):
        v = (1 - t) * v1 + t * v2
        nv = np.linalg.norm(v)
        if nv < 1e-8:
            continue
        v /= nv
        xs.append(jx + v[0] * radius)
        ys.append(jy + v[1] * radius)
    ax.plot(xs, ys, color=color, linewidth=lw, solid_capstyle="round", zorder=5)


def angle_3pt(landmarks, a_idx, joint_idx, c_idx):
    """Angle in degrees at joint_idx between segments to a_idx and c_idx."""
    v1 = lm_pt(landmarks, a_idx)  - lm_pt(landmarks, joint_idx)
    v2 = lm_pt(landmarks, c_idx)  - lm_pt(landmarks, joint_idx)
    cos = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6)
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))


# ── Video scanning ────────────────────────────────────────────────────────────

def scan_video(video_path, detector, pose_estimator,
               max_frames=900, sample_every=4):
    """
    Single-pass scan.  Returns:
        best   — (frame, det, landmarks) with the most visible key landmarks
        seqs   — list of landmark dicts (or None) for gait analysis
    """
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    best_score = -1
    best = None
    seqs = []
    frame_idx = 0

    print(f"  Scanning up to {min(max_frames, total)} frames...")
    while True:
        ret, frame = cap.read()
        if not ret or frame_idx >= max_frames:
            break
        frame_idx += 1
        if frame_idx % sample_every != 0:
            continue

        dets = detector.detect(frame)
        if not dets:
            seqs.append(None)
            continue

        det = max(dets, key=lambda d: (d["bbox"][2] - d["bbox"][0]) *
                                       (d["bbox"][3] - d["bbox"][1]))
        lms = pose_estimator.estimate(frame, det["bbox"])
        seqs.append(lms)

        if lms is not None:
            score = sum(lm_vis(lms, i) for i in KEY_LANDMARK_IDXS
                        if lm_vis(lms, i) > 0.3)
            if score > best_score:
                best_score = score
                best = (frame.copy(), det, lms)

    cap.release()
    print(f"  Best frame score: {best_score:.2f}  |  sequence length: {len(seqs)}")
    return best, seqs


# ── Step visualizations ───────────────────────────────────────────────────────

def viz_detection(frame, det, out_path):
    """Step 1 — bounding box + track ID."""
    fig, ax, _ = _base_ax(frame, "Step 1 — Person Detection & Tracking\n"
                                  "YOLO v8n backbone  ·  ByteTrack multi-object tracker")
    x1, y1, x2, y2 = det["bbox"]
    rect = mpatches.FancyBboxPatch(
        (x1, y1), x2 - x1, y2 - y1,
        boxstyle="round,pad=2", linewidth=2.5,
        edgecolor="#00e5ff", facecolor="none", zorder=4,
    )
    ax.add_patch(rect)
    ax.text(x1 + 6, y1 - 12, f"Track #{det['track_id']}",
            color="#00e5ff", fontsize=11, fontweight="bold",
            bbox=dict(facecolor=BG_PANEL, edgecolor="none", alpha=0.7, pad=3))

    # Confidence badge
    conf = det.get("conf", None)
    if conf is not None:
        ax.text(x2 - 4, y2 + 14, f"conf {conf:.2f}",
                color="#00e5ff", fontsize=8, ha="right",
                bbox=dict(facecolor=BG_PANEL, edgecolor="none", alpha=0.6, pad=2))

    save_fig(fig, out_path)


def viz_segmentation(frame, bbox, mask, out_path):
    """Step 2 — SAM 2 silhouette mask overlaid on the frame."""
    overlay = frame.copy()
    if mask is not None:
        overlay[mask > 0] = (30, 210, 120)   # green tint for person pixels
        cv2.addWeighted(overlay, 0.50, frame, 0.50, 0, overlay)
    else:
        x1, y1, x2, y2 = bbox
        overlay[y1:y2, x1:x2] = (30, 210, 120)

    fig, ax, _ = _base_ax(overlay, "Step 2 — Person Segmentation\n"
                                    "SAM 2 (Segment Anything Model v2)  ·  per-pixel foreground mask")

    # Outline the mask boundary
    if mask is not None:
        contours, _ = cv2.findContours(mask.astype(np.uint8),
                                       cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            cnt = cnt.squeeze(1)
            if cnt.ndim == 2 and len(cnt) > 2:
                ax.plot(cnt[:, 0], cnt[:, 1], color="#00ff88", linewidth=1.5, zorder=4)

    save_fig(fig, out_path)


def viz_pose(frame, landmarks, out_path):
    """Step 3 — all 33 MediaPipe landmarks with colour-coded skeleton."""
    LEFT_C  = "#ff6b6b"   # person's left side → appears on image right
    RIGHT_C = "#74b9ff"   # person's right side
    CTR_C   = "#a8e6cf"

    LEFT_IDS  = {11, 13, 15, 23, 25, 27, 29, 31}
    RIGHT_IDS = {12, 14, 16, 24, 26, 28, 30, 32}

    def seg_color(a, b):
        if a in LEFT_IDS or b in LEFT_IDS:
            return LEFT_C
        if a in RIGHT_IDS or b in RIGHT_IDS:
            return RIGHT_C
        return CTR_C

    fig, ax, _ = _base_ax(frame, "Step 3 — Pose Estimation\n"
                                  "MediaPipe Tasks API  ·  33 body landmarks  ·  3-D coordinates + visibility")

    # Skeleton lines
    for a_idx, b_idx in SKELETON_LINES:
        if lm_vis(landmarks, a_idx) < 0.3 or lm_vis(landmarks, b_idx) < 0.3:
            continue
        ax.plot([lm_xy(landmarks, a_idx)[0], lm_xy(landmarks, b_idx)[0]],
                [lm_xy(landmarks, a_idx)[1], lm_xy(landmarks, b_idx)[1]],
                color=seg_color(a_idx, b_idx), linewidth=2.5,
                solid_capstyle="round", zorder=3)

    # Landmark dots
    for idx in range(33):
        if lm_vis(landmarks, idx) < 0.25:
            continue
        x, y = lm_xy(landmarks, idx)
        c = LEFT_C if idx in LEFT_IDS else (RIGHT_C if idx in RIGHT_IDS else CTR_C)
        ax.plot(x, y, "o", color=c, markersize=3, zorder=4)

    # Label a few key points
    labels = {
        Landmark.NOSE:          "nose",
        Landmark.LEFT_SHOULDER: "L.shoulder",
        Landmark.RIGHT_SHOULDER:"R.shoulder",
        Landmark.LEFT_HIP:      "L.hip",
        Landmark.RIGHT_HIP:     "R.hip",
        Landmark.LEFT_KNEE:     "L.knee",
        Landmark.RIGHT_KNEE:    "R.knee",
        Landmark.LEFT_ANKLE:    "L.ankle",
        Landmark.RIGHT_ANKLE:   "R.ankle",
    }
    for idx, label in labels.items():
        if lm_vis(landmarks, idx) < 0.3:
            continue
        x, y = lm_xy(landmarks, idx)
        c = LEFT_C if idx in LEFT_IDS else (RIGHT_C if idx in RIGHT_IDS else CTR_C)
        ax.text(x + 6, y, label, color=c, fontsize=6.5,
                bbox=dict(facecolor=BG_PANEL, alpha=0.55, edgecolor="none", pad=1))

    handles = [
        mpatches.Patch(color=LEFT_C,  label="Person's left side"),
        mpatches.Patch(color=RIGHT_C, label="Person's right side"),
        mpatches.Patch(color=CTR_C,   label="Midline"),
    ]
    ax.legend(handles=handles, loc="upper right", framealpha=0.65,
              facecolor=BG_PANEL, labelcolor=TEXT_CLR, fontsize=9)

    save_fig(fig, out_path)


def viz_skeletal_features(frame, landmarks, features, out_path):
    """Step 4 — annotated measurement lines + feature value table."""
    fig, (ax_img, ax_tbl) = plt.subplots(
        1, 2, figsize=(14, 8), facecolor=BG_DARK,
        gridspec_kw={"width_ratios": [2.2, 1]},
    )
    ax_img.imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    ax_img.set_title(
        "Step 4 — Scale-Invariant Skeletal Features\n"
        "7-dimensional body proportion vector  ·  all values are ratios → camera-distance-invariant",
        color=TEXT_CLR, fontsize=11, fontweight="bold", pad=8,
    )
    ax_img.axis("off")

    MIN_VIS = 0.4
    COLORS = {
        "body_h":   "#ffffff",
        "shoulder": "#4ecdc4",
        "hip":      "#f7d794",
        "torso":    "#6c5ce7",
        "leg":      "#fd79a8",
        "thigh":    "#00cec9",
        "calf":     "#fab1a0",
        "knee_arc": "#ffeaa7",
    }

    def ok(*idxs):
        return all(lm_vis(landmarks, i) > MIN_VIS for i in idxs)

    def mline(p1, p2, color, lw=3, label=None, dx=14):
        ax_img.plot([p1[0], p2[0]], [p1[1], p2[1]],
                   color=color, linewidth=lw, solid_capstyle="round", zorder=4)
        ax_img.plot(*p1, "o", color=color, markersize=3, zorder=5)
        ax_img.plot(*p2, "o", color=color, markersize=3, zorder=5)
        if label:
            mid = (np.array(p1) + np.array(p2)) / 2
            ax_img.annotate(
                label, xy=mid, xytext=(mid[0] + dx, mid[1]),
                color=color, fontsize=7.5, fontweight="bold", va="center",
                arrowprops=dict(arrowstyle="-", color=color, lw=0.7),
            )

    nose  = lm_pt(landmarks, Landmark.NOSE)
    l_sh  = lm_pt(landmarks, Landmark.LEFT_SHOULDER)
    r_sh  = lm_pt(landmarks, Landmark.RIGHT_SHOULDER)
    l_hp  = lm_pt(landmarks, Landmark.LEFT_HIP)
    r_hp  = lm_pt(landmarks, Landmark.RIGHT_HIP)
    sh_mid = (l_sh + r_sh) / 2
    hp_mid = (l_hp + r_hp) / 2

    ankles_ok = ok(Landmark.LEFT_ANKLE, Landmark.RIGHT_ANKLE)
    knees_ok  = ok(Landmark.LEFT_KNEE,  Landmark.RIGHT_KNEE)

    if ankles_ok:
        l_an   = lm_pt(landmarks, Landmark.LEFT_ANKLE)
        r_an   = lm_pt(landmarks, Landmark.RIGHT_ANKLE)
        an_mid = (l_an + r_an) / 2

        # Body height reference (dashed white)
        ax_img.plot([nose[0], an_mid[0]], [nose[1], an_mid[1]],
                   color=COLORS["body_h"], linewidth=1.2, linestyle="--",
                   alpha=0.45, zorder=3)
        ax_img.text(an_mid[0] + 6, (nose[1] + an_mid[1]) / 2,
                   "body height\n(reference)",
                   color=COLORS["body_h"], fontsize=6.5, alpha=0.6, va="center")

        # Leg: hip_mid → ankle_mid
        mline(hp_mid, an_mid, COLORS["leg"], label="leg", dx=-60)

    # Shoulders
    if ok(Landmark.LEFT_SHOULDER, Landmark.RIGHT_SHOULDER):
        mline(l_sh, r_sh, COLORS["shoulder"], label="shoulder\nwidth", dx=14)

    # Hips
    if ok(Landmark.LEFT_HIP, Landmark.RIGHT_HIP):
        mline(l_hp, r_hp, COLORS["hip"], label="hip\nwidth", dx=-70)

    # Torso: shoulder_mid → hip_mid
    if ok(Landmark.LEFT_SHOULDER, Landmark.LEFT_HIP):
        mline(sh_mid, hp_mid, COLORS["torso"], label="torso", dx=12)

    # Left thigh + calf (shown on the person's left leg)
    if knees_ok and ok(Landmark.LEFT_KNEE, Landmark.LEFT_HIP):
        l_kn = lm_pt(landmarks, Landmark.LEFT_KNEE)
        mline(l_hp, l_kn, COLORS["thigh"], lw=4.5, label="thigh", dx=12)
        if ankles_ok:
            mline(l_kn, l_an, COLORS["calf"], lw=4.5, label="calf", dx=12)

        # Knee angle arc
        if ankles_ok:
            draw_angle_arc(ax_img, l_kn, l_hp, l_an,
                          radius=32, color=COLORS["knee_arc"], lw=2.8)
            ax_img.text(l_kn[0] - 50, l_kn[1] - 4,
                       f"{features['left_knee_angle']:.0f}°",
                       color=COLORS["knee_arc"], fontsize=10,
                       fontweight="bold", zorder=6)

    # ── Table (right panel) ───────────────────────────────────────────────────
    ax_tbl.set_facecolor(BG_PANEL)
    ax_tbl.axis("off")
    ax_tbl.set_title("Feature vector  (7-dim)", color=TEXT_CLR,
                     fontsize=11, fontweight="bold", pad=6)

    rows = [
        ("shoulder_ratio",    "shoulder_w / body_h",    features["shoulder_ratio"],    COLORS["shoulder"]),
        ("torso_ratio",       "torso / body_h",          features["torso_ratio"],       COLORS["torso"]),
        ("leg_ratio",         "leg / body_h",            features["leg_ratio"],          COLORS["leg"]),
        ("shoulder_hip",      "shoulder_w / hip_w",      features["shoulder_hip_ratio"], COLORS["shoulder"]),
        ("thigh_calf",        "thigh / calf",            features["thigh_calf_ratio"],   COLORS["thigh"]),
        ("L knee angle",      "∠ hip–knee–ankle",        features["left_knee_angle"],    COLORS["knee_arc"]),
        ("R knee angle",      "∠ hip–knee–ankle",        features["right_knee_angle"],   COLORS["knee_arc"]),
    ]

    y = 0.93
    dy = 0.118
    for feat, formula, val, color in rows:
        # Feature name
        ax_tbl.text(0.04, y, feat, transform=ax_tbl.transAxes,
                   color=color, fontsize=9, fontweight="bold", va="top",
                   family="monospace")
        # Formula
        ax_tbl.text(0.04, y - 0.042, formula, transform=ax_tbl.transAxes,
                   color="#aaaaaa", fontsize=7, va="top")
        # Value
        unit = "°" if "angle" in feat else ""
        ax_tbl.text(0.96, y - 0.015, f"{val:.3f}{unit}" if not unit else f"{val:.1f}{unit}",
                   transform=ax_tbl.transAxes, color=color,
                   fontsize=11, fontweight="bold", va="top", ha="right")
        ax_tbl.axhline(y=y - dy + 0.01, xmin=0.02, xmax=0.98,
                      color=GRID_CLR, linewidth=0.6)
        y -= dy

    ax_tbl.text(0.5, 0.02,
               "All features are ratios.\nCamera distance cancels out.",
               transform=ax_tbl.transAxes, color="#888888",
               fontsize=8, ha="center", style="italic")

    plt.tight_layout()
    save_fig(fig, out_path)


def viz_masked_crop(frame, bbox, mask, embedder, out_path):
    """Step 5 — raw crop vs masked crop, with the math explained inline."""
    x1, y1, x2, y2 = bbox
    raw = frame[y1:y2, x1:x2].copy()

    bg_bgr = np.array([104, 116, 124], dtype=np.uint8)   # ImageNet mean in BGR
    if mask is not None:
        mc = mask[y1:y2, x1:x2]
        background = np.full_like(raw, bg_bgr)
        masked = np.where(mc[:, :, np.newaxis].astype(bool), raw, background)
    else:
        masked = raw.copy()

    H, W = 256, 128
    raw_rgb    = cv2.resize(cv2.cvtColor(raw,    cv2.COLOR_BGR2RGB), (W, H))
    masked_rgb = cv2.resize(cv2.cvtColor(masked, cv2.COLOR_BGR2RGB), (W, H))

    # Compute what background pixel looks like after ImageNet normalisation
    MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    bg_rgb_f = bg_bgr[::-1].astype(np.float32) / 255.0   # BGR→RGB, [0,1]
    bg_norm  = (bg_rgb_f - MEAN) / STD                    # ≈ [0, 0, 0]

    dim = embedder._embed_dim
    model_name = "OSNet" if dim == 512 else "ResNet-50"

    fig, (ax_raw, ax_masked) = plt.subplots(1, 2, figsize=(10, 6.5), facecolor=BG_DARK)

    ax_raw.imshow(raw_rgb)
    ax_raw.set_title("Without masking", color=TEXT_CLR, fontsize=11, fontweight="bold", pad=8)
    ax_raw.axis("off")
    ax_raw.text(0.5, -0.04,
               "Background pixels carry\nscene-specific signal\n"
               "→ same person, different location = different embedding",
               transform=ax_raw.transAxes, color="#ff7675",
               fontsize=8.5, ha="center", va="top", style="italic")

    ax_masked.imshow(masked_rgb)
    ax_masked.set_title("With background masking", color="#55efc4",
                        fontsize=11, fontweight="bold", pad=8)
    ax_masked.axis("off")
    ax_masked.text(0.5, -0.04,
                  f"Background → BGR {tuple(bg_bgr)}  (ImageNet mean)\n"
                  f"After model normalisation: ({bg_norm[0]:.2f}, {bg_norm[1]:.2f}, {bg_norm[2]:.2f}) ≈ 0\n"
                  "→ zero input to CNN = no signal from background",
                  transform=ax_masked.transAxes, color="#55efc4",
                  fontsize=8.5, ha="center", va="top", style="italic")

    fig.suptitle(
        f"Step 5 — Appearance Embedding  ·  {model_name}  ·  {dim}-dim L2-normalised vector\n"
        "The ImageNet mean colour is chosen so that after normalisation it becomes ≈ 0 — "
        "background pixels contribute zero activation.\n"
        "The CNN only responds to the person's clothing and body shape.",
        color=TEXT_CLR, fontsize=10, fontweight="bold", y=1.05,
    )

    plt.tight_layout()
    save_fig(fig, out_path)


def viz_gait(frame, landmarks, landmark_sequences, out_path):
    """
    Step 6 — gait encoding.
    Left: frame annotated with angle arcs at 6 joints.
    Right: horizontal bar chart (mean ± std) for each angle across the full sequence.
    """
    MIN_VIS = 0.3

    # (label, joint_vertex, segment_endpoint_A, segment_endpoint_C, color)
    JOINTS = [
        ("L knee",  Landmark.LEFT_KNEE,   Landmark.LEFT_HIP,       Landmark.LEFT_ANKLE,        "#ff6b6b"),
        ("R knee",  Landmark.RIGHT_KNEE,  Landmark.RIGHT_HIP,      Landmark.RIGHT_ANKLE,       "#74b9ff"),
        ("L hip",   Landmark.LEFT_HIP,    Landmark.LEFT_SHOULDER,  Landmark.LEFT_KNEE,         "#fd79a8"),
        ("R hip",   Landmark.RIGHT_HIP,   Landmark.RIGHT_SHOULDER, Landmark.RIGHT_KNEE,        "#a29bfe"),
        ("L ankle", Landmark.LEFT_ANKLE,  Landmark.LEFT_KNEE,      Landmark.LEFT_FOOT_INDEX,   "#55efc4"),
        ("R ankle", Landmark.RIGHT_ANKLE, Landmark.RIGHT_KNEE,     Landmark.RIGHT_FOOT_INDEX,  "#fdcb6e"),
    ]

    fig, (ax_img, ax_bar) = plt.subplots(
        1, 2, figsize=(14, 8), facecolor=BG_DARK,
        gridspec_kw={"width_ratios": [2.2, 1]},
    )
    ax_img.imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    ax_img.set_title(
        "Step 6 — Gait Encoding (Joint Angle Statistics)\n"
        "18-dim L2-normalized vector  ·  6 joints × {mean, std, amplitude}",
        color=TEXT_CLR, fontsize=11, fontweight="bold", pad=8,
    )
    ax_img.axis("off")

    # Draw faint skeleton
    for a_idx, b_idx in SKELETON_LINES:
        if lm_vis(landmarks, a_idx) < MIN_VIS or lm_vis(landmarks, b_idx) < MIN_VIS:
            continue
        ax_img.plot(
            [lm_xy(landmarks, a_idx)[0], lm_xy(landmarks, b_idx)[0]],
            [lm_xy(landmarks, a_idx)[1], lm_xy(landmarks, b_idx)[1]],
            color="#444466", linewidth=1.5, zorder=2,
        )

    # Draw angle arcs on the frame
    for label, j_idx, a_idx, c_idx, color in JOINTS:
        if (lm_vis(landmarks, j_idx) < MIN_VIS or
                lm_vis(landmarks, a_idx) < MIN_VIS or
                lm_vis(landmarks, c_idx) < MIN_VIS):
            continue
        jx, jy = lm_xy(landmarks, j_idx)
        ax_img.plot(jx, jy, "o",
                   markersize=9, zorder=4,
                   markerfacecolor="none",
                   markeredgecolor=color,
                   markeredgewidth=2.2)
        draw_angle_arc(ax_img, (jx, jy),
                      lm_xy(landmarks, a_idx), lm_xy(landmarks, c_idx),
                      radius=30, color=color, lw=3)
        ang = angle_3pt(landmarks, a_idx, j_idx, c_idx)
        ax_img.text(jx + 12, jy, f"{ang:.0f}°",
                   color=color, fontsize=9, fontweight="bold", zorder=6,
                   bbox=dict(facecolor=BG_DARK, alpha=0.65, edgecolor="none", pad=1))

    # ── Bar chart: mean ± std from sequence ───────────────────────────────────
    ax_bar.set_facecolor(BG_PANEL)
    ax_bar.set_title("Angle stats over full clip", color=TEXT_CLR,
                     fontsize=10, fontweight="bold")
    ax_bar.tick_params(colors=TEXT_CLR, labelsize=8)
    for spine in ax_bar.spines.values():
        spine.set_edgecolor(GRID_CLR)
    ax_bar.set_xlabel("degrees", color=TEXT_CLR, fontsize=8)

    # Accumulate angle sequences
    angle_data = {label: [] for label, *_ in JOINTS}
    for lms in landmark_sequences:
        if lms is None:
            continue
        for label, j_idx, a_idx, c_idx, _ in JOINTS:
            if (lm_vis(lms, j_idx) > MIN_VIS and
                    lm_vis(lms, a_idx) > MIN_VIS and
                    lm_vis(lms, c_idx) > MIN_VIS):
                angle_data[label].append(angle_3pt(lms, a_idx, j_idx, c_idx))

    bar_labels, means, stds, amps, bar_colors = [], [], [], [], []
    for label, *_, color in JOINTS:
        seq = angle_data[label]
        if len(seq) >= 2:
            arr = np.array(seq)
            bar_labels.append(label)
            means.append(arr.mean())
            stds.append(arr.std())
            amps.append(arr.max() - arr.min())
            bar_colors.append(color)

    if bar_labels:
        y_pos = np.arange(len(bar_labels))
        ax_bar.barh(y_pos, means, xerr=stds,
                   color=bar_colors, alpha=0.75, height=0.55,
                   error_kw=dict(ecolor="white", capsize=4, lw=1.5))
        for i, (m, a, s) in enumerate(zip(means, amps, stds)):
            ax_bar.text(m + s + 1.5, i, f"Δ {a:.0f}°",
                       color=bar_colors[i], va="center", fontsize=7.5,
                       fontweight="bold")
        ax_bar.set_yticks(y_pos)
        ax_bar.set_yticklabels(bar_labels, color=TEXT_CLR)
        ax_bar.set_xlim(0, 210)
        ax_bar.axvline(x=180, color=GRID_CLR, linestyle="--", lw=0.8)
        ax_bar.text(182, -0.6, "180°", color=GRID_CLR, fontsize=7)

        ax_bar.text(0.5, -0.12,
                   "bar = mean  |  whisker = ±std  |  Δ = amplitude",
                   transform=ax_bar.transAxes, color="#888888",
                   fontsize=7, ha="center", style="italic")
    else:
        ax_bar.text(0.5, 0.5, "No angle data\n(< 2 frames detected)",
                   transform=ax_bar.transAxes, color="#888888",
                   ha="center", va="center", fontsize=10)

    plt.tight_layout()
    save_fig(fig, out_path)


def viz_feature_summary(features, gait_vec, emb_vec, out_path):
    """
    Step 7 — full feature vector overview:
    skeletal (7) + gait (18) as bar charts, appearance as embedding heatmap.
    """
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), facecolor=BG_DARK,
                              gridspec_kw={"width_ratios": [3, 4.5, 2.5]})
    fig.suptitle("Complete Feature Vector Stored per Identity",
                color=TEXT_CLR, fontsize=13, fontweight="bold", y=1.02)

    # ── Skeletal 7-dim ────────────────────────────────────────────────────────
    ax_s = axes[0]
    ax_s.set_facecolor(BG_PANEL)
    skel_labels = [
        "shoulder\nratio", "torso\nratio", "leg\nratio",
        "shoulder/\nhip", "thigh/\ncalf", "L knee\n÷180", "R knee\n÷180",
    ]
    skel_colors = [
        "#4ecdc4", "#6c5ce7", "#fd79a8",
        "#4ecdc4", "#00cec9", "#ffeaa7", "#ffeaa7",
    ]
    skel_vals = [
        features["shoulder_ratio"],
        features["torso_ratio"],
        features["leg_ratio"],
        min(features["shoulder_hip_ratio"] / 2.0, 1.0),
        min(features["thigh_calf_ratio"]  / 2.0, 1.0),
        features["left_knee_angle"]  / 180.0,
        features["right_knee_angle"] / 180.0,
    ]
    ax_s.bar(range(7), skel_vals, color=skel_colors, alpha=0.85, width=0.7)
    ax_s.set_xticks(range(7))
    ax_s.set_xticklabels(skel_labels, fontsize=7, color=TEXT_CLR)
    ax_s.set_ylim(0, 1.15)
    ax_s.set_ylabel("normalized value", color=TEXT_CLR, fontsize=8)
    ax_s.set_title("Skeletal features  (7-dim)", color=TEXT_CLR,
                  fontsize=10, fontweight="bold")
    ax_s.tick_params(axis="y", colors=TEXT_CLR, labelsize=8)
    for spine in ax_s.spines.values():
        spine.set_edgecolor(GRID_CLR)

    # ── Gait 18-dim ───────────────────────────────────────────────────────────
    ax_g = axes[1]
    ax_g.set_facecolor(BG_PANEL)

    joint_names  = ["L knee", "R knee", "L hip", "R hip", "L ankle", "R ankle"]
    stat_names   = ["mean", "std", "amp"]
    gait_labels  = [f"{j}\n{s}" for j in joint_names for s in stat_names]
    gait_palette = (["#ff6b6b"] * 3 + ["#74b9ff"] * 3 +
                    ["#fd79a8"] * 3 + ["#a29bfe"] * 3 +
                    ["#55efc4"] * 3 + ["#fdcb6e"] * 3)

    if gait_vec is not None and len(gait_vec) == 18:
        ax_g.bar(range(18), gait_vec, color=gait_palette, alpha=0.85, width=0.75)
        ax_g.set_xticks(range(18))
        ax_g.set_xticklabels(gait_labels, fontsize=5.5, color=TEXT_CLR,
                             rotation=35, ha="right")
        ax_g.set_ylim(0, 1.15)
        # Separator lines between joints
        for x in [3, 6, 9, 12, 15]:
            ax_g.axvline(x=x - 0.5, color=GRID_CLR, linewidth=0.8, linestyle="--")
    else:
        ax_g.text(0.5, 0.5, "No gait data\n(< 3 frames)", transform=ax_g.transAxes,
                 color="#888888", ha="center", va="center", fontsize=11)

    ax_g.set_title("Gait features  (18-dim  =  6 joints × 3 stats)",
                  color=TEXT_CLR, fontsize=10, fontweight="bold")
    ax_g.tick_params(axis="y", colors=TEXT_CLR, labelsize=8)
    ax_g.set_ylabel("normalized value", color=TEXT_CLR, fontsize=8)
    for spine in ax_g.spines.values():
        spine.set_edgecolor(GRID_CLR)

    # ── Appearance embedding heatmap ──────────────────────────────────────────
    ax_a = axes[2]
    ax_a.set_facecolor(BG_PANEL)

    if emb_vec is not None:
        dim = len(emb_vec)
        # Reshape into the nearest square
        cols = int(np.sqrt(dim))
        while dim % cols != 0:
            cols -= 1
        rows_g = dim // cols
        heatmap = emb_vec.reshape(rows_g, cols)
        im = ax_a.imshow(heatmap, cmap="plasma", aspect="auto",
                        interpolation="nearest")
        plt.colorbar(im, ax=ax_a, fraction=0.046, pad=0.04).ax.tick_params(
            colors=TEXT_CLR, labelsize=7
        )
        ax_a.set_title(f"Appearance embedding\n({dim}-dim)",
                      color=TEXT_CLR, fontsize=10, fontweight="bold")
        ax_a.set_xlabel("feature index →", color=TEXT_CLR, fontsize=7)
        ax_a.tick_params(colors=TEXT_CLR, labelsize=7)
    else:
        ax_a.text(0.5, 0.5, "No embedding", transform=ax_a.transAxes,
                 color="#888888", ha="center", va="center")
        ax_a.set_title("Appearance embedding", color=TEXT_CLR, fontsize=10)
    for spine in ax_a.spines.values():
        spine.set_edgecolor(GRID_CLR)

    plt.tight_layout()
    save_fig(fig, out_path)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Generate annotated pipeline visualization images."
    )
    parser.add_argument("--video",  required=True, help="Input video path")
    parser.add_argument("--out",    default="data/viz/",
                        help="Output directory (default: data/viz/)")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    cfg = load_config(args.config)
    base = os.path.splitext(os.path.basename(args.video))[0]

    def out(suffix):
        return os.path.join(args.out, f"{base}_{suffix}.png")

    print("\nLoading pipeline components...")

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

    print(f"\nScanning video: {args.video}")
    best, landmark_seqs = scan_video(args.video, detector, pose_estimator)
    if best is None:
        print("No person detected in video. Exiting.")
        sys.exit(1)

    frame, det, landmarks = best
    bbox = det["bbox"]
    frame_h = frame.shape[0]

    print("Running segmentation on best frame...")
    mask = segmentor.segment(frame, bbox)

    print("Extracting skeletal features...")
    features = extractor.extract(landmarks, frame_h)

    print("Computing gait vector from sequence...")
    gait_vec = gait_encoder.encode(landmark_seqs)
    if gait_vec is not None:
        print(f"  Gait vector: {len(gait_vec)}-dim (from "
              f"{sum(1 for s in landmark_seqs if s is not None)} valid frames)")
    else:
        print("  Gait: insufficient frames.")

    print("Computing appearance embedding...")
    emb_vec = embedder.embed(frame, bbox, mask=mask)

    print("\nGenerating visualizations...")
    viz_detection(frame, det,                             out("1_detection"))
    viz_segmentation(frame, bbox, mask,                   out("2_segmentation"))
    viz_pose(frame, landmarks,                            out("3_pose"))
    if features is not None:
        viz_skeletal_features(frame, landmarks, features, out("4_skeletal_features"))
    else:
        print("  Skipping skeletal features (not enough visible landmarks).")
    viz_masked_crop(frame, bbox, mask, embedder,          out("5_appearance"))
    viz_gait(frame, landmarks, landmark_seqs,             out("6_gait"))
    if features is not None:
        viz_feature_summary(features, gait_vec, emb_vec, out("7_feature_vector"))

    pose_estimator.close()
    print(f"\nDone. All images saved to: {args.out}")


if __name__ == "__main__":
    main()
