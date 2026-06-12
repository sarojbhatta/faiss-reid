import numpy as np
from .pose import Landmark


class FeatureExtractor:
    """
    Extracts scale-invariant skeletal body proportions from MediaPipe landmarks.

    All features are ratios of distances measured in the same frame, so the
    camera-to-subject distance cancels out completely. Validated against:
      - "Human skeleton mutual learning for person re-identification" (Neurocomputing 2020)
      - "Person Identification Using Anthropometric and Gait Data" (AAAI 2015)
      - "3D Skeleton and Two Streams Approach to Person Re-identification" (ACM 2022)

    Feature vector (7 values):
      0  shoulder_ratio    = shoulder_width / body_height
      1  torso_ratio       = shoulder_mid→hip_mid / body_height
      2  leg_ratio         = hip_mid→ankle_mid / body_height
      3  shoulder_hip_ratio= shoulder_width / hip_width   (body taper/shape)
      4  thigh_calf_ratio  = thigh / calf                 (limb segment proportion)
      5  left_knee_angle   / 180  (averaged over frames → gait signature)
      6  right_knee_angle  / 180
    """

    def __init__(self, min_visibility: float = 0.5):
        self.min_vis = min_visibility

    def extract(self, landmarks: list[dict], frame_height: int) -> dict | None:
        if landmarks is None:
            return None

        def pt(idx: int) -> np.ndarray:
            return np.array([landmarks[idx]["x"], landmarks[idx]["y"]])

        def vis(idx: int) -> float:
            return landmarks[idx]["visibility"]

        if any(vis(i) < self.min_vis for i in [Landmark.NOSE, Landmark.LEFT_HIP, Landmark.RIGHT_HIP]):
            return None

        nose    = pt(Landmark.NOSE)
        l_hip   = pt(Landmark.LEFT_HIP)
        r_hip   = pt(Landmark.RIGHT_HIP)
        hip_mid = (l_hip + r_hip) / 2

        # ── Body height (nose → ankle midpoint, or estimated from hip) ────────
        ankles_visible = vis(Landmark.LEFT_ANKLE) > self.min_vis and vis(Landmark.RIGHT_ANKLE) > self.min_vis
        knees_visible  = vis(Landmark.LEFT_KNEE)  > self.min_vis and vis(Landmark.RIGHT_KNEE)  > self.min_vis

        if ankles_visible:
            ankle_mid      = (pt(Landmark.LEFT_ANKLE) + pt(Landmark.RIGHT_ANKLE)) / 2
            body_height_px = ankle_mid[1] - nose[1]
        else:
            # hip sits at ~57% from ground → nose-to-hip is 43% of total height
            body_height_px = (hip_mid[1] - nose[1]) / 0.43

        if body_height_px < 5:
            return None

        # ── Shoulder width and torso ──────────────────────────────────────────
        shoulders_visible = vis(Landmark.LEFT_SHOULDER) > self.min_vis and vis(Landmark.RIGHT_SHOULDER) > self.min_vis

        if shoulders_visible:
            l_shoulder     = pt(Landmark.LEFT_SHOULDER)
            r_shoulder     = pt(Landmark.RIGHT_SHOULDER)
            shoulder_mid   = (l_shoulder + r_shoulder) / 2
            shoulder_width = np.linalg.norm(l_shoulder - r_shoulder)
            shoulder_ratio = shoulder_width / body_height_px
            torso_ratio    = np.linalg.norm(shoulder_mid - hip_mid) / body_height_px
        else:
            shoulder_width = 0.0
            shoulder_ratio = 0.0
            torso_ratio    = 0.0

        # ── Leg length ────────────────────────────────────────────────────────
        if ankles_visible:
            leg_ratio = np.linalg.norm(ankle_mid - hip_mid) / body_height_px
        else:
            leg_ratio = 0.0

        # ── Shoulder / hip width (body taper) ─────────────────────────────────
        # Both distances are in the same frame → camera distance cancels.
        hip_width = np.linalg.norm(l_hip - r_hip)
        if shoulders_visible and hip_width > 1:
            shoulder_hip_ratio = shoulder_width / hip_width
        else:
            shoulder_hip_ratio = 0.0

        # ── Thigh / calf ratio (upper vs lower leg segment) ───────────────────
        # Validated in anthropometric ReID literature as person-discriminative.
        if ankles_visible and knees_visible:
            l_knee = pt(Landmark.LEFT_KNEE)
            r_knee = pt(Landmark.RIGHT_KNEE)
            l_thigh = np.linalg.norm(l_hip   - l_knee)
            l_calf  = np.linalg.norm(l_knee  - pt(Landmark.LEFT_ANKLE))
            r_thigh = np.linalg.norm(r_hip   - r_knee)
            r_calf  = np.linalg.norm(r_knee  - pt(Landmark.RIGHT_ANKLE))
            # Average both legs; guard against near-zero calf (occlusion artifact)
            l_tc = l_thigh / l_calf if l_calf > 1 else 0.0
            r_tc = r_thigh / r_calf if r_calf > 1 else 0.0
            thigh_calf_ratio = (l_tc + r_tc) / 2 if (l_tc > 0 and r_tc > 0) else max(l_tc, r_tc)
        else:
            thigh_calf_ratio = 0.0

        # ── Knee angles (gait phase — meaningful when averaged over many frames) ─
        if ankles_visible and knees_visible:
            def joint_angle(top, mid, bot) -> float:
                v1  = top - mid
                v2  = bot - mid
                cos = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6)
                return float(np.degrees(np.arccos(np.clip(cos, -1, 1))))

            left_knee_angle  = joint_angle(pt(Landmark.LEFT_HIP),  pt(Landmark.LEFT_KNEE),  pt(Landmark.LEFT_ANKLE))
            right_knee_angle = joint_angle(pt(Landmark.RIGHT_HIP), pt(Landmark.RIGHT_KNEE), pt(Landmark.RIGHT_ANKLE))
        else:
            left_knee_angle  = 0.0
            right_knee_angle = 0.0

        return {
            "shoulder_ratio":    float(shoulder_ratio),
            "torso_ratio":       float(torso_ratio),
            "leg_ratio":         float(leg_ratio),
            "shoulder_hip_ratio": float(shoulder_hip_ratio),
            "thigh_calf_ratio":  float(thigh_calf_ratio),
            "left_knee_angle":   left_knee_angle,
            "right_knee_angle":  right_knee_angle,
        }

    def to_vector(self, features: dict) -> np.ndarray:
        """
        7-element float32 vector, each value in [0, 1].
        thigh_calf_ratio is clipped at 2.0 (>2 is physiologically implausible).
        """
        return np.array([
            np.clip(features["shoulder_ratio"],     0.0, 1.0),
            np.clip(features["torso_ratio"],         0.0, 1.0),
            np.clip(features["leg_ratio"],           0.0, 1.0),
            np.clip(features["shoulder_hip_ratio"],  0.0, 2.0) / 2.0,
            np.clip(features["thigh_calf_ratio"],    0.0, 2.0) / 2.0,
            features["left_knee_angle"]  / 180.0,
            features["right_knee_angle"] / 180.0,
        ], dtype=np.float32)
