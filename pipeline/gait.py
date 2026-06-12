import numpy as np
from .pose import Landmark


class GaitEncoder:
    """
    Skeleton-sequence gait encoding.

    Collects joint angle sequences across walking frames and computes temporal
    statistics (mean, std, amplitude) per angle. This replaces the silhouette-
    based Gait Energy Image (GEI) because:

      - GEI is camera-angle dependent (side vs 45° produce completely different
        silhouette shapes).
      - Joint angles computed from pose landmarks are largely view-invariant:
        the angle at the knee between thigh and calf is approximately the same
        whether you observe from 45° or 90°, because the movement is in the
        sagittal plane and the angle computation cancels the projection.

    Feature vector: 18 values
        [mean, std, amplitude] × 6 joints (l_knee, r_knee, l_hip, r_hip,
                                            l_ankle, r_ankle)

    References:
      - "Person Identification Using Anthropometric and Gait Data" (AAAI 2015)
      - "Using Joint Angles Based on Biomechanical Standards" (arXiv 2024)
    """

    FEATURE_DIM = 18
    MIN_FRAMES  = 3
    MIN_VIS     = 0.3

    def encode(self, landmark_sequences: list[list[dict] | None]) -> np.ndarray | None:
        """
        landmark_sequences: list of per-frame landmark lists (output of PoseEstimator).
        Returns 18-dim L2-normalised float32 vector, or None if insufficient data.
        """
        valid = [lm for lm in landmark_sequences if lm is not None]
        if len(valid) < self.MIN_FRAMES:
            return None

        angle_seqs: dict[str, list[float]] = {
            "l_knee": [], "r_knee": [],
            "l_hip":  [], "r_hip":  [],
            "l_ankle": [], "r_ankle": [],
        }

        for lms in valid:
            def pt(idx: int) -> np.ndarray:
                return np.array([lms[idx]["x"], lms[idx]["y"], lms[idx]["z"]])

            def vis(idx: int) -> float:
                return lms[idx]["visibility"]

            def angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
                v1  = a - b
                v2  = c - b
                cos = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6)
                return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))

            v = self.MIN_VIS

            # Knee: hip → knee → ankle
            if vis(Landmark.LEFT_HIP) > v and vis(Landmark.LEFT_KNEE) > v and vis(Landmark.LEFT_ANKLE) > v:
                angle_seqs["l_knee"].append(angle(pt(Landmark.LEFT_HIP), pt(Landmark.LEFT_KNEE), pt(Landmark.LEFT_ANKLE)))
            if vis(Landmark.RIGHT_HIP) > v and vis(Landmark.RIGHT_KNEE) > v and vis(Landmark.RIGHT_ANKLE) > v:
                angle_seqs["r_knee"].append(angle(pt(Landmark.RIGHT_HIP), pt(Landmark.RIGHT_KNEE), pt(Landmark.RIGHT_ANKLE)))

            # Hip swing: shoulder → hip → knee  (captures leg forward/back pendulum)
            if vis(Landmark.LEFT_SHOULDER) > v and vis(Landmark.LEFT_HIP) > v and vis(Landmark.LEFT_KNEE) > v:
                angle_seqs["l_hip"].append(angle(pt(Landmark.LEFT_SHOULDER), pt(Landmark.LEFT_HIP), pt(Landmark.LEFT_KNEE)))
            if vis(Landmark.RIGHT_SHOULDER) > v and vis(Landmark.RIGHT_HIP) > v and vis(Landmark.RIGHT_KNEE) > v:
                angle_seqs["r_hip"].append(angle(pt(Landmark.RIGHT_SHOULDER), pt(Landmark.RIGHT_HIP), pt(Landmark.RIGHT_KNEE)))

            # Ankle: knee → ankle → foot index  (foot strike pattern)
            if vis(Landmark.LEFT_KNEE) > v and vis(Landmark.LEFT_ANKLE) > v and vis(Landmark.LEFT_FOOT_INDEX) > v:
                angle_seqs["l_ankle"].append(angle(pt(Landmark.LEFT_KNEE), pt(Landmark.LEFT_ANKLE), pt(Landmark.LEFT_FOOT_INDEX)))
            if vis(Landmark.RIGHT_KNEE) > v and vis(Landmark.RIGHT_ANKLE) > v and vis(Landmark.RIGHT_FOOT_INDEX) > v:
                angle_seqs["r_ankle"].append(angle(pt(Landmark.RIGHT_KNEE), pt(Landmark.RIGHT_ANKLE), pt(Landmark.RIGHT_FOOT_INDEX)))

        features = []
        for key in ["l_knee", "r_knee", "l_hip", "r_hip", "l_ankle", "r_ankle"]:
            seq = angle_seqs[key]
            if len(seq) >= 2:
                arr = np.array(seq)
                mean      = arr.mean()  / 180.0
                std       = arr.std()   / 90.0   # range [0,1] for typical std values
                amplitude = (arr.max() - arr.min()) / 180.0
            else:
                mean, std, amplitude = 0.0, 0.0, 0.0
            features.extend([mean, std, amplitude])

        vec  = np.array(features, dtype=np.float32)
        norm = np.linalg.norm(vec)
        return (vec / norm).astype(np.float32) if norm > 1e-6 else None
