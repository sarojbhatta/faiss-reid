import sqlite3
import numpy as np
import faiss
import json
import os
from dataclasses import dataclass, field
from datetime import datetime


@dataclass
class Identity:
    id: int
    name: str
    appearance_vec: np.ndarray   # (D_app,)
    skeletal_vec: np.ndarray     # (6,)
    gait_vec: np.ndarray | None  # (H*W,) or None
    created_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    notes: str = ""


class IdentityDatabase:
    """
    Two-layer store:
      - SQLite  : identity metadata + raw serialized vectors
      - FAISS   : fused feature index for fast approximate search
    """

    APPEARANCE_W = 0.6
    SKELETAL_W = 0.2
    GAIT_W = 0.2

    def __init__(self, db_path: str, faiss_index_path: str,
                 match_threshold: float = 0.75,
                 appearance_weight: float = 0.6,
                 skeletal_weight: float = 0.2,
                 gait_weight: float = 0.2):
        self.db_path = db_path
        self.faiss_path = faiss_index_path
        self.threshold = match_threshold
        self.w_app = appearance_weight
        self.w_skel = skeletal_weight
        self.w_gait = gait_weight

        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        self._conn = sqlite3.connect(db_path)
        self._init_schema()

        self._index: faiss.Index | None = None
        self._id_map: list[int] = []   # FAISS row → identity id
        self._fused_dim: int | None = None
        self._gait_dim: int = 0        # set on first gait vector seen
        self._load_faiss()

    def _init_schema(self):
        self._conn.execute("""
            CREATE TABLE IF NOT EXISTS identities (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                name          TEXT,
                appearance    BLOB,
                skeletal      BLOB,
                gait          BLOB,
                created_at    TEXT,
                notes         TEXT
            )
        """)
        self._conn.commit()

    # ── FAISS helpers ──────────────────────────────────────────────────────────

    def _fuse(self, app: np.ndarray, skel: np.ndarray,
              gait: np.ndarray | None) -> np.ndarray:
        """
        Weighted concat of L2-normed feature blocks.
        Gait slot is always included (zeros when unavailable) so the
        FAISS index dimension stays fixed regardless of gait availability.
        """
        a = app / (np.linalg.norm(app) + 1e-6) * self.w_app
        s = skel / (np.linalg.norm(skel) + 1e-6) * self.w_skel
        if gait is not None:
            g = gait / (np.linalg.norm(gait) + 1e-6) * self.w_gait
            self._gait_dim = len(gait)
        else:
            # zero-pad to whatever gait dim was established; 0 if never seen
            g = np.zeros(self._gait_dim, dtype=np.float32)
        vec = np.concatenate([a, s, g]).astype(np.float32)
        return vec / (np.linalg.norm(vec) + 1e-6)

    def _load_faiss(self):
        if os.path.exists(self.faiss_path):
            self._index = faiss.read_index(self.faiss_path)
            self._fused_dim = self._index.d   # restore dim so queries don't mismatch
            map_path = self.faiss_path + ".idmap.json"
            if os.path.exists(map_path):
                with open(map_path) as f:
                    data = json.load(f)
                    self._id_map = data["id_map"]
                    self._gait_dim = data.get("gait_dim", 0)

    def _save_faiss(self):
        if self._index is not None:
            faiss.write_index(self._index, self.faiss_path)
            with open(self.faiss_path + ".idmap.json", "w") as f:
                json.dump({"id_map": self._id_map, "gait_dim": self._gait_dim}, f)

    def _ensure_index(self, dim: int):
        if self._index is None:
            self._fused_dim = dim
            self._index = faiss.IndexFlatIP(dim)  # inner product on L2-normed vecs = cosine sim
        elif dim != self._fused_dim:
            raise ValueError(f"Dimension mismatch: index={self._fused_dim}, got={dim}")

    # ── Public API ─────────────────────────────────────────────────────────────

    def add(self, name: str, appearance: np.ndarray, skeletal: np.ndarray,
            gait: np.ndarray | None = None, notes: str = "") -> int:
        """Add a new identity. Returns assigned id."""
        cur = self._conn.execute(
            "INSERT INTO identities (name, appearance, skeletal, gait, created_at, notes) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (name,
             appearance.tobytes(),
             skeletal.tobytes(),
             gait.tobytes() if gait is not None else None,
             datetime.utcnow().isoformat(),
             notes)
        )
        self._conn.commit()
        identity_id = cur.lastrowid

        fused = self._fuse(appearance, skeletal, gait)
        self._ensure_index(len(fused))
        self._index.add(fused.reshape(1, -1))
        self._id_map.append(identity_id)
        self._save_faiss()
        return identity_id

    def query(self, appearance: np.ndarray, skeletal: np.ndarray,
              gait: np.ndarray | None = None, top_k: int = 3,
              ignore_threshold: bool = False
              ) -> list[tuple[int, str, float]]:
        """
        Find closest identities.
        Returns list of (identity_id, name, cosine_similarity), best first.
        Empty list if database is empty or no match above threshold.
        """
        if self._index is None or self._index.ntotal == 0:
            return []

        fused = self._fuse(appearance, skeletal, gait)
        self._ensure_index(len(fused))
        sims, indices = self._index.search(fused.reshape(1, -1), min(top_k, self._index.ntotal))

        results = []
        for sim, idx in zip(sims[0], indices[0]):
            if idx < 0:
                continue
            if not ignore_threshold and float(sim) < self.threshold:
                continue
            identity_id = self._id_map[idx]
            row = self._conn.execute(
                "SELECT name FROM identities WHERE id=?", (identity_id,)
            ).fetchone()
            if row:
                results.append((identity_id, row[0], float(sim)))
        return results

    def update(self, identity_id: int, appearance: np.ndarray,
               skeletal: np.ndarray, gait: np.ndarray | None = None):
        """
        Blend new feature vectors into an existing identity using a running average,
        then rebuild the FAISS index so the entry reflects the updated profile.
        """
        row = self._conn.execute(
            "SELECT appearance, skeletal, gait, notes FROM identities WHERE id=?",
            (identity_id,)
        ).fetchone()
        if row is None:
            raise ValueError(f"Identity {identity_id} not found.")

        old_app  = np.frombuffer(row[0], dtype=np.float32).copy()
        old_skel = np.frombuffer(row[1], dtype=np.float32).copy()
        old_gait = np.frombuffer(row[2], dtype=np.float32).copy() if row[2] else None

        merged_app  = (old_app  + appearance) / 2
        merged_skel = (old_skel + skeletal)   / 2
        if old_gait is not None and gait is not None:
            merged_gait = (old_gait + gait) / 2
        else:
            merged_gait = gait if gait is not None else old_gait

        self._conn.execute(
            "UPDATE identities SET appearance=?, skeletal=?, gait=? WHERE id=?",
            (merged_app.tobytes(),
             merged_skel.tobytes(),
             merged_gait.tobytes() if merged_gait is not None else None,
             identity_id)
        )
        self._conn.commit()
        self._rebuild_index()

    def get_by_name(self, name: str) -> dict | None:
        row = self._conn.execute(
            "SELECT id, name, created_at, notes FROM identities WHERE name=?", (name,)
        ).fetchone()
        return {"id": row[0], "name": row[1], "created_at": row[2], "notes": row[3]} if row else None

    def _rebuild_index(self):
        """Rebuild FAISS index from all stored identities (needed after any update)."""
        rows = self._conn.execute(
            "SELECT id, appearance, skeletal, gait FROM identities"
        ).fetchall()

        self._index = None
        self._id_map = []

        for row in rows:
            identity_id = row[0]
            app  = np.frombuffer(row[1], dtype=np.float32).copy()
            skel = np.frombuffer(row[2], dtype=np.float32).copy()
            gait = np.frombuffer(row[3], dtype=np.float32).copy() if row[3] else None
            fused = self._fuse(app, skel, gait)
            self._ensure_index(len(fused))
            self._index.add(fused.reshape(1, -1))
            self._id_map.append(identity_id)

        self._save_faiss()

    def get_all(self) -> list[dict]:
        rows = self._conn.execute(
            "SELECT id, name, created_at, notes FROM identities"
        ).fetchall()
        return [{"id": r[0], "name": r[1], "created_at": r[2], "notes": r[3]} for r in rows]

    def rename(self, identity_id: int, name: str):
        self._conn.execute("UPDATE identities SET name=? WHERE id=?", (name, identity_id))
        self._conn.commit()

    def close(self):
        self._conn.close()
