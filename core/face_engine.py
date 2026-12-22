"""Privacy-preserving AI Face Detection (YuNet) & Consent-Based Recognition (SFace)."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Optional
import uuid

import cv2
import numpy as np

from config.settings import FACES_DIR, SFACE_MODEL_PATH, YUNET_MODEL_PATH
from core.database import CrowdDatabase

# Official OpenCV SFace cosine similarity threshold
DEFAULT_COSINE_THRESHOLD = 0.363


@dataclass
class DetectedFace:
    face_num: int
    bbox: tuple[int, int, int, int]  # x, y, w, h
    confidence: float
    landmarks: list[tuple[float, float]]
    face_id: Optional[str] = None
    full_name: str = "Anonymous"
    similarity: float = 0.0
    is_recognized: bool = False
    is_new_sighting: bool = False


class FaceRecognitionEngine:
    """Simultaneous multi-face detector (YuNet) + consent-gated recognizer (SFace).

    Defaults to privacy-preserving mode (anonymous counting, optional face blur).
    Recognition only compares against registered individuals with consent_given=1.
    """

    def __init__(
        self,
        db: Optional[CrowdDatabase] = None,
        yunet_path: Path = YUNET_MODEL_PATH,
        sface_path: Path = SFACE_MODEL_PATH,
        det_score_thresh: float = 0.60,
        nms_thresh: float = 0.30,
        cosine_threshold: float = DEFAULT_COSINE_THRESHOLD,
        sighting_cooldown_sec: float = 20.0,
    ):
        self.db = db
        self.yunet_path = Path(yunet_path)
        self.sface_path = Path(sface_path)
        self.det_score_thresh = det_score_thresh
        self.nms_thresh = nms_thresh
        self.cosine_threshold = cosine_threshold
        self.sighting_cooldown_sec = sighting_cooldown_sec

        self._detector = None
        self._recognizer = None
        self._input_size: tuple[int, int] = (0, 0)
        self._gallery: list[dict] = []  # cached consented embeddings

        # Deduplication state so lingering people are NOT counted repeatedly
        self._last_identity_ts: dict[str, float] = {}
        self._anon_centroids: list[tuple[float, float, float]] = []  # (cx, cy, last_ts)
        self.unique_faces_count = 0
        self.unique_recognized_ids: set[str] = set()

        self._init_models()
        self.reload_gallery()

    def _init_models(self) -> None:
        if self.yunet_path.exists():
            self._detector = cv2.FaceDetectorYN.create(
                str(self.yunet_path),
                "",
                (640, 480),
                self.det_score_thresh,
                self.nms_thresh,
                5000,
            )
            self._input_size = (640, 480)
        if self.sface_path.exists():
            self._recognizer = cv2.FaceRecognizerSF.create(str(self.sface_path), "")

    @property
    def models_ready(self) -> bool:
        return self._detector is not None and self._recognizer is not None

    def reset_session(self) -> None:
        self._last_identity_ts.clear()
        self._anon_centroids.clear()
        self.unique_faces_count = 0
        self.unique_recognized_ids.clear()

    def reload_gallery(self) -> int:
        """Load active, explicitly consenting face embeddings from SQLite."""
        self._gallery.clear()
        if self.db is None:
            return 0
        df = self.db.list_registered_faces(only_consented_active=True)
        if df.empty:
            return 0
        for _, row in df.iterrows():
            try:
                emb = np.array(json.loads(row["embedding_json"]), dtype=np.float32).reshape(1, -1)
                self._gallery.append(
                    {
                        "face_id": str(row["face_id"]),
                        "full_name": str(row["full_name"]),
                        "role": str(row["role"]),
                        "embedding": emb,
                    }
                )
            except Exception:
                continue
        return len(self._gallery)

    def _ensure_input_size(self, w: int, h: int) -> None:
        if self._detector is not None and self._input_size != (w, h):
            self._detector.setInputSize((w, h))
            self._input_size = (w, h)

    def _detect_raw(self, frame_bgr: np.ndarray) -> np.ndarray:
        if self._detector is None or frame_bgr is None or frame_bgr.size == 0:
            return np.empty((0, 15), dtype=np.float32)
        h, w = frame_bgr.shape[:2]
        self._ensure_input_size(w, h)
        _, faces = self._detector.detect(frame_bgr)
        if faces is None:
            return np.empty((0, 15), dtype=np.float32)
        return faces

    def enroll_face_from_image(
        self,
        image_bgr: np.ndarray,
        full_name: str,
        role: str = "Staff / Volunteer",
        department: str = "Operations",
        consent_confirmed: bool = False,
        consent_note: str = "",
    ) -> dict:
        """Extract a 128-D SFace embedding and enroll a consenting individual into SQLite."""
        if not consent_confirmed:
            return {"ok": False, "error": "Explicit consent is required before registering a face."}
        if not full_name.strip():
            return {"ok": False, "error": "Full name is required."}
        if not self.models_ready:
            return {"ok": False, "error": "YuNet/SFace ONNX models are not loaded."}
        if image_bgr is None or image_bgr.size == 0:
            return {"ok": False, "error": "Invalid or empty image."}

        faces = self._detect_raw(image_bgr)
        if len(faces) == 0:
            return {"ok": False, "error": "No clear human face detected. Use a well-lit front-facing photo."}

        # Pick the largest face in the enrollment photo
        best = max(faces, key=lambda f: float(f[2]) * float(f[3]))
        aligned = self._recognizer.alignCrop(image_bgr, best)
        feat = self._recognizer.feature(aligned)
        norm_feat = feat / (np.linalg.norm(feat) + 1e-8)

        face_id = f"face_{uuid.uuid4().hex[:7]}"
        preview_file = FACES_DIR / f"{face_id}.jpg"
        cv2.imwrite(str(preview_file), aligned)

        from datetime import datetime, timezone

        now_iso = datetime.now(timezone.utc).isoformat()
        rec = {
            "face_id": face_id,
            "full_name": full_name.strip(),
            "role": role.strip(),
            "department": department.strip(),
            "consent_given": 1,
            "consent_date": now_iso,
            "consent_note": consent_note.strip() or "Verified opt-in consent",
            "embedding_json": json.dumps(norm_feat.flatten().round(6).tolist()),
            "preview_path": str(preview_file),
            "active": 1,
            "created_at": now_iso,
        }
        if self.db is not None:
            self.db.upsert_registered_face(rec)
            self.reload_gallery()
        return {"ok": True, "face_id": face_id, "full_name": rec["full_name"], "preview_path": str(preview_file)}

    def match_embedding(self, embedding: np.ndarray) -> tuple[Optional[str], str, float]:
        """Return (face_id, full_name, similarity) against consented gallery."""
        if not self._gallery or self._recognizer is None:
            return None, "Guest", 0.0
        best_score = -1.0
        best_entry = None
        for entry in self._gallery:
            score = float(self._recognizer.match(embedding, entry["embedding"], cv2.FaceRecognizerSF_FR_COSINE))
            if score > best_score:
                best_score = score
                best_entry = entry
        if best_entry is not None and best_score >= self.cosine_threshold:
            return best_entry["face_id"], best_entry["full_name"], round(best_score, 3)
        return None, "Unregistered", round(max(0.0, best_score), 3)

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        session_id: str,
        location_id: str,
        elapsed_sec: float,
        recognition_enabled: bool = False,
        blur_faces: bool = False,
        log_to_db: bool = True,
    ) -> list[DetectedFace]:
        """Detect multiple faces simultaneously, optionally match consented IDs, and deduplicate sightings."""
        faces_raw = self._detect_raw(frame_bgr)
        detected: list[DetectedFace] = []

        # Prune stale anonymous centroids older than cooldown
        self._anon_centroids = [
            (cx, cy, t) for cx, cy, t in self._anon_centroids if (elapsed_sec - t) <= self.sighting_cooldown_sec
        ]

        for idx, f in enumerate(faces_raw, start=1):
            x, y, w, h = int(max(0, f[0])), int(max(0, f[1])), int(f[2]), int(f[3])
            conf = float(f[14])
            landmarks = [(float(f[4 + 2 * k]), float(f[5 + 2 * k])) for k in range(5)]
            cx, cy = x + w * 0.5, y + h * 0.5

            df_obj = DetectedFace(
                face_num=idx,
                bbox=(x, y, w, h),
                confidence=round(conf, 3),
                landmarks=landmarks,
                full_name="Anonymous" if not recognition_enabled else "Unregistered",
            )

            if recognition_enabled and self._recognizer is not None and len(self._gallery) > 0 and w >= 24 and h >= 24:
                try:
                    aligned = self._recognizer.alignCrop(frame_bgr, f)
                    feat = self._recognizer.feature(aligned)
                    fid, fname, sim = self.match_embedding(feat)
                    if fid is not None:
                        df_obj.face_id = fid
                        df_obj.full_name = fname
                        df_obj.similarity = sim
                        df_obj.is_recognized = True
                except Exception:
                    pass

            # Duplicate suppression: same identity or same spatial location within cooldown
            is_new = False
            if df_obj.is_recognized and df_obj.face_id:
                last_t = self._last_identity_ts.get(df_obj.face_id, -9999.0)
                if (elapsed_sec - last_t) >= self.sighting_cooldown_sec:
                    is_new = True
                    self._last_identity_ts[df_obj.face_id] = elapsed_sec
                    if df_obj.face_id not in self.unique_recognized_ids:
                        self.unique_recognized_ids.add(df_obj.face_id)
                        self.unique_faces_count += 1
            else:
                matched_idx = -1
                for ci, (ox, oy, _) in enumerate(self._anon_centroids):
                    if np.hypot(cx - ox, cy - oy) <= max(45.0, w * 1.1):
                        matched_idx = ci
                        break
                if matched_idx >= 0:
                    self._anon_centroids[matched_idx] = (cx, cy, elapsed_sec)
                else:
                    self._anon_centroids.append((cx, cy, elapsed_sec))
                    self.unique_faces_count += 1
                    is_new = True

            df_obj.is_new_sighting = is_new
            if is_new and log_to_db and self.db is not None and (recognition_enabled or df_obj.is_recognized):
                self.db.log_face_sighting(
                    session_id=session_id,
                    location_id=location_id,
                    full_name=df_obj.full_name,
                    similarity=df_obj.similarity,
                    is_recognized=df_obj.is_recognized,
                    face_id=df_obj.face_id,
                )
            detected.append(df_obj)

        return detected

    @staticmethod
    def draw_faces(
        frame_bgr: np.ndarray,
        faces: list[DetectedFace],
        blur_faces: bool = False,
        recognition_enabled: bool = False,
    ) -> np.ndarray:
        """Render privacy blur or crisp face recognition bounding boxes onto frame."""
        out = frame_bgr.copy()
        fh, fw = out.shape[:2]
        for face in faces:
            x, y, w, h = face.bbox
            x1, y1 = max(0, x), max(0, y)
            x2, y2 = min(fw, x + w), min(fh, y + h)
            if x2 <= x1 or y2 <= y1:
                continue

            if blur_faces:
                roi = out[y1:y2, x1:x2]
                k = max(15, (min(w, h) // 2) | 1)
                out[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (k, k), 18)

            if face.is_recognized:
                col = (129, 185, 16)  # emerald
                label = f"{face.full_name} ({face.similarity * 100:.0f}%)"
            elif recognition_enabled:
                col = (11, 158, 245)  # amber
                label = "Unregistered"
            else:
                col = (246, 130, 59)  # blue (privacy anonymous)
                label = "Anon Face"

            cv2.rectangle(out, (x1, y1), (x2, y2), col, 2)
            # Small label pill above face box
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
            cv2.rectangle(out, (x1, max(0, y1 - th - 8)), (x1 + tw + 8, max(th + 8, y1)), col, -1)
            cv2.putText(out, label, (x1 + 4, max(th + 2, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (8, 12, 22), 1, cv2.LINE_AA)
        return out
