"""AI-Based Face Recognition & Individual Identity Management System for CrowdPulse.

Uses real OpenCV YuNet face detection + OpenCV SFace 128-D deep face embeddings
with Fernet-encrypted biometric templates at rest in SQLite, duplicate-safe
visitor tracking, consent management, and smart fusion with CrowdPulse crowd counts.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
import random
import time
from typing import Any, Optional
import urllib.request

import cv2
import numpy as np

from config.settings import DEMO_FACES_DIR, FACES_DIR, SFACE_MODEL_PATH, YUNET_MODEL_PATH
from core.database import CrowdDatabase
from core.identity_crypto import ENCRYPTION_SCHEME, decrypt_embedding, encrypt_embedding

DEFAULT_COSINE_THRESH = 0.55
MAX_INFERENCE_SIDE = 1280

YUNET_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/"
    "face_detection_yunet_2023mar.onnx"
)
SFACE_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/"
    "face_recognition_sface_2021dec.onnx"
)


def resize_for_inference(frame_bgr: np.ndarray, max_side: int = MAX_INFERENCE_SIDE) -> np.ndarray:
    """Downscale oversized uploads while preserving aspect ratio for fast CPU inference."""
    if frame_bgr is None or frame_bgr.size == 0:
        return frame_bgr
    h, w = frame_bgr.shape[:2]
    longest = max(h, w)
    if longest <= max_side:
        return frame_bgr
    scale = max_side / float(longest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(frame_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)

# 15 fictional sample individuals paired with synthetic AI portraits (data/demo_faces/CP-ID-001..015.jpg)
FICTIONAL_SEED_PEOPLE: list[dict[str, Any]] = [
    {"person_id": "CP-ID-001", "full_name": "Priya Menon", "age": 21, "category": "Student", "contact_info": "priya.menon@demo.invalid", "entry_status": "INSIDE", "total_visits": 8},
    {"person_id": "CP-ID-002", "full_name": "Rohan Deshmukh", "age": 34, "category": "Staff", "contact_info": "rohan.staff@demo.invalid", "entry_status": "INSIDE", "total_visits": 19},
    {"person_id": "CP-ID-003", "full_name": "Mei-Ling Zhou", "age": 28, "category": "Organizer", "contact_info": "meiling.org@demo.invalid", "entry_status": "INSIDE", "total_visits": 14},
    {"person_id": "CP-ID-004", "full_name": "Daniel Brooks", "age": 42, "category": "Visitor", "contact_info": "daniel.b@demo.invalid", "entry_status": "OUTSIDE", "total_visits": 3},
    {"person_id": "CP-ID-005", "full_name": "Amara Okafor", "age": 23, "category": "Student", "contact_info": "amara.o@demo.invalid", "entry_status": "INSIDE", "total_visits": 6},
    {"person_id": "CP-ID-006", "full_name": "Karthik Nair", "age": 29, "category": "Staff", "contact_info": "karthik.staff@demo.invalid", "entry_status": "INSIDE", "total_visits": 16},
    {"person_id": "CP-ID-007", "full_name": "Sofia Herrera", "age": 37, "category": "Organizer", "contact_info": "sofia.org@demo.invalid", "entry_status": "OUTSIDE", "total_visits": 11},
    {"person_id": "CP-ID-008", "full_name": "Arjun Kulkarni", "age": 20, "category": "Student", "contact_info": "arjun.k@demo.invalid", "entry_status": "INSIDE", "total_visits": 5},
    {"person_id": "CP-ID-009", "full_name": "Tariq Al-Mansoor", "age": 48, "category": "Visitor", "contact_info": "tariq.m@demo.invalid", "entry_status": "OUTSIDE", "total_visits": 2},
    {"person_id": "CP-ID-010", "full_name": "Dr. Kavita Rao", "age": 31, "category": "Staff", "contact_info": "kavita.med@demo.invalid", "entry_status": "INSIDE", "total_visits": 12},
    {"person_id": "CP-ID-011", "full_name": "Budi Santoso", "age": 26, "category": "Visitor", "contact_info": "budi.s@demo.invalid", "entry_status": "OUTSIDE", "total_visits": 4},
    {"person_id": "CP-ID-012", "full_name": "Suresh Venkatesh", "age": 54, "category": "Organizer", "contact_info": "suresh.org@demo.invalid", "entry_status": "INSIDE", "total_visits": 22},
    {"person_id": "CP-ID-013", "full_name": "Hannah Lindqvist", "age": 22, "category": "Student", "contact_info": "hannah.l@demo.invalid", "entry_status": "OUTSIDE", "total_visits": 7},
    {"person_id": "CP-ID-014", "full_name": "Marcus Grant", "age": 39, "category": "Staff", "contact_info": "marcus.staff@demo.invalid", "entry_status": "INSIDE", "total_visits": 15},
    {"person_id": "CP-ID-015", "full_name": "Divya Subramanian", "age": 24, "category": "Visitor", "contact_info": "divya.s@demo.invalid", "entry_status": "OUTSIDE", "total_visits": 3},
]


@dataclass
class IdentityMatch:
    face_index: int
    bbox: tuple[int, int, int, int]  # x, y, w, h
    det_confidence: float
    is_registered: bool
    person_id: Optional[str]
    full_name: str
    category: str
    match_confidence: float  # cosine similarity 0..1
    track_id: str
    is_new_visitor: bool = False


@dataclass
class RecognitionFrameResult:
    annotated_bgr: np.ndarray
    matches: list[IdentityMatch] = field(default_factory=list)
    total_faces: int = 0
    registered_count: int = 0
    unknown_count: int = 0
    new_unique_visitors: int = 0
    models_ready: bool = False
    note: str = ""
    latency_ms: float = 0.0


def ensure_face_models_available(
    yunet_path: Path = YUNET_MODEL_PATH,
    sface_path: Path = SFACE_MODEL_PATH,
    timeout_sec: int = 30,
    retries: int = 2,
) -> tuple[bool, str]:
    """Download YuNet / SFace ONNX models from OpenCV Zoo only if missing locally, with timeout & retry."""
    yunet_path.parent.mkdir(parents=True, exist_ok=True)
    for target, url in [(yunet_path, YUNET_URL), (sface_path, SFACE_URL)]:
        if target.exists() and target.stat().st_size > 100_000:
            continue
        last_err: Exception | None = None
        for attempt in range(retries + 1):
            tmp = target.with_suffix(".tmp")
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "CrowdPulse/1.0"})
                with urllib.request.urlopen(req, timeout=timeout_sec) as resp, open(tmp, "wb") as out_f:
                    while True:
                        chunk = resp.read(256 * 1024)
                        if not chunk:
                            break
                        out_f.write(chunk)
                if tmp.stat().st_size < 100_000:
                    raise IOError(f"Downloaded file too small ({tmp.stat().st_size} bytes)")
                tmp.replace(target)
                last_err = None
                break
            except Exception as exc:
                last_err = exc
                tmp.unlink(missing_ok=True)
                if attempt < retries:
                    time.sleep(0.8 * (attempt + 1))
        if last_err is not None:
            return False, f"Failed to load {target.name}: {last_err}"
    return True, "OK"


class IdentityManager:
    """Complete encrypted face recognition, profile search, consent & tracking manager."""

    def __init__(
        self,
        db: CrowdDatabase,
        yunet_path: Path = YUNET_MODEL_PATH,
        sface_path: Path = SFACE_MODEL_PATH,
        det_score_thresh: float = 0.58,
        cosine_threshold: float = DEFAULT_COSINE_THRESH,
        auto_download_models: bool = True,
    ):
        self.db = db
        self.yunet_path = Path(yunet_path)
        self.sface_path = Path(sface_path)
        self.det_score_thresh = det_score_thresh
        self.cosine_threshold = cosine_threshold
        self._detector = None
        self._recognizer = None
        self._input_size: tuple[int, int] = (0, 0)
        self._gallery: list[dict[str, Any]] = []
        self._gallery_matrix: np.ndarray = np.empty((0, 128), dtype=np.float32)
        self._init_error = ""

        if auto_download_models:
            ok, msg = ensure_face_models_available(self.yunet_path, self.sface_path)
            if not ok:
                self._init_error = msg
        self._init_models()
        self.reload_gallery()

    def _init_models(self) -> None:
        try:
            if self.yunet_path.exists():
                self._detector = cv2.FaceDetectorYN.create(
                    str(self.yunet_path), "", (640, 480), self.det_score_thresh, 0.30, 5000
                )
                self._input_size = (640, 480)
            if self.sface_path.exists():
                self._recognizer = cv2.FaceRecognizerSF.create(str(self.sface_path), "")
        except Exception as exc:
            self._init_error = str(exc)

    @property
    def models_ready(self) -> bool:
        return self._detector is not None and self._recognizer is not None

    @property
    def init_error(self) -> str:
        return self._init_error

    @property
    def gallery_size(self) -> int:
        return len(self._gallery)

    def _detect_raw(self, frame_bgr: np.ndarray) -> np.ndarray:
        if self._detector is None or frame_bgr is None or frame_bgr.size == 0:
            return np.empty((0, 15), dtype=np.float32)
        h, w = frame_bgr.shape[:2]
        if self._input_size != (w, h):
            self._detector.setInputSize((w, h))
            self._input_size = (w, h)
        _, faces = self._detector.detect(frame_bgr)
        return np.empty((0, 15), dtype=np.float32) if faces is None else faces

    def extract_embedding(self, image_bgr: np.ndarray, face_row: Optional[np.ndarray] = None) -> tuple[Optional[np.ndarray], Optional[np.ndarray], str]:
        """Extract normalized 128-D SFace embedding from an image (or specified face row)."""
        if not self.models_ready:
            return None, None, self._init_error or "Face recognition models are not loaded."
        if image_bgr is None or image_bgr.size == 0:
            return None, None, "Empty or invalid image."
        if face_row is None:
            faces = self._detect_raw(image_bgr)
            if len(faces) == 0:
                return None, None, "No clear face detected. Use a well-lit front-facing photo."
            face_row = max(faces, key=lambda f: float(f[2]) * float(f[3]))
        try:
            aligned = self._recognizer.alignCrop(image_bgr, face_row)
            feat = self._recognizer.feature(aligned)
            norm_feat = feat / (np.linalg.norm(feat) + 1e-8)
            return norm_feat.astype(np.float32), aligned, "OK"
        except Exception as exc:
            return None, None, f"Embedding extraction failed: {exc}"

    def reload_gallery(self) -> int:
        """Decrypt active consented biometric embeddings into a contiguous L2-normalized matrix for fast BLAS 1:N matching."""
        self._gallery.clear()
        vecs: list[np.ndarray] = []
        df = self.db.list_active_face_profiles()
        if df.empty:
            self._gallery_matrix = np.empty((0, 128), dtype=np.float32)
            return 0
        for _, row in df.iterrows():
            try:
                emb = decrypt_embedding(str(row["embedding_enc"])).astype(np.float32).reshape(-1)
                norm = float(np.linalg.norm(emb))
                if norm < 1e-8:
                    continue
                emb_u = emb / norm
                vecs.append(emb_u)
                self._gallery.append(
                    {
                        "person_id": str(row["person_id"]),
                        "full_name": str(row["full_name"]),
                        "category": str(row["category"]),
                        "entry_status": str(row["entry_status"]),
                        "photo_path": str(row["photo_path"]),
                        "embedding": emb_u.reshape(1, -1),
                    }
                )
            except Exception:
                continue
        if vecs:
            self._gallery_matrix = np.ascontiguousarray(np.vstack(vecs), dtype=np.float32)
        else:
            self._gallery_matrix = np.empty((0, 128), dtype=np.float32)
        return len(self._gallery)

    def register_person(
        self,
        person_id: str,
        full_name: str,
        image_bgr: np.ndarray,
        category: str = "Visitor",
        age: Optional[int] = None,
        contact_info: str = "",
        entry_status: str = "OUTSIDE",
        consent_confirmed: bool = False,
        consent_note: str = "",
        recorded_by: str = "ADMIN",
        is_demo: int = 0,
        save_photo_path: Optional[Path] = None,
        total_visits: int = 0,
    ) -> dict[str, Any]:
        """Register a consenting individual with an encrypted 128-D SFace embedding."""
        pid = person_id.strip().upper()
        if not consent_confirmed:
            return {"ok": False, "error": "Explicit consent is required before registering a face profile."}
        if not pid or not full_name.strip():
            return {"ok": False, "error": "Both Person ID and Full Name are required."}

        work_img = resize_for_inference(image_bgr)
        emb, aligned, msg = self.extract_embedding(work_img)
        if emb is None:
            return {"ok": False, "error": msg}

        if save_photo_path is not None:
            photo_file = Path(save_photo_path)
            photo_file.parent.mkdir(parents=True, exist_ok=True)
            if not photo_file.exists():
                cv2.imwrite(str(photo_file), cv2.resize(work_img, (320, 320), interpolation=cv2.INTER_AREA))
        else:
            photo_file = FACES_DIR / f"{pid}.jpg"
            cv2.imwrite(str(photo_file), cv2.resize(aligned if aligned is not None else work_img, (256, 256), interpolation=cv2.INTER_AREA))

        now_iso = datetime.now(timezone.utc).isoformat()
        self.db.upsert_person(
            {
                "person_id": pid,
                "full_name": full_name.strip(),
                "age": int(age) if age is not None else None,
                "category": category.strip(),
                "contact_info": contact_info.strip(),
                "entry_status": entry_status.strip(),
                "registration_date": now_iso[:10],
                "total_visits": int(total_visits),
                "photo_path": str(photo_file),
                "is_demo": int(is_demo),
                "active": 1,
                "created_at": now_iso,
            }
        )
        enc_token = encrypt_embedding(emb)
        self.db.upsert_face_profile(
            person_id=pid,
            embedding_enc=enc_token,
            embedding_dim=int(emb.size),
            model_name="SFace-2021dec",
            encryption_scheme=ENCRYPTION_SCHEME,
            consent_active=1,
        )
        self.db.record_consent(
            person_id=pid,
            consent_status="GRANTED",
            consent_note=consent_note.strip() or ("Synthetic demo fixture" if is_demo else "Verified opt-in consent"),
            recorded_by=recorded_by,
        )
        self.reload_gallery()
        return {"ok": True, "person_id": pid, "full_name": full_name.strip(), "photo_path": str(photo_file)}

    def match_embedding(self, emb: np.ndarray) -> tuple[Optional[dict[str, Any]], float]:
        """Vectorized O(N*128) BLAS cosine similarity matching against the decrypted gallery matrix."""
        if self._gallery_matrix.shape[0] == 0 or not self._gallery:
            return None, 0.0
        q = np.asarray(emb, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(q))
        if norm < 1e-8 or q.size != self._gallery_matrix.shape[1]:
            return None, 0.0
        q_u = q / norm
        sims = self._gallery_matrix @ q_u
        best_idx = int(np.argmax(sims))
        best_score = float(sims[best_idx])
        if best_score >= self.cosine_threshold:
            return self._gallery[best_idx], round(best_score, 3)
        return None, round(max(0.0, best_score), 3)

    def recognize_frame(
        self,
        frame_bgr: np.ndarray,
        camera_id: str = "CAM-ID-01",
        log_to_db: bool = True,
        record_entry_exit: bool = False,
        gate_direction: str = "IN",
        gate_id: str = "LOC-G1",
        is_demo: int = 0,
    ) -> RecognitionFrameResult:
        """Detect all faces, match against encrypted gallery (vectorized BLAS), draw green/yellow boxes, and prevent duplicate visitor counts."""
        t0 = time.perf_counter()
        if not self.models_ready:
            return RecognitionFrameResult(
                annotated_bgr=frame_bgr.copy() if frame_bgr is not None else np.zeros((360, 640, 3), dtype=np.uint8),
                models_ready=False,
                note=self._init_error or "Face recognition models unavailable.",
            )

        if frame_bgr is None or frame_bgr.size == 0:
            return RecognitionFrameResult(
                annotated_bgr=np.zeros((360, 640, 3), dtype=np.uint8),
                models_ready=True,
                note="Empty or unreadable image.",
            )

        work = resize_for_inference(frame_bgr)
        out = work.copy()
        fh, fw = out.shape[:2]
        faces_raw = self._detect_raw(work)
        matches: list[IdentityMatch] = []
        reg_count = 0
        unk_count = 0
        new_visitors = 0

        for idx, f in enumerate(faces_raw, start=1):
            x, y, w, h = int(max(0, f[0])), int(max(0, f[1])), int(f[2]), int(f[3])
            det_conf = float(f[14])
            emb, _, _ = self.extract_embedding(work, face_row=f)

            entry = None
            sim = 0.0
            if emb is not None:
                entry, sim = self.match_embedding(emb)

            if entry is not None:
                is_reg = True
                pid = entry["person_id"]
                fname = entry["full_name"]
                cat = entry["category"]
                track_id = f"TRK-{pid}"
                reg_count += 1
                box_bgr = (129, 185, 16)  # Green (#10B981)
                label_top = f"{fname} ({pid})"
                label_sub = f"{cat} · {sim * 100:.0f}%"
            else:
                is_reg = False
                pid = None
                fname = "Unknown"
                cat = "Unregistered"
                cx_b = int((x + w * 0.5) // 48)
                cy_b = int((y + h * 0.5) // 48)
                track_id = f"UNK-{camera_id}-{cx_b}x{cy_b}"
                unk_count += 1
                box_bgr = (36, 214, 250)  # Yellow (#FACC15)
                label_top = "Unknown"
                label_sub = f"Det {det_conf * 100:.0f}%"

            is_new_v = False
            if log_to_db:
                is_new_v = self.db.upsert_visitor_track(person_id=pid, track_id=track_id, camera_id=camera_id)
                if is_new_v:
                    new_visitors += 1
                self.db.log_recognition_event(
                    person_id=pid,
                    recognized_name=fname,
                    status="RECOGNIZED" if is_reg else "UNKNOWN",
                    confidence=sim if is_reg else det_conf,
                    camera_id=camera_id,
                    track_id=track_id,
                    is_demo=is_demo,
                )
                if record_entry_exit and is_reg and pid is not None:
                    self.db.log_entry_exit(
                        person_id=pid,
                        full_name=fname,
                        direction=gate_direction,
                        gate_id=gate_id,
                        camera_id=camera_id,
                        confidence=sim,
                    )

            # Draw crisp bounding box + edge-clamped non-clipping label pill
            cv2.rectangle(out, (x, y), (min(fw - 1, x + w), min(fh - 1, y + h)), box_bgr, 3)
            font = cv2.FONT_HERSHEY_SIMPLEX
            (tw1, _), _ = cv2.getTextSize(label_top, font, 0.48, 1)
            (tw2, _), _ = cv2.getTextSize(label_sub, font, 0.40, 1)
            pill_w = min(fw - 2, max(tw1, tw2) + 14)
            px1 = max(0, min(x, fw - pill_w - 1))
            py1 = y - 38 if y >= 40 else min(max(0, fh - 38), y + h + 4)
            cv2.rectangle(out, (px1, py1), (min(fw - 1, px1 + pill_w), min(fh - 1, py1 + 36)), (12, 17, 28), -1)
            cv2.rectangle(out, (px1, py1), (min(fw - 1, px1 + pill_w), min(fh - 1, py1 + 36)), box_bgr, 1)
            cv2.putText(out, label_top, (px1 + 6, py1 + 15), font, 0.48, box_bgr, 1, cv2.LINE_AA)
            cv2.putText(out, label_sub, (px1 + 6, py1 + 30), font, 0.40, (226, 232, 240), 1, cv2.LINE_AA)

            matches.append(
                IdentityMatch(
                    face_index=idx,
                    bbox=(x, y, w, h),
                    det_confidence=round(det_conf, 3),
                    is_registered=is_reg,
                    person_id=pid,
                    full_name=fname,
                    category=cat,
                    match_confidence=round(sim if is_reg else det_conf, 3),
                    track_id=track_id,
                    is_new_visitor=is_new_v,
                )
            )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return RecognitionFrameResult(
            annotated_bgr=out,
            matches=matches,
            total_faces=len(matches),
            registered_count=reg_count,
            unknown_count=unk_count,
            new_unique_visitors=new_visitors,
            models_ready=True,
            latency_ms=round(elapsed_ms, 1),
        )

    def search_by_face_image(self, image_bgr: np.ndarray, top_k: int = 3) -> dict[str, Any]:
        """Match an uploaded/captured face photo against encrypted active registered profiles using vectorized cosine dot product."""
        work = resize_for_inference(image_bgr)
        emb, _, msg = self.extract_embedding(work)
        if emb is None:
            return {"ok": False, "error": msg, "matches": []}
        if self._gallery_matrix.shape[0] == 0 or not self._gallery:
            return {"ok": True, "matches": [], "note": "No active registered face profiles."}

        q = np.asarray(emb, dtype=np.float32).reshape(-1)
        q_u = q / (float(np.linalg.norm(q)) + 1e-8)
        sims = self._gallery_matrix @ q_u
        k = min(int(top_k), len(self._gallery))
        top_indices = np.argsort(-sims)[:k]
        matches = [
            {
                "person_id": self._gallery[int(i)]["person_id"],
                "full_name": self._gallery[int(i)]["full_name"],
                "category": self._gallery[int(i)]["category"],
                "similarity": round(float(sims[int(i)]), 3),
                "matched": bool(float(sims[int(i)]) >= self.cosine_threshold),
            }
            for i in top_indices
        ]
        return {"ok": True, "matches": matches}

    def revoke_consent_and_delete(self, person_id: str, recorded_by: str = "ADMIN", delete_person: bool = True) -> dict[str, Any]:
        photo_path = self.db.revoke_consent_and_delete_biometrics(person_id, recorded_by=recorded_by, delete_person=delete_person)
        # Remove uploaded photo copy inside data/faces/ (never delete repo-bundled demo fixture portraits)
        if photo_path:
            pp = Path(photo_path)
            if pp.exists() and FACES_DIR.resolve() in pp.resolve().parents:
                pp.unlink(missing_ok=True)
        self.reload_gallery()
        return {"ok": True, "person_id": person_id}

    def seed_fictional_identities_if_empty(self) -> int:
        """Seed 15 fictional sample individuals using synthetic AI portraits + real encrypted SFace embeddings."""
        existing = self.db.list_persons(only_active=False)
        if not existing.empty:
            return 0
        if not self.models_ready:
            return 0

        rng = random.Random(2026)
        now = datetime.now(timezone.utc)
        seeded = 0

        for item in FICTIONAL_SEED_PEOPLE:
            pid = item["person_id"]
            img_path = DEMO_FACES_DIR / f"{pid}.jpg"
            if not img_path.exists():
                continue
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            res = self.register_person(
                person_id=pid,
                full_name=item["full_name"],
                image_bgr=img,
                category=item["category"],
                age=item["age"],
                contact_info=item["contact_info"],
                entry_status=item["entry_status"],
                consent_confirmed=True,
                consent_note="Fictional synthetic demo identity (no real person data)",
                recorded_by="SYSTEM_SEED",
                is_demo=1,
                save_photo_path=img_path,
                total_visits=item["total_visits"],
            )
            if not res["ok"]:
                continue
            seeded += 1

            # Seed deduplicated visitor track + realistic multi-day recognition & entry/exit history (flagged is_demo=1)
            # Keep historical log entries from overwriting intended current entry_status (INSIDE/OUTSIDE).
            self.db.upsert_visitor_track(
                person_id=pid,
                track_id=f"TRK-{pid}",
                camera_id=rng.choice(["CAM-ID-01", "CAM-ID-02"]),
                ts_iso=(now - timedelta(hours=rng.randint(1, 5))).isoformat(),
                increment_visits=False,
            )
            for d_off in range(min(5, item["total_visits"])):
                ts_in = now - timedelta(days=d_off, hours=rng.randint(1, 8), minutes=rng.randint(0, 50))
                sim = round(rng.uniform(0.62, 0.94), 3)
                cam = rng.choice(["CAM-ID-01", "CAM-ID-02"])
                gate = rng.choice(["LOC-G1", "LOC-G2", "LOC-G3"])
                self.db.log_recognition_event(pid, item["full_name"], "RECOGNIZED", sim, camera_id=cam, track_id=f"TRK-{pid}", is_demo=1, ts_iso=ts_in.isoformat())
                self.db.log_entry_exit(pid, item["full_name"], "IN", gate_id=gate, camera_id=cam, confidence=sim, ts_iso=ts_in.isoformat(), update_status=False)
                if item["entry_status"] == "OUTSIDE" or d_off > 0:
                    ts_out = ts_in + timedelta(hours=rng.randint(1, 4))
                    if ts_out < now:
                        self.db.log_entry_exit(pid, item["full_name"], "OUT", gate_id=gate, camera_id=cam, confidence=sim, ts_iso=ts_out.isoformat(), update_status=False)

        # Seed a few anonymous unknown detections + deduplicated tracks for analytics charts (flagged is_demo=1)
        for k in range(12):
            ts_u = now - timedelta(days=rng.randint(0, 4), hours=rng.randint(0, 10))
            self.db.upsert_visitor_track(person_id=None, track_id=f"UNK-SEED-{k}", camera_id="CAM-ID-01", ts_iso=ts_u.isoformat(), increment_visits=False)
            self.db.log_recognition_event(None, "Unknown", "UNKNOWN", round(rng.uniform(0.71, 0.95), 3), camera_id="CAM-ID-01", track_id=f"UNK-SEED-{k}", is_demo=1, ts_iso=ts_u.isoformat())

        self.reload_gallery()
        return seeded
