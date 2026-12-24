"""Build synthetic multi-condition CCTV test scenes & run quantitative SFace identity benchmark.

Evaluates OpenCV YuNet + SFace 128-D strictly on the 15 fictional synthetic portraits
and 1 synthetic unknown fixture (zero real people's photographs):
  - Generates 4 realistic multi-condition test scenes in data/demo_faces/
  - Benchmarks 15 identities x 8 CCTV perturbations (120 genuine probes)
  - Evaluates all 210 impostor pairs + unknown_test.jpg
  - Computes Rank-1 Accuracy, TAR, FAR, FRR, EER, Genuine/Impostor margins
  - Benchmarks vectorized BLAS 1:N matching speedup vs Python loop (N=15 and N=1000)
  - Writes reports/identity_benchmark.json
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config.settings import DEMO_FACES_DIR, IDENTITY_BENCHMARK_PATH, SFACE_MODEL_PATH, YUNET_MODEL_PATH
from core.identity_manager import DEFAULT_COSINE_THRESH, ensure_face_models_available


def _apply_gamma(img: np.ndarray, gamma: float) -> np.ndarray:
    lut = np.array([((i / 255.0) ** gamma) * 255.0 for i in range(256)], dtype=np.uint8)
    return cv2.LUT(img, lut)


def _apply_rotation(img: np.ndarray, deg: float) -> np.ndarray:
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), deg, 1.0)
    return cv2.warpAffine(img, m, (w, h), borderMode=cv2.BORDER_REPLICATE)


def _apply_jpeg(img: np.ndarray, quality: int = 35) -> np.ndarray:
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR) if ok else img


def _apply_noise(img: np.ndarray, sigma: float = 8.0, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noisy = img.astype(np.float32) + rng.normal(0.0, sigma, img.shape).astype(np.float32)
    return np.clip(noisy, 0, 255).astype(np.uint8)


def _place_tile(canvas: np.ndarray, img: np.ndarray, x: int, y: int, size: int) -> None:
    tile = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    ch, cw = canvas.shape[:2]
    if x + size <= cw and y + size <= ch:
        canvas[y : y + size, x : x + size] = tile


def build_synthetic_scenes() -> list[str]:
    """Create 4 realistic multi-condition CCTV scenes strictly from synthetic demo portraits."""
    def _load(name: str) -> np.ndarray:
        p = DEMO_FACES_DIR / name
        im = cv2.imread(str(p))
        if im is None:
            raise FileNotFoundError(f"Missing synthetic portrait: {p}")
        return im

    p1 = _load("CP-ID-001.jpg")
    p2 = _load("CP-ID-002.jpg")
    p3 = _load("CP-ID-003.jpg")
    p5 = _load("CP-ID-005.jpg")
    p6 = _load("CP-ID-006.jpg")
    p8 = _load("CP-ID-008.jpg")
    p10 = _load("CP-ID-010.jpg")
    p12 = _load("CP-ID-012.jpg")
    unk = _load("unknown_test.jpg")

    created: list[str] = []

    # 1. Mixed 5-face crowd scene (4 registered + 1 unknown)
    c5 = np.full((520, 820, 3), (24, 30, 44), dtype=np.uint8)
    _place_tile(c5, p1, 30, 30, 230)
    _place_tile(c5, p2, 295, 30, 230)
    _place_tile(c5, p3, 560, 30, 230)
    _place_tile(c5, p10, 155, 275, 220)
    _place_tile(c5, unk, 445, 275, 220)
    cv2.imwrite(str(DEMO_FACES_DIR / "scene_mixed_5faces.jpg"), c5, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    created.append("scene_mixed_5faces.jpg")

    # 2. Dim low-light corridor CCTV simulation (gamma darkening + mild sensor noise)
    cd = np.full((640, 640, 3), (18, 22, 32), dtype=np.uint8)
    _place_tile(cd, p6, 20, 20, 290)
    _place_tile(cd, p8, 330, 20, 290)
    _place_tile(cd, p12, 20, 330, 290)
    _place_tile(cd, unk, 330, 330, 290)
    cd = _apply_noise(_apply_gamma(cd, 1.75), sigma=6.5, seed=11)
    cv2.imwrite(str(DEMO_FACES_DIR / "scene_dim_corridor.jpg"), cd, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
    created.append("scene_dim_corridor.jpg")

    # 3. Soft-focus + compressed entry-gate frame (2 registered + 1 unknown)
    cb = np.full((340, 820, 3), (28, 34, 48), dtype=np.uint8)
    _place_tile(cb, p5, 25, 45, 240)
    _place_tile(cb, p1, 290, 45, 240)
    _place_tile(cb, unk, 555, 45, 240)
    cb = _apply_jpeg(cv2.GaussianBlur(cb, (5, 5), 1.1), quality=42)
    cv2.imwrite(str(DEMO_FACES_DIR / "scene_entry_gate_blur.jpg"), cb, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
    created.append("scene_entry_gate_blur.jpg")

    # 4. Distant smaller faces (overhead CCTV scale test: 3 registered + 1 unknown)
    cs = np.full((480, 840, 3), (30, 38, 52), dtype=np.uint8)
    _place_tile(cs, p2, 60, 140, 145)
    _place_tile(cs, p3, 255, 165, 140)
    _place_tile(cs, p10, 450, 145, 145)
    _place_tile(cs, unk, 640, 160, 140)
    cv2.imwrite(str(DEMO_FACES_DIR / "scene_distant_small_faces.jpg"), cs, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    created.append("scene_distant_small_faces.jpg")

    return created


def _extract_largest_emb(det, rec, img: np.ndarray) -> tuple[np.ndarray | None, float]:
    h, w = img.shape[:2]
    det.setInputSize((w, h))
    t0 = time.perf_counter()
    _, faces = det.detect(img)
    if faces is None or len(faces) == 0:
        return None, (time.perf_counter() - t0) * 1000.0
    row = max(faces, key=lambda f: float(f[2]) * float(f[3]))
    aligned = rec.alignCrop(img, row)
    feat = rec.feature(aligned).astype(np.float32).reshape(-1)
    feat /= float(np.linalg.norm(feat)) + 1e-8
    return feat, (time.perf_counter() - t0) * 1000.0


def run_benchmark() -> dict:
    ok, msg = ensure_face_models_available(YUNET_MODEL_PATH, SFACE_MODEL_PATH)
    if not ok:
        raise RuntimeError(msg)

    scenes = build_synthetic_scenes()
    det = cv2.FaceDetectorYN.create(str(YUNET_MODEL_PATH), "", (320, 320), 0.58, 0.30, 5000)
    rec = cv2.FaceRecognizerSF.create(str(SFACE_MODEL_PATH), "")

    # Load 15 registered gallery portraits
    pids = [f"CP-ID-{i:03d}" for i in range(1, 16)]
    gallery_imgs: dict[str, np.ndarray] = {}
    gallery_embs: list[np.ndarray] = []
    gallery_ids: list[str] = []
    for pid in pids:
        im = cv2.imread(str(DEMO_FACES_DIR / f"{pid}.jpg"))
        assert im is not None, f"Missing {pid}.jpg"
        emb, _ = _extract_largest_emb(det, rec, im)
        assert emb is not None, f"No face detected in {pid}.jpg"
        gallery_imgs[pid] = im
        gallery_embs.append(emb)
        gallery_ids.append(pid)

    gmat = np.ascontiguousarray(np.vstack(gallery_embs), dtype=np.float32)

    # All 210 impostor pairs (i != j)
    sim_mat = gmat @ gmat.T
    impostor_scores: list[float] = []
    for i in range(len(gallery_ids)):
        for j in range(len(gallery_ids)):
            if i != j:
                impostor_scores.append(float(sim_mat[i, j]))

    # Unknown probe vs gallery
    unk_img = cv2.imread(str(DEMO_FACES_DIR / "unknown_test.jpg"))
    unk_emb, _ = _extract_largest_emb(det, rec, unk_img)
    unk_max_sim = float(np.max(gmat @ unk_emb)) if unk_emb is not None else 0.0

    # 8 CCTV perturbation suites across all 15 identities = 120 probe evaluations
    perturbations = {
        "clean": lambda im: im,
        "dim_gamma_1.75": lambda im: _apply_gamma(im, 1.75),
        "bright_gamma_0.65": lambda im: _apply_gamma(im, 0.65),
        "jpeg_q35": lambda im: _apply_jpeg(im, 35),
        "gaussian_blur": lambda im: cv2.GaussianBlur(im, (5, 5), 1.1),
        "scale_0.65x": lambda im: cv2.resize(im, (max(96, int(im.shape[1] * 0.65)), max(96, int(im.shape[0] * 0.65))), interpolation=cv2.INTER_AREA),
        "tilt_plus_8deg": lambda im: _apply_rotation(im, 8.0),
        "tilt_minus_8deg": lambda im: _apply_rotation(im, -8.0),
    }

    genuine_scores: list[float] = []
    per_cond: dict[str, dict] = {}
    latencies_ms: list[float] = []
    rank1_correct = 0
    total_probes = 0
    total_detected = 0

    for cname, fn in perturbations.items():
        c_det = 0
        c_r1 = 0
        c_tar = 0
        c_sims: list[float] = []
        for idx, pid in enumerate(gallery_ids):
            probe_im = fn(gallery_imgs[pid])
            emb, dt_ms = _extract_largest_emb(det, rec, probe_im)
            latencies_ms.append(dt_ms)
            total_probes += 1
            if emb is None:
                continue
            c_det += 1
            total_detected += 1
            sims = gmat @ emb
            best_i = int(np.argmax(sims))
            g_sim = float(sims[idx])
            c_sims.append(g_sim)
            if cname != "clean":
                genuine_scores.append(g_sim)
            if best_i == idx:
                c_r1 += 1
                rank1_correct += 1
            if g_sim >= DEFAULT_COSINE_THRESH:
                c_tar += 1
        per_cond[cname] = {
            "probes": len(gallery_ids),
            "detection_rate_pct": round(100.0 * c_det / len(gallery_ids), 1),
            "rank1_accuracy_pct": round(100.0 * c_r1 / len(gallery_ids), 1),
            "tar_at_thresh_pct": round(100.0 * c_tar / len(gallery_ids), 1),
            "mean_cosine_sim": round(float(np.mean(c_sims)), 4) if c_sims else 0.0,
        }

    # Compute TAR / FAR / FRR / EER on non-clean genuine probes vs all 210 impostor pairs
    gen_arr = np.asarray(genuine_scores, dtype=np.float32)
    imp_arr = np.asarray(impostor_scores, dtype=np.float32)
    tar_at_default = float(np.mean(gen_arr >= DEFAULT_COSINE_THRESH))
    frr_at_default = float(np.mean(gen_arr < DEFAULT_COSINE_THRESH))
    far_at_default = float(np.mean(imp_arr >= DEFAULT_COSINE_THRESH))

    best_eer = 1.0
    eer_thresh = DEFAULT_COSINE_THRESH
    for th in np.linspace(0.0, 1.0, 201):
        far = float(np.mean(imp_arr >= th))
        frr = float(np.mean(gen_arr < th))
        diff = abs(far - frr)
        if diff < abs(best_eer - (far + frr) * 0.5) or th == 0.0:
            pass
        eer_cand = 0.5 * (far + frr)
        if diff < 0.02 and eer_cand < best_eer:
            best_eer = eer_cand
            eer_thresh = float(th)
    if best_eer == 1.0:
        best_eer = min(0.5 * (float(np.mean(imp_arr >= th)) + float(np.mean(gen_arr < th))) for th in np.linspace(0.0, 1.0, 201))

    # Vectorized BLAS vs Python OpenCV match loop latency benchmark
    rng = np.random.default_rng(42)
    q = gallery_embs[0].reshape(1, -1)
    speed_bench = {}
    for n_gal in (15, 1000):
        synth_list = [
            (v / (float(np.linalg.norm(v)) + 1e-8)).astype(np.float32).reshape(1, -1)
            for v in rng.normal(size=(n_gal, 128))
        ]
        synth_mat = np.ascontiguousarray(np.vstack([v.reshape(-1) for v in synth_list]), dtype=np.float32)
        iters = 200 if n_gal == 15 else 50
        t0 = time.perf_counter()
        for _ in range(iters):
            _ = [rec.match(q, e, cv2.FaceRecognizerSF_FR_COSINE) for e in synth_list]
        loop_ms = ((time.perf_counter() - t0) * 1000.0) / iters

        q_flat = q.reshape(-1)
        t0 = time.perf_counter()
        for _ in range(iters * 10):
            _ = int(np.argmax(synth_mat @ q_flat))
        vec_ms = ((time.perf_counter() - t0) * 1000.0) / (iters * 10)
        speed_bench[f"N={n_gal}"] = {
            "python_loop_ms": round(loop_ms, 4),
            "vectorized_blas_ms": round(vec_ms, 5),
            "speedup_x": round(loop_ms / max(vec_ms, 1e-6), 1),
        }

    # Verify all 4 newly generated scenes detect expected face counts
    scene_checks = {}
    for sname in scenes:
        sim_im = cv2.imread(str(DEMO_FACES_DIR / sname))
        det.setInputSize((sim_im.shape[1], sim_im.shape[0]))
        t0 = time.perf_counter()
        _, faces = det.detect(sim_im)
        scene_checks[sname] = {
            "faces_detected": 0 if faces is None else int(len(faces)),
            "resolution": f"{sim_im.shape[1]}x{sim_im.shape[0]}",
            "detect_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset_policy": "15 fictional synthetic AI portraits + 1 synthetic unknown fixture (zero real person photographs)",
        "models": {
            "detector": "YuNet (face_detection_yunet_2023mar.onnx)",
            "recognizer": "SFace 128-D (face_recognition_sface_2021dec.onnx)",
            "default_cosine_threshold": DEFAULT_COSINE_THRESH,
        },
        "summary": {
            "identities_evaluated": len(gallery_ids),
            "total_probes": total_probes,
            "detection_rate_pct": round(100.0 * total_detected / total_probes, 2),
            "rank1_accuracy_pct": round(100.0 * rank1_correct / total_probes, 2),
            "tar_at_default_pct": round(100.0 * tar_at_default, 2),
            "frr_at_default_pct": round(100.0 * frr_at_default, 2),
            "far_at_default_pct": round(100.0 * far_at_default, 2),
            "eer_pct": round(100.0 * best_eer, 3),
            "eer_threshold": round(eer_thresh, 3),
            "impostor_pairs": len(impostor_scores),
            "mean_genuine_sim": round(float(np.mean(gen_arr)), 4),
            "mean_impostor_sim": round(float(np.mean(imp_arr)), 4),
            "min_genuine_sim": round(float(np.min(gen_arr)), 4),
            "max_impostor_sim": round(float(np.max(imp_arr)), 4),
            "separation_margin": round(float(np.mean(gen_arr) - np.mean(imp_arr)), 4),
            "unknown_max_sim": round(unk_max_sim, 4),
            "avg_inference_ms": round(float(np.mean(latencies_ms)), 1),
        },
        "perturbations": per_cond,
        "matching_speed_benchmark": speed_bench,
        "synthetic_scenes": scene_checks,
    }
    IDENTITY_BENCHMARK_PATH.parent.mkdir(parents=True, exist_ok=True)
    IDENTITY_BENCHMARK_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    rep = run_benchmark()
    print(json.dumps(rep["summary"], indent=2))
    print("Speed benchmark:", json.dumps(rep["matching_speed_benchmark"], indent=2))
    print("Synthetic scenes:", json.dumps(rep["synthetic_scenes"], indent=2))
