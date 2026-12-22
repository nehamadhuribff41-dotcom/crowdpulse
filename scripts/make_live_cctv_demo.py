"""Render a real moving-CCTV CrowdPulse demo video (frame-by-frame YOLOv8n + ByteTrack)."""

from __future__ import annotations

from collections import deque
from pathlib import Path
import sys
import time

import av
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config.settings import OUTPUTS_DIR, SAMPLES_DIR
from config.venues import ZoneDef, VenuePreset
from core.density import DensityAnalyzer, draw_zone_overlays
from core.detector import TrackedPerson

ART_DIR = Path("/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/9321071b-c8ef-4bb8-b0e2-114c8106f9b3")

W, H = 1280, 720
FPS = 25

FONT_BOLD = "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"
FONT_REG = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_MONO_B = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"
FONT_MONO = "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf"

F_HERO = ImageFont.truetype(FONT_BOLD, 68)
F_H2 = ImageFont.truetype(FONT_BOLD, 28)
F_H3 = ImageFont.truetype(FONT_BOLD, 20)
F_SMALL = ImageFont.truetype(FONT_REG, 16)
F_MONO_B = ImageFont.truetype(FONT_MONO_B, 15)
F_TINY = ImageFont.truetype(FONT_MONO, 13)


def make_bg() -> Image.Image:
    yy, xx = np.mgrid[0:H, 0:W]
    dist = np.sqrt(((xx - W * 0.25) / W) ** 2 + ((yy - H * 0.22) / H) ** 2)
    glow = np.clip(1.0 - dist * 1.45, 0.0, 1.0)
    arr = np.dstack([
        (7 + glow * 10).astype(np.uint8),
        (11 + glow * 26).astype(np.uint8),
        (20 + glow * 44).astype(np.uint8),
    ])
    img = Image.fromarray(arr)
    d = ImageDraw.Draw(img, "RGBA")
    for x in range(0, W, 64):
        d.line([(x, 0), (x, H)], fill=(148, 163, 184, 16), width=1)
    for y in range(0, H, 64):
        d.line([(0, y), (W, y)], fill=(148, 163, 184, 16), width=1)
    return img


def title_frame(bg: Image.Image, t: float, dur: float, heading: str, sub: str, tag: str) -> np.ndarray:
    img = bg.copy()
    d = ImageDraw.Draw(img, "RGBA")
    alpha = int(min(1.0, t / 0.5) * min(1.0, (dur - t) / 0.45) * 255)
    d.rounded_rectangle([72, 208, 72 + 410, 242], radius=17, fill=(0, 229, 255, int(35 * alpha / 255)), outline=(0, 229, 255, int(200 * alpha / 255)), width=2)
    d.text((90, 217), tag, font=F_TINY, fill=(0, 229, 255, alpha))
    d.text((72, 266), heading, font=F_HERO, fill=(248, 250, 252, alpha))
    d.text((74, 358), sub, font=F_H2, fill=(148, 163, 184, alpha))
    return np.array(img)


def render_tracked_clip(
    video_path: Path,
    venue: VenuePreset,
    cam_label: str,
    max_frames: int,
    scale_div: float,
    conf: float,
    stream: av.video.stream.VideoStream,
    container: av.container.OutputContainer,
    alert_banner_text: str | None = None,
) -> dict:
    # Fresh YOLO tracker instance per camera so IDs reset cleanly per cam
    model = YOLO(str(ROOT / "yolov8n.pt"))
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(video_path)

    dens_eng = DensityAnalyzer(grid_w=160, grid_h=90, sigma=5.2)
    trails: dict[int, deque] = {}
    stats = {"frames": 0, "peak_count": 0, "peak_risk": 0.0, "unique_ids": set()}
    ema_risks: dict[str, float] = {z.zone_id: 0.0 for z in venue.zones}

    t_start = time.time()
    for fi in range(max_frames):
        ok, raw = cap.read()
        if not ok:
            break
        frame = cv2.resize(raw, (W, H), interpolation=cv2.INTER_AREA)
        ts = fi / float(FPS)

        res = model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            classes=[0],
            conf=conf,
            iou=0.50,
            imgsz=640,
            max_det=200,
            verbose=False,
        )[0]

        people: list[TrackedPerson] = []
        if res.boxes is not None and len(res.boxes) > 0:
            xyxy = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            ids = res.boxes.id.int().cpu().numpy() if res.boxes.id is not None else np.arange(1, len(xyxy) + 1)
            for b, c, tid in zip(xyxy, confs, ids):
                tid_i = int(tid)
                stats["unique_ids"].add(tid_i)
                x1, y1, x2, y2 = int(b[0]), int(b[1]), int(b[2]), int(b[3])
                fx, fy = (x1 + x2) * 0.5, float(y2)
                q = trails.setdefault(tid_i, deque(maxlen=22))
                q.append((fx, fy, ts))
                vx = vy = 0.0
                if len(q) >= 3:
                    x0, y0, t0 = q[max(0, len(q) - 7)]
                    dt = max(1e-3, ts - t0)
                    vx = (fx - x0) / dt
                    vy = (fy - y0) / dt
                spd_px = float(np.hypot(vx, vy))
                people.append(
                    TrackedPerson(
                        track_id=tid_i,
                        bbox=(x1, y1, x2, y2),
                        confidence=float(c),
                        foot_xy=(fx, fy),
                        center_xy=((x1 + x2) * 0.5, (y1 + y2) * 0.5),
                        vx=vx,
                        vy=vy,
                        speed_mps=min(4.5, spd_px / 32.0),
                        heading_rad=float(np.arctan2(vy, vx)) if spd_px > 2.0 else 0.0,
                        history=[(p[0], p[1]) for p in q],
                    )
                )

        # Dynamic thermal KDE heatmap moving with the people!
        grid = dens_eng.compute_heatmap_grid(people, W, H)
        peak_ref = max(0.065, float(np.max(grid)) * 0.92)
        grid_norm = np.clip(grid / peak_ref, 0.0, 1.0)
        out = dens_eng.render_heatmap_overlay(frame, grid_norm, alpha=0.40)

        # Per-zone live metrics (smoothed so HUD numbers don't flicker)
        z_counts, z_dens, z_risks, z_labels = {}, {}, {}, {}
        for z in venue.zones:
            cnt = sum(1 for p in people if z.contains_norm(p.foot_xy[0] / W, p.foot_xy[1] / H))
            dens = round(min(5.2, (cnt * z.perspective_factor) / max(1.0, z.area_m2 / scale_div)), 2)
            raw_risk = min(96.0, max(5.0, dens * 21.0 + (8.0 if cnt >= 10 else 0.0)))
            ema_risks[z.zone_id] = 0.72 * ema_risks[z.zone_id] + 0.28 * raw_risk
            risk = round(ema_risks[z.zone_id], 1)
            lvl = "CRITICAL" if risk >= 80 else ("WARNING" if risk >= 60 else ("WATCH" if risk >= 35 else "SAFE"))
            z_counts[z.zone_id], z_dens[z.zone_id], z_risks[z.zone_id], z_labels[z.zone_id] = cnt, dens, risk, lvl

        # Draw motion trails + velocity arrows + ByteTrack boxes & persistent IDs
        for p in people:
            if p.speed_mps >= 2.0:
                col = (68, 68, 239)   # fast/red
            elif p.speed_mps >= 1.2:
                col = (11, 158, 245)  # brisk/amber
            else:
                col = (255, 229, 0)   # normal/cyan (BGR)

            if len(p.history) >= 2:
                pts = np.array(p.history[-16:], dtype=np.int32).reshape((-1, 1, 2))
                cv2.polylines(out, [pts], False, col, 2, cv2.LINE_AA)

            x1, y1, x2, y2 = p.bbox
            cv2.rectangle(out, (x1, y1), (x2, y2), col, 2)
            cv2.rectangle(out, (x1, max(0, y1 - 17)), (x1 + 42, max(17, y1)), col, -1)
            cv2.putText(out, f"#{p.track_id}", (x1 + 3, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (8, 12, 22), 1, cv2.LINE_AA)

            if p.speed_mps >= 0.35:
                fx, fy = int(p.foot_xy[0]), int(p.foot_xy[1])
                tx = int(np.clip(fx + p.vx * 0.38, 0, W - 1))
                ty = int(np.clip(fy + p.vy * 0.38, 0, H - 1))
                cv2.arrowedLine(out, (fx, fy), (tx, ty), (255, 255, 255), 2, tipLength=0.35)

        out = draw_zone_overlays(out, venue, z_risks, z_counts, z_dens, z_labels)

        hotspot = max(z_risks, key=z_risks.get)
        overall = round(0.65 * z_risks[hotspot] + 0.35 * (sum(z_risks.values()) / len(z_risks)), 1)
        olvl = "CRITICAL" if overall >= 80 else ("WARNING" if overall >= 60 else ("WATCH" if overall >= 35 else "SAFE"))
        ocol = (68, 68, 239) if overall >= 80 else ((22, 115, 249) if overall >= 60 else ((11, 158, 245) if overall >= 35 else (129, 185, 16)))

        stats["frames"] += 1
        stats["peak_count"] = max(stats["peak_count"], len(people))
        stats["peak_risk"] = max(stats["peak_risk"], overall)

        # Compose inside clean 1280x720 tactical frame: 52px top bar | 630px video | 38px bottom HUD
        rgb = cv2.cvtColor(out, cv2.COLOR_BGR2RGB)
        video_band = cv2.resize(rgb, (W, H - 90), interpolation=cv2.INTER_AREA)
        pil_img = Image.new("RGB", (W, H), (8, 12, 22))
        pil_img.paste(Image.fromarray(video_band), (0, 52))
        d = ImageDraw.Draw(pil_img, "RGBA")

        # Subtle dividers
        d.line([(0, 51), (W, 51)], fill=(30, 41, 59, 255), width=2)
        d.line([(0, H - 39), (W, H - 39)], fill=(30, 41, 59, 255), width=2)

        # Top-left live camera badge (zero overlap with Z1/Z2/Z3!)
        blink = (fi // 12) % 2 == 0
        d.rounded_rectangle([16, 10, 450, 42], radius=8, fill=(14, 22, 38, 255), outline=(0, 229, 255, 180), width=1)
        if blink:
            d.ellipse([28, 21, 38, 31], fill=(239, 68, 68, 255))
        d.text((46, 17), f"LIVE  {cam_label}  •  T+{ts:04.1f}s", font=F_MONO_B, fill=(248, 250, 252, 255))

        # Top-right dynamic alert pill when hotspot exceeds threshold
        if alert_banner_text and z_risks[hotspot] >= 55:
            ac = (239, 68, 68) if z_risks[hotspot] >= 75 else (249, 115, 22)
            d.rounded_rectangle([W - 440, 10, W - 16, 42], radius=8, fill=(32, 14, 18, 255), outline=(*ac, 240), width=2)
            d.text((W - 424, 19), f"ALERT {hotspot}: {alert_banner_text}", font=F_TINY, fill=(*ac, 255))
        else:
            d.rounded_rectangle([W - 250, 10, W - 16, 42], radius=8, fill=(12, 30, 26, 255), outline=(16, 185, 129, 180), width=1)
            d.text((W - 232, 19), "STATUS: ALL ZONES NORMAL", font=F_TINY, fill=(16, 185, 129, 255))

        # Crisp bottom HUD telemetry bar
        rgb_col = (ocol[2], ocol[1], ocol[0])
        d.text(
            (18, H - 28),
            f"CROWDPULSE [YOLOv8n+BYTETRACK]  |  ACTIVE: {len(people):02d} PAX  |  UNIQUE TRACKS: {len(stats['unique_ids']):03d}  |  HOTSPOT: {hotspot} ({z_dens[hotspot]:.2f}/m²)  |  RISK: {overall:.0f}/100 ({olvl})",
            font=F_MONO_B,
            fill=(*rgb_col, 255),
        )

        final_rgb = np.array(pil_img)
        vf = av.VideoFrame.from_ndarray(final_rgb, format="rgb24")
        for pkt in stream.encode(vf):
            container.mux(pkt)

        if (fi + 1) % 50 == 0:
            print(f"[{cam_label}] processed {fi+1}/{max_frames} frames ({(fi+1)/(time.time()-t_start):.1f} fps), active={len(people)}, risk={overall:.1f}", flush=True)

    cap.release()
    stats["unique_total"] = len(stats["unique_ids"])
    stats.pop("unique_ids")
    return stats


def main() -> None:
    bg = make_bg()
    out_art = ART_DIR / "crowdpulse_live_cctv_demo.mp4"
    out_repo = OUTPUTS_DIR / "crowdpulse_live_cctv_demo.mp4"

    container = av.open(str(out_art), mode="w")
    stream = container.add_stream("libx264", rate=FPS)
    stream.width = W
    stream.height = H
    stream.pix_fmt = "yuv420p"
    stream.options = {"crf": "22", "preset": "fast", "movflags": "+faststart"}

    # 1. Brief 2.0s intro card
    for i in range(int(2.0 * FPS)):
        fr = title_frame(
            bg, i / FPS, 2.0,
            "CrowdPulse Live",
            "Real Moving CCTV  •  Frame-by-Frame YOLOv8n + ByteTrack",
            "REAL VIDEO DEMO  •  1280×720  •  25 FPS",
        )
        for pkt in stream.encode(av.VideoFrame.from_ndarray(fr, format="rgb24")):
            container.mux(pkt)

    # 2. CAM-01: Real Elevated Concourse CCTV (250 frames = 10.0s real playback)
    v_concourse = VenuePreset(
        venue_id="concourse_live",
        name="Transit Concourse (CAM-01)",
        venue_type="Transit",
        description="Real elevated atrium CCTV",
        zones=[
            ZoneDef("Z1", "North-West", 0.0, 0.0, 0.33, 0.50, 20.0, 12, 20, is_entry=True, perspective_factor=1.25),
            ZoneDef("Z2", "North Center", 0.33, 0.0, 0.67, 0.50, 18.0, 10, 18, perspective_factor=1.35),
            ZoneDef("Z3", "North-East", 0.67, 0.0, 1.0, 0.50, 20.0, 12, 20, is_exit=True, perspective_factor=1.25),
            ZoneDef("Z4", "West Bypass", 0.0, 0.50, 0.33, 1.0, 22.0, 14, 22, is_exit=True, perspective_factor=0.90),
            ZoneDef("Z5", "Central Hall", 0.33, 0.50, 0.67, 1.0, 22.0, 14, 22, perspective_factor=0.95),
            ZoneDef("Z6", "South Exit", 0.67, 0.50, 1.0, 1.0, 22.0, 14, 22, is_exit=True, perspective_factor=0.90),
        ],
    )
    s1 = render_tracked_clip(
        SAMPLES_DIR / "real_concourse_cctv.mp4",
        v_concourse,
        "CAM-01 CONCOURSE",
        max_frames=250,
        scale_div=4.2,
        conf=0.20,
        stream=stream,
        container=container,
        alert_banner_text="NOTIFY Z2 TEAM → Neha (ntfy)",
    )
    print("CAM-01 DONE:", s1, flush=True)

    # 3. CAM-02: Real Color Street CCTV (225 frames = 9.0s real playback)
    v_street = VenuePreset(
        venue_id="street_live",
        name="Market Street (CAM-02)",
        venue_type="Public Street",
        description="Real color elevated pedestrian CCTV",
        zones=[
            ZoneDef("Z1", "Storefront W", 0.0, 0.0, 0.35, 0.55, 20.0, 12, 20, perspective_factor=1.2),
            ZoneDef("Z2", "Mid Corridor", 0.35, 0.0, 0.70, 0.55, 18.0, 10, 18, perspective_factor=1.35),
            ZoneDef("Z3", "East Side", 0.70, 0.0, 1.0, 0.55, 20.0, 12, 20, is_exit=True, perspective_factor=1.2),
            ZoneDef("Z4", "SW Walk", 0.0, 0.55, 0.50, 1.0, 24.0, 14, 24, is_exit=True, perspective_factor=0.9),
            ZoneDef("Z5", "SE Exit", 0.50, 0.55, 1.0, 1.0, 24.0, 14, 24, is_exit=True, perspective_factor=0.9),
        ],
    )
    s2 = render_tracked_clip(
        SAMPLES_DIR / "real_street_cctv.mp4",
        v_street,
        "CAM-02 STREET",
        max_frames=225,
        scale_div=4.2,
        conf=0.22,
        stream=stream,
        container=container,
        alert_banner_text="FLOW SURGE MONITORED",
    )
    print("CAM-02 DONE:", s2, flush=True)

    # 4. Brief 2.0s outro card
    for i in range(int(2.0 * FPS)):
        fr = title_frame(
            bg, i / FPS, 2.0,
            "CrowdPulse Ready",
            f"Tracked {s1['unique_total'] + s2['unique_total']} unique people across 2 live cameras",
            "REAL-TIME DETECTION  •  HEATMAPS  •  COORDINATOR ALERTS",
        )
        for pkt in stream.encode(av.VideoFrame.from_ndarray(fr, format="rgb24")):
            container.mux(pkt)

    for pkt in stream.encode():
        container.mux(pkt)
    container.close()

    out_repo.write_bytes(out_art.read_bytes())
    print(f"FINAL VIDEO: {out_art} ({out_art.stat().st_size / (1024*1024):.2f} MB)")


if __name__ == "__main__":
    main()
