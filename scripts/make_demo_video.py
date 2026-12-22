"""Render a polished 1280x720 H.264 CrowdPulse product demo video using PyAV (libx264) & Pillow."""

from __future__ import annotations

import math
from pathlib import Path
import sys

import av
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config.settings import OUTPUTS_DIR
from config.venues import get_venue_presets
from core.simulation import SimulationParams, run_whatif_comparison

ART_DIR = Path("/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/9321071b-c8ef-4bb8-b0e2-114c8106f9b3")

W, H = 1280, 720
FPS = 24

FONT_BOLD = "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"
FONT_REG = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_MONO = "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf"
FONT_MONO_B = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"


def _f(path: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(path, size)


F_HERO = _f(FONT_BOLD, 74)
F_H1 = _f(FONT_BOLD, 42)
F_H2 = _f(FONT_BOLD, 28)
F_H3 = _f(FONT_BOLD, 21)
F_BODY = _f(FONT_REG, 19)
F_SMALL = _f(FONT_REG, 15)
F_TINY = _f(FONT_MONO, 13)
F_MONO_B = _f(FONT_MONO_B, 17)
F_MONO_SM = _f(FONT_MONO, 15)
F_KPI = _f(FONT_MONO_B, 42)


def ease_in_out(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def ease_out(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 1.0 - (1.0 - t) ** 3


def make_dark_bg() -> Image.Image:
    """Create sleek dark command-center radial gradient background with subtle grid."""
    yy, xx = np.mgrid[0:H, 0:W]
    cx, cy = W * 0.25, H * 0.2
    dist = np.sqrt(((xx - cx) / W) ** 2 + ((yy - cy) / H) ** 2)
    glow = np.clip(1.0 - dist * 1.4, 0.0, 1.0)
    r = (7 + glow * 10).astype(np.uint8)
    g = (11 + glow * 26).astype(np.uint8)
    b = (20 + glow * 44).astype(np.uint8)
    arr = np.dstack([r, g, b])
    img = Image.fromarray(arr, mode="RGB")
    draw = ImageDraw.Draw(img, "RGBA")
    for x in range(0, W, 64):
        draw.line([(x, 0), (x, H)], fill=(148, 163, 184, 16), width=1)
    for y in range(0, H, 64):
        draw.line([(0, y), (W, y)], fill=(148, 163, 184, 16), width=1)
    return img


def load_rgb(path: Path) -> np.ndarray:
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(path)
    img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def draw_top_badge(draw: ImageDraw.ImageDraw, text: str, color=(0, 229, 255), x: int = 44, y: int = 30) -> None:
    bbox = draw.textbbox((0, 0), text, font=F_TINY)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.rounded_rectangle([x, y, x + tw + 28, y + th + 16], radius=14, fill=(9, 16, 30, 215), outline=(*color, 180), width=2)
    draw.ellipse([x + 10, y + (th + 16) // 2 - 4, x + 18, y + (th + 16) // 2 + 4], fill=(*color, 255))
    draw.text((x + 24, y + 7), text, font=F_TINY, fill=(*color, 255))


def draw_progress_bar(draw: ImageDraw.ImageDraw, global_t: float, total_t: float) -> None:
    frac = max(0.0, min(1.0, global_t / total_t))
    draw.rectangle([0, H - 5, W, H], fill=(30, 41, 59, 200))
    draw.rectangle([0, H - 5, int(W * frac), H], fill=(0, 229, 255, 255))


def draw_rounded_card(draw: ImageDraw.ImageDraw, box, fill=(13, 21, 38, 228), outline=(30, 41, 59, 255), radius=16, accent=None) -> None:
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=2)
    if accent is not None:
        x0, y0, x1, y1 = box
        draw.rounded_rectangle([x0, y0, x0 + 6, y1], radius=4, fill=(*accent, 255))


def ken_burns(rgb: np.ndarray, zoom: float, cx_norm: float, cy_norm: float) -> np.ndarray:
    cw = int(W / zoom)
    ch = int(H / zoom)
    x0 = int(np.clip(cx_norm * W - cw / 2, 0, W - cw))
    y0 = int(np.clip(cy_norm * H - ch / 2, 0, H - ch))
    crop = rgb[y0 : y0 + ch, x0 : x0 + cw]
    return cv2.resize(crop, (W, H), interpolation=cv2.INTER_LINEAR)


# ---------------------------------------------------------------------------
# Scene Renderers (each returns an RGB uint8 numpy frame of shape (H, W, 3))
# ---------------------------------------------------------------------------
def scene_title(bg: Image.Image, t: float, dur: float) -> np.ndarray:
    img = bg.copy()
    draw = ImageDraw.Draw(img, "RGBA")

    # Subtle pulsing concentric radar rings
    rcx, rcy = int(W * 0.78), int(H * 0.48)
    for k in range(4):
        phase = (t * 0.55 + k * 0.25) % 1.0
        rad = int(60 + phase * 310)
        alpha = int((1.0 - phase) * 95)
        draw.ellipse([rcx - rad, rcy - rad, rcx + rad, rcy + rad], outline=(0, 229, 255, alpha), width=2)
    draw.ellipse([rcx - 10, rcy - 10, rcx + 10, rcy + 10], fill=(0, 229, 255, 220))
    draw.ellipse([rcx - 24, rcy - 24, rcx + 24, rcy + 24], outline=(0, 229, 255, 130), width=2)

    p = ease_out(t / 1.1)
    y_shift = int((1.0 - p) * 28)
    a = int(p * 255)

    draw_top_badge(draw, "AI & ML / DISASTER PREVENTION PLATFORM", (0, 229, 255), x=72, y=132 + y_shift)
    draw.text((72, 186 + y_shift), "Crowd", font=F_HERO, fill=(248, 250, 252, a))
    cw = draw.textbbox((72, 186), "Crowd", font=F_HERO)[2]
    draw.text((cw, 186 + y_shift), "Pulse", font=F_HERO, fill=(0, 229, 255, a))

    draw.text((74, 282 + y_shift), "Predictive Crowd Intelligence & Real-Time", font=F_H2, fill=(226, 232, 240, a))
    draw.text((74, 320 + y_shift), "Disaster Prevention Command Center", font=F_H2, fill=(148, 163, 184, a))

    pills = [
        ("YOLOv8s + ByteTrack", (0, 229, 255)),
        ("KDE Thermal Heatmaps", (245, 158, 11)),
        ("Helbing Pressure & ML", (139, 92, 246)),
        ("NetworkX Safe Routing", (16, 185, 129)),
        ("Live Phone Alerts (ntfy)", (239, 68, 68)),
    ]
    px, py = 74, 412 + y_shift
    for i, (label, col) in enumerate(pills):
        pp = ease_out((t - 0.35 - i * 0.14) / 0.55)
        if pp <= 0:
            continue
        bb = draw.textbbox((0, 0), label, font=F_SMALL)
        pw = bb[2] - bb[0] + 28
        if px + pw > W - 90:
            px = 74
            py += 46
        draw.rounded_rectangle([px, py, px + pw, py + 34], radius=17, fill=(*col, int(34 * pp)), outline=(*col, int(185 * pp)), width=1)
        draw.text((px + 14, py + 8), label, font=F_SMALL, fill=(241, 245, 249, int(255 * pp)))
        px += pw + 12

    draw.text((74, 595), "DEMO PREVIEW  •  REAL CCTV DETECTION  •  LIVE COORDINATOR ALERTS  •  WHAT-IF DIGITAL TWIN", font=F_TINY, fill=(100, 116, 139, 230))
    return np.array(img)


def scene_cctv_wipe(raw_rgb: np.ndarray, ai_rgb: np.ndarray, badge: str, title: str, stats: list[tuple[str, str, tuple[int, int, int]]], focus_xy: tuple[float, float], t: float, dur: float) -> np.ndarray:
    # Smooth scanner wipe from 0..2.2s, then gentle Ken Burns zoom onto hotspot
    wipe_p = ease_in_out((t - 0.45) / 1.9)
    zoom_p = ease_in_out((t - 2.2) / (dur - 2.2))
    zoom = 1.0 + 0.14 * zoom_p

    raw_z = ken_burns(raw_rgb, zoom, focus_xy[0], focus_xy[1])
    ai_z = ken_burns(ai_rgb, zoom, focus_xy[0], focus_xy[1])

    wipe_x = int(W * wipe_p)
    comp = raw_z.copy()
    if wipe_x > 0:
        comp[:, :wipe_x] = ai_z[:, :wipe_x]

    img = Image.fromarray(comp)
    draw = ImageDraw.Draw(img, "RGBA")

    # Glowing vertical scanner line during wipe
    if 0.01 < wipe_p < 0.99:
        draw.rectangle([wipe_x - 3, 0, wipe_x + 3, H], fill=(0, 229, 255, 255))
        draw.rectangle([wipe_x - 18, 0, wipe_x, H], fill=(0, 229, 255, 55))
        draw.rounded_rectangle([wipe_x - 76, 12, wipe_x - 10, 40], radius=6, fill=(0, 229, 255, 235))
        draw.text((wipe_x - 66, 18), "AI SCAN", font=F_TINY, fill=(4, 16, 24, 255))

    # Top-left label card
    draw_top_badge(draw, badge, (0, 229, 255), x=28, y=22)

    # Bottom-right floating summary card fading in after wipe
    cp = ease_out((t - 1.5) / 0.7)
    if cp > 0:
        card_w, card_h = 370, 122
        cx0, cy0 = W - card_w - 28, 22
        draw_rounded_card(draw, [cx0, cy0, cx0 + card_w, cy0 + card_h], fill=(8, 13, 24, int(225 * cp)), outline=(0, 229, 255, int(140 * cp)), radius=14, accent=(245, 158, 11))
        draw.text((cx0 + 18, cy0 + 13), title, font=F_H3, fill=(248, 250, 252, int(255 * cp)))
        sx = cx0 + 18
        for lbl, val, col in stats:
            draw.text((sx, cy0 + 50), lbl, font=F_TINY, fill=(148, 163, 184, int(255 * cp)))
            draw.text((sx, cy0 + 70), val, font=F_MONO_B, fill=(*col, int(255 * cp)))
            sx += 116

    return np.array(img)


def scene_coordinator_alerts(bg: Image.Image, fest_ai_rgb: np.ndarray, t: float, dur: float) -> np.ndarray:
    img = bg.copy()
    draw = ImageDraw.Draw(img, "RGBA")

    draw_top_badge(draw, "LIVE COORDINATOR ALERT DISPATCH  •  TARGETED BY ZONE (2–8 DEVICES)", (239, 68, 68), x=48, y=28)
    draw.text((48, 76), "Real Condition-Change Push Alerts → Neha's Phone", font=F_H1, fill=(248, 250, 252, 255))
    draw.text((48, 128), "ntfy Topic: <your-private-topic>  •  Verified HTTP 200 Delivery  •  Zone 2 (Stage Front)", font=F_BODY, fill=(148, 163, 184, 255))

    # Left panel: mini live CCTV feed thumbnail + active zone card
    thumb = cv2.resize(fest_ai_rgb, (560, 315), interpolation=cv2.INTER_AREA)
    img.paste(Image.fromarray(thumb), (48, 182))
    draw = ImageDraw.Draw(img, "RGBA")

    # Pulse border color matching current alert phase
    if t < 2.0:
        phase_col, phase_lbl, risk_str, dens_str = (249, 115, 22), "WARNING", "76 / 100", "3.18 p/m²"
    elif t < 4.2:
        phase_col, phase_lbl, risk_str, dens_str = (239, 68, 68), "CRITICAL", "87.5 / 100", "4.22 p/m²"
    else:
        phase_col, phase_lbl, risk_str, dens_str = (16, 185, 129), "ALL CLEAR", "24 / 100", "0.88 p/m²"

    draw.rectangle([48, 182, 608, 497], outline=(*phase_col, 240), width=4)
    draw.rounded_rectangle([62, 196, 232, 228], radius=8, fill=(8, 12, 22, 230), outline=(*phase_col, 220), width=2)
    draw.text((74, 204), f"Z2: {phase_lbl}", font=F_MONO_B, fill=(*phase_col, 255))

    # Left bottom live status strip
    draw_rounded_card(draw, [48, 514, 608, 646], fill=(13, 21, 38, 235), outline=(30, 41, 59, 255), accent=phase_col)
    draw.text((72, 532), "ZONE 2 LIVE TELEMETRY", font=F_TINY, fill=(148, 163, 184, 255))
    draw.text((72, 558), f"Risk: {risk_str}", font=F_H2, fill=(*phase_col, 255))
    draw.text((310, 558), f"Density: {dens_str}", font=F_H2, fill=(248, 250, 252, 255))
    draw.text((72, 604), "4/8 Coordinators Assigned  •  Only Z2 Devices Receive Signal", font=F_SMALL, fill=(148, 163, 184, 255))

    # Animated dashed signal arrow from CCTV -> Smartphone
    ax0, ax1, ay = 618, 704, 380
    for dx in range(0, ax1 - ax0, 18):
        off = int((t * 95) % 18)
        x_s = ax0 + ((dx + off) % (ax1 - ax0))
        x_e = min(ax1, x_s + 10)
        draw.line([(x_s, ay), (x_e, ay)], fill=(*phase_col, 255), width=4)
    draw.polygon([(ax1 + 12, ay), (ax1 - 2, ay - 9), (ax1 - 2, ay + 9)], fill=(*phase_col, 255))

    # Right side: Sleek realistic smartphone mockup receiving 3 stacked ntfy notifications
    px0, py0, px1, py1 = 724, 174, 1216, 658
    draw.rounded_rectangle([px0, py0, px1, py1], radius=32, fill=(10, 16, 28, 255), outline=(71, 85, 105, 255), width=3)
    draw.rounded_rectangle([px0 + 185, py0 + 12, px1 - 185, py0 + 28], radius=8, fill=(22, 30, 46, 255))
    draw.text((px0 + 28, py0 + 38), "ntfy  •  Neha (Zone 2 Phone)", font=F_MONO_B, fill=(0, 229, 255, 255))
    draw.text((px1 - 110, py0 + 40), "LIVE ●", font=F_TINY, fill=(16, 185, 129, 255))
    draw.line([(px0 + 20, py0 + 70), (px1 - 20, py0 + 70)], fill=(30, 41, 59, 255), width=2)

    notifs = [
        (0.25, (249, 115, 22), "WARNING  •  DOUBLE_VIBRATE", "Dispatch #20  •  HTTP 200  •  653 ms",
         "Z2 Stage Front: SAFE → WARNING", "Risk 76/100 · 3.18 p/m² · Divert via Z3"),
        (2.05, (239, 68, 68), "CRITICAL  •  SIREN_PULSE", "Dispatch #24  •  HTTP 200  •  695 ms",
         "Z2 Stage Front: HALT ENTRY NOW", "Risk 87.5/100 · 4.22 p/m² · Route Z2→Z3"),
        (4.15, (16, 185, 129), "ALL CLEAR  •  STAND DOWN", "Dispatch #28  •  HTTP 200  •  656 ms",
         "Z2 Stage Front: CRITICAL → SAFE", "Risk 24/100 · 0.88 p/m² · Resume normal"),
    ]
    ny = py0 + 88
    for appear_t, ncol, head, meta, l1, l2 in notifs:
        np_p = ease_out((t - appear_t) / 0.45)
        if np_p <= 0:
            ny += 126
            continue
        slide = int((1.0 - np_p) * 32)
        cbox = [px0 + 22, ny + slide, px1 - 22, ny + 110 + slide]
        draw_rounded_card(draw, cbox, fill=(19, 29, 49, int(245 * np_p)), outline=(*ncol, int(210 * np_p)), radius=14, accent=ncol)
        draw.text((px0 + 40, ny + 12 + slide), head, font=F_MONO_B, fill=(*ncol, int(255 * np_p)))
        draw.text((px0 + 40, ny + 38 + slide), l1, font=F_H3, fill=(248, 250, 252, int(255 * np_p)))
        draw.text((px0 + 40, ny + 64 + slide), l2, font=F_SMALL, fill=(203, 213, 225, int(255 * np_p)))
        draw.text((px0 + 40, ny + 86 + slide), meta, font=F_TINY, fill=(148, 163, 184, int(255 * np_p)))
        ny += 126

    return np.array(img)


def scene_whatif_chart(bg: Image.Image, comp: dict, t: float, dur: float) -> np.ndarray:
    img = bg.copy()
    draw = ImageDraw.Draw(img, "RGBA")

    draw_top_badge(draw, "WHAT-IF DIGITAL TWIN  •  HELBING SOCIAL-FORCE SIMULATION", (16, 185, 129), x=48, y=28)
    draw.text((48, 76), "Proving Mitigation Before a Surge Happens", font=F_H1, fill=(248, 250, 252, 255))
    draw.text((48, 128), "Festival Surge (155 pax, 1.25× inflow) vs. 45% Crowd Diversion + Emergency Exit Open", font=F_BODY, fill=(148, 163, 184, 255))

    # Chart box
    gx0, gy0, gx1, gy1 = 64, 194, 830, 622
    draw_rounded_card(draw, [gx0 - 16, gy0 - 20, gx1 + 24, gy1 + 52], fill=(11, 18, 33, 238), outline=(30, 41, 59, 255), radius=16)

    # Grid lines & thresholds
    for val in (20, 40, 60, 80, 100):
        yy = int(gy1 - (val / 105.0) * (gy1 - gy0))
        col = (239, 68, 68, 130) if val == 80 else ((245, 158, 11, 115) if val == 60 else (148, 163, 184, 34))
        draw.line([(gx0, yy), (gx1, yy)], fill=col, width=2 if val in (60, 80) else 1)
        draw.text((gx0 + 6, yy - 18), f"Critical 80" if val == 80 else (f"Warn 60" if val == 60 else f"{val}"), font=F_TINY, fill=(239, 68, 68, 220) if val == 80 else ((245, 158, 11, 210) if val == 60 else (100, 116, 139, 220)))

    base_r = comp["baseline"]["peak_risks"]
    mit_r = comp["mitigation"]["peak_risks"]
    n_pts = len(base_r)
    prog = ease_out(t / 3.8)
    k = max(2, int(n_pts * prog))

    def _to_pts(vals):
        return [
            (
                int(gx0 + (i / max(1, n_pts - 1)) * (gx1 - gx0)),
                int(gy1 - (v / 105.0) * (gy1 - gy0)),
            )
            for i, v in enumerate(vals[:k])
        ]

    b_pts = _to_pts(base_r)
    m_pts = _to_pts(mit_r)
    draw.line(b_pts, fill=(239, 68, 68, 255), width=5, joint="curve")
    draw.line(m_pts, fill=(16, 185, 129, 255), width=5, joint="curve")
    draw.ellipse([b_pts[-1][0] - 7, b_pts[-1][1] - 7, b_pts[-1][0] + 7, b_pts[-1][1] + 7], fill=(239, 68, 68, 255))
    draw.ellipse([m_pts[-1][0] - 7, m_pts[-1][1] - 7, m_pts[-1][0] + 7, m_pts[-1][1] + 7], fill=(16, 185, 129, 255))

    # Legend below chart
    draw.rectangle([gx0 + 130, gy1 + 18, gx0 + 158, gy1 + 26], fill=(239, 68, 68, 255))
    draw.text((gx0 + 168, gy1 + 12), "Baseline Surge (No Action)", font=F_SMALL, fill=(226, 232, 240, 255))
    draw.rectangle([gx0 + 420, gy1 + 18, gx0 + 448, gy1 + 26], fill=(16, 185, 129, 255))
    draw.text((gx0 + 458, gy1 + 12), "With CrowdPulse Mitigation", font=F_SMALL, fill=(226, 232, 240, 255))

    # Right KPI delta cards (animated count-up!)
    kp = ease_out((t - 0.5) / 2.6)
    cards = [
        ("PEAK RISK REDUCTION", f"-{comp['risk_reduction'] * kp:.1f} pts", f"{comp['baseline']['peak_risk']:.1f} → {comp['mitigation']['peak_risk']:.1f}", (16, 185, 129)),
        ("PEAK DENSITY DROP", f"-{comp['density_reduction'] * kp:.2f} /m²", f"{comp['baseline']['peak_density']:.2f} → {comp['mitigation']['peak_density']:.2f} p/m²", (0, 229, 255)),
        ("EVAC TIME SAVED", f"-{comp['evac_time_saved'] * kp:.1f} s", f"{comp['baseline']['est_evac_sec']:.0f}s → {comp['mitigation']['est_evac_sec']:.0f}s", (139, 92, 246)),
    ]
    cy = 186
    for lbl, val, sub, col in cards:
        draw_rounded_card(draw, [886, cy, 1232, cy + 142], fill=(13, 21, 38, 238), outline=(30, 41, 59, 255), accent=col)
        draw.text((914, cy + 20), lbl, font=F_TINY, fill=(148, 163, 184, 255))
        draw.text((914, cy + 48), val, font=F_KPI, fill=(*col, 255))
        draw.text((914, cy + 104), sub, font=F_MONO_SM, fill=(203, 213, 225, 255))
        cy += 164

    return np.array(img)


def scene_outro(bg: Image.Image, t: float, dur: float) -> np.ndarray:
    img = bg.copy()
    draw = ImageDraw.Draw(img, "RGBA")
    p = ease_out(t / 0.8)
    a = int(p * 255)

    draw.text((W // 2 - 210, 178), "Crowd", font=F_HERO, fill=(248, 250, 252, a))
    cw = draw.textbbox((W // 2 - 210, 178), "Crowd", font=F_HERO)[2]
    draw.text((cw, 178), "Pulse", font=F_HERO, fill=(0, 229, 255, a))

    sub = "From Reactive Supervision to Predictive Crowd Safety"
    bb = draw.textbbox((0, 0), sub, font=F_H2)
    draw.text(((W - (bb[2] - bb[0])) // 2, 276), sub, font=F_H2, fill=(203, 213, 225, a))

    steps = [
        ("1. DETECT", "YOLOv8s + ByteTrack", (0, 229, 255)),
        ("2. PREDICT", "Density & Risk Engine", (245, 158, 11)),
        ("3. ROUTE", "Risk-Weighted Diversion", (139, 92, 246)),
        ("4. ALERT", "Zone Devices & ALL_CLEAR", (16, 185, 129)),
    ]
    sx = 128
    for title, desc, col in steps:
        draw_rounded_card(draw, [sx, 366, sx + 236, 482], fill=(13, 21, 38, 232), outline=(*col, 190), radius=14, accent=col)
        draw.text((sx + 22, 392), title, font=F_MONO_B, fill=(*col, 255))
        draw.text((sx + 22, 428), desc, font=F_SMALL, fill=(226, 232, 240, 255))
        sx += 262

    foot = "Python  •  YOLOv8  •  OpenCV  •  ByteTrack  •  Scikit-Learn  •  NetworkX  •  Streamlit  •  Plotly  •  SQLite"
    fb = draw.textbbox((0, 0), foot, font=F_TINY)
    draw.text(((W - (fb[2] - fb[0])) // 2, 560), foot, font=F_TINY, fill=(100, 116, 139, 235))
    return np.array(img)


def main() -> None:
    print("Loading assets & running calibrated What-If simulation...")
    bg = make_dark_bg()
    fest_raw = load_rgb(ART_DIR / "real_festival_cctv_1797878439294.jpg")
    fest_ai = load_rgb(ART_DIR / "real_demo_festival_annotated.png")
    rail_raw = load_rgb(ART_DIR / "real_railway_cctv_1797878461763.jpg")
    rail_ai = load_rgb(ART_DIR / "real_demo_railway_annotated.png")

    v_fest = get_venue_presets()["festival_plaza"]
    comp = run_whatif_comparison(
        v_fest,
        SimulationParams(scenario="festival_surge", n_agents=155, surge_multiplier=1.25, bottleneck_severity=0.75, seed=77),
        SimulationParams(scenario="festival_surge", n_agents=155, surge_multiplier=1.0, diversion_pct=0.45, open_emergency_exit=True, bottleneck_severity=0.25, seed=77),
        steps=65,
        dt=0.25,
    )

    # Timeline: (duration_sec, render_fn)
    scenes = [
        (4.0, lambda t, d: scene_title(bg, t, d)),
        (
            6.0,
            lambda t, d: scene_cctv_wipe(
                fest_raw,
                fest_ai,
                "CAM-01  •  OUTDOOR FESTIVAL PLAZA  •  YOLOv8s@1280",
                "Stage Front Hotspot Analysis",
                [("DETECTED", "62 pax", (0, 229, 255)), ("Z2 DENSITY", "2.50/m²", (245, 158, 11)), ("RISK", "47/100", (249, 115, 22))],
                (0.50, 0.56),
                t,
                d,
            ),
        ),
        (
            6.0,
            lambda t, d: scene_cctv_wipe(
                rail_raw,
                rail_ai,
                "CAM-02  •  RAILWAY FOOTBRIDGE  •  YOLOv8s@1280",
                "Stairs Bottleneck Detection",
                [("DETECTED", "68 pax", (0, 229, 255)), ("Z5 DENSITY", "3.06/m²", (245, 158, 11)), ("RISK", "58/100", (249, 115, 22))],
                (0.50, 0.72),
                t,
                d,
            ),
        ),
        (6.2, lambda t, d: scene_coordinator_alerts(bg, fest_ai, t, d)),
        (6.0, lambda t, d: scene_whatif_chart(bg, comp, t, d)),
        (4.0, lambda t, d: scene_outro(bg, t, d)),
    ]
    total_dur = sum(d for d, _ in scenes)
    crossfade_sec = 0.45

    out_art = ART_DIR / "crowdpulse_demo_video.mp4"
    out_repo = OUTPUTS_DIR / "crowdpulse_demo_video.mp4"

    # Pre-render frames with clean crossfades and encode with libx264 (yuv420p)
    container = av.open(str(out_art), mode="w")
    stream = container.add_stream("libx264", rate=FPS)
    stream.width = W
    stream.height = H
    stream.pix_fmt = "yuv420p"
    stream.options = {"crf": "21", "preset": "medium", "movflags": "+faststart"}

    global_frame = 0
    total_frames = int(total_dur * FPS)
    prev_tail_frame: np.ndarray | None = None

    for s_idx, (dur, fn) in enumerate(scenes):
        n_f = int(dur * FPS)
        cf_f = int(crossfade_sec * FPS) if s_idx > 0 else 0
        for i in range(n_f):
            lt = i / FPS
            gt = global_frame / FPS
            frame = fn(lt, dur)
            if prev_tail_frame is not None and i < cf_f:
                alpha = ease_in_out(i / float(cf_f))
                frame = (prev_tail_frame.astype(np.float32) * (1.0 - alpha) + frame.astype(np.float32) * alpha).astype(np.uint8)

            # Fade out on final 0.5s
            if s_idx == len(scenes) - 1 and i >= n_f - 12:
                f_alpha = max(0.0, (n_f - 1 - i) / 12.0)
                frame = (frame.astype(np.float32) * f_alpha).astype(np.uint8)

            # Draw global subtle progress bar
            pil_f = Image.fromarray(frame)
            draw_progress_bar(ImageDraw.Draw(pil_f, "RGBA"), gt, total_dur)
            final_rgb = np.array(pil_f)

            vf = av.VideoFrame.from_ndarray(final_rgb, format="rgb24")
            for packet in stream.encode(vf):
                container.mux(packet)
            global_frame += 1
            if i == n_f - 1:
                prev_tail_frame = frame

    for packet in stream.encode():
        container.mux(packet)
    container.close()

    # Copy to repo outputs dir as well
    out_repo.write_bytes(out_art.read_bytes())
    size_mb = out_art.stat().st_size / (1024 * 1024)
    print(f"DONE: {out_art} ({total_frames} frames, {total_dur:.1f}s, {size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
