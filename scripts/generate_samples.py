"""Generate bundled sample CCTV MP4 clips and seed the CrowdPulse SQLite database."""

from __future__ import annotations

from pathlib import Path
import sys

import cv2

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config.settings import FRAME_HEIGHT, FRAME_WIDTH, SAMPLES_DIR
from config.venues import get_venue_presets
from core.database import CrowdDatabase
from core.simulation import CrowdSimulator, SimulationParams


def generate_video(output_path: Path, venue_id: str, params: SimulationParams, num_frames: int = 150, fps: int = 15) -> None:
    venues = get_venue_presets()
    venue = venues[venue_id]
    sim = CrowdSimulator(venue=venue, params=params, width=FRAME_WIDTH, height=FRAME_HEIGHT)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (FRAME_WIDTH, FRAME_HEIGHT))
    if not writer.isOpened():
        raise RuntimeError(f"Could not open VideoWriter for {output_path}")
    for _ in range(num_frames):
        frame, _ = sim.step(dt=0.22)
        writer.write(frame)
    writer.release()
    print(f"Generated {output_path} ({num_frames} frames, {output_path.stat().st_size // 1024} KB)")


def main() -> None:
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    clips = [
        (
            SAMPLES_DIR / "festival_stage_surge.mp4",
            "festival_plaza",
            SimulationParams(scenario="festival_surge", n_agents=150, surge_multiplier=1.15, bottleneck_severity=0.7, seed=11),
            135,
        ),
        (
            SAMPLES_DIR / "railway_footbridge_rush.mp4",
            "railway_hub",
            SimulationParams(scenario="railway_rush", n_agents=145, surge_multiplier=1.1, bottleneck_severity=0.85, seed=23),
            135,
        ),
        (
            SAMPLES_DIR / "counterflow_bottleneck.mp4",
            "festival_plaza",
            SimulationParams(scenario="counterflow_clash", n_agents=130, panic_mode=True, bottleneck_severity=0.6, seed=37),
            120,
        ),
    ]
    for path, vid, params, n_frames in clips:
        generate_video(path, vid, params, num_frames=n_frames, fps=15)

    db = CrowdDatabase()
    db.seed_historical_data_if_empty()
    print("Database initialized and seeded with historical sample archives.")


if __name__ == "__main__":
    main()
