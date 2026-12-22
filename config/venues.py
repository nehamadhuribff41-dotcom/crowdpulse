"""Preset venue geometries, zone polygons, capacities, and routing graphs."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ZoneDef:
    zone_id: str
    name: str
    # Normalized rectangle bounds in frame space (0..1)
    x1: float
    y1: float
    x2: float
    y2: float
    area_m2: float
    safe_capacity: int
    max_capacity: int
    is_exit: bool = False
    is_entry: bool = False
    perspective_factor: float = 1.0  # scales pixel-to-ground area near camera vs far
    color_rgb: tuple[int, int, int] = (0, 229, 255)

    def to_pixel_rect(self, width: int, height: int) -> tuple[int, int, int, int]:
        return (
            int(self.x1 * width),
            int(self.y1 * height),
            int(self.x2 * width),
            int(self.y2 * height),
        )

    def center_norm(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)

    def contains_norm(self, nx: float, ny: float) -> bool:
        return self.x1 <= nx <= self.x2 and self.y1 <= ny <= self.y2


@dataclass
class CorridorEdge:
    source: str
    target: str
    distance_m: float
    width_m: float
    capacity_per_min: int
    bidirectional: bool = True
    is_emergency: bool = False


@dataclass
class VenuePreset:
    venue_id: str
    name: str
    venue_type: str
    description: str
    zones: list[ZoneDef] = field(default_factory=list)
    corridors: list[CorridorEdge] = field(default_factory=list)
    total_area_m2: float = 0.0

    def __post_init__(self) -> None:
        if self.total_area_m2 <= 0:
            self.total_area_m2 = sum(z.area_m2 for z in self.zones)

    def zone_map(self) -> dict[str, ZoneDef]:
        return {z.zone_id: z for z in self.zones}


def get_venue_presets() -> dict[str, VenuePreset]:
    """Return all built-in venue presets with realistic areas and graphs."""
    festival = VenuePreset(
        venue_id="festival_plaza",
        name="Grand Festival Main Plaza",
        venue_type="Festival / Concert",
        description="Open-air festival plaza with main stage front, central plaza, entry gates, and east/west bypass corridors.",
        zones=[
            ZoneDef("Z1", "Main Gate North", 0.0, 0.0, 0.33, 0.50, 26.0, 38, 65, is_entry=True, perspective_factor=1.25),
            ZoneDef("Z2", "Stage Front", 0.33, 0.0, 0.67, 0.50, 22.0, 32, 55, perspective_factor=1.30),
            ZoneDef("Z3", "East VIP Exit", 0.67, 0.0, 1.0, 0.50, 24.0, 36, 62, is_exit=True, perspective_factor=1.20),
            ZoneDef("Z4", "West Bypass", 0.0, 0.50, 0.33, 1.0, 28.0, 42, 72, is_exit=True, perspective_factor=0.85),
            ZoneDef("Z5", "Central Plaza", 0.33, 0.50, 0.67, 1.0, 30.0, 45, 78, perspective_factor=0.80),
            ZoneDef("Z6", "South Concourse", 0.67, 0.50, 1.0, 1.0, 28.0, 42, 72, is_entry=True, is_exit=True, perspective_factor=0.85),
        ],
        corridors=[
            CorridorEdge("Z1", "Z2", 25, 6.0, 140),
            CorridorEdge("Z1", "Z4", 22, 7.0, 170),
            CorridorEdge("Z1", "Z5", 32, 5.5, 130),
            CorridorEdge("Z2", "Z3", 24, 5.0, 110),
            CorridorEdge("Z2", "Z5", 20, 6.5, 150),
            CorridorEdge("Z3", "Z6", 22, 6.5, 155, is_emergency=True),
            CorridorEdge("Z4", "Z5", 24, 7.0, 165),
            CorridorEdge("Z5", "Z6", 26, 6.5, 150),
        ],
    )

    railway = VenuePreset(
        venue_id="railway_hub",
        name="Central Railway Footbridge & Concourse",
        venue_type="Transit / Railway Station",
        description="High-throughput railway concourse feeding Platforms 1-4 via central footbridge choke point.",
        zones=[
            ZoneDef("Z1", "Ticket Hall", 0.0, 0.0, 0.33, 0.50, 28.0, 40, 70, is_entry=True, perspective_factor=1.20),
            ZoneDef("Z2", "Footbridge Entry", 0.33, 0.0, 0.67, 0.50, 18.0, 26, 48, perspective_factor=1.35),
            ZoneDef("Z3", "Platform 1-2 Stairs", 0.67, 0.0, 1.0, 0.50, 20.0, 28, 52, is_exit=True, perspective_factor=1.25),
            ZoneDef("Z4", "West Underpass", 0.0, 0.50, 0.33, 1.0, 26.0, 38, 66, is_exit=True, perspective_factor=0.85),
            ZoneDef("Z5", "Central Waiting Hall", 0.33, 0.50, 0.67, 1.0, 32.0, 48, 84, perspective_factor=0.80),
            ZoneDef("Z6", "Platform 3-4 Exit", 0.67, 0.50, 1.0, 1.0, 24.0, 36, 64, is_exit=True, perspective_factor=0.85),
        ],
        corridors=[
            CorridorEdge("Z1", "Z2", 20, 4.5, 105),
            CorridorEdge("Z1", "Z4", 24, 6.0, 145),
            CorridorEdge("Z1", "Z5", 26, 6.5, 160),
            CorridorEdge("Z2", "Z3", 18, 4.0, 95),
            CorridorEdge("Z2", "Z5", 22, 5.0, 115),
            CorridorEdge("Z3", "Z6", 28, 5.5, 130, is_emergency=True),
            CorridorEdge("Z4", "Z5", 22, 6.5, 155),
            CorridorEdge("Z5", "Z6", 22, 6.0, 145),
        ],
    )

    stadium = VenuePreset(
        venue_id="stadium_bowl",
        name="Arena Exit Concourse & Gates",
        venue_type="Sports / Stadium",
        description="Post-match egress concourse with North Tunnel choke point and multi-exit radial discharge.",
        zones=[
            ZoneDef("Z1", "Gate A (West)", 0.0, 0.0, 0.33, 0.50, 25.0, 38, 64, is_exit=True, perspective_factor=1.15),
            ZoneDef("Z2", "North Tunnel", 0.33, 0.0, 0.67, 0.50, 19.0, 28, 50, is_entry=True, perspective_factor=1.30),
            ZoneDef("Z3", "Gate B (East)", 0.67, 0.0, 1.0, 0.50, 25.0, 38, 64, is_exit=True, perspective_factor=1.15),
            ZoneDef("Z4", "SW Ramp Exit", 0.0, 0.50, 0.33, 1.0, 27.0, 40, 68, is_exit=True, perspective_factor=0.85),
            ZoneDef("Z5", "Inner Concourse", 0.33, 0.50, 0.67, 1.0, 30.0, 45, 78, is_entry=True, perspective_factor=0.80),
            ZoneDef("Z6", "SE Emergency Gate", 0.67, 0.50, 1.0, 1.0, 26.0, 39, 68, is_exit=True, perspective_factor=0.85),
        ],
        corridors=[
            CorridorEdge("Z2", "Z1", 22, 5.5, 130),
            CorridorEdge("Z2", "Z3", 22, 5.5, 130),
            CorridorEdge("Z2", "Z5", 18, 6.0, 140),
            CorridorEdge("Z1", "Z4", 26, 6.0, 145),
            CorridorEdge("Z3", "Z6", 26, 6.0, 145, is_emergency=True),
            CorridorEdge("Z5", "Z4", 24, 6.5, 155),
            CorridorEdge("Z5", "Z6", 24, 6.5, 155, is_emergency=True),
            CorridorEdge("Z5", "Z1", 30, 5.0, 115),
            CorridorEdge("Z5", "Z3", 30, 5.0, 115),
        ],
    )

    return {
        festival.venue_id: festival,
        railway.venue_id: railway,
        stadium.venue_id: stadium,
    }


def make_custom_grid_venue(
    name: str,
    rows: int = 2,
    cols: int = 3,
    zone_area_m2: float = 25.0,
) -> VenuePreset:
    """Create a dynamic rows x cols venue grid."""
    zones: list[ZoneDef] = []
    corridors: list[CorridorEdge] = []
    for r in range(rows):
        for c in range(cols):
            idx = r * cols + c + 1
            zid = f"Z{idx}"
            x1, x2 = c / cols, (c + 1) / cols
            y1, y2 = r / rows, (r + 1) / rows
            is_exit = (c == cols - 1) or (r == rows - 1 and c == 0)
            is_entry = (c == 0 and r == 0) or (r == 0 and c == cols // 2)
            zones.append(
                ZoneDef(
                    zone_id=zid,
                    name=f"Zone {zid} ({'R' + str(r+1) + 'C' + str(c+1)})",
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                    area_m2=zone_area_m2,
                    safe_capacity=int(zone_area_m2 * 1.5),
                    max_capacity=int(zone_area_m2 * 2.6),
                    is_exit=is_exit,
                    is_entry=is_entry,
                    perspective_factor=1.15 - 0.3 * (r / max(1, rows - 1)),
                )
            )
            if c + 1 < cols:
                corridors.append(CorridorEdge(zid, f"Z{idx + 1}", 22.0, 6.0, 140))
            if r + 1 < rows:
                corridors.append(CorridorEdge(zid, f"Z{idx + cols}", 20.0, 6.0, 140))
    return VenuePreset(
        venue_id=f"custom_{rows}x{cols}",
        name=name,
        venue_type="Custom Grid",
        description=f"Custom {rows}x{cols} monitoring matrix.",
        zones=zones,
        corridors=corridors,
    )
