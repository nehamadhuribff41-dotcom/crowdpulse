"""Smart crowd-management routing (NetworkX) balancing safety AND distance across multiple exits."""

from __future__ import annotations

import math
from typing import Optional

import networkx as nx

from config.venues import VenuePreset
from core.risk_engine import ZoneRiskReport


def _format_walk_time(seconds: float) -> str:
    """Return friendly walk time like '~45 sec' or '~1m 30s'."""
    sec = max(5, int(round(seconds)))
    if sec < 60:
        return f"~{sec} sec"
    mins, rem = divmod(sec, 60)
    return f"~{mins} min" if rem < 10 else f"~{mins}m {rem}s"


def _plain_crowding(density_ppm2: float) -> str:
    if density_ppm2 >= 3.5:
        return "Very Packed"
    if density_ppm2 >= 2.0:
        return "Packed"
    if density_ppm2 >= 1.2:
        return "Busy"
    if density_ppm2 >= 0.6:
        return "Light Crowd"
    return "Open Space"


def _plain_route_status(safety_score: float) -> tuple[str, str]:
    if safety_score >= 78:
        return "CLEAR & FAST", "#10B981"
    if safety_score >= 58:
        return "MODERATE", "#FBBF24"
    if safety_score >= 38:
        return "CROWDED", "#F97316"
    return "AVOID", "#EF4444"


def _behavior_penalty(rep: Optional[ZoneRiskReport]) -> float:
    """Extra penalty for dangerous crowd motion dynamics along a route."""
    if rep is None:
        return 0.0
    pen = 0.0
    tag = str(rep.behavior_tag or "NORMAL").upper()
    if tag == "PANIC":
        pen += 38.0
    elif tag == "BOTTLENECK":
        pen += 28.0
    elif tag == "SURGE":
        pen += 22.0
    elif tag == "COUNTER-FLOW":
        pen += 18.0
    pen += min(18.0, float(rep.anomaly_score or 0.0) * 18.0)
    pen += min(12.0, float(rep.counter_flow_score or 0.0) * 12.0)
    pen += min(10.0, float(rep.stagnation_score or 0.0) * 10.0)
    return pen


def _predicted_trend_penalty(rep: Optional[ZoneRiskReport]) -> float:
    """Penalize zones that are rapidly filling up or nearing critical ETA."""
    if rep is None:
        return 0.0
    pen = 0.0
    if rep.eta_critical_sec is not None and rep.eta_critical_sec >= 0:
        if rep.eta_critical_sec <= 60:
            pen += 22.0
        elif rep.eta_critical_sec <= 180:
            pen += 12.0
        elif rep.eta_critical_sec <= 300:
            pen += 6.0
    if rep.trend_per_min > 4.0:
        pen += min(12.0, (rep.trend_per_min - 4.0) * 1.2)
    return pen


class SmartCrowdRouter:
    """Computes multi-parameter routes balancing BOTH shortest time/distance AND crowd safety."""

    def __init__(self, venue: VenuePreset, safety_weight: float = 0.62):
        self.venue = venue
        self.zones = venue.zone_map()
        # 0.62 safety / 0.38 speed-distance balances avoiding danger while still staying short
        self.safety_weight = max(0.0, min(1.0, float(safety_weight)))

    def _node_hazard_score(self, zone_id: str, zone_reports: dict[str, ZoneRiskReport]) -> float:
        """Compute 0–100 composite danger score for traversing or exiting through zone_id."""
        rep = zone_reports.get(zone_id)
        if rep is None:
            return 12.0
        base_risk = float(rep.risk_score)
        density_pen = max(0.0, float(rep.density_ppm2) - 0.8) * 14.0
        pressure_pen = max(0.0, float(rep.crowd_pressure) - 0.6) * 10.0
        beh_pen = _behavior_penalty(rep)
        trend_pen = _predicted_trend_penalty(rep)
        raw = 0.62 * base_risk + 0.16 * density_pen + 0.08 * pressure_pen + 0.22 * beh_pen + 0.14 * trend_pen
        return max(0.0, min(100.0, raw))

    def _edge_walk_seconds(
        self,
        dist_m: float,
        width_m: float,
        dst_density: float,
        capacity_per_min: float,
    ) -> float:
        """Density- and corridor-width-adjusted pedestrian travel time in seconds."""
        # Free-flow walk speed ~1.25 m/s; slows sharply in dense/packed crowds (Fruin curve)
        speed_mps = max(0.32, 1.25 * math.exp(-0.28 * max(0.0, dst_density - 0.4)))
        width_slow = 1.0 if width_m >= 5.0 else (5.0 / max(2.0, width_m)) * 0.85
        cap_slow = 1.0 if capacity_per_min >= 120 else 1.15
        return (dist_m / speed_mps) * width_slow * cap_slow

    def build_graph(
        self,
        zone_reports: dict[str, ZoneRiskReport],
        closed_zones: Optional[set[str]] = None,
        safety_weight: Optional[float] = None,
    ) -> nx.DiGraph:
        closed = closed_zones or set()
        sw = self.safety_weight if safety_weight is None else max(0.0, min(1.0, float(safety_weight)))
        dw = 1.0 - sw
        G = nx.DiGraph()
        for z in self.venue.zones:
            rep = zone_reports.get(z.zone_id)
            risk = rep.risk_score if rep else 15.0
            density = rep.density_ppm2 if rep else 0.5
            G.add_node(
                z.zone_id,
                name=z.name,
                risk=risk,
                density=density,
                hazard=self._node_hazard_score(z.zone_id, zone_reports),
                is_exit=z.is_exit,
                is_entry=z.is_entry,
                closed=z.zone_id in closed,
            )

        for e in self.venue.corridors:
            if e.source in closed or e.target in closed:
                continue

            def _edge_attrs(dst: str) -> dict:
                rep = zone_reports.get(dst)
                dst_dens = rep.density_ppm2 if rep else 0.5
                dst_haz = self._node_hazard_score(dst, zone_reports)
                walk_sec = self._edge_walk_seconds(e.distance_m, e.width_m, dst_dens, e.capacity_per_min)
                # Normalized safety penalty multiplier scales sharply with sw (safety preference)
                haz_mult = 1.0 + sw * (((dst_haz / 26.0) ** 2.15) + max(0.0, dst_dens - 1.4) * 1.4)
                dist_term = (e.distance_m * (0.45 + 0.9 * dw)) + (walk_sec * 0.35 * (0.5 + dw))
                width_factor = 5.5 / max(2.0, e.width_m)
                emerg_bonus = 0.82 if e.is_emergency else 1.0
                weight = round(dist_term * haz_mult * width_factor * emerg_bonus, 2)
                return {
                    "weight": weight,
                    "dist": e.distance_m,
                    "walk_sec": round(walk_sec, 1),
                    "width": e.width_m,
                    "capacity": e.capacity_per_min,
                    "emergency": e.is_emergency,
                }

            G.add_edge(e.source, e.target, **_edge_attrs(e.target))
            if e.bidirectional:
                G.add_edge(e.target, e.source, **_edge_attrs(e.source))
        return G

    def _evaluate_path(
        self,
        path: list[str],
        G: nx.DiGraph,
        zone_reports: dict[str, ZoneRiskReport],
        shortest_dist_ref: float,
        shortest_sec_ref: float,
        safety_weight: float,
    ) -> dict:
        edges = list(zip(path[:-1], path[1:]))
        dist_m = sum(float(G[u][v]["dist"]) for u, v in edges)
        walk_sec = sum(float(G[u][v]["walk_sec"]) for u, v in edges)
        cost = sum(float(G[u][v]["weight"]) for u, v in edges)
        min_width = min((float(G[u][v]["width"]) for u, v in edges), default=6.0)
        has_emergency_lane = any(bool(G[u][v]["emergency"]) for u, v in edges)

        # Evaluate every intermediate + destination zone (skipping origin so origin danger doesn't hide better exits)
        eval_nodes = path[1:] if len(path) > 1 else path
        hazards_vals = [self._node_hazard_score(z, zone_reports) for z in eval_nodes]
        risks_vals = [float(zone_reports[z].risk_score) if z in zone_reports else 10.0 for z in eval_nodes]
        dens_vals = [float(zone_reports[z].density_ppm2) if z in zone_reports else 0.4 for z in eval_nodes]

        avg_haz = sum(hazards_vals) / max(1, len(hazards_vals))
        worst_haz = max(hazards_vals, default=0.0)
        # Path hazard blends average journey risk with worst bottleneck along the way
        route_hazard = 0.45 * avg_haz + 0.55 * worst_haz
        safety_score = round(max(0.0, min(100.0, 100.0 - route_hazard)), 1)

        # Normalized shortest/fastest score (100 = ties fastest/shortest available open path)
        dist_ratio = max(1.0, dist_m / max(1.0, shortest_dist_ref))
        time_ratio = max(1.0, walk_sec / max(1.0, shortest_sec_ref))
        speed_score = round(max(0.0, min(100.0, 100.0 / (0.5 * dist_ratio + 0.5 * time_ratio))), 1)

        # Small bonus for wide emergency corridors, strong penalty if destination exit itself is packed/full
        corridor_bonus = 3.0 if has_emergency_lane else 0.0
        corridor_pen = 5.0 if min_width < 3.5 else 0.0
        hazards: list[str] = []
        ex = path[-1]
        ex_rep = zone_reports.get(ex)
        exit_load_pen = 0.0
        if ex_rep is not None:
            ex_z = self.zones.get(ex)
            ex_occ = (ex_rep.count / max(1, ex_z.safe_capacity)) * 100.0 if ex_z else 0.0
            if ex_rep.density_ppm2 >= 2.6 or ex_rep.risk_score >= 78 or ex_occ >= 100:
                exit_load_pen = 22.0
                hazards.insert(0, f"Exit {self.zones[ex].name} is FULL / AVOID")
            elif ex_rep.density_ppm2 >= 1.6 or ex_rep.risk_score >= 55 or ex_occ >= 72:
                exit_load_pen = 8.0
        combined_score = round(
            max(
                0.0,
                min(
                    100.0,
                    safety_weight * safety_score
                    + (1.0 - safety_weight) * speed_score
                    + corridor_bonus
                    - corridor_pen
                    - exit_load_pen,
                ),
            ),
            1,
        )

        # Collect plain-English hazard notes & reasons
        avoided_tags: list[str] = []
        for z in eval_nodes:
            rep = zone_reports.get(z)
            if rep is None:
                continue
            zname = self.zones[z].name if z in self.zones else z
            if rep.risk_score >= 78:
                hazards.append(f"Very crowded at {zname} ({z})")
            elif rep.risk_score >= 58:
                hazards.append(f"Busy at {zname} ({z})")
            if rep.behavior_tag in {"PANIC", "COUNTER-FLOW", "BOTTLENECK", "SURGE"}:
                hazards.append(f"{rep.behavior_tag.title()} in {z}")
            if rep.eta_critical_sec is not None and 0 < rep.eta_critical_sec <= 180:
                hazards.append(f"{z} filling fast")

        # Identify which danger zone this path successfully avoids
        all_hot = [
            zid for zid, r in zone_reports.items()
            if zid != path[0] and r.risk_score >= 60 and zid not in path
        ]
        if all_hot:
            avoided_tags.append(f"avoids {', '.join(all_hot[:2])}")

        plain_status, badge_color = _plain_route_status(safety_score)
        if not hazards:
            why = f"Open path, {_format_walk_time(walk_sec)}"
            if avoided_tags:
                why += f" · {avoided_tags[0]}"
        else:
            why = hazards[0]
            if avoided_tags:
                why += f" (still {avoided_tags[0]})"

        return {
            "path": path,
            "path_names": [self.zones[z].name for z in path],
            "target_exit": ex,
            "target_exit_name": self.zones[ex].name,
            "cost": round(cost, 1),
            "distance_m": round(dist_m, 1),
            "est_evac_sec": int(round(walk_sec)),
            "walk_time_label": _format_walk_time(walk_sec),
            "safety_score": safety_score,
            "speed_score": speed_score,
            "combined_score": combined_score,
            "target_risk": round(ex_rep.risk_score, 1) if ex_rep else 0.0,
            "target_density": round(ex_rep.density_ppm2, 2) if ex_rep else 0.0,
            "max_density": round(max(dens_vals, default=0.0), 2),
            "max_risk": round(max(risks_vals, default=0.0), 1),
            "min_width_m": round(min_width, 1),
            "is_emergency_corridor": has_emergency_lane,
            "plain_status": plain_status,
            "badge_color": badge_color,
            "hazards": hazards[:3],
            "why_chosen": why,
        }

    def find_alternative_routes(
        self,
        source_zone_id: str,
        zone_reports: dict[str, ZoneRiskReport],
        closed_zones: Optional[set[str]] = None,
        k: int = 3,
        safety_weight: Optional[float] = None,
    ) -> list[dict]:
        """Return up to k ranked routes balancing safety + shortest distance across ALL open exits.

        Considers multiple distinct paths per exit (not only the single shortest corridor) so a
        slightly longer detour around a packed/panic zone can beat a crowded shortcut.
        """
        sw = self.safety_weight if safety_weight is None else max(0.0, min(1.0, float(safety_weight)))
        closed = closed_zones or set()
        G = self.build_graph(zone_reports, closed_zones, safety_weight=sw)
        exits = [z.zone_id for z in self.venue.zones if z.is_exit and z.zone_id not in closed and z.zone_id != source_zone_id]
        if not exits or source_zone_id not in G:
            return []

        # Collect candidate simple paths across all exits (bounded cutoff keeps large venues fast)
        candidate_paths: list[list[str]] = []
        seen_keys: set[tuple[str, ...]] = set()

        def _add_path(p: list[str]) -> None:
            key = tuple(p)
            if key not in seen_keys and len(p) >= 2:
                seen_keys.add(key)
                candidate_paths.append(p)

        for ex in exits:
            # Always include pure shortest-distance, safest-weighted, and up to 4 simple alternatives
            try:
                _add_path(nx.dijkstra_path(G, source_zone_id, ex, weight="dist"))
            except nx.NetworkXNoPath:
                continue
            try:
                _add_path(nx.dijkstra_path(G, source_zone_id, ex, weight="weight"))
            except nx.NetworkXNoPath:
                pass
            try:
                _add_path(nx.dijkstra_path(G, source_zone_id, ex, weight="walk_sec"))
            except nx.NetworkXNoPath:
                pass
            if len(self.venue.zones) <= 14:
                try:
                    for p in nx.all_simple_paths(G, source_zone_id, ex, cutoff=min(6, len(self.venue.zones))):
                        # Avoid detouring through another exit unnecessarily
                        if any(node in exits and node != ex for node in p[1:-1]):
                            continue
                        _add_path(p)
                        if len(candidate_paths) >= 48:
                            break
                except nx.NetworkXNoPath:
                    pass

        if not candidate_paths:
            return []

        # Reference shortest distance & fastest time across all open exits
        shortest_dist_ref = min(
            sum(float(G[u][v]["dist"]) for u, v in zip(p[:-1], p[1:])) for p in candidate_paths
        )
        shortest_sec_ref = min(
            sum(float(G[u][v]["walk_sec"]) for u, v in zip(p[:-1], p[1:])) for p in candidate_paths
        )

        evaluated = [
            self._evaluate_path(p, G, zone_reports, shortest_dist_ref, shortest_sec_ref, sw)
            for p in candidate_paths
        ]
        # Rank primarily by combined_score (higher = safer AND shorter), tie-break by lower walk time
        evaluated.sort(key=lambda r: (-r["combined_score"], -r["safety_score"], r["est_evac_sec"], r["distance_m"]))

        # Pick diverse routes: best path per distinct exit first, then best alternative path if fewer exits than k
        picked: list[dict] = []
        used_exits: set[str] = set()
        used_paths: set[tuple[str, ...]] = set()
        for r in evaluated:
            if r["target_exit"] not in used_exits:
                picked.append(r)
                used_exits.add(r["target_exit"])
                used_paths.add(tuple(r["path"]))
                if len(picked) >= k:
                    break
        if len(picked) < k:
            for r in evaluated:
                pk = tuple(r["path"])
                if pk not in used_paths:
                    picked.append(r)
                    used_paths.add(pk)
                    if len(picked) >= k:
                        break

        # Assign intuitive labels (Best Balanced, Safest, Fastest, Backup)
        if picked:
            safest_ex = max(picked, key=lambda r: (r["safety_score"], -r["est_evac_sec"]))
            fastest_ex = min(picked, key=lambda r: (r["est_evac_sec"], r["distance_m"]))
            for i, r in enumerate(picked):
                if i == 0:
                    r["rank_label"] = "⭐ BEST (SAFER & SHORTER)"
                elif r is safest_ex and r["safety_score"] > picked[0]["safety_score"] + 2.0:
                    r["rank_label"] = f"🛡️ SAFEST EXIT (#{i + 1})"
                elif r is fastest_ex and r["est_evac_sec"] < picked[0]["est_evac_sec"]:
                    r["rank_label"] = f"⚡ FASTEST EXIT (#{i + 1})"
                else:
                    r["rank_label"] = f"🔁 BACKUP EXIT #{i}"
        return picked[:k]

    def find_safest_exit_route(
        self,
        source_zone_id: str,
        zone_reports: dict[str, ZoneRiskReport],
        closed_zones: Optional[set[str]] = None,
        safety_weight: Optional[float] = None,
    ) -> dict:
        routes = self.find_alternative_routes(
            source_zone_id, zone_reports, closed_zones=closed_zones, k=2, safety_weight=safety_weight
        )
        if not routes:
            zname = self.zones[source_zone_id].name if source_zone_id in self.zones else source_zone_id
            return {
                "path": [source_zone_id],
                "path_names": [zname],
                "cost": 9999.0,
                "target_exit": None,
                "target_exit_name": "No open exit",
                "distance_m": 0.0,
                "est_evac_sec": 0,
                "walk_time_label": "-",
                "safety_score": 0.0,
                "speed_score": 0.0,
                "combined_score": 0.0,
                "plain_status": "BLOCKED",
                "badge_color": "#EF4444",
                "why_chosen": "No open exit reachable from this zone",
            }
        best = dict(routes[0])
        if len(routes) >= 2:
            best["backup_path"] = routes[1]["path"]
            best["backup_exit_name"] = routes[1]["target_exit_name"]
            best["backup_walk_time"] = routes[1]["walk_time_label"]
        return best

    def format_simple_exit_brief(
        self,
        source_zone_id: str,
        zone_reports: dict[str, ZoneRiskReport],
        closed_zones: Optional[set[str]] = None,
    ) -> str:
        """Short, field-friendly exit instructions for coordinator phone alerts."""
        routes = self.find_alternative_routes(source_zone_id, zone_reports, closed_zones=closed_zones, k=2)
        if not routes:
            return "Exits: Check nearest open gate immediately."
        r1 = routes[0]
        lines = [
            f"Best Exit: {r1['target_exit_name']} ({r1['target_exit']}) · {r1['walk_time_label']} · {r1['safety_score']:.0f}% safe",
            f"Path: {' → '.join(r1['path'])}",
        ]
        if len(routes) >= 2:
            r2 = routes[1]
            lines.append(
                f"Backup Exit: {r2['target_exit_name']} ({r2['target_exit']}) · {r2['walk_time_label']} ({r2['plain_status'].title()})"
            )
        return "\n".join(lines)

    def get_exit_statuses(
        self,
        zone_reports: dict[str, ZoneRiskReport],
        closed_zones: Optional[set[str]] = None,
    ) -> list[dict]:
        """Classify every venue emergency exit as OPEN, BUSY, CROWDED, or CLOSED."""
        closed = closed_zones or set()
        statuses: list[dict] = []
        for z in self.venue.zones:
            if not z.is_exit:
                continue
            rep = zone_reports.get(z.zone_id)
            density = rep.density_ppm2 if rep else 0.0
            risk = rep.risk_score if rep else 0.0
            count = rep.count if rep else 0
            occ_pct = round((count / max(1, z.safe_capacity)) * 100.0, 1)
            if z.zone_id in closed:
                status, color = "CLOSED", "#EF4444"
            elif density >= 2.6 or risk >= 78 or occ_pct >= 100:
                status, color = "FULL / AVOID", "#EF4444"
            elif density >= 1.6 or risk >= 55 or occ_pct >= 72:
                status, color = "BUSY", "#F97316"
            else:
                status, color = "OPEN", "#10B981"
            statuses.append(
                {
                    "exit_id": z.zone_id,
                    "exit_name": z.name,
                    "status": status,
                    "color": color,
                    "count": count,
                    "safe_capacity": z.safe_capacity,
                    "occupancy_pct": occ_pct,
                    "density_ppm2": round(density, 2),
                    "risk_score": round(risk, 1),
                    "crowding_label": _plain_crowding(density),
                }
            )
        order = {"OPEN": 0, "BUSY": 1, "FULL / AVOID": 2, "CLOSED": 3}
        return sorted(statuses, key=lambda s: (order.get(s["status"], 4), s["risk_score"]))

    def zone_evacuation_plan(
        self,
        zone_reports: dict[str, ZoneRiskReport],
        closed_zones: Optional[set[str]] = None,
        safety_weight: Optional[float] = None,
    ) -> list[dict]:
        """Build a plain-English zone-by-zone evacuation plan with Best + Backup exits."""
        plan: list[dict] = []
        closed = closed_zones or set()
        for z in self.venue.zones:
            rep = zone_reports.get(z.zone_id)
            routes = self.find_alternative_routes(
                z.zone_id, zone_reports, closed_zones, k=2, safety_weight=safety_weight
            )
            primary = routes[0] if routes else None
            backup = routes[1] if len(routes) >= 2 else None
            if z.zone_id in closed:
                status_lbl = "CLOSED"
            elif rep is None:
                status_lbl = "SAFE"
            else:
                status_lbl = rep.risk_level
            plan.append(
                {
                    "Zone": f"{z.zone_id} — {z.name}",
                    "Status": status_lbl,
                    "People": rep.count if rep else 0,
                    "Crowding": _plain_crowding(rep.density_ppm2 if rep else 0.0),
                    "Best Exit": primary["target_exit_name"] if primary else ("Already at Exit" if z.is_exit and z.zone_id not in closed else "No Open Exit"),
                    "Best Path": " → ".join(primary["path"]) if primary else "-",
                    "Walk Time": primary["walk_time_label"] if primary else "-",
                    "Route Safety": f"{primary['safety_score']:.0f}%" if primary else "-",
                    "Backup Exit": backup["target_exit_name"] if backup else "-",
                    "Backup Path": " → ".join(backup["path"]) if backup else "-",
                    # Backward-compatible keys for AI Emergency Assistant & callers
                    "zone_id": z.zone_id,
                    "zone_name": z.name,
                    "status": status_lbl,
                    "count": rep.count if rep else 0,
                    "density_ppm2": round(rep.density_ppm2, 2) if rep else 0.0,
                    "risk_score": round(rep.risk_score, 1) if rep else 0.0,
                    "primary_exit": primary["target_exit_name"] if primary else ("HOLD / THIS EXIT" if z.is_exit and z.zone_id not in closed else "NO PATH"),
                    "primary_route": " -> ".join(primary["path"]) if primary else "-",
                    "est_evac_sec": primary["est_evac_sec"] if primary else None,
                    "backup_exit": backup["target_exit_name"] if backup else "-",
                    "backup_route": " -> ".join(backup["path"]) if backup else "-",
                }
            )
        return sorted(plan, key=lambda r: -r["risk_score"])

    def generate_recommendations(
        self,
        zone_reports: dict[str, ZoneRiskReport],
        closed_zones: Optional[set[str]] = None,
    ) -> tuple[list[dict], dict[str, str]]:
        """Produce simple, action-first guidance for coordinators and a per-zone quick string map."""
        recs: list[dict] = []
        by_zone: dict[str, str] = {}
        sorted_zones = sorted(zone_reports.values(), key=lambda r: -r.risk_score)
        safest_zones = sorted(zone_reports.values(), key=lambda r: r.risk_score)

        for rep in sorted_zones:
            routes = self.find_alternative_routes(rep.zone_id, zone_reports, closed_zones, k=2)
            route = routes[0] if routes else self.find_safest_exit_route(rep.zone_id, zone_reports, closed_zones)
            backup = routes[1] if len(routes) >= 2 else None
            route_str = " → ".join(route["path"])
            exit_lbl = f"{route['target_exit_name']} ({route['walk_time_label']}, {route['safety_score']:.0f}% safe)"
            backup_txt = f" Backup: {backup['target_exit_name']} ({' → '.join(backup['path'])})." if backup else ""

            if rep.risk_score >= 80:
                action = (
                    f"STOP new entries into {rep.zone_name}. Guide crowd out to {exit_lbl} "
                    f"via {route_str}.{backup_txt} Keep path clear."
                )
                recs.append(
                    {
                        "priority": "URGENT",
                        "zone_id": rep.zone_id,
                        "zone_name": rep.zone_name,
                        "title": f"Clear {rep.zone_name} Now",
                        "action": action,
                        "route": route_str,
                        "impact": f"Safest & fastest relief · {route['walk_time_label']} walk",
                        "color": "#EF4444",
                    }
                )
                by_zone[rep.zone_id] = f"Stop entry & guide out via {route_str} → {route['target_exit_name']}"
            elif rep.risk_score >= 60:
                action = (
                    f"Slow down entries into {rep.zone_name} and direct people toward {exit_lbl} "
                    f"via {route_str}.{backup_txt}"
                )
                recs.append(
                    {
                        "priority": "IMPORTANT",
                        "zone_id": rep.zone_id,
                        "zone_name": rep.zone_name,
                        "title": f"Ease Crowding — {rep.zone_name}",
                        "action": action,
                        "route": route_str,
                        "impact": f"Prevents overcrowding · {route['walk_time_label']} walk",
                        "color": "#F97316",
                    }
                )
                by_zone[rep.zone_id] = f"Slow entry & guide via {route_str} → {route['target_exit_name']}"
            elif rep.behavior_tag in {"PANIC", "BOTTLENECK"}:
                action = (
                    f"Unusual crowd push in {rep.zone_name}. Keep lanes one-way and guide people out via {route_str} "
                    f"to {exit_lbl}.{backup_txt}"
                )
                recs.append(
                    {
                        "priority": "IMPORTANT",
                        "zone_id": rep.zone_id,
                        "zone_name": rep.zone_name,
                        "title": f"Keep Lanes Moving — {rep.zone_name}",
                        "action": action,
                        "route": route_str,
                        "impact": "Separates pushing & opens steady outflow",
                        "color": "#F59E0B",
                    }
                )
                by_zone[rep.zone_id] = f"Keep one-way flow via {route_str}"
            else:
                by_zone[rep.zone_id] = "Normal — keep watching"

        if not recs and safest_zones:
            recs.append(
                {
                    "priority": "ALL SAFE",
                    "zone_id": "ALL",
                    "zone_name": self.venue.name,
                    "title": "Everything Looks Safe Right Now",
                    "action": (
                        f"All zones and exits are moving smoothly. Keep {safest_zones[0].zone_name} clear as overflow space."
                    ),
                    "route": "-",
                    "impact": "No action needed — routine monitoring",
                    "color": "#10B981",
                }
            )

        return recs, by_zone
