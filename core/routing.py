"""Smart crowd-management routing (NetworkX) and actionable recommendation engine."""

from __future__ import annotations

from typing import Optional

import networkx as nx

from config.venues import VenuePreset
from core.risk_engine import ZoneRiskReport


class SmartCrowdRouter:
    """Computes risk-weighted evacuation/diversion routes and authority playbooks."""

    def __init__(self, venue: VenuePreset):
        self.venue = venue
        self.zones = venue.zone_map()

    def build_graph(
        self,
        zone_reports: dict[str, ZoneRiskReport],
        closed_zones: Optional[set[str]] = None,
    ) -> nx.DiGraph:
        closed = closed_zones or set()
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
                is_exit=z.is_exit,
                is_entry=z.is_entry,
                closed=z.zone_id in closed,
            )

        for e in self.venue.corridors:
            if e.source in closed or e.target in closed:
                continue

            def _edge_weight(dst: str) -> float:
                rep = zone_reports.get(dst)
                dst_risk = rep.risk_score if rep else 15.0
                dst_dens = rep.density_ppm2 if rep else 0.5
                # Penalize congested/critical zones heavily so routes detour around hotspots
                risk_penalty = 1.0 + (dst_risk / 22.0) ** 2.1 + max(0.0, dst_dens - 1.5) * 2.5
                width_factor = 5.5 / max(2.0, e.width_m)
                emerg_bonus = 0.85 if e.is_emergency else 1.0
                return round(e.distance_m * risk_penalty * width_factor * emerg_bonus, 2)

            G.add_edge(e.source, e.target, weight=_edge_weight(e.target), dist=e.distance_m, width=e.width_m, emergency=e.is_emergency)
            if e.bidirectional:
                G.add_edge(e.target, e.source, weight=_edge_weight(e.source), dist=e.distance_m, width=e.width_m, emergency=e.is_emergency)
        return G

    def find_safest_exit_route(
        self,
        source_zone_id: str,
        zone_reports: dict[str, ZoneRiskReport],
        closed_zones: Optional[set[str]] = None,
    ) -> dict:
        G = self.build_graph(zone_reports, closed_zones)
        closed = closed_zones or set()
        exits = [z.zone_id for z in self.venue.zones if z.is_exit and z.zone_id not in closed and z.zone_id != source_zone_id]
        if not exits or source_zone_id not in G:
            return {"path": [source_zone_id], "cost": 9999.0, "target_exit": None, "path_names": [self.zones[source_zone_id].name]}

        best_path: list[str] = []
        best_cost = float("inf")
        best_exit = None
        for ex in exits:
            try:
                cost = nx.dijkstra_path_length(G, source_zone_id, ex, weight="weight")
                if cost < best_cost:
                    best_cost = cost
                    best_path = nx.dijkstra_path(G, source_zone_id, ex, weight="weight")
                    best_exit = ex
            except nx.NetworkXNoPath:
                continue

        if not best_path:
            return {"path": [source_zone_id], "cost": 9999.0, "target_exit": None, "path_names": [self.zones[source_zone_id].name]}

        return {
            "path": best_path,
            "path_names": [self.zones[z].name for z in best_path],
            "cost": round(best_cost, 1),
            "target_exit": best_exit,
            "target_risk": zone_reports[best_exit].risk_score if best_exit in zone_reports else 0.0,
        }

    def generate_recommendations(
        self,
        zone_reports: dict[str, ZoneRiskReport],
        closed_zones: Optional[set[str]] = None,
    ) -> tuple[list[dict], dict[str, str]]:
        """Produce prioritized crowd-control actions and a per-zone quick string map."""
        recs: list[dict] = []
        by_zone: dict[str, str] = {}
        sorted_zones = sorted(zone_reports.values(), key=lambda r: -r.risk_score)
        safest_zones = sorted(zone_reports.values(), key=lambda r: r.risk_score)

        for rep in sorted_zones:
            route = self.find_safest_exit_route(rep.zone_id, zone_reports, closed_zones)
            route_str = " → ".join(route["path"])
            route_names = " → ".join(route["path_names"])

            if rep.risk_score >= 80:
                est_drop = round(min(2.2, max(0.8, rep.density_ppm2 * 0.36)), 1)
                action = (
                    f"HALT incoming entry to {rep.zone_name} immediately. Activate emergency signage and "
                    f"divert 45-60% of crowd along {route_names} ({route_str}). Deploy response marshals."
                )
                recs.append(
                    {
                        "priority": "P1 CRITICAL",
                        "zone_id": rep.zone_id,
                        "zone_name": rep.zone_name,
                        "title": f"Immediate Decompression — {rep.zone_name}",
                        "action": action,
                        "route": route_str,
                        "impact": f"Est. density reduction -{est_drop:.1f} p/m² within ~90s",
                        "color": "#EF4444",
                    }
                )
                by_zone[rep.zone_id] = f"HALT inflow & divert via {route_str}"
            elif rep.risk_score >= 60:
                est_drop = round(min(1.4, max(0.4, rep.density_ppm2 * 0.25)), 1)
                action = (
                    f"Throttle upstream inflow by 30-40% into {rep.zone_name} and guide outflow toward "
                    f"{route_names} ({route_str}). Open auxiliary lanes."
                )
                recs.append(
                    {
                        "priority": "P2 HIGH",
                        "zone_id": rep.zone_id,
                        "zone_name": rep.zone_name,
                        "title": f"Proactive Flow Diversion — {rep.zone_name}",
                        "action": action,
                        "route": route_str,
                        "impact": f"Est. density reduction -{est_drop:.1f} p/m² within ~120s",
                        "color": "#F97316",
                    }
                )
                by_zone[rep.zone_id] = f"Throttle inflow 35% & route via {route_str}"
            elif rep.behavior_tag == "COUNTER-FLOW":
                action = (
                    f"Deploy temporary lane dividers / stanchions in {rep.zone_name} to separate opposing "
                    f"streams (counter-flow index {rep.counter_flow_score:.2f})."
                )
                recs.append(
                    {
                        "priority": "P2 HIGH",
                        "zone_id": rep.zone_id,
                        "zone_name": rep.zone_name,
                        "title": f"Separate Counter-Flow — {rep.zone_name}",
                        "action": action,
                        "route": route_str,
                        "impact": "Reduces collision turbulence & crowd pressure by ~30%",
                        "color": "#F59E0B",
                    }
                )
                by_zone[rep.zone_id] = "Install one-way lane dividers"
            elif rep.risk_score >= 38 and rep.eta_critical_sec and rep.eta_critical_sec <= 180:
                action = (
                    f"Pre-stage stewards at {rep.zone_name}. Trend indicates critical threshold in "
                    f"~{rep.eta_critical_sec}s. Prepare diversion route {route_str}."
                )
                recs.append(
                    {
                        "priority": "P3 WATCH",
                        "zone_id": rep.zone_id,
                        "zone_name": rep.zone_name,
                        "title": f"Pre-Emptive Staging — {rep.zone_name}",
                        "action": action,
                        "route": route_str,
                        "impact": "Prevents escalation before bottleneck locks",
                        "color": "#FBBF24",
                    }
                )
                by_zone[rep.zone_id] = f"Pre-stage marshals; ready {route_str}"
            else:
                by_zone[rep.zone_id] = "Maintain normal monitoring"

        if not recs and safest_zones:
            recs.append(
                {
                    "priority": "NORMAL",
                    "zone_id": "ALL",
                    "zone_name": self.venue.name,
                    "title": "All Zones Operating Safely",
                    "action": (
                        f"All corridors remain within safe Fruin LOS limits. "
                        f"Keep {safest_zones[0].zone_name} clear as primary overflow reserve."
                    ),
                    "route": "-",
                    "impact": "Sustained safe throughput",
                    "color": "#10B981",
                }
            )

        return recs, by_zone
