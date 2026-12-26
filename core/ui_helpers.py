"""Custom command-center CSS, KPI cards, and Plotly visualizations for CrowdPulse."""

from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config.settings import THEME
from config.venues import VenuePreset
from core.risk_engine import ZoneRiskReport


COMMAND_CSS = f"""
<style>

:root {{
    --cp-bg: {THEME['bg']};
    --cp-surface: {THEME['surface']};
    --cp-surface-alt: {THEME['surface_alt']};
    --cp-border: {THEME['border']};
    --cp-text: {THEME['text']};
    --cp-muted: {THEME['muted']};
    --cp-cyan: {THEME['cyan']};
}}

html, body, [class*="css"] {{
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}}

.stApp {{
    background: radial-gradient(circle at 12% 0%, #0D1B2A 0%, {THEME['bg']} 48%, #05080F 100%);
    color: {THEME['text']};
}}

header[data-testid="stHeader"] {{
    background: rgba(7, 11, 20, 0.88) !important;
    border-bottom: 1px solid rgba(30, 41, 59, 0.6);
}}

section[data-testid="stSidebar"] {{
    background: linear-gradient(180deg, #090F1D 0%, #070B14 100%);
    border-right: 1px solid #1E293B;
}}

section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] span {{
    color: #CBD5E1;
}}

div[data-testid="stBaseButton-secondary"] button,
button[kind="secondary"] {{
    background: #131C31 !important;
    color: #E2E8F0 !important;
    border: 1px solid #334155 !important;
}}
div[data-testid="stBaseButton-secondary"] button:hover,
button[kind="secondary"]:hover {{
    border-color: #00E5FF !important;
    color: #00E5FF !important;
}}

button[kind="primary"],
div[data-testid="stFormSubmitButton"] button[kind="primaryFormSubmit"],
div[data-testid="stFormSubmitButton"] button {{
    background: linear-gradient(135deg, #0284C7 0%, #00B8D4 100%) !important;
    color: #041018 !important;
    font-weight: 700 !important;
    border: none !important;
}}

.block-container {{
    padding-top: 1.4rem;
    padding-bottom: 2.2rem;
    max-width: 1480px;
}}

.cp-hero {{
    background: linear-gradient(125deg, rgba(15, 23, 42, 0.96) 0%, rgba(12, 32, 56, 0.92) 100%);
    border: 1px solid rgba(0, 229, 255, 0.22);
    border-radius: 14px;
    padding: 18px 24px;
    margin-bottom: 16px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    box-shadow: 0 10px 30px rgba(0, 0, 0, 0.35);
}}
.cp-hero-title {{
    font-size: 1.55rem;
    font-weight: 800;
    letter-spacing: -0.02em;
    color: #F8FAFC;
    margin: 0;
}}
.cp-hero-title span {{
    color: #00E5FF;
}}
.cp-hero-sub {{
    color: #94A3B8;
    font-size: 0.88rem;
    margin-top: 3px;
}}
.cp-status-pill {{
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 7px 14px;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 700;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    font-family: 'JetBrains Mono', monospace;
    border: 1px solid;
}}
.cp-dot {{
    width: 8px;
    height: 8px;
    border-radius: 50%;
    animation: cp-pulse 1.8s infinite;
}}
@keyframes cp-pulse {{
    0% {{ opacity: 1; transform: scale(1); }}
    50% {{ opacity: 0.45; transform: scale(1.25); }}
    100% {{ opacity: 1; transform: scale(1); }}
}}

.cp-kpi {{
    background: linear-gradient(180deg, rgba(17, 26, 46, 0.96) 0%, rgba(11, 18, 33, 0.96) 100%);
    border: 1px solid #1E293B;
    border-top: 3px solid var(--accent, #00E5FF);
    border-radius: 11px;
    padding: 13px 15px;
    box-shadow: 0 4px 16px rgba(0, 0, 0, 0.25);
}}
.cp-kpi-label {{
    font-size: 0.70rem;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #94A3B8;
    font-weight: 600;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}}
.cp-kpi-val {{
    font-size: 1.32rem;
    font-weight: 800;
    color: #F8FAFC;
    font-family: 'JetBrains Mono', monospace;
    margin-top: 5px;
    line-height: 1.18;
    white-space: nowrap;
}}
.cp-kpi-sub {{
    font-size: 0.73rem;
    color: #94A3B8;
    margin-top: 4px;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}}

.cp-panel {{
    background: rgba(15, 23, 42, 0.85);
    border: 1px solid #1E293B;
    border-radius: 12px;
    padding: 14px 16px;
    margin-bottom: 12px;
}}

.cp-rec-card {{
    background: rgba(15, 23, 42, 0.92);
    border: 1px solid #1E293B;
    border-left: 4px solid var(--accent, #00E5FF);
    border-radius: 10px;
    padding: 12px 15px;
    margin-bottom: 10px;
}}
.cp-rec-head {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 5px;
}}
.cp-badge {{
    font-size: 0.68rem;
    font-weight: 700;
    padding: 2px 8px;
    border-radius: 999px;
    letter-spacing: 0.04em;
    font-family: 'JetBrains Mono', monospace;
}}

.stTabs [data-baseweb="tab-list"] {{
    gap: 6px;
    background: rgba(15, 23, 42, 0.82);
    padding: 6px;
    border-radius: 12px;
    border: 1px solid #1E293B;
}}
.stTabs [data-baseweb="tab"] {{
    border-radius: 8px;
    padding: 8px 16px;
    color: #CBD5E1 !important;
    font-weight: 600;
    font-size: 0.86rem;
}}
.stTabs [aria-selected="true"] {{
    background: linear-gradient(135deg, rgba(0, 229, 255, 0.18), rgba(59, 130, 246, 0.22)) !important;
    color: #00E5FF !important;
    border: 1px solid rgba(0, 229, 255, 0.40) !important;
}}

/* Mobile-first responsive polish for citizens & coordinators on phones */
@media (max-width: 768px) {{
    .block-container {{
        padding: 0.9rem 0.65rem 2.2rem 0.65rem !important;
    }}
    .cp-hero {{
        flex-direction: column;
        align-items: flex-start;
        gap: 10px;
        padding: 14px 16px;
    }}
    .cp-hero h1 {{
        font-size: 1.32rem !important;
    }}
    .cp-kpi {{
        padding: 10px 12px;
        margin-bottom: 6px;
    }}
    .cp-kpi-val {{
        font-size: 1.15rem !important;
    }}
    .stTabs [data-baseweb="tab-list"] {{
        overflow-x: auto !important;
        flex-wrap: nowrap !important;
        -webkit-overflow-scrolling: touch;
        scrollbar-width: thin;
    }}
    .stTabs [data-baseweb="tab"] {{
        flex: 0 0 auto !important;
        white-space: nowrap !important;
        padding: 8px 12px !important;
        font-size: 0.80rem !important;
    }}
    .stButton > button, .stDownloadButton > button {{
        min-height: 44px !important;
        font-size: 0.90rem !important;
    }}
}}
</style>
"""


def inject_css() -> None:
    st.markdown(COMMAND_CSS, unsafe_allow_html=True)


def render_hero(venue_name: str, risk_level: str, risk_color: str, active_backend: str) -> None:
    st.markdown(
        f"""
        <div class="cp-hero">
          <div>
            <div class="cp-hero-title">Crowd<span>Pulse</span> &nbsp;Predictive Crowd Intelligence</div>
            <div class="cp-hero-sub">Venue: <strong>{venue_name}</strong> &bull; Engine: <code>{active_backend}</code> &bull; Real-Time Detection, Density Forecasting & Disaster Prevention</div>
          </div>
          <div class="cp-status-pill" style="color:{risk_color}; border-color:{risk_color}66; background:{risk_color}1A;">
            <span class="cp-dot" style="background:{risk_color};"></span>
            {risk_level}
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def kpi_card(label: str, value: str, sub: str = "", accent: str = "#00E5FF") -> str:
    return f"""
    <div class="cp-kpi" style="--accent:{accent};">
      <div class="cp-kpi-label">{label}</div>
      <div class="cp-kpi-val">{value}</div>
      <div class="cp-kpi-sub">{sub}</div>
    </div>
    """


def _base_layout(title: str = "", height: int = 310) -> dict:
    return dict(
        title=dict(text=title, font=dict(size=13, color="#E2E8F0", family="Inter"), y=0.96, yanchor="top"),
        height=height,
        paper_bgcolor="rgba(15, 23, 42, 0.0)",
        plot_bgcolor="rgba(11, 18, 33, 0.72)",
        font=dict(color="#CBD5E1", family="Inter", size=11),
        margin=dict(l=48, r=24, t=46, b=52),
        xaxis=dict(
            gridcolor="rgba(148,163,184,0.14)",
            zerolinecolor="rgba(148,163,184,0.22)",
            tickfont=dict(color="#94A3B8", size=10),
            title_font=dict(color="#CBD5E1", size=11),
        ),
        yaxis=dict(
            gridcolor="rgba(148,163,184,0.14)",
            zerolinecolor="rgba(148,163,184,0.22)",
            tickfont=dict(color="#CBD5E1", size=10),
            title_font=dict(color="#CBD5E1", size=11),
        ),
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            font=dict(color="#CBD5E1", size=10),
            orientation="h",
            yanchor="top",
            y=-0.20,
            xanchor="center",
            x=0.5,
        ),
    )


def plot_spatial_heatmap(density_grid: np.ndarray, venue: VenuePreset, title: str = "Live Spatial Density Heatmap") -> go.Figure:
    z_flip = np.flipud(density_grid)
    fig = go.Figure(
        data=go.Heatmap(
            z=z_flip,
            colorscale="Turbo",
            zmin=0,
            zmax=1.0,
            showscale=True,
            colorbar=dict(title=dict(text="Norm", font=dict(color="#CBD5E1", size=10)), tickfont=dict(size=10, color="#94A3B8"), len=0.85),
            hovertemplate="X: %{x} | Y: %{y} | Density: %{z:.2f}<extra></extra>",
        )
    )
    h, w = density_grid.shape
    for z in venue.zones:
        x0, x1 = z.x1 * w, z.x2 * w
        y0, y1 = (1.0 - z.y2) * h, (1.0 - z.y1) * h
        fig.add_shape(type="rect", x0=x0, x1=x1, y0=y0, y1=y1, line=dict(color="rgba(255,255,255,0.45)", width=1, dash="dot"))
        short_name = z.name.split()[0][:8]
        fig.add_annotation(
            x=(x0 + x1) / 2,
            y=(y0 + y1) / 2,
            text=f"<b>{z.zone_id}</b><br>{short_name}",
            showarrow=False,
            font=dict(size=9, color="#FFFFFF"),
            bgcolor="rgba(7,11,20,0.58)",
            borderpad=3,
        )
    layout = _base_layout(title=title, height=295)
    layout["margin"] = dict(l=14, r=16, t=42, b=14)
    layout["xaxis"]["showticklabels"] = False
    layout["yaxis"]["showticklabels"] = False
    fig.update_layout(**layout)
    return fig


def plot_zone_risk_bars(zone_reports: dict[str, ZoneRiskReport]) -> go.Figure:
    ordered = sorted(zone_reports.values(), key=lambda r: r.risk_score)
    fig = go.Figure(
        go.Bar(
            x=[r.risk_score for r in ordered],
            y=[f"{r.zone_id} {r.zone_name[:12]}" for r in ordered],
            orientation="h",
            marker=dict(color=[r.risk_color for r in ordered], line=dict(color="rgba(255,255,255,0.22)", width=1)),
            text=[f"{r.risk_score:.0f} ({r.density_ppm2:.1f}/m²)" for r in ordered],
            textposition="inside",
            insidetextfont=dict(color="#070B14", size=10),
            hovertemplate="%{y}<br>Risk: %{x:.1f}/100<extra></extra>",
        )
    )
    fig.add_vline(
        x=60,
        line_dash="dash",
        line_color="#F97316",
        annotation_text="W:60",
        annotation_position="top left",
        annotation_yshift=4,
        annotation_font=dict(color="#F97316", size=10),
    )
    fig.add_vline(
        x=80,
        line_dash="dash",
        line_color="#EF4444",
        annotation_text="C:80",
        annotation_position="top right",
        annotation_yshift=4,
        annotation_font=dict(color="#EF4444", size=10),
    )
    layout = _base_layout(title="Zone Risk Index (0–100)", height=300)
    layout["margin"] = dict(l=142, r=24, t=54, b=36)
    layout["xaxis"]["range"] = [0, 108]
    fig.update_layout(**layout)
    return fig


def plot_forecast_fan(zone_report: ZoneRiskReport) -> go.Figure:
    xs = [0] + [f.horizon_sec for f in zone_report.forecasts]
    ys = [zone_report.risk_score] + [f.predicted_risk for f in zone_report.forecasts]
    lo = [zone_report.risk_score] + [f.lower_risk for f in zone_report.forecasts]
    hi = [zone_report.risk_score] + [f.upper_risk for f in zone_report.forecasts]
    labels = ["Now"] + [f"T+{h}s" for h in xs[1:]]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=labels + labels[::-1],
            y=hi + lo[::-1],
            fill="toself",
            fillcolor="rgba(0, 229, 255, 0.14)",
            line=dict(color="rgba(0,0,0,0)"),
            hoverinfo="skip",
            name="Confidence Band",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=labels,
            y=ys,
            mode="lines+markers+text",
            line=dict(color="#00E5FF", width=3),
            marker=dict(size=8, color=zone_report.risk_color, line=dict(color="#FFFFFF", width=1)),
            text=[f"{v:.0f}" for v in ys],
            textposition="top center",
            name="Predicted Risk",
        )
    )
    fig.add_hline(y=80, line_dash="dash", line_color="#EF4444", annotation_text="Critical (80)", annotation_font=dict(color="#EF4444", size=10))
    fig.add_hline(y=60, line_dash="dot", line_color="#F97316", annotation_text="Warning (60)", annotation_font=dict(color="#F97316", size=10))
    layout = _base_layout(title=f"Predictive Risk Horizon — {zone_report.zone_id}: {zone_report.zone_name}", height=300)
    layout["yaxis"]["range"] = [0, 114]
    layout["margin"] = dict(l=48, r=24, t=46, b=58)
    fig.update_layout(**layout)
    return fig


def plot_risk_components_radar(zone_report: ZoneRiskReport) -> go.Figure:
    rename = {"Chaos / Counter-Flow": "Turbulence", "Inflow Surge": "Inflow", "ML Anomaly": "Anomaly"}
    cats = [rename.get(k, k) for k in zone_report.components.keys()]
    vals = list(zone_report.components.values())
    fig = go.Figure(
        go.Scatterpolar(
            r=vals + [vals[0]],
            theta=cats + [cats[0]],
            fill="toself",
            fillcolor="rgba(239, 68, 68, 0.18)" if zone_report.risk_score >= 70 else "rgba(0, 229, 255, 0.18)",
            line=dict(color=zone_report.risk_color, width=2),
            name=zone_report.zone_id,
        )
    )
    fig.update_layout(
        title=dict(text=f"Risk Factor Decomposition — {zone_report.zone_id}", font=dict(size=13, color="#E2E8F0"), y=0.96),
        height=300,
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#CBD5E1", size=10),
        margin=dict(l=64, r=64, t=50, b=36),
        polar=dict(
            bgcolor="rgba(11, 18, 33, 0.72)",
            radialaxis=dict(visible=True, range=[0, 100], gridcolor="rgba(148,163,184,0.22)", tickfont=dict(color="#94A3B8", size=9)),
            angularaxis=dict(gridcolor="rgba(148,163,184,0.22)", tickfont=dict(color="#CBD5E1", size=10)),
        ),
        showlegend=False,
    )
    return fig


def plot_live_timeline(history_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    if not history_df.empty:
        fig.add_trace(
            go.Scatter(
                x=history_df["elapsed_sec"],
                y=history_df["overall_risk"],
                name="Overall Risk",
                mode="lines",
                line=dict(color="#EF4444", width=2.5),
                fill="tozeroy",
                fillcolor="rgba(239,68,68,0.10)",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=history_df["elapsed_sec"],
                y=history_df["total_count"],
                name="Total Crowd",
                mode="lines",
                yaxis="y2",
                line=dict(color="#00E5FF", width=2, dash="dot"),
            )
        )
    layout = _base_layout(title="Real-Time Risk & Crowd Count Trajectory", height=300)
    layout["margin"] = dict(l=48, r=54, t=46, b=62)
    layout["xaxis"]["title"] = "Elapsed Time (s)"
    layout["yaxis"]["title"] = "Risk Score"
    layout["yaxis"]["range"] = [0, 105]
    layout["yaxis2"] = dict(
        title=dict(text="Crowd Count", font=dict(color="#00E5FF", size=11)),
        tickfont=dict(color="#00E5FF", size=10),
        overlaying="y",
        side="right",
        showgrid=False,
    )
    fig.update_layout(**layout)
    return fig


def plot_venue_routing_graph(
    venue: VenuePreset,
    zone_reports: dict[str, ZoneRiskReport],
    highlight_path: list[str] | None = None,
    closed_zones: set[str] | None = None,
) -> go.Figure:
    closed = closed_zones or set()
    highlight_edges = set()
    if highlight_path and len(highlight_path) >= 2:
        for a, b in zip(highlight_path[:-1], highlight_path[1:]):
            highlight_edges.add((a, b))
            highlight_edges.add((b, a))

    fig = go.Figure()
    pos = {}
    for z in venue.zones:
        cx, cy = z.center_norm()
        pos[z.zone_id] = (cx, 1.0 - cy)

    for e in venue.corridors:
        x0, y0 = pos[e.source]
        x1, y1 = pos[e.target]
        is_hl = (e.source, e.target) in highlight_edges
        is_closed = (e.source in closed) or (e.target in closed)
        if is_closed:
            col, width, dash = "#475569", 1.5, "dot"
        elif is_hl:
            col, width, dash = "#00E5FF", 4.5, "solid"
        elif e.is_emergency:
            col, width, dash = "#10B981", 2.2, "dash"
        else:
            col, width, dash = "rgba(148,163,184,0.45)", 2.0, "solid"
        fig.add_trace(
            go.Scatter(
                x=[x0, x1],
                y=[y0, y1],
                mode="lines",
                line=dict(color=col, width=width, dash=dash),
                hoverinfo="skip",
                showlegend=False,
            )
        )

    xs, ys, colors, texts, hovers = [], [], [], [], []
    for z in venue.zones:
        x, y = pos[z.zone_id]
        rep = zone_reports.get(z.zone_id)
        risk = rep.risk_score if rep else 0.0
        col = "#475569" if z.zone_id in closed else (rep.risk_color if rep else "#10B981")
        tag = "CLOSED" if z.zone_id in closed else ("EXIT" if z.is_exit else ("ENTRY" if z.is_entry else "ZONE"))
        xs.append(x)
        ys.append(y)
        colors.append(col)
        texts.append(f"<b>{z.zone_id}</b><br>{risk:.0f}")
        hovers.append(f"{z.zone_id}: {z.name}<br>Type: {tag}<br>Risk: {risk:.1f}/100<br>Count: {rep.count if rep else 0}")

    fig.add_trace(
        go.Scatter(
            x=xs,
            y=ys,
            mode="markers+text",
            marker=dict(size=44, color=colors, line=dict(color="#F8FAFC", width=2)),
            text=texts,
            textfont=dict(color="#070B14", size=11),
            hovertext=hovers,
            hoverinfo="text",
            showlegend=False,
        )
    )
    for z in venue.zones:
        x, y = pos[z.zone_id]
        y_off = 0.14 if y >= 0.5 else -0.14
        fig.add_annotation(
            x=x,
            y=y + y_off,
            text=f"{z.name} {'[EXIT]' if z.is_exit else ''}",
            showarrow=False,
            font=dict(size=10, color="#E2E8F0"),
            bgcolor="rgba(7,11,20,0.82)",
            borderpad=2,
        )

    layout = _base_layout(title="Risk-Weighted Safe Evacuation & Diversion Graph", height=340)
    layout["xaxis"] = dict(range=[-0.10, 1.10], visible=False)
    layout["yaxis"] = dict(range=[-0.10, 1.10], visible=False)
    fig.update_layout(**layout)
    return fig


def plot_whatif_comparison(comp: dict) -> go.Figure:
    base = comp["baseline"]
    mit = comp["mitigation"]
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=base["times"],
            y=base["peak_risks"],
            mode="lines",
            name="Baseline Scenario",
            line=dict(color="#EF4444", width=3),
            fill="tozeroy",
            fillcolor="rgba(239,68,68,0.08)",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=mit["times"],
            y=mit["peak_risks"],
            mode="lines",
            name="With Mitigation Plan",
            line=dict(color="#10B981", width=3),
            fill="tozeroy",
            fillcolor="rgba(16,185,129,0.10)",
        )
    )
    fig.add_hline(y=80, line_dash="dash", line_color="#EF4444", annotation_text="Critical Threshold (80)", annotation_font=dict(color="#EF4444", size=10))
    fig.add_hline(y=60, line_dash="dot", line_color="#F59E0B", annotation_text="Warning (60)", annotation_font=dict(color="#F59E0B", size=10))
    layout = _base_layout(title="What-If Comparison: Peak Zone Risk Over Virtual Time", height=340)
    layout["margin"] = dict(l=50, r=24, t=46, b=66)
    layout["xaxis"]["title"] = "Simulated Event Time (s)"
    layout["yaxis"]["title"] = "Peak Zone Risk (0–100)"
    layout["yaxis"]["range"] = [0, 106]
    fig.update_layout(**layout)
    return fig


def plot_historical_zones(zone_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    palette = ["#00E5FF", "#EF4444", "#10B981", "#F59E0B", "#8B5CF6", "#3B82F6"]
    if not zone_df.empty:
        for i, (zid, grp) in enumerate(zone_df.groupby("zone_id")):
            name = grp["zone_name"].iloc[0]
            fig.add_trace(
                go.Scatter(
                    x=grp["elapsed_sec"],
                    y=grp["risk_score"],
                    mode="lines",
                    name=f"{zid}: {name[:10]}",
                    line=dict(color=palette[i % len(palette)], width=2),
                )
            )
    fig.add_hline(y=80, line_dash="dash", line_color="#EF4444")
    layout = _base_layout(title="Historical Zone Risk Evolution", height=320)
    layout["margin"] = dict(l=48, r=24, t=46, b=78)
    layout["xaxis"]["title"] = "Session Time (s)"
    layout["yaxis"]["title"] = "Risk Score"
    layout["yaxis"]["range"] = [0, 105]
    fig.update_layout(**layout)
    return fig


def plot_inout_analytics(df: pd.DataFrame, x_col: str, title: str, show_curve: bool = False) -> go.Figure:
    fig = go.Figure()
    if not df.empty:
        fig.add_trace(
            go.Bar(
                x=df[x_col],
                y=df["entries"],
                name="Total IN (Entries)",
                marker_color="#10B981",
            )
        )
        fig.add_trace(
            go.Bar(
                x=df[x_col],
                y=df["exits"],
                name="Total OUT (Exits)",
                marker_color="#F97316",
            )
        )
        if show_curve and "occupancy_curve" in df.columns:
            fig.add_trace(
                go.Scatter(
                    x=df[x_col],
                    y=df["occupancy_curve"],
                    name="Net Crowd (IN − OUT)",
                    mode="lines+markers",
                    yaxis="y2",
                    line=dict(color="#00E5FF", width=2.5),
                    marker=dict(size=5, color="#00E5FF"),
                )
            )
    layout = _base_layout(title=title, height=320)
    layout["barmode"] = "group"
    layout["margin"] = dict(l=48, r=54 if show_curve else 24, t=46, b=70)
    layout["yaxis"]["title"] = "People Count"
    if show_curve:
        layout["yaxis2"] = dict(
            title=dict(text="Net Crowd", font=dict(color="#00E5FF", size=11)),
            tickfont=dict(color="#00E5FF", size=10),
            overlaying="y",
            side="right",
            showgrid=False,
        )
    fig.update_layout(**layout)
    return fig


def plot_location_occupancy_bars(locs_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    if not locs_df.empty:
        pcts = []
        colors = []
        labels = []
        texts = []
        for _, r in locs_df.iterrows():
            cap = max(1, int(r["max_capacity"]))
            cur = int(r["current_crowd"])
            pct = round((cur / float(cap)) * 100.0, 1)
            pcts.append(pct)
            colors.append("#EF4444" if pct >= 90 else ("#F97316" if pct >= 70 else ("#F59E0B" if pct >= 40 else "#10B981")))
            labels.append(str(r["name"])[:18])
            texts.append(f"{cur}/{cap} ({pct:.0f}%)")
        fig.add_trace(
            go.Bar(
                x=pcts,
                y=labels,
                orientation="h",
                marker=dict(color=colors, line=dict(color="rgba(255,255,255,0.2)", width=1)),
                text=texts,
                textposition="auto",
                hovertemplate="%{y}<br>Occupancy: %{x:.1f}%<extra></extra>",
            )
        )
    fig.add_vline(x=70, line_dash="dash", line_color="#F97316", annotation_text="High 70%", annotation_position="top left", annotation_font=dict(color="#F97316", size=10))
    fig.add_vline(x=90, line_dash="dash", line_color="#EF4444", annotation_text="Crit 90%", annotation_position="top right", annotation_font=dict(color="#EF4444", size=10))
    layout = _base_layout(title="Location Capacity & Occupancy (%)", height=300)
    layout["margin"] = dict(l=165, r=24, t=54, b=38)
    layout["xaxis"]["range"] = [0, 118]
    layout["xaxis"]["title"] = "Occupancy (%)"
    fig.update_layout(**layout)
    return fig


def plot_peak_hours_bars(hourly_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    if not hourly_df.empty:
        peak_val = int(hourly_df["entries"].max())
        colors = [
            "#EF4444" if (v == peak_val and peak_val > 0) else ("#00E5FF" if v >= peak_val * 0.72 else "#3B82F6")
            for v in hourly_df["entries"]
        ]
        fig.add_trace(
            go.Bar(
                x=hourly_df["hour_label"],
                y=hourly_df["entries"],
                marker_color=colors,
                name="Entries",
                hovertemplate="Hour %{x}<br>Entries: %{y}<extra></extra>",
            )
        )
    layout = _base_layout(title="Peak Crowd Hours Distribution (Entries / Hour)", height=280)
    layout["margin"] = dict(l=46, r=20, t=44, b=52)
    layout["yaxis"]["title"] = "Entries"
    layout["xaxis"]["tickangle"] = -35
    fig.update_layout(**layout)
    return fig


def plot_kaggle_model_comparison(mall_report: dict) -> go.Figure:
    fig = go.Figure()
    models = mall_report.get("models", {})
    best_name = mall_report.get("best_model", "")
    if models:
        label_map = {
            "raw_yolov8n": "Raw YOLOv8n",
            "ridge": "Ridge",
            "random_forest": "Random Forest",
            "gradient_boosting": "Gradient Boost",
        }
        names, maes, rmses, colors = [], [], [], []
        for k, v in models.items():
            names.append(label_map.get(k, k))
            t = v.get("test", {})
            maes.append(float(t.get("mae", 0.0)))
            rmses.append(float(t.get("rmse", 0.0)))
            colors.append("#00E5FF" if k == best_name else ("#F97316" if k == "raw_yolov8n" else "#3B82F6"))
        fig.add_trace(
            go.Bar(
                name="Test MAE (people)",
                x=names,
                y=maes,
                marker_color=colors,
                text=[f"{m:.2f}" for m in maes],
                textposition="auto",
            )
        )
        fig.add_trace(
            go.Bar(
                name="Test RMSE (people)",
                x=names,
                y=rmses,
                marker_color="#8B5CF6",
                opacity=0.65,
                text=[f"{r:.2f}" for r in rmses],
                textposition="auto",
            )
        )
    layout = _base_layout(title="Kaggle Mall Held-Out Test Error (Lower is Better)", height=300)
    layout["barmode"] = "group"
    layout["yaxis"]["title"] = "Count Error (people)"
    layout["margin"] = dict(l=52, r=20, t=48, b=58)
    layout["legend"] = dict(orientation="h", yanchor="top", y=-0.18, xanchor="center", x=0.5)
    fig.update_layout(**layout)
    return fig


def plot_kaggle_calibration_curve(curve_rows: list[dict], best_label: str = "Calibrated ML") -> go.Figure:
    fig = go.Figure()
    if curve_rows:
        frames = [r["frame"] for r in curve_rows]
        fig.add_trace(
            go.Scatter(
                x=frames,
                y=[r["ground_truth"] for r in curve_rows],
                mode="lines",
                name="Ground Truth",
                line=dict(color="#10B981", width=2.4),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=frames,
                y=[r["raw_yolo"] for r in curve_rows],
                mode="lines",
                name="Raw YOLOv8n",
                line=dict(color="#F97316", width=1.8, dash="dot"),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=frames,
                y=[r["calibrated"] for r in curve_rows],
                mode="lines",
                name=best_label,
                line=dict(color="#00E5FF", width=2.2),
            )
        )
    layout = _base_layout(title="Held-Out Mall CCTV Frames (1701–2000): Count Tracking", height=300)
    layout["xaxis"]["title"] = "Video Frame #"
    layout["yaxis"]["title"] = "People Count"
    layout["margin"] = dict(l=52, r=20, t=48, b=60)
    layout["legend"] = dict(orientation="h", yanchor="top", y=-0.22, xanchor="center", x=0.5)
    fig.update_layout(**layout)
    return fig


def plot_predictive_horizons(pred_report) -> go.Figure:
    """Plot Actual crowd count vs +5, +10, +15, +30 min predicted count with confidence band."""
    fig = go.Figure()
    labels = ["NOW (Actual)"] + [f"+{h.horizon_min}m" for h in pred_report.horizons]
    x_pos = [0] + [h.horizon_min for h in pred_report.horizons]
    y_mid = [float(pred_report.current_crowd)] + [float(h.predicted_crowd) for h in pred_report.horizons]
    y_up = [float(pred_report.current_crowd)] + [float(h.upper_crowd) for h in pred_report.horizons]
    y_lo = [float(pred_report.current_crowd)] + [float(h.lower_crowd) for h in pred_report.horizons]

    # Confidence band
    fig.add_trace(
        go.Scatter(
            x=x_pos + x_pos[::-1],
            y=y_up + y_lo[::-1],
            fill="toself",
            fillcolor="rgba(0, 229, 255, 0.14)",
            line=dict(color="rgba(0,0,0,0)"),
            hoverinfo="skip",
            name="Prediction Confidence Band",
        )
    )
    # Predicted trajectory (dashed)
    fig.add_trace(
        go.Scatter(
            x=x_pos,
            y=y_mid,
            mode="lines+markers+text",
            line=dict(color="#00E5FF", width=2.6, dash="dash"),
            marker=dict(size=9, color=["#10B981"] + [h.predicted_color for h in pred_report.horizons]),
            text=[f"{int(round(pred_report.current_crowd))}"] + [f"{h.predicted_crowd:.0f}" for h in pred_report.horizons],
            textposition="top center",
            name="Predicted Crowd (Forecast)",
        )
    )
    # Actual anchor marker
    fig.add_trace(
        go.Scatter(
            x=[0],
            y=[float(pred_report.current_crowd)],
            mode="markers",
            marker=dict(size=13, color="#10B981", line=dict(color="#FFFFFF", width=2)),
            name="Actual Count (Current)",
        )
    )
    # Capacity reference line
    fig.add_hline(
        y=pred_report.max_capacity * 0.85,
        line_dash="dot",
        line_color="#F97316",
        annotation_text=f"Overcrowd Warning (85% = {int(pred_report.max_capacity * 0.85)})",
        annotation_position="top right",
        annotation_font=dict(color="#F97316", size=10),
    )
    layout = _base_layout(
        title=f"Actual vs. Predicted Crowd Count (+5 to +30 min) — {pred_report.data_mode.replace('_', ' ')}",
        height=320,
    )
    layout["xaxis"]["tickmode"] = "array"
    layout["xaxis"]["tickvals"] = x_pos
    layout["xaxis"]["ticktext"] = labels
    layout["xaxis"]["title"] = "Horizon (Actual vs. Forecast)"
    layout["yaxis"]["title"] = "People Count"
    layout["margin"] = dict(l=52, r=24, t=48, b=66)
    layout["legend"] = dict(orientation="h", yanchor="top", y=-0.24, xanchor="center", x=0.5)
    fig.update_layout(**layout)
    return fig


def plot_recognition_top_participants(top_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    if not top_df.empty:
        fig.add_trace(
            go.Bar(
                x=top_df["detections"],
                y=[f"{r['full_name']} ({r['person_id']})" for _, r in top_df.iterrows()],
                orientation="h",
                marker_color="#10B981",
                text=[f"{int(r['detections'])} hits" for _, r in top_df.iterrows()],
                textposition="auto",
                hovertemplate="%{y}<br>Detections: %{x}<extra></extra>",
            )
        )
    layout = _base_layout(title="Most Frequently Detected Registered Participants", height=300)
    layout["margin"] = dict(l=185, r=24, t=46, b=40)
    layout["xaxis"]["title"] = "Recognition Events"
    layout["yaxis"]["autorange"] = "reversed"
    fig.update_layout(**layout)
    return fig


def plot_recognition_daily_stats(daily_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    if not daily_df.empty:
        fig.add_trace(
            go.Bar(
                name="Recognized",
                x=daily_df["date_bucket"],
                y=daily_df["recognized"],
                marker_color="#10B981",
            )
        )
        fig.add_trace(
            go.Bar(
                name="Unknown",
                x=daily_df["date_bucket"],
                y=daily_df["unknown"],
                marker_color="#FACC15",
            )
        )
    layout = _base_layout(title="Daily Recognition Statistics (Recognized vs. Unknown)", height=300)
    layout["barmode"] = "stack"
    layout["xaxis"]["title"] = "Date (UTC)"
    layout["yaxis"]["title"] = "Detections"
    layout["margin"] = dict(l=48, r=20, t=46, b=58)
    layout["legend"] = dict(orientation="h", yanchor="top", y=-0.20, xanchor="center", x=0.5)
    fig.update_layout(**layout)
    return fig


def plot_identity_robustness_bars(perturbations: dict[str, dict]) -> go.Figure:
    fig = go.Figure()
    if perturbations:
        labels = [k.replace("_", " ").title() for k in perturbations.keys()]
        tar_vals = [float(v.get("tar_at_thresh_pct", 0.0)) for v in perturbations.values()]
        mean_sim = [round(float(v.get("mean_cosine_sim", 0.0)) * 100.0, 1) for v in perturbations.values()]
        fig.add_trace(
            go.Bar(
                name="TAR @ Threshold (%)",
                x=labels,
                y=tar_vals,
                marker_color="#10B981",
                text=[f"{v:.0f}%" for v in tar_vals],
                textposition="auto",
            )
        )
        fig.add_trace(
            go.Bar(
                name="Mean Cosine Sim (%)",
                x=labels,
                y=mean_sim,
                marker_color="#00E5FF",
                text=[f"{v:.0f}%" for v in mean_sim],
                textposition="auto",
            )
        )
    layout = _base_layout(title="CCTV Perturbation Robustness (15 Identities × 8 Conditions)", height=290)
    layout["barmode"] = "group"
    layout["yaxis"]["range"] = [0, 112]
    layout["yaxis"]["title"] = "Percentage (%)"
    layout["margin"] = dict(l=48, r=20, t=46, b=76)
    layout["xaxis"]["tickangle"] = -20
    layout["legend"] = dict(orientation="h", yanchor="top", y=-0.30, xanchor="center", x=0.5)
    fig.update_layout(**layout)
    return fig


def plot_ml_actual_vs_predicted(curve_rows: list[dict], model_name: str = "ML Model") -> go.Figure:
    fig = go.Figure()
    if curve_rows:
        df = pd.DataFrame(curve_rows)
        fig.add_trace(
            go.Scatter(
                x=df["step"],
                y=df["actual"],
                mode="lines+markers",
                name="Actual Occupancy",
                line=dict(color="#10B981", width=2.2),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=df["step"],
                y=df["predicted"],
                mode="lines+markers",
                name=f"Predicted ({model_name})",
                line=dict(color="#00E5FF", width=2.2, dash="dash"),
            )
        )
    layout = _base_layout(title=f"Chronological Test Validation — Actual vs. Predicted ({model_name})", height=290)
    layout["xaxis"]["title"] = "Held-Out Test Hour Index"
    layout["yaxis"]["title"] = "Crowd Count"
    layout["margin"] = dict(l=48, r=20, t=46, b=58)
    fig.update_layout(**layout)
    return fig


def plot_macro_evac_curve(sim_res: dict) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=sim_res["curve_min"],
            y=sim_res["remaining_baseline"],
            mode="lines+markers",
            name="Baseline (No Action)",
            line=dict(color="#EF4444", width=2.6),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=sim_res["curve_min"],
            y=sim_res["remaining_combined"],
            mode="lines+markers",
            name="Full Combined Response",
            line=dict(color="#10B981", width=2.6, dash="dash"),
        )
    )
    layout = _base_layout(title=f"Large-Scale Evacuation Curve ({sim_res['crowd_size']:,} People — SIMULATED)", height=290)
    layout["xaxis"]["title"] = "Elapsed Evacuation Time (minutes)"
    layout["yaxis"]["title"] = "People Remaining Inside"
    layout["margin"] = dict(l=54, r=20, t=46, b=58)
    fig.update_layout(**layout)
    return fig


def plot_macro_density_heatmap(grid: np.ndarray, title: str) -> go.Figure:
    fig = go.Figure(
        data=go.Heatmap(
            z=np.flipud(grid),
            colorscale=[
                [0.0, "#10B981"],
                [0.32, "#FACC15"],
                [0.60, "#F97316"],
                [1.0, "#EF4444"],
            ],
            zmin=0.0,
            zmax=5.0,
            colorbar=dict(title=dict(text="p/m²", font=dict(color="#CBD5E1", size=10)), tickfont=dict(color="#94A3B8", size=9), len=0.85),
        )
    )
    layout = _base_layout(title=title, height=265)
    layout["margin"] = dict(l=16, r=16, t=42, b=16)
    layout["xaxis"]["showticklabels"] = False
    layout["yaxis"]["showticklabels"] = False
    fig.update_layout(**layout)
    return fig




