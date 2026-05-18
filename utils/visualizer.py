"""
visualizer.py — Chart & Graph Building Utilities
=================================================
All Plotly and Matplotlib chart builders used across the Streamlit pages.
"""

import plotly.graph_objects as go
import plotly.express       as px
import pandas               as pd
import numpy                as np


# ── Color Palette ─────────────────────────────────────────────
CLEAN_COLOR      = "#22c55e"   # green
SUSPICIOUS_COLOR = "#ef4444"   # red
MEDIUM_COLOR     = "#f59e0b"   # amber
ACCENT_COLOR     = "#6366f1"   # indigo
BG_COLOR         = "#0f172a"   # dark slate
CARD_BG          = "#1e293b"


def plot_suspicion_gauge(score: float, candidate_name: str) -> go.Figure:
    """
    Render a gauge / speedometer for the suspicion score.

    Args:
        score          : Float 0.0–1.0
        candidate_name : Name for the title

    Returns:
        Plotly Figure
    """
    pct   = score * 100
    color = SUSPICIOUS_COLOR if pct >= 60 else (MEDIUM_COLOR if pct >= 30 else CLEAN_COLOR)

    fig = go.Figure(go.Indicator(
        mode  = "gauge+number+delta",
        value = pct,
        delta = {"reference": 50, "increasing": {"color": SUSPICIOUS_COLOR}},
        title = {"text": f"Suspicion Score<br><span style='font-size:0.8em'>{candidate_name}</span>",
                 "font": {"color": "white"}},
        number= {"suffix": "%", "font": {"size": 40, "color": "white"}},
        gauge = {
            "axis"      : {"range": [0, 100], "tickcolor": "white"},
            "bar"       : {"color": color},
            "bgcolor"   : CARD_BG,
            "bordercolor": "gray",
            "steps"     : [
                {"range": [0,  30], "color": "#14532d"},
                {"range": [30, 60], "color": "#713f12"},
                {"range": [60, 100],"color": "#7f1d1d"},
            ],
            "threshold" : {
                "line" : {"color": "white", "width": 3},
                "thickness": 0.8,
                "value": 60,
            },
        },
    ))
    fig.update_layout(
        paper_bgcolor=BG_COLOR,
        font_color="white",
        height=280,
        margin=dict(t=60, b=10, l=30, r=30),
    )
    return fig


def plot_wpm_timeline(wpm_timeline: list[dict], bursts: list[dict]) -> go.Figure:
    """
    Line chart of WPM over time with burst markers overlaid.

    Args:
        wpm_timeline : List of {'time': float, 'wpm': float}
        bursts       : Burst event list from sliding_window

    Returns:
        Plotly Figure
    """
    times = [p["time"] / 60 for p in wpm_timeline]   # convert to minutes
    wpms  = [p["wpm"]       for p in wpm_timeline]

    fig = go.Figure()

    # Main WPM line
    fig.add_trace(go.Scatter(
        x=times, y=wpms,
        mode="lines",
        name="WPM",
        line=dict(color=ACCENT_COLOR, width=2),
        fill="tozeroy",
        fillcolor="rgba(99,102,241,0.15)",
    ))

    # Threshold line
    fig.add_hline(y=120, line_dash="dash", line_color=SUSPICIOUS_COLOR,
                  annotation_text="Burst Threshold", annotation_font_color=SUSPICIOUS_COLOR)

    # Burst markers
    if bursts:
        bx = [b["timestamp"] / 60 for b in bursts]
        by = [b["cps"] * 12       for b in bursts]   # scale to WPM space
        fig.add_trace(go.Scatter(
            x=bx, y=by,
            mode="markers",
            name="Burst",
            marker=dict(color=SUSPICIOUS_COLOR, size=12, symbol="x"),
        ))

    fig.update_layout(
        title="Typing Speed (WPM) Over Time",
        xaxis_title="Time (minutes)",
        yaxis_title="WPM",
        paper_bgcolor=BG_COLOR,
        plot_bgcolor=CARD_BG,
        font_color="white",
        height=300,
        margin=dict(t=50, b=40, l=50, r=20),
        legend=dict(bgcolor=CARD_BG, bordercolor="gray", borderwidth=1),
    )
    return fig


def plot_tab_events(tab_events: list[dict], duration_minutes: float = 60.0) -> go.Figure:
    """
    Timeline bar chart of tab-switch durations.

    Args:
        tab_events       : List of tab switch event dicts
        duration_minutes : Total interview duration

    Returns:
        Plotly Figure
    """
    if not tab_events:
        fig = go.Figure()
        fig.add_annotation(text="No tab-switch events detected",
                           xref="paper", yref="paper", x=0.5, y=0.5,
                           showarrow=False, font=dict(color="gray", size=16))
        fig.update_layout(paper_bgcolor=BG_COLOR, plot_bgcolor=CARD_BG,
                          font_color="white", height=200)
        return fig

    times     = [e["timestamp"] / 60 for e in tab_events]
    durations = [e.get("duration", 10) / 60 for e in tab_events]

    fig = go.Figure(go.Bar(
        x=times,
        y=durations,
        width=[0.5] * len(times),
        marker_color=SUSPICIOUS_COLOR,
        name="Tab Away (min)",
        text=[f"{d*60:.0f}s" for d in durations],
        textposition="outside",
    ))

    fig.update_layout(
        title="Tab-Switch Events (time spent on other tab)",
        xaxis_title="Interview Time (minutes)",
        yaxis_title="Duration Away (minutes)",
        xaxis=dict(range=[0, duration_minutes]),
        paper_bgcolor=BG_COLOR,
        plot_bgcolor=CARD_BG,
        font_color="white",
        height=260,
        margin=dict(t=50, b=40, l=50, r=20),
    )
    return fig


def plot_suspicion_leaderboard(candidates: list[dict]) -> go.Figure:
    """
    Horizontal bar chart ranking all candidates by suspicion score.

    Args:
        candidates : List of candidate dicts with 'name' and 'score_result'

    Returns:
        Plotly Figure
    """
    sorted_cands = sorted(candidates,
                           key=lambda c: c["score_result"]["score"],
                           reverse=True)

    names   = [c["name"]                              for c in sorted_cands]
    scores  = [c["score_result"]["score"] * 100       for c in sorted_cands]
    colors  = [SUSPICIOUS_COLOR if s >= 60 else (MEDIUM_COLOR if s >= 30 else CLEAN_COLOR)
               for s in scores]

    fig = go.Figure(go.Bar(
        x=scores,
        y=names,
        orientation="h",
        marker_color=colors,
        text=[f"{s:.1f}%" for s in scores],
        textposition="auto",
    ))

    fig.update_layout(
        title="Candidate Suspicion Leaderboard",
        xaxis_title="Suspicion Score (%)",
        xaxis=dict(range=[0, 100]),
        paper_bgcolor=BG_COLOR,
        plot_bgcolor=CARD_BG,
        font_color="white",
        height=max(300, len(candidates) * 28),
        margin=dict(t=50, b=40, l=150, r=40),
    )
    return fig


def plot_signal_radar(signals: dict[str, float], candidate_name: str) -> go.Figure:
    """
    Radar / spider chart of individual signal contributions.

    Args:
        signals        : Dict of signal_name → float (0–1)
        candidate_name : For the chart title

    Returns:
        Plotly Figure
    """
    labels = list(signals.keys())
    values = list(signals.values())
    values_pct = [v * 100 for v in values]

    fig = go.Figure(go.Scatterpolar(
        r=values_pct + [values_pct[0]],
        theta=labels + [labels[0]],
        fill="toself",
        fillcolor="rgba(239,68,68,0.25)",
        line=dict(color=SUSPICIOUS_COLOR, width=2),
        name=candidate_name,
    ))

    fig.update_layout(
        polar=dict(
            bgcolor=CARD_BG,
            radialaxis=dict(
                visible=True, range=[0, 100],
                tickcolor="white", gridcolor="gray",
            ),
            angularaxis=dict(tickcolor="white", gridcolor="gray"),
        ),
        title=f"Signal Profile — {candidate_name}",
        paper_bgcolor=BG_COLOR,
        font_color="white",
        height=360,
        margin=dict(t=60, b=20),
        showlegend=False,
    )
    return fig


def plot_similarity_heatmap(sim_matrix: list[list[float]],
                             names: list[str]) -> go.Figure:
    """
    Heatmap of pairwise code similarity between candidates.

    Args:
        sim_matrix : n × n similarity scores
        names      : Candidate names

    Returns:
        Plotly Figure
    """
    z = np.array(sim_matrix)

    fig = go.Figure(go.Heatmap(
        z=z,
        x=names,
        y=names,
        colorscale="RdYlGn_r",
        zmin=0, zmax=1,
        text=[[f"{v:.2f}" for v in row] for row in z],
        texttemplate="%{text}",
        colorbar=dict(title="Similarity", tickcolor="white"),
    ))

    fig.update_layout(
        title="Code Similarity Matrix (LCS-based)",
        paper_bgcolor=BG_COLOR,
        plot_bgcolor=CARD_BG,
        font_color="white",
        height=500,
        margin=dict(t=50, b=120, l=120, r=20),
        xaxis=dict(tickangle=-45),
    )
    return fig


def plot_cluster_network(clusters: list[dict],
                          candidates: list[dict]) -> go.Figure:
    """
    Scatter plot representing candidate clusters (simple 2D layout).
    Nodes coloured by cluster; size proportional to suspicion score.

    Args:
        clusters   : Cluster info list
        candidates : Full candidate list

    Returns:
        Plotly Figure
    """
    import math

    # Assign each candidate a (x, y) position based on cluster
    positions  = {}
    color_map  = {}
    palette    = px.colors.qualitative.Vivid

    for ci, cluster in enumerate(clusters):
        n     = len(cluster["member_ids"])
        color = palette[ci % len(palette)]
        for rank_in_cluster, mid in enumerate(cluster["member_ids"]):
            angle = 2 * math.pi * rank_in_cluster / max(n, 1)
            radius= 1.0 + ci * 3.5
            positions[mid] = (radius * math.cos(angle),
                              radius * math.sin(angle))
            color_map[mid] = color

    cand_map = {c["index"]: c for c in candidates}

    xs, ys, sizes, colors, texts = [], [], [], [], []
    for idx, (x, y) in positions.items():
        c     = cand_map.get(idx)
        if not c:
            continue
        score = c.get("score_result", {}).get("score", 0)
        xs.append(x);  ys.append(y)
        sizes.append(10 + score * 40)
        colors.append(color_map[idx])
        texts.append(f"{c['name']}<br>{score*100:.0f}%")

    fig = go.Figure(go.Scatter(
        x=xs, y=ys,
        mode="markers+text",
        marker=dict(size=sizes, color=colors,
                    line=dict(width=1, color="white")),
        text=texts,
        textposition="top center",
        textfont=dict(size=10, color="white"),
    ))

    fig.update_layout(
        title="Candidate Similarity Clusters",
        paper_bgcolor=BG_COLOR,
        plot_bgcolor=CARD_BG,
        font_color="white",
        height=450,
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        margin=dict(t=50, b=20, l=20, r=20),
    )
    return fig


def plot_score_breakdown_bar(breakdown: list[dict]) -> go.Figure:
    """
    Stacked bar showing each signal's contribution to the final score.

    Args:
        breakdown : List of {signal, value, weight, contribution} dicts

    Returns:
        Plotly Figure
    """
    signals       = [b["signal"]       for b in breakdown]
    contributions = [b["contribution"] * 100 for b in breakdown]
    colors        = [SUSPICIOUS_COLOR if c > 15 else MEDIUM_COLOR if c > 8 else CLEAN_COLOR
                     for c in contributions]

    fig = go.Figure(go.Bar(
        x=signals,
        y=contributions,
        marker_color=colors,
        text=[f"{c:.1f}%" for c in contributions],
        textposition="outside",
    ))

    fig.update_layout(
        title="Score Breakdown by Signal",
        yaxis_title="Contribution (%)",
        paper_bgcolor=BG_COLOR,
        plot_bgcolor=CARD_BG,
        font_color="white",
        height=280,
        margin=dict(t=50, b=80, l=50, r=20),
        xaxis=dict(tickangle=-20),
    )
    return fig


def plot_keyword_bar(keyword_hits: dict) -> go.Figure:
    """
    Bar chart of suspicious keyword hit counts.

    Args:
        keyword_hits : {keyword: count} dict from Trie analysis

    Returns:
        Plotly Figure
    """
    if not keyword_hits:
        fig = go.Figure()
        fig.add_annotation(text="No suspicious keywords found",
                           xref="paper", yref="paper", x=0.5, y=0.5,
                           showarrow=False, font=dict(color="gray", size=16))
        fig.update_layout(paper_bgcolor=BG_COLOR, plot_bgcolor=CARD_BG,
                          font_color="white", height=200)
        return fig

    sorted_kw = sorted(keyword_hits.items(), key=lambda x: x[1], reverse=True)
    kws    = [k for k, _ in sorted_kw]
    counts = [v for _, v in sorted_kw]

    fig = go.Figure(go.Bar(
        x=kws, y=counts,
        marker_color=ACCENT_COLOR,
        text=counts,
        textposition="outside",
    ))

    fig.update_layout(
        title="Suspicious Keyword Frequency (Trie Detector)",
        xaxis_title="Keyword",
        yaxis_title="Occurrences",
        paper_bgcolor=BG_COLOR,
        plot_bgcolor=CARD_BG,
        font_color="white",
        height=280,
        margin=dict(t=50, b=80, l=50, r=20),
        xaxis=dict(tickangle=-30),
    )
    return fig