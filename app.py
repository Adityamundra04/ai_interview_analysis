"""
app.py — AI Interview Cheating Pattern Detector
================================================
Main Streamlit application entry point.

Run with:
    streamlit run app.py

Pages:
    1. Dashboard
    2. Candidate Analysis
    3. Algorithm Visualizer
    4. Simulation Panel
    5. About Project
"""

import streamlit as st
import pandas as pd
import time
import random
import sys
import os

# ── Ensure project root is importable ─────────────────────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.data_generator import generate_full_dataset
from utils.visualizer     import (
    plot_suspicion_gauge,
    plot_wpm_timeline,
    plot_tab_events,
    plot_suspicion_leaderboard,
    plot_signal_radar,
    plot_similarity_heatmap,
    plot_cluster_network,
    plot_score_breakdown_bar,
    plot_keyword_bar,
)
from utils.helper import (
    severity_color,
    severity_badge,
    truncate_text,
    candidates_to_table_rows,
    get_suspicion_summary,
    format_duration,
)

from algorithms.rabin_karp          import rabin_karp_search, detect_copied_segments
from algorithms.sliding_window      import detect_typing_bursts, compute_wpm_timeline
from algorithms.dynamic_programming import lcs_similarity, lcs_reconstruct
from algorithms.trie_detector       import Trie, analyse_code_keywords
from algorithms.greedy_score        import greedy_suspicion_score, SIGNAL_WEIGHTS
from algorithms.graph_cluster       import build_similarity_graph, bfs_connected_components

# ──────────────────────────────────────────────────────────────
# Page config
# ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Interview Cheating Detector",
    page_icon="🕵️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────────────────────────
# Custom CSS — dark theme with accent colours
# ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
  /* ── Global ── */
  html, body, [class*="css"] {
    font-family: 'IBM Plex Mono', 'Courier New', monospace;
    background-color: #0f172a;
    color: #e2e8f0;
  }

  /* ── Sidebar ── */
  [data-testid="stSidebar"] {
    background-color: #1e293b;
    border-right: 1px solid #334155;
  }
  [data-testid="stSidebar"] * {
    color: #e2e8f0 !important;
  }

  /* ── Metric cards ── */
  [data-testid="metric-container"] {
    background-color: #1e293b;
    border: 1px solid #334155;
    border-radius: 12px;
    padding: 16px;
  }
  [data-testid="stMetricValue"] {
    font-size: 2rem !important;
    font-weight: 700 !important;
  }

  /* ── Section headers ── */
  h1, h2, h3 {
    color: #f8fafc !important;
    letter-spacing: -0.5px;
  }

  /* ── Alert boxes ── */
  .alert-red {
    background: rgba(239,68,68,0.12);
    border-left: 4px solid #ef4444;
    padding: 12px 16px;
    border-radius: 6px;
    margin: 8px 0;
    color: #fca5a5;
    font-size: 0.9rem;
  }
  .alert-amber {
    background: rgba(245,158,11,0.12);
    border-left: 4px solid #f59e0b;
    padding: 12px 16px;
    border-radius: 6px;
    margin: 8px 0;
    color: #fde68a;
    font-size: 0.9rem;
  }
  .alert-green {
    background: rgba(34,197,94,0.12);
    border-left: 4px solid #22c55e;
    padding: 12px 16px;
    border-radius: 6px;
    margin: 8px 0;
    color: #86efac;
    font-size: 0.9rem;
  }

  /* ── Code block ── */
  .code-block {
    background: #0f172a;
    border: 1px solid #334155;
    border-radius: 8px;
    padding: 14px;
    font-family: monospace;
    font-size: 0.82rem;
    white-space: pre-wrap;
    overflow-x: auto;
    color: #94a3b8;
  }

  /* ── Card ── */
  .card {
    background: #1e293b;
    border: 1px solid #334155;
    border-radius: 12px;
    padding: 20px;
    margin-bottom: 16px;
  }

  /* ── Tag pill ── */
  .tag {
    display: inline-block;
    background: #334155;
    color: #94a3b8;
    border-radius: 999px;
    padding: 2px 10px;
    font-size: 0.78rem;
    margin: 2px;
  }

  /* ── Sidebar nav link style ── */
  .nav-item {
    padding: 6px 12px;
    border-radius: 8px;
    cursor: pointer;
    transition: background 0.15s;
  }

  /* ── Table ── */
  .dataframe { background: #1e293b !important; }

  /* ── Divider ── */
  hr { border-color: #334155; }

  /* ── Streamlit button ── */
  .stButton > button {
    background-color: #6366f1;
    color: white;
    border: none;
    border-radius: 8px;
    font-weight: 600;
    letter-spacing: 0.3px;
    transition: background 0.2s;
  }
  .stButton > button:hover {
    background-color: #4f46e5;
  }

  /* ── Selectbox ── */
  .stSelectbox > div > div {
    background-color: #1e293b;
    border-color: #334155;
    color: #e2e8f0;
  }

  /* Main content padding */
  .main .block-container { padding-top: 1.5rem; }
</style>
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600;700&display=swap" rel="stylesheet">
""", unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────
# Load / cache dataset
# ──────────────────────────────────────────────────────────────
@st.cache_data(show_spinner="Generating candidate data…")
def load_dataset():
    return generate_full_dataset(n_candidates=20, duration_minutes=60)


dataset    = load_dataset()
candidates = dataset["candidates"]
clusters   = dataset["clusters"]
sim_matrix = dataset["similarity_matrix"]
graph_stats= dataset["graph_stats"]

# Helper maps
cand_by_name = {c["name"]: c for c in candidates}
cand_names   = [c["name"] for c in candidates]


# ──────────────────────────────────────────────────────────────
# Sidebar Navigation
# ──────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🕵️ Cheat Detector")
    st.markdown("**DAA Mini Project**")
    st.markdown("---")

    page = st.radio(
        "Navigate",
        options=[
            "📊 Dashboard",
            "🔍 Candidate Analysis",
            "🧠 Algorithm Visualizer",
            "🎬 Simulation Panel",
            "📖 About Project",
        ],
        label_visibility="collapsed",
    )

    st.markdown("---")

    # Quick stats in sidebar
    suspicious_count = sum(1 for c in candidates if c["is_suspicious"])
    clean_count      = len(candidates) - suspicious_count

    st.markdown("### 📈 Session Stats")
    st.metric("Total Candidates", len(candidates))
    st.metric("Suspicious 🚨",     suspicious_count)
    st.metric("Clean ✅",           clean_count)
    st.metric("Clusters Found",     len(clusters))

    st.markdown("---")

    if st.button("🔄 Regenerate Data"):
        st.cache_data.clear()
        st.rerun()

    st.markdown("---")
    st.caption("v1.0 · Pure Python + Streamlit\nNo ML · DAA-powered")


# ══════════════════════════════════════════════════════════════
# PAGE 1 — DASHBOARD
# ══════════════════════════════════════════════════════════════
if page == "📊 Dashboard":
    st.markdown("# 📊 Interview Monitoring Dashboard")
    st.markdown("Real-time overview of all candidate interview sessions")
    st.markdown("---")

    # ── Top KPI row ──
    col1, col2, col3, col4, col5 = st.columns(5)
    total      = len(candidates)
    critical   = sum(1 for c in candidates if c["score_result"]["score"] >= 0.80)
    high       = sum(1 for c in candidates if 0.60 <= c["score_result"]["score"] < 0.80)
    medium     = sum(1 for c in candidates if 0.40 <= c["score_result"]["score"] < 0.60)
    clean_cnt  = sum(1 for c in candidates if c["score_result"]["score"] < 0.40)
    avg_score  = sum(c["score_result"]["score"] for c in candidates) / total

    col1.metric("🎯 Total Candidates",  total)
    col2.metric("🔴 Critical",          critical,  delta=f"{critical/total*100:.0f}%")
    col3.metric("🟠 High",              high)
    col4.metric("🟡 Medium",            medium)
    col5.metric("⚪ Clean",             clean_cnt)

    st.markdown("---")

    # ── Active alerts ──
    critical_cands = [c for c in candidates if c["score_result"]["score"] >= 0.60]
    if critical_cands:
        st.markdown("### 🚨 Active Cheating Alerts")
        for c in sorted(critical_cands, key=lambda x: x["score_result"]["score"], reverse=True)[:5]:
            color_cls = "alert-red" if c["score_result"]["score"] >= 0.80 else "alert-amber"
            st.markdown(
                f'<div class="{color_cls}">'
                f'<strong>{c["name"]}</strong> ({c["college"]}) — '
                f'{get_suspicion_summary(c)}'
                f'</div>',
                unsafe_allow_html=True,
            )
    else:
        st.markdown('<div class="alert-green">✅ No critical alerts at this time.</div>',
                    unsafe_allow_html=True)

    st.markdown("---")

    # ── Leaderboard ──
    col_left, col_right = st.columns([3, 2])

    with col_left:
        st.markdown("### 🏆 Suspicion Leaderboard")
        st.plotly_chart(
            plot_suspicion_leaderboard(candidates),
            use_container_width=True,
        )

    with col_right:
        st.markdown("### 🗺️ Candidate Clusters")
        st.plotly_chart(
            plot_cluster_network(clusters, candidates),
            use_container_width=True,
        )

    st.markdown("---")

    # ── Similarity heatmap ──
    st.markdown("### 🔥 Code Similarity Heatmap (DP / LCS)")
    # Show only first 10 for readability
    n_show  = min(10, len(candidates))
    sub_sim = [row[:n_show] for row in sim_matrix[:n_show]]
    sub_names = cand_names[:n_show]
    st.plotly_chart(
        plot_similarity_heatmap(sub_sim, sub_names),
        use_container_width=True,
    )

    st.markdown("---")

    # ── Candidate summary table ──
    st.markdown("### 📋 All Candidates Summary")
    rows = candidates_to_table_rows(candidates)
    df   = pd.DataFrame(rows)
    st.dataframe(
        df,
        use_container_width=True,
        height=500,
        column_config={
            "Score %"  : st.column_config.ProgressColumn("Score %", min_value=0, max_value=100),
            "Severity" : st.column_config.TextColumn("Severity"),
            "Suspicious": st.column_config.TextColumn("Suspicious"),
        },
    )

    # ── Graph stats ──
    st.markdown("---")
    st.markdown("### 🕸️ Similarity Graph Statistics")
    g1, g2, g3, g4 = st.columns(4)
    g1.metric("Vertices (Candidates)", graph_stats["vertices"])
    g2.metric("Edges (Similar Pairs)", graph_stats["edges"])
    g3.metric("Graph Density",         f"{graph_stats['density']:.3f}")
    g4.metric("Max Connections",        graph_stats["max_deg"])


# ══════════════════════════════════════════════════════════════
# PAGE 2 — CANDIDATE ANALYSIS
# ══════════════════════════════════════════════════════════════
elif page == "🔍 Candidate Analysis":
    st.markdown("# 🔍 Deep Candidate Analysis")
    st.markdown("Select a candidate to inspect all signals")
    st.markdown("---")

    # ── Candidate selector ──
    selected_name = st.selectbox(
        "Choose a Candidate",
        options=sorted(cand_names, key=lambda n: cand_by_name[n]["score_result"]["score"], reverse=True),
        format_func=lambda n: (
            f"{'⚠️ ' if cand_by_name[n]['score_result']['score'] >= 0.60 else '✅ '}"
            f"{n}  —  {cand_by_name[n]['score_result']['percentage']}%"
        ),
    )
    cand = cand_by_name[selected_name]

    # ── Profile card ──
    col_info, col_gauge = st.columns([2, 2])

    with col_info:
        score_result = cand["score_result"]
        sev_color    = severity_color(score_result["score"])

        st.markdown(f"""
        <div class="card">
          <h3 style="margin-top:0">{cand['name']}</h3>
          <p>
            <span class="tag">🏫 {cand['college']}</span>
            <span class="tag">💻 {cand['language']}</span>
            <span class="tag">📅 {cand['experience_yrs']} yrs exp</span>
            <span class="tag">🆔 {cand['id']}</span>
          </p>
          <p>
            <strong>Suspicion Type:</strong>
            <span style="color:{sev_color}">{cand['suspicion_type'].replace('_',' ').title()}</span>
          </p>
          <p>
            <strong>Severity:</strong>
            <span style="color:{sev_color}; font-size:1.2rem">{score_result['severity']}</span>
          </p>
          <p>
            <strong>Dominant Signal:</strong>
            <code>{score_result['dominant']}</code>
          </p>
        </div>
        """, unsafe_allow_html=True)

        # Quick metrics
        ev   = cand["event_summary"]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Tab Switches",   ev["tab_switch_count"])
        m2.metric("Paste Events",   ev["paste_count"])
        m3.metric("Chars Pasted",   ev["total_pasted_chars"])
        m4.metric("Copy Score",     f"{cand['copy_result']['copy_score']*100:.0f}%")

    with col_gauge:
        st.plotly_chart(
            plot_suspicion_gauge(score_result["score"], cand["name"]),
            use_container_width=True,
        )
        st.plotly_chart(
            plot_signal_radar(cand["signals"], cand["name"]),
            use_container_width=True,
        )

    st.markdown("---")

    # ── Typing Activity ──
    st.markdown("### ⌨️ Typing Activity (Sliding Window Algorithm)")
    burst_result = cand["burst_result"]
    wpm_timeline = cand["wpm_timeline"]

    bc1, bc2, bc3 = st.columns(3)
    bc1.metric("Burst Events",  burst_result["burst_count"])
    bc2.metric("Max CPS",       burst_result["max_cps"])
    bc3.metric("Burst Score",   f"{burst_result['burst_score']*100:.1f}%")

    st.plotly_chart(
        plot_wpm_timeline(wpm_timeline, burst_result["bursts"]),
        use_container_width=True,
    )

    # ── Tab-Switch Events ──
    st.markdown("### 🔀 Tab-Switch Events")
    st.plotly_chart(
        plot_tab_events(cand["tab_events"]),
        use_container_width=True,
    )

    # ── Copy Detection ──
    st.markdown("### 📋 Copy-Paste Detection (Rabin-Karp)")
    copy_result = cand["copy_result"]

    cr1, cr2, cr3 = st.columns(3)
    cr1.metric("Matched Patterns", copy_result["num_matches"])
    cr2.metric("Copy Score",       f"{copy_result['copy_score']*100:.1f}%")
    cr3.metric("Paste Events",     ev["paste_count"])

    if copy_result["matched_patterns"]:
        st.markdown("**Detected copied snippets:**")
        for i, snippet in enumerate(copy_result["matched_patterns"][:5], 1):
            st.markdown(
                f'<div class="alert-red">Match #{i}: <code>{truncate_text(snippet, 120)}</code></div>',
                unsafe_allow_html=True,
            )
    else:
        st.markdown('<div class="alert-green">✅ No copy-paste patterns detected.</div>',
                    unsafe_allow_html=True)

    # ── Keyword Analysis (Trie) ──
    st.markdown("### 🌲 Suspicious Keyword Detection (Trie)")
    kw_result = cand["keyword_result"]

    kw1, kw2 = st.columns(2)
    kw1.metric("Total Keyword Hits",  kw_result["total_hits"])
    kw2.metric("Keyword Score",       f"{kw_result['keyword_score']*100:.0f}%")

    if kw_result["hits"]:
        st.plotly_chart(plot_keyword_bar(kw_result["hits"]), use_container_width=True)
    else:
        st.markdown('<div class="alert-green">✅ No suspicious keywords detected.</div>',
                    unsafe_allow_html=True)

    # ── Score Breakdown ──
    st.markdown("### 📊 Score Breakdown (Greedy Algorithm)")
    st.plotly_chart(
        plot_score_breakdown_bar(score_result["breakdown"]),
        use_container_width=True,
    )

    # ── Code Submission ──
    st.markdown("### 💻 Code Submission")
    code_str = cand["code"]
    st.markdown(f'<div class="code-block">{truncate_text(code_str, 600)}</div>',
                unsafe_allow_html=True)

    # ── Similar Candidates ──
    st.markdown("### 👥 Similar Candidates (LCS / DP)")
    sim_row = cand["similarity_row"]
    cand_idx = cand["index"]

    similar = sorted(
        [(candidates[j]["name"], sim_row[j]) for j in range(len(candidates)) if j != cand_idx],
        key=lambda x: x[1],
        reverse=True,
    )[:5]

    if similar:
        for sname, sscore in similar:
            bar_w = int(sscore * 100)
            color = "#ef4444" if sscore > 0.65 else "#f59e0b" if sscore > 0.45 else "#22c55e"
            st.markdown(f"""
            <div style="margin:4px 0">
              <span style="display:inline-block; width:180px">{sname}</span>
              <span style="display:inline-block; width:{bar_w}px; height:14px;
                           background:{color}; border-radius:3px; vertical-align:middle"></span>
              &nbsp;<code>{sscore*100:.1f}%</code>
            </div>
            """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
# PAGE 3 — ALGORITHM VISUALIZER
# ══════════════════════════════════════════════════════════════
elif page == "🧠 Algorithm Visualizer":
    st.markdown("# 🧠 Algorithm Visualizer")
    st.markdown("Step-through visualizations of each DAA algorithm")
    st.markdown("---")

    algo = st.selectbox("Select Algorithm", [
        "1. Rabin-Karp String Matching",
        "2. Sliding Window (Burst Detection)",
        "3. Dynamic Programming (LCS)",
        "4. Trie Keyword Detector",
        "5. Greedy Score Calculator",
        "6. Graph Clustering (BFS)",
    ])

    # ── RABIN-KARP ────────────────────────────────────────────
    if algo.startswith("1"):
        st.markdown("## 🔍 Rabin-Karp String Matching")
        st.markdown("""
        **Concept**: Uses a rolling hash to find pattern occurrences in text in O(n+m) time.
        Instead of comparing every window character-by-character, it computes a hash and only
        verifies on hash matches — eliminating most unnecessary comparisons.
        """)

        col_l, col_r = st.columns(2)
        with col_l:
            text_in    = st.text_area("Text (Candidate's Code)",
                                       value="def binary_search(arr, target): lo, hi = 0, len(arr) - 1",
                                       height=80)
        with col_r:
            pattern_in = st.text_input("Pattern (Leaked Snippet)", value="binary_search")

        if st.button("🔎 Run Rabin-Karp"):
            with st.spinner("Running…"):
                time.sleep(0.3)
                hits = rabin_karp_search(text_in, pattern_in)

            if hits:
                st.success(f"✅ Pattern found at positions: {hits}")
                # Highlight in text
                highlighted = text_in
                offset = 0
                for pos in hits:
                    adj = pos + offset
                    highlighted = (highlighted[:adj]
                                   + f"**[{highlighted[adj:adj+len(pattern_in)]}]**"
                                   + highlighted[adj+len(pattern_in):])
                    offset += 6
                st.markdown(f"**Highlighted text:** {highlighted}")
            else:
                st.warning("Pattern not found in text.")

        st.markdown("---")
        st.markdown("""
        | Metric | Value |
        |---|---|
        | **Time Complexity** | O(n + m) average |
        | **Worst Case** | O(n × m) on hash collision |
        | **Space Complexity** | O(1) extra |
        | **Hash function** | Polynomial rolling hash mod PRIME=101 |
        """)

    # ── SLIDING WINDOW ────────────────────────────────────────
    elif algo.startswith("2"):
        st.markdown("## 🪟 Sliding Window — Typing Burst Detection")
        st.markdown("""
        **Concept**: Maintains a fixed-width time window over the keystroke event stream.
        Computes characters-per-second inside the window in a single O(n) pass using two pointers.
        Windows exceeding the WPM threshold are flagged as "paste bursts".
        """)

        cand_choice = st.selectbox("Candidate", cand_names)
        cand_data   = cand_by_name[cand_choice]

        st.plotly_chart(
            plot_wpm_timeline(cand_data["wpm_timeline"], cand_data["burst_result"]["bursts"]),
            use_container_width=True,
        )

        bursts = cand_data["burst_result"]["bursts"]
        if bursts:
            st.markdown("**Detected Bursts:**")
            burst_df = pd.DataFrame(bursts)
            st.dataframe(burst_df, use_container_width=True)
        else:
            st.info("No suspicious bursts detected for this candidate.")

        st.markdown("---")
        st.markdown("""
        | Metric | Value |
        |---|---|
        | **Time Complexity** | O(n) single pass |
        | **Space Complexity** | O(w) where w = window size |
        | **Window size** | 5 seconds |
        | **Burst threshold** | 120 WPM (≈ 10 chars/sec) |
        """)

    # ── DP / LCS ──────────────────────────────────────────────
    elif algo.startswith("3"):
        st.markdown("## 📐 Dynamic Programming — LCS Code Similarity")
        st.markdown("""
        **Concept**: Builds an m×n DP table where dp[i][j] = length of LCS of
        s1[:i] and s2[:j]. Fills bottom-up. The final value dp[m][n] divided by
        max(m, n) gives the similarity score.
        """)

        col1, col2 = st.columns(2)
        with col1:
            s1 = st.text_area("Code A", value="def solve(arr):\n    arr.sort()\n    return arr[0]", height=100)
        with col2:
            s2 = st.text_area("Code B", value="def solve(arr):\n    arr.sort()\n    return arr[-1]", height=100)

        if st.button("⚙️ Compute LCS Similarity"):
            with st.spinner("Computing DP table…"):
                time.sleep(0.2)
                sim   = lcs_similarity(s1, s2)
                lcs_s = lcs_reconstruct(s1, s2)

            st.metric("LCS Similarity", f"{sim*100:.1f}%")
            verdict = "🔴 SUSPICIOUS — high similarity!" if sim > 0.65 else (
                      "🟡 MODERATE"                      if sim > 0.40 else
                      "🟢 NORMAL")
            st.markdown(f"**Verdict:** {verdict}")
            st.markdown("**Longest Common Subsequence:**")
            st.code(truncate_text(lcs_s, 300), language="python")

            # Show a snippet of the DP table
            if len(s1) <= 15 and len(s2) <= 15:
                st.markdown("**DP Table:**")
                import numpy as np
                m, n = len(s1), len(s2)
                dp = [[0]*(n+1) for _ in range(m+1)]
                for i in range(1,m+1):
                    for j in range(1,n+1):
                        if s1[i-1]==s2[j-1]: dp[i][j]=dp[i-1][j-1]+1
                        else: dp[i][j]=max(dp[i-1][j],dp[i][j-1])
                df = pd.DataFrame(dp,
                                   index=[""] + list(s1),
                                   columns=[""] + list(s2))
                st.dataframe(df, height=300)

        st.markdown("---")
        st.markdown("""
        | Metric | Value |
        |---|---|
        | **Time Complexity** | O(m × n) |
        | **Space Complexity** | O(m × n) |
        | **Similarity threshold** | > 0.65 flagged |
        | **Also available** | Edit Distance (Levenshtein) |
        """)

    # ── TRIE ─────────────────────────────────────────────────
    elif algo.startswith("4"):
        st.markdown("## 🌲 Trie — Suspicious Keyword Detector")
        st.markdown("""
        **Concept**: A Trie (prefix tree) stores all known suspicious keywords.
        For each position in the candidate's code, we attempt to follow the Trie.
        When we reach an end node, we record a keyword hit. All in O(T × L) time.
        """)

        code_in = st.text_area("Paste code to analyse", height=180,
                                value="""import heapq
from collections import defaultdict, deque
def dijkstra(graph, src):
    dist = defaultdict(lambda: float('inf'))
    pq = [(0, src)]
    heapq.heappush(pq, (0, src))
    while pq:
        d, u = heapq.heappop(pq)
""")

        if st.button("🔍 Scan with Trie"):
            result = analyse_code_keywords(code_in)
            kw1, kw2 = st.columns(2)
            kw1.metric("Total Hits",     result["total_hits"])
            kw2.metric("Keyword Score",  f"{result['keyword_score']*100:.0f}%")

            if result["hits"]:
                st.plotly_chart(plot_keyword_bar(result["hits"]), use_container_width=True)
                st.markdown("**All detected keywords:**")
                for kw, cnt in sorted(result["hits"].items(), key=lambda x: x[1], reverse=True):
                    st.markdown(f"- `{kw}` → **{cnt}** occurrence(s)")
            else:
                st.success("No suspicious keywords found.")

        st.markdown("---")
        st.markdown("""
        | Metric | Value |
        |---|---|
        | **Insert / Search** | O(L) where L = keyword length |
        | **Count in text** | O(T × L) where T = text length |
        | **Space** | O(A × N) where A = alphabet size |
        | **Keywords loaded** | 40+ suspicious identifiers |
        """)

    # ── GREEDY SCORE ──────────────────────────────────────────
    elif algo.startswith("5"):
        st.markdown("## ⚖️ Greedy Score Calculator")
        st.markdown("""
        **Concept**: Signals are sorted by weight (highest first — greedy choice).
        We multiply each signal's value by its weight and sum them.
        This mirrors the fractional knapsack: always pick the most valuable item first.
        """)

        st.markdown("### Adjust Signals Manually")
        col_s = st.columns(len(SIGNAL_WEIGHTS))
        custom_signals = {}
        for i, (sig, wt) in enumerate(SIGNAL_WEIGHTS.items()):
            custom_signals[sig] = col_s[i].slider(
                f"{sig}\n(weight={wt})",
                min_value=0.0, max_value=1.0,
                value=0.5, step=0.05,
            )

        result = greedy_suspicion_score(custom_signals)
        res1, res2, res3 = st.columns(3)
        res1.metric("Final Score",   f"{result['percentage']}%")
        res2.metric("Severity",      result["severity"])
        res3.metric("Dominant",      result["dominant"])

        st.plotly_chart(plot_score_breakdown_bar(result["breakdown"]),
                        use_container_width=True)

        st.markdown("**Greedy Order (sorted by weight descending):**")
        for b in result["breakdown"]:
            st.markdown(
                f"- **{b['signal']}** — weight `{b['weight']}` × value `{b['value']}` "
                f"= contribution `{b['contribution']:.4f}`"
            )

        st.markdown("---")
        st.markdown("""
        | Metric | Value |
        |---|---|
        | **Time Complexity** | O(k log k) — sort by weight |
        | **Space Complexity** | O(k) |
        | **k** | 5 signal types |
        """)

    # ── GRAPH CLUSTER ─────────────────────────────────────────
    elif algo.startswith("6"):
        st.markdown("## 🕸️ Graph Clustering (BFS Connected Components)")
        st.markdown("""
        **Concept**: Build an undirected graph where each candidate is a node.
        An edge connects two candidates if their LCS similarity exceeds the threshold.
        BFS from each unvisited node finds a connected component — a "cheating ring".
        """)

        threshold = st.slider("Similarity Threshold for Edge", 0.3, 0.95, 0.55, 0.05)

        n_show  = min(10, len(candidates))
        sub_sim = [row[:n_show] for row in sim_matrix[:n_show]]
        sub_names = cand_names[:n_show]

        graph  = build_similarity_graph(sub_sim, threshold)
        comps  = bfs_connected_components(graph)

        st.metric("Clusters Found", len(comps))

        # Draw adjacency list
        st.markdown("**Adjacency List (edges above threshold):**")
        for node, neighbours in graph.items():
            if neighbours:
                st.markdown(f"- `{sub_names[node]}` ↔ {[sub_names[n] for n in neighbours]}")

        st.markdown("**Connected Components (Cheating Rings):**")
        for ci, comp in enumerate(comps):
            members = [sub_names[i] for i in comp]
            ring    = len(comp) > 1
            icon    = "🔴" if ring else "🟢"
            st.markdown(
                f"{icon} **Cluster {ci+1}** ({len(comp)} member{'s' if len(comp)>1 else ''}): "
                + ", ".join(members)
            )

        st.markdown("---")
        st.markdown("""
        | Metric | Value |
        |---|---|
        | **Time Complexity** | O(V + E) BFS |
        | **Space Complexity** | O(V + E) adjacency list |
        | **V** | Candidate count |
        | **E** | Similar pairs above threshold |
        """)


# ══════════════════════════════════════════════════════════════
# PAGE 4 — SIMULATION PANEL
# ══════════════════════════════════════════════════════════════
elif page == "🎬 Simulation Panel":
    st.markdown("# 🎬 Live Interview Simulation")
    st.markdown("Simulate a real-time coding interview and watch events fire")
    st.markdown("---")

    # ── Config ──
    col_cfg1, col_cfg2, col_cfg3 = st.columns(3)
    with col_cfg1:
        sim_candidate = st.selectbox("Candidate to Simulate", cand_names)
    with col_cfg2:
        sim_speed = st.slider("Simulation Speed (events/sec)", 1, 20, 5)
    with col_cfg3:
        sim_duration = st.slider("Interview Duration (min)", 5, 30, 10)

    cand_sim = cand_by_name[sim_candidate]

    col_run, col_reset = st.columns([1, 5])
    run_sim   = col_run.button("▶ Run Simulation")

    if run_sim:
        st.markdown("---")
        st.markdown(f"### 🎥 Simulating: **{sim_candidate}**")

        log      = cand_sim["keystroke_log"][:80]   # cap for display speed
        tab_evts = cand_sim["tab_events"]
        paste_evts = cand_sim["paste_events"]

        event_feed   = st.empty()
        progress_bar = st.progress(0)
        wpm_chart    = st.empty()
        alert_box    = st.empty()

        timeline   = []
        all_events = []

        # Merge and sort all events
        for e in log:
            all_events.append({"t": e["timestamp"], "kind": "key",   "data": e})
        for e in tab_evts:
            all_events.append({"t": e["timestamp"], "kind": "tab",   "data": e})
        for e in paste_evts:
            all_events.append({"t": e["timestamp"], "kind": "paste", "data": e})

        all_events.sort(key=lambda x: x["t"])
        total_events = len(all_events)

        feed_lines = []

        for idx, ev in enumerate(all_events[:50]):
            kind = ev["kind"]
            t_m  = ev["t"] / 60

            if kind == "key":
                ch   = ev["data"]["char_count"]
                burst= ev["data"].get("type") == "burst"
                icon = "💥" if burst else "⌨️"
                line = f'<span style="color:{"#ef4444" if burst else "#94a3b8"}">' \
                       f'{icon} [{t_m:.1f}m] Typed {ch} chars{"  ← BURST DETECTED!" if burst else ""}</span>'
            elif kind == "tab":
                line = f'<span style="color:#f59e0b">🔀 [{t_m:.1f}m] Tab switch — away for {ev["data"]["duration"]:.0f}s</span>'
            else:
                line = f'<span style="color:#ef4444">📋 [{t_m:.1f}m] PASTE — {ev["data"]["char_count"]} chars from {ev["data"]["source_hint"]}</span>'

            feed_lines.append(line)
            if len(feed_lines) > 12:
                feed_lines.pop(0)

            event_feed.markdown(
                '<div class="code-block">' + "<br>".join(feed_lines) + "</div>",
                unsafe_allow_html=True,
            )
            progress_bar.progress((idx + 1) / max(total_events, 1))

            # Show growing WPM timeline
            if kind == "key":
                timeline.append({"time": ev["t"], "wpm": ev["data"]["char_count"] * 12})

            if len(timeline) > 3:
                # Reuse pre-computed timeline for chart
                sub_tl = cand_sim["wpm_timeline"][:max(1, int(ev["t"] / cand_sim["wpm_timeline"][-1]["time"] * len(cand_sim["wpm_timeline"])))]
                wpm_chart.plotly_chart(
                    plot_wpm_timeline(sub_tl, []),
                    use_container_width=True,
                )

            # Active alert
            if kind == "paste" and ev["data"]["char_count"] > 150:
                alert_box.markdown(
                    f'<div class="alert-red">🚨 ALERT: Large paste event ({ev["data"]["char_count"]} chars) '
                    f'from <strong>{ev["data"]["source_hint"]}</strong></div>',
                    unsafe_allow_html=True,
                )

            time.sleep(1.0 / sim_speed)

        # Final result
        st.markdown("---")
        st.markdown("### ✅ Simulation Complete — Final Analysis")
        final_score = cand_sim["score_result"]
        sf1, sf2, sf3 = st.columns(3)
        sf1.metric("Final Score",   f"{final_score['percentage']}%")
        sf2.metric("Severity",      final_score["severity"])
        sf3.metric("Dominant",      final_score["dominant"])

        st.plotly_chart(
            plot_suspicion_gauge(final_score["score"], sim_candidate),
            use_container_width=True,
        )

    else:
        # Show pre-run info
        st.markdown(f"""
        <div class="card">
          <h4>Candidate: {cand_sim['name']}</h4>
          <p>Suspicious: <strong>{'Yes ⚠️' if cand_sim['is_suspicious'] else 'No ✅'}</strong></p>
          <p>Type: <strong>{cand_sim['suspicion_type']}</strong></p>
          <p>Expected events: <strong>{len(cand_sim['keystroke_log'])} keystrokes,
             {len(cand_sim['tab_events'])} tab-switches,
             {len(cand_sim['paste_events'])} pastes</strong></p>
        </div>
        <p>Press <strong>▶ Run Simulation</strong> to start the live feed.</p>
        """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
# PAGE 5 — ABOUT PROJECT
# ══════════════════════════════════════════════════════════════
elif page == "📖 About Project":
    st.markdown("# 📖 About This Project")
    st.markdown("---")

    st.markdown("""
    ## 🎓 AI Interview Cheating Pattern Detector

    A **college-level DAA mini-project** that detects suspicious behavior in coding interviews
    using classical algorithms — no machine learning, no external APIs.

    ---

    ## 🧠 DAA Algorithms

    | # | Algorithm | File | What it does | Complexity |
    |---|---|---|---|---|
    | 1 | **Rabin-Karp** | `rabin_karp.py` | Rolling-hash copy detection | O(n+m) avg |
    | 2 | **Sliding Window** | `sliding_window.py` | Typing burst detection | O(n) |
    | 3 | **DP / LCS** | `dynamic_programming.py` | Code similarity scoring | O(m×n) |
    | 4 | **Trie** | `trie_detector.py` | Keyword frequency tracking | O(L) |
    | 5 | **Greedy** | `greedy_score.py` | Weighted suspicion score | O(k log k) |
    | 6 | **Graph BFS** | `graph_cluster.py` | Cheating ring detection | O(V+E) |

    ---

    ## 🔄 Project Workflow

    ```
    ┌─────────────────────────────────────┐
    │         Data Generation Layer        │
    │  candidate_simulator + event_gen    │
    │  20 fake candidates, some suspicious│
    └────────────────┬────────────────────┘
                     │
                     ▼
    ┌─────────────────────────────────────┐
    │          Algorithm Layer             │
    │  Rabin-Karp  │  Sliding Window      │
    │  DP (LCS)   │  Trie                 │
    │  Greedy     │  Graph BFS            │
    └────────────────┬────────────────────┘
                     │
                     ▼
    ┌─────────────────────────────────────┐
    │          Scoring Layer               │
    │   Greedy Score → Suspicion %        │
    └────────────────┬────────────────────┘
                     │
                     ▼
    ┌─────────────────────────────────────┐
    │          Streamlit UI Layer          │
    │  Dashboard │ Analysis │ Visualizer  │
    └─────────────────────────────────────┘
    ```

    ---

    ## 📂 Project Structure

    ```
    AI_INTERVIEW_CHEATING_DETECTOR/
    ├── app.py                         Main Streamlit app
    ├── requirements.txt
    ├── README.md
    ├── algorithms/
    │   ├── rabin_karp.py              Rolling hash copy detection
    │   ├── sliding_window.py          Typing burst detection
    │   ├── dynamic_programming.py     LCS similarity
    │   ├── trie_detector.py           Keyword frequency tracking
    │   ├── greedy_score.py            Suspicion score
    │   └── graph_cluster.py           Candidate clustering
    ├── simulator/
    │   ├── candidate_simulator.py     Fake profiles
    │   ├── typing_simulator.py        Keystroke logs
    │   └── event_generator.py         Tab/paste events
    ├── utils/
    │   ├── data_generator.py          Orchestrates everything
    │   ├── visualizer.py              Plotly charts
    │   └── helper.py                  Utilities
    └── data/
        └── sample_candidates.json     Cached dataset
    ```

    ---

    ## 🚀 Running Instructions

    ```bash
    pip install -r requirements.txt
    streamlit run app.py
    ```

    ---

    ## 👨‍💻 Tech Stack

    - **Frontend** : Streamlit
    - **Backend**  : Pure Python 3.10+
    - **Charts**   : Plotly, Matplotlib, Pandas
    - **Data**     : Locally generated (no downloads)
    - **ML**       : ❌ None used — pure DAA
    """)

    st.markdown("---")
    st.markdown("""
    <div style="text-align:center; color:#475569; font-size:0.85rem">
        <p>🕵️ AI Interview Cheating Pattern Detector · v1.0<br>
        Built with ❤️ using pure Python + Streamlit · DAA Mini Project</p>
    </div>
    """, unsafe_allow_html=True)