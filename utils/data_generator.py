"""
data_generator.py — Master Data Generation Orchestrator
=========================================================
Ties together all simulator modules and algorithm modules to build
the full dataset of 20 candidates with all signals computed.
Results are cached in data/sample_candidates.json.
"""

import json
import os
import sys

# Make sure project root is on path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from simulator.candidate_simulator import generate_candidates
from simulator.typing_simulator    import simulate_typing_log, simulate_code_submission
from simulator.event_generator     import generate_all_events, summarise_events

from algorithms.rabin_karp          import detect_copied_segments
from algorithms.sliding_window      import detect_typing_bursts, compute_wpm_timeline
from algorithms.dynamic_programming import lcs_similarity, pairwise_similarity_matrix
from algorithms.trie_detector       import analyse_code_keywords
from algorithms.greedy_score        import (greedy_suspicion_score,
                                             rank_candidates,
                                             compute_tab_switch_score)
from algorithms.graph_cluster       import full_cluster_pipeline

# ──────────────────────────────────────────────────────────────
# Reference solution bank (leaked answers that suspicious
# candidates may copy from)
# ──────────────────────────────────────────────────────────────
SOLUTION_BANK = [
    """def two_sum(nums, target):
    seen = {}
    for i, n in enumerate(nums):
        diff = target - n
        if diff in seen:
            return [seen[diff], i]
        seen[n] = i
    return []""",

    """def binary_search(arr, target):
    lo, hi = 0, len(arr) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        if arr[mid] == target:
            return mid
        elif arr[mid] < target:
            lo = mid + 1
        else:
            hi = mid - 1
    return -1""",

    """def merge_sort(arr):
    if len(arr) <= 1:
        return arr
    mid   = len(arr) // 2
    left  = merge_sort(arr[:mid])
    right = merge_sort(arr[mid:])
    return merge(left, right)

def merge(left, right):
    result = []
    i = j  = 0
    while i < len(left) and j < len(right):
        if left[i] < right[j]:
            result.append(left[i]); i += 1
        else:
            result.append(right[j]); j += 1
    return result + left[i:] + right[j:]""",

    """import heapq
def dijkstra(graph, src):
    dist = {node: float('inf') for node in graph}
    dist[src] = 0
    pq = [(0, src)]
    while pq:
        d, u = heapq.heappop(pq)
        for v, w in graph[u]:
            if dist[u] + w < dist[v]:
                dist[v] = dist[u] + w
                heapq.heappush(pq, (dist[v], v))
    return dist""",

    """def knapsack(weights, values, capacity):
    n  = len(weights)
    dp = [[0]*(capacity+1) for _ in range(n+1)]
    for i in range(1, n+1):
        for w in range(capacity+1):
            dp[i][w] = dp[i-1][w]
            if weights[i-1] <= w:
                dp[i][w] = max(dp[i][w], dp[i-1][w-weights[i-1]] + values[i-1])
    return dp[n][capacity]""",
]


DATA_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                          "data", "sample_candidates.json")


def generate_full_dataset(n_candidates: int = 20,
                           duration_minutes: float = 60.0,
                           force_regenerate: bool = False) -> dict:
    """
    Generate (or load from cache) the complete interview dataset.

    Pipeline:
        1. Generate candidate profiles
        2. For each candidate:
            a. Simulate typing log → Sliding Window burst detection
            b. Simulate code submission → Rabin-Karp copy detection
            c. Trie keyword analysis
            d. Generate tab/paste events
        3. Pairwise LCS similarity matrix
        4. Greedy suspicion score per candidate
        5. Graph clustering
        6. Save to JSON

    Args:
        n_candidates     : Number of fake candidates to create
        duration_minutes : Interview duration per candidate
        force_regenerate : If True, ignore cached file

    Returns:
        dict with 'candidates', 'clusters', 'similarity_matrix', 'graph_stats'
    """
    # ── Load from cache ──
    os.makedirs(os.path.dirname(DATA_PATH), exist_ok=True)
    if not force_regenerate and os.path.exists(DATA_PATH):
        with open(DATA_PATH, "r") as f:
            return json.load(f)

    print("[DataGenerator] Generating fresh dataset…")

    # ── Step 1: Candidate profiles ──
    candidates = generate_candidates(n_candidates)

    # ── Steps 2a-2d: Per-candidate simulation + algorithms ──
    codes = []
    for cand in candidates:
        # Typing log + burst detection
        keystroke_log    = simulate_typing_log(cand, duration_minutes)
        burst_result     = detect_typing_bursts(keystroke_log)
        wpm_timeline     = compute_wpm_timeline(keystroke_log)

        # Code submission + Rabin-Karp copy detection
        code             = simulate_code_submission(cand, SOLUTION_BANK)
        copy_result      = detect_copied_segments(code, SOLUTION_BANK, min_match_len=12)

        # Trie keyword analysis
        keyword_result   = analyse_code_keywords(code)

        # Tab / paste events
        events           = generate_all_events(cand, duration_minutes)
        event_summary    = summarise_events(events["tab_events"], events["paste_events"])
        tab_score        = compute_tab_switch_score(events["tab_events"], duration_minutes * 60)

        # Store all computed data into candidate dict
        cand["keystroke_log"]  = keystroke_log
        cand["wpm_timeline"]   = wpm_timeline
        cand["burst_result"]   = burst_result
        cand["code"]           = code
        cand["copy_result"]    = copy_result
        cand["keyword_result"] = keyword_result
        cand["tab_events"]     = events["tab_events"]
        cand["paste_events"]   = events["paste_events"]
        cand["event_summary"]  = event_summary
        cand["tab_score"]      = tab_score

        codes.append(code)

    # ── Step 3: Pairwise LCS similarity ──
    print("[DataGenerator] Computing pairwise similarity matrix…")
    # Use first 100 chars of each code for speed (O(100²) per pair)
    short_codes = [c[:200] for c in codes]
    sim_matrix  = pairwise_similarity_matrix(short_codes)

    # Attach similarity row to each candidate
    for i, cand in enumerate(candidates):
        cand["similarity_row"] = sim_matrix[i]
        # Average similarity to others (exclude self)
        others = [sim_matrix[i][j] for j in range(n_candidates) if j != i]
        cand["avg_similarity"] = round(sum(others) / max(len(others), 1), 4)

    # ── Step 4: Greedy suspicion score ──
    for cand in candidates:
        signals = {
            "copy_score"      : cand["copy_result"]["copy_score"],
            "burst_score"     : cand["burst_result"]["burst_score"],
            "keyword_score"   : cand["keyword_result"]["keyword_score"],
            "tab_switch_score": cand["tab_score"],
            "code_similarity" : cand["avg_similarity"],
        }
        cand["signals"]      = signals
        score_result         = greedy_suspicion_score(signals)
        cand["score_result"] = score_result

    # ── Step 4b: Global ranking ──
    ranked   = rank_candidates(candidates)
    # Copy rank back
    rank_map = {c["id"]: c["rank"] for c in ranked}
    for cand in candidates:
        cand["rank"] = rank_map[cand["id"]]

    # ── Step 5: Graph clustering ──
    names  = [c["name"]                         for c in candidates]
    scores = [c["score_result"]["score"]         for c in candidates]
    cluster_result = full_cluster_pipeline(sim_matrix, names, scores, threshold=0.55)

    # ── Assemble output ──
    dataset = {
        "candidates"       : candidates,
        "clusters"         : cluster_result["clusters"],
        "graph_stats"      : cluster_result["stats"],
        "similarity_matrix": sim_matrix,
    }

    # ── Save to JSON ──
    with open(DATA_PATH, "w") as f:
        json.dump(dataset, f, indent=2)
    print(f"[DataGenerator] Saved to {DATA_PATH}")

    return dataset


if __name__ == "__main__":
    ds = generate_full_dataset(force_regenerate=True)
    print(f"Generated {len(ds['candidates'])} candidates, "
          f"{len(ds['clusters'])} clusters.")