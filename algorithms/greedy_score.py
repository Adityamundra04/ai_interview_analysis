"""
greedy_score.py — Greedy Suspicion Score Calculator
=====================================================
Purpose : Combine multiple cheating signals (copy-paste, burst typing,
          tab-switches, keyword hits, code similarity) into a single
          suspicion score using a greedy weighted strategy.

          "Greedy" here means: we assign the highest weight to the most
          damning signal first, then add contributions from less severe
          signals — analogous to the greedy fractional knapsack approach
          (take the most valuable items first until the bag is full).

Time Complexity  : O(k log k)  where k = number of signal types (sort by weight)
Space Complexity : O(k)

Where used in project:
    - Candidate Analysis → Suspicion Score meter
    - Dashboard          → Leaderboard ranking
"""

from __future__ import annotations


# ──────────────────────────────────────────────────────────────
# Signal weights (must sum ≤ 1.0; greedy orders these)
# ──────────────────────────────────────────────────────────────
SIGNAL_WEIGHTS: dict[str, float] = {
    "copy_score"      : 0.35,   # Rabin-Karp copy detection (highest weight)
    "code_similarity" : 0.25,   # DP LCS similarity to other candidates
    "burst_score"     : 0.20,   # Sliding window typing burst
    "keyword_score"   : 0.10,   # Trie keyword frequency
    "tab_switch_score": 0.10,   # Tab switch frequency
}

# Thresholds for severity labelling
SEVERITY_LEVELS = [
    (0.80, "🔴 CRITICAL"),
    (0.60, "🟠 HIGH"),
    (0.40, "🟡 MEDIUM"),
    (0.20, "🟢 LOW"),
    (0.00, "⚪ CLEAN"),
]


def greedy_suspicion_score(signals: dict[str, float]) -> dict:
    """
    Compute a composite suspicion score using a greedy weighting strategy.

    Steps:
        1. Sort signals by weight (descending) — greedy choice: most impactful first.
        2. For each signal, add weight × signal_value to the total score.
        3. Cap the total at 1.0.
        4. Return score + severity label.

    Args:
        signals : dict mapping signal name → float value in [0, 1]
                  Expected keys (subset of SIGNAL_WEIGHTS):
                    'copy_score', 'burst_score', 'keyword_score',
                    'tab_switch_score', 'code_similarity'

    Returns:
        dict with:
            'score'       : float suspicion score in [0.0, 1.0]
            'percentage'  : int 0–100
            'severity'    : severity label string
            'breakdown'   : list of (signal, value, weight, contribution) tuples
            'dominant'    : name of the signal contributing most
    """
    # ── Step 1: Sort signals by weight descending ──
    sorted_signals = sorted(
        SIGNAL_WEIGHTS.items(),
        key=lambda item: item[1],
        reverse=True,   # Greedy: highest weight first
    )

    total_score = 0.0
    breakdown   = []
    dominant    = ("none", 0.0)

    # ── Step 2: Accumulate contributions ──
    for signal_name, weight in sorted_signals:
        value        = signals.get(signal_name, 0.0)
        value        = max(0.0, min(1.0, value))   # clamp to [0, 1]
        contribution = weight * value

        breakdown.append({
            "signal"      : signal_name,
            "value"       : round(value, 4),
            "weight"      : weight,
            "contribution": round(contribution, 4),
        })

        total_score += contribution

        if contribution > dominant[1]:
            dominant = (signal_name, contribution)

    # ── Step 3: Cap at 1.0 ──
    total_score = min(total_score, 1.0)

    # ── Step 4: Determine severity ──
    severity = "⚪ CLEAN"
    for threshold, label in SEVERITY_LEVELS:
        if total_score >= threshold:
            severity = label
            break

    return {
        "score"      : round(total_score, 4),
        "percentage" : int(total_score * 100),
        "severity"   : severity,
        "breakdown"  : breakdown,
        "dominant"   : dominant[0],
    }


def rank_candidates(candidates: list[dict]) -> list[dict]:
    """
    Rank all candidates by suspicion score (highest first).
    Uses a simple comparison sort — O(n log n).

    Each candidate dict must have a 'signals' key.

    Args:
        candidates : List of candidate dicts with 'name' and 'signals'

    Returns:
        Same list, sorted by suspicion score descending, with scores added.
    """
    scored = []
    for cand in candidates:
        result = greedy_suspicion_score(cand["signals"])
        scored.append({
            **cand,
            "suspicion_score": result["score"],
            "percentage"     : result["percentage"],
            "severity"       : result["severity"],
            "breakdown"      : result["breakdown"],
            "dominant_signal": result["dominant"],
        })

    # Sort greedy-style: always pick the most suspicious next
    scored.sort(key=lambda x: x["suspicion_score"], reverse=True)

    # Add rank
    for i, cand in enumerate(scored, start=1):
        cand["rank"] = i

    return scored


def compute_tab_switch_score(tab_events: list[dict],
                              interview_duration_sec: float = 3600.0) -> float:
    """
    Convert raw tab-switch events into a normalised score.

    Heuristic (greedy threshold): 
        0–2  switches → score 0.0
        3–5  switches → score 0.3
        6–10 switches → score 0.6
        11+  switches → score 1.0

    Args:
        tab_events           : List of {'timestamp': float, 'direction': str} events
        interview_duration_sec : Total interview time in seconds (for rate calc)

    Returns:
        Float score in [0.0, 1.0]
    """
    count = len(tab_events)
    rate  = count / max(interview_duration_sec / 60, 1)  # switches per minute

    if rate >= 0.3:     # >1 switch every ~3 minutes
        return 1.0
    elif rate >= 0.15:
        return 0.6
    elif rate >= 0.05:
        return 0.3
    else:
        return 0.0


# ──────────────────────────────────────────────────────────────
# Quick self-test
# ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    test_signals = {
        "copy_score"      : 0.8,
        "code_similarity" : 0.7,
        "burst_score"     : 0.5,
        "keyword_score"   : 0.6,
        "tab_switch_score": 0.4,
    }
    result = greedy_suspicion_score(test_signals)
    print("Score      :", result["score"])
    print("Percentage :", result["percentage"], "%")
    print("Severity   :", result["severity"])
    print("Dominant   :", result["dominant"])
    print("Breakdown  :")
    for b in result["breakdown"]:
        print(f"  {b['signal']:20s}  value={b['value']}  contrib={b['contribution']}")