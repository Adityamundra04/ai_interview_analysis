"""
sliding_window.py — Sliding Window for Typing Speed Burst Detection
====================================================================
Purpose : Detect abnormally fast typing bursts in a candidate's keystroke log.
          A "burst" is a time window where WPM (words-per-minute) exceeds a
          human-possible threshold, suggesting pasted text rather than typed.

Time Complexity  : O(n)  — single pass with two pointers
Space Complexity : O(w)  — where w = window size (events stored in deque)

Where used in project:
    - Candidate Analysis → Typing Activity section
    - Simulation Panel  → real-time event feed
"""

from collections import deque


# ──────────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────────
WINDOW_SECONDS   = 5       # Rolling window length in seconds
WPM_THRESHOLD    = 120     # Characters-per-5s threshold (≈ 120 WPM × 5 chars/word / 60s)
BURST_CHAR_LIMIT = 50      # Min chars in window to consider a burst (filters noise)


def detect_typing_bursts(keystroke_log: list[dict],
                          window_sec: float = WINDOW_SECONDS,
                          wpm_threshold: int = WPM_THRESHOLD) -> dict:
    """
    Slide a time window over a stream of keystroke events.
    Flag windows where characters-per-second exceeds the threshold.

    Each event in `keystroke_log` should have:
        {
            'timestamp': float,   # seconds since interview start
            'char_count': int,    # number of characters typed in this event
        }

    Algorithm:
        1. Use a deque to maintain events inside the current window.
        2. For each new event, pop old events from the left whose timestamp
           falls outside [current_time - window_sec, current_time].
        3. Compute total chars in the window.
        4. If chars/sec exceeds threshold → flag as a burst.

    Args:
        keystroke_log  : List of keystroke event dicts
        window_sec     : Width of the sliding window in seconds
        wpm_threshold  : Characters-per-second threshold for a burst

    Returns:
        dict with:
            'bursts'          : list of burst event dicts with window stats
            'burst_count'     : total number of detected bursts
            'max_cps'         : maximum characters-per-second seen
            'burst_score'     : float 0–1 representing overall burst severity
    """
    window   = deque()          # (timestamp, char_count) pairs in current window
    bursts   = []
    max_cps  = 0.0

    window_chars = 0            # Running sum of chars in the window

    for event in keystroke_log:
        t  = event["timestamp"]
        ch = event.get("char_count", 1)

        # ── Step 2: Evict events that have fallen outside the window ──
        while window and window[0][0] < t - window_sec:
            old_t, old_ch = window.popleft()
            window_chars -= old_ch

        # ── Add current event ──
        window.append((t, ch))
        window_chars += ch

        # ── Step 3: Compute chars-per-second for this window ──
        actual_span = max(t - window[0][0], 0.01)   # avoid divide-by-zero
        cps         = window_chars / actual_span
        max_cps     = max(max_cps, cps)

        # ── Step 4: Flag as burst if over threshold ──
        threshold_cps = (wpm_threshold * 5) / 60    # convert WPM to CPS
        if cps > threshold_cps and window_chars >= BURST_CHAR_LIMIT:
            bursts.append({
                "timestamp"   : round(t, 2),
                "window_chars": window_chars,
                "cps"         : round(cps, 2),
                "threshold"   : round(threshold_cps, 2),
                "severity"    : round(cps / threshold_cps, 2),
            })

    # Burst score: ratio of burst events to total events, weighted by severity
    total_events = max(len(keystroke_log), 1)
    severity_sum = sum(b["severity"] for b in bursts)
    burst_score  = min(severity_sum / (total_events * 2), 1.0)

    return {
        "bursts"      : bursts,
        "burst_count" : len(bursts),
        "max_cps"     : round(max_cps, 2),
        "burst_score" : round(burst_score, 4),
    }


def compute_wpm_timeline(keystroke_log: list[dict],
                          window_sec: float = 10.0) -> list[dict]:
    """
    Build a smooth WPM timeline for charting purposes.
    Returns one data point per event with a rolling-average WPM.

    Args:
        keystroke_log : List of keystroke event dicts
        window_sec    : Width of the rolling average window

    Returns:
        List of {'time': float, 'wpm': float} dicts for plotting
    """
    window       = deque()
    window_chars = 0
    timeline     = []

    for event in keystroke_log:
        t  = event["timestamp"]
        ch = event.get("char_count", 1)

        # Evict expired events
        while window and window[0][0] < t - window_sec:
            old_t, old_ch = window.popleft()
            window_chars -= old_ch

        window.append((t, ch))
        window_chars += ch

        span   = max(t - window[0][0], 0.01)
        cps    = window_chars / span
        # Convert CPS → WPM (assume avg 5 chars per word)
        wpm    = (cps * 60) / 5

        timeline.append({"time": round(t, 2), "wpm": round(wpm, 1)})

    return timeline


# ──────────────────────────────────────────────────────────────
# Quick self-test
# ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import random

    # Generate a fake keystroke log
    log = []
    t   = 0.0
    for _ in range(60):
        t   += random.uniform(0.3, 2.0)
        log.append({"timestamp": t, "char_count": random.randint(1, 30)})

    # Inject a suspicious burst
    t += 0.5
    log.append({"timestamp": t, "char_count": 200})

    result = detect_typing_bursts(log)
    print("Burst result:", result)
    print("WPM timeline sample:", compute_wpm_timeline(log)[:5])