"""
helper.py — Shared Utility Functions
=====================================
Small helpers used across multiple modules.
"""

import time
import hashlib


def severity_badge(score: float) -> str:
    """Return an emoji severity label for a 0–1 score."""
    if score >= 0.80:
        return "🔴 CRITICAL"
    elif score >= 0.60:
        return "🟠 HIGH"
    elif score >= 0.40:
        return "🟡 MEDIUM"
    elif score >= 0.20:
        return "🟢 LOW"
    else:
        return "⚪ CLEAN"


def severity_color(score: float) -> str:
    """Return a hex color for a 0–1 score."""
    if score >= 0.80:
        return "#ef4444"
    elif score >= 0.60:
        return "#f97316"
    elif score >= 0.40:
        return "#f59e0b"
    elif score >= 0.20:
        return "#22c55e"
    else:
        return "#6b7280"


def format_duration(seconds: float) -> str:
    """Format a duration in seconds as mm:ss string."""
    m = int(seconds) // 60
    s = int(seconds) % 60
    return f"{m:02d}:{s:02d}"


def truncate_text(text: str, max_len: int = 300) -> str:
    """Truncate a string to max_len characters with ellipsis."""
    if len(text) <= max_len:
        return text
    return text[:max_len] + "…"


def highlight_differences(s1: str, s2: str, context: int = 40) -> list[dict]:
    """
    Find character-level differences between two strings and return
    a list of {'position': int, 'char_s1': str, 'char_s2': str} dicts.
    Limited to first 20 differences for display.
    """
    diffs = []
    for i, (c1, c2) in enumerate(zip(s1, s2)):
        if c1 != c2:
            diffs.append({
                "position": i,
                "char_s1" : repr(c1),
                "char_s2" : repr(c2),
                "context" : s1[max(0, i - context // 2): i + context // 2],
            })
            if len(diffs) >= 20:
                break
    return diffs


def compute_fingerprint(text: str) -> str:
    """Return an 8-char MD5 fingerprint of a string (for display)."""
    return hashlib.md5(text.encode()).hexdigest()[:8].upper()


def get_suspicion_summary(candidate: dict) -> str:
    """
    Build a one-line human-readable suspicion summary.

    Args:
        candidate : Full candidate dict (post scoring)

    Returns:
        String like "HIGH suspicion — dominant signal: copy_score (35%)"
    """
    result = candidate.get("score_result", {})
    pct    = result.get("percentage", 0)
    sev    = result.get("severity", "UNKNOWN")
    dom    = result.get("dominant", "none")
    return f"{sev} — dominant signal: {dom} — total: {pct}%"


def candidates_to_table_rows(candidates: list[dict]) -> list[dict]:
    """
    Flatten candidates into simple dicts suitable for a DataFrame / table.

    Returns:
        List of flat dicts with: rank, name, college, score_pct, severity, dominant
    """
    rows = []
    for c in sorted(candidates, key=lambda x: x.get("rank", 99)):
        score_result = c.get("score_result", {})
        rows.append({
            "Rank"     : c.get("rank", "—"),
            "Name"     : c["name"],
            "College"  : c["college"],
            "Language" : c["language"],
            "Score %"  : score_result.get("percentage", 0),
            "Severity" : score_result.get("severity", "—"),
            "Dominant" : score_result.get("dominant", "—"),
            "Suspicious": "Yes" if c.get("is_suspicious") else "No",
        })
    return rows