"""
candidate_simulator.py — Fake Candidate Profile Generator
==========================================================
Generates 20 synthetic candidate profiles with realistic metadata.
Some candidates are flagged as "suspicious" and will receive
injected cheating signals from the other simulator modules.
"""

import random
import hashlib

# ── Seed for reproducibility ──────────────────────────────────
random.seed(42)

FIRST_NAMES = [
    "Aarav", "Priya", "Rahul", "Sneha", "Vikram",
    "Ananya", "Karan", "Meera", "Arjun", "Divya",
    "Rohan", "Pooja", "Nikhil", "Kavya", "Siddharth",
    "Riya", "Aditya", "Swati", "Ishaan", "Nandini",
]

LAST_NAMES = [
    "Sharma", "Patel", "Kumar", "Singh", "Verma",
    "Gupta", "Nair", "Mehta", "Joshi", "Reddy",
]

COLLEGES = [
    "IIT Bombay", "IIT Delhi", "NIT Trichy", "BITS Pilani",
    "IIT Madras", "VIT Vellore", "IIIT Hyderabad", "IIT Kanpur",
    "Manipal Institute", "SRM University",
]

LANGUAGES = ["Python", "Java", "C++", "JavaScript", "Go"]


def _make_candidate_id(name: str, index: int) -> str:
    """Generate a short deterministic ID from name + index."""
    raw = f"{name}-{index}"
    return "C" + hashlib.md5(raw.encode()).hexdigest()[:6].upper()


def generate_candidates(n: int = 20) -> list[dict]:
    """
    Generate `n` fake candidate profiles.

    ~40 % are suspicious (is_suspicious=True).
    The remaining 60 % are clean.

    Returns:
        List of candidate dicts with fields:
            id, name, college, language, experience_yrs,
            is_suspicious, suspicion_type
    """
    candidates = []
    suspicious_indices = random.sample(range(n), k=max(1, n * 4 // 10))

    suspicion_types = [
        "copy_paste_heavy",
        "typing_bursts",
        "tab_switcher",
        "code_similarity",
        "multi_signal",
    ]

    used_names = set()

    for i in range(n):
        # Ensure unique names
        while True:
            first = random.choice(FIRST_NAMES)
            last  = random.choice(LAST_NAMES)
            name  = f"{first} {last}"
            if name not in used_names:
                used_names.add(name)
                break

        is_suspicious  = i in suspicious_indices
        suspicion_type = random.choice(suspicion_types) if is_suspicious else "none"

        candidates.append({
            "id"             : _make_candidate_id(name, i),
            "name"           : name,
            "college"        : random.choice(COLLEGES),
            "language"       : random.choice(LANGUAGES),
            "experience_yrs" : random.randint(0, 4),
            "is_suspicious"  : is_suspicious,
            "suspicion_type" : suspicion_type,
            "index"          : i,
        })

    return candidates


# Quick self-test
if __name__ == "__main__":
    cands = generate_candidates(20)
    for c in cands:
        flag = "⚠" if c["is_suspicious"] else "✓"
        print(f"  {flag} [{c['id']}] {c['name']:<22} {c['college']:<20} {c['suspicion_type']}")