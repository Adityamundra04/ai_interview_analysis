"""
event_generator.py — Tab-Switch & Copy-Paste Event Generator
=============================================================
Generates synthetic tab-switch events and copy-paste events for each candidate.
Suspicious candidates have more frequent and patterned events.
"""

import random

random.seed(7)


def generate_tab_events(candidate: dict, duration_minutes: float = 60.0) -> list[dict]:
    """
    Simulate tab-switch events for a candidate.

    Normal   : 0–2 switches per hour (accidental / checking email)
    Suspicious: 5–15 switches (checking reference tab)

    Each event:
        {
            'timestamp' : float  seconds from start
            'direction' : str    'away' | 'return'
            'duration'  : float  seconds spent on other tab
        }

    Args:
        candidate        : Candidate profile dict
        duration_minutes : Interview duration in minutes

    Returns:
        List of tab-switch event dicts sorted by timestamp
    """
    end_time      = duration_minutes * 60.0
    is_suspicious = candidate.get("is_suspicious", False)
    stype         = candidate.get("suspicion_type", "none")

    if is_suspicious and stype in ("tab_switcher", "multi_signal"):
        n_switches = random.randint(6, 15)
    elif is_suspicious:
        n_switches = random.randint(2, 5)
    else:
        n_switches = random.randint(0, 2)

    events = []
    used_times = set()

    for _ in range(n_switches):
        # Pick a random point in the interview
        for attempt in range(10):
            t = round(random.uniform(60, end_time - 60), 1)
            # Avoid clustering
            if all(abs(t - ut) > 30 for ut in used_times):
                used_times.add(t)
                break

        duration_away = round(random.uniform(5, 120), 1)

        events.append({
            "timestamp"    : t,
            "direction"    : "away",
            "duration"     : duration_away,
            "candidate_id" : candidate["id"],
        })

    return sorted(events, key=lambda e: e["timestamp"])


def generate_paste_events(candidate: dict, duration_minutes: float = 60.0) -> list[dict]:
    """
    Simulate copy-paste events for a candidate.

    A paste event represents a large chunk of text inserted at once.
    Normal candidates rarely paste (copy their own work).
    Suspicious candidates paste large chunks from external sources.

    Each event:
        {
            'timestamp'  : float
            'char_count' : int   characters pasted
            'source_hint': str   guessed source label
        }

    Args:
        candidate        : Candidate profile dict
        duration_minutes : Interview duration in minutes

    Returns:
        List of paste event dicts sorted by timestamp
    """
    end_time      = duration_minutes * 60.0
    is_suspicious = candidate.get("is_suspicious", False)
    stype         = candidate.get("suspicion_type", "none")

    if is_suspicious and stype in ("copy_paste_heavy", "multi_signal"):
        n_pastes  = random.randint(4, 8)
        char_low  = 150
        char_high = 600
    elif is_suspicious:
        n_pastes  = random.randint(1, 3)
        char_low  = 80
        char_high = 300
    else:
        n_pastes  = random.randint(0, 1)
        char_low  = 20
        char_high = 60

    sources = ["stackoverflow.com", "geeksforgeeks.org", "leetcode.com",
               "github.com", "own notes", "local clipboard"]

    events = []
    for _ in range(n_pastes):
        t          = round(random.uniform(30, end_time - 30), 1)
        char_count = random.randint(char_low, char_high)
        source     = random.choice(sources[:3] if is_suspicious else sources[3:])

        events.append({
            "timestamp"   : t,
            "char_count"  : char_count,
            "source_hint" : source,
            "candidate_id": candidate["id"],
        })

    return sorted(events, key=lambda e: e["timestamp"])


def generate_all_events(candidate: dict,
                         duration_minutes: float = 60.0) -> dict:
    """
    Generate all event types for a candidate in one call.

    Returns:
        dict with 'tab_events' and 'paste_events' lists
    """
    return {
        "tab_events"  : generate_tab_events(candidate, duration_minutes),
        "paste_events": generate_paste_events(candidate, duration_minutes),
    }


def summarise_events(tab_events: list[dict], paste_events: list[dict]) -> dict:
    """
    Compute summary statistics from raw event lists.

    Returns:
        dict with counts and total suspicious duration
    """
    total_away_time = sum(e.get("duration", 0) for e in tab_events)
    total_pasted    = sum(e.get("char_count", 0) for e in paste_events)

    return {
        "tab_switch_count" : len(tab_events),
        "paste_count"      : len(paste_events),
        "total_away_secs"  : round(total_away_time, 1),
        "total_pasted_chars": total_pasted,
    }


# Quick self-test
if __name__ == "__main__":
    from candidate_simulator import generate_candidates

    for c in generate_candidates(5):
        events  = generate_all_events(c)
        summary = summarise_events(events["tab_events"], events["paste_events"])
        print(f"{c['name']:<25} tabs={summary['tab_switch_count']}  "
              f"pastes={summary['paste_count']}  "
              f"chars_pasted={summary['total_pasted_chars']}")