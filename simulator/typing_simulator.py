"""
typing_simulator.py — Keystroke Log Simulator
==============================================
Generates realistic (and suspicious) keystroke event streams for candidates.
Normal candidates type at 40–80 WPM with some pauses.
Suspicious candidates get injected "burst" events mimicking paste actions.
"""

import random
import math

random.seed(99)

# Average characters per keystroke event
NORMAL_CHARS_PER_EVENT    = (1, 8)      # range: (min, max)
BURST_CHARS_PER_EVENT     = (80, 250)   # suspicious paste burst
NORMAL_PAUSE_SECONDS      = (0.2, 3.0)  # range of pause between events
BURST_PAUSE_SECONDS       = (0.05, 0.3) # very fast = suspicious


def _normal_typing_event(current_time: float) -> tuple[dict, float]:
    """Generate one normal keystroke event. Returns (event, next_time)."""
    pause      = random.uniform(*NORMAL_PAUSE_SECONDS)
    char_count = random.randint(*NORMAL_CHARS_PER_EVENT)
    next_time  = current_time + pause

    return {
        "timestamp" : round(next_time, 3),
        "char_count": char_count,
        "type"      : "normal",
    }, next_time


def _burst_event(current_time: float) -> tuple[dict, float]:
    """Generate one suspicious burst event (simulates paste). Returns (event, next_time)."""
    pause      = random.uniform(*BURST_PAUSE_SECONDS)
    char_count = random.randint(*BURST_CHARS_PER_EVENT)
    next_time  = current_time + pause

    return {
        "timestamp" : round(next_time, 3),
        "char_count": char_count,
        "type"      : "burst",
    }, next_time


def simulate_typing_log(candidate: dict,
                         duration_minutes: float = 60.0) -> list[dict]:
    """
    Generate a full keystroke log for `candidate` over `duration_minutes`.

    Suspicious candidates get:
        - 3–6 burst events injected at random points
        - Shorter pauses overall

    Normal candidates get:
        - Only normal events
        - Occasional long pauses (thinking)

    Args:
        candidate        : Candidate profile dict (must have 'is_suspicious', 'suspicion_type')
        duration_minutes : Total interview duration in minutes

    Returns:
        List of keystroke event dicts sorted by timestamp
    """
    events       = []
    current_time = 0.0
    end_time     = duration_minutes * 60.0

    is_suspicious  = candidate.get("is_suspicious", False)
    suspicion_type = candidate.get("suspicion_type", "none")

    # Determine burst count
    burst_count = 0
    if is_suspicious and suspicion_type in ("copy_paste_heavy", "typing_bursts", "multi_signal"):
        burst_count = random.randint(3, 7)

    # Pre-select burst timestamps
    burst_times = sorted(random.uniform(0.1 * end_time, 0.9 * end_time)
                         for _ in range(burst_count))
    burst_idx   = 0

    while current_time < end_time:
        # Check if a burst should be injected
        if burst_idx < len(burst_times) and current_time >= burst_times[burst_idx]:
            event, current_time = _burst_event(current_time)
            events.append(event)
            burst_idx += 1
        else:
            event, current_time = _normal_typing_event(current_time)

            # Occasionally insert a long "thinking" pause for normal candidates
            if not is_suspicious and random.random() < 0.05:
                current_time += random.uniform(30, 120)

            if current_time <= end_time:
                events.append(event)

    return sorted(events, key=lambda e: e["timestamp"])


def simulate_code_submission(candidate: dict, solution_bank: list[str]) -> str:
    """
    Generate a fake code submission string for the candidate.

    Suspicious candidates: their code is a near-copy of a solution
    Normal candidates   : code has unique variable names and structure

    Args:
        candidate    : Candidate profile dict
        solution_bank: List of reference solution strings

    Returns:
        A code string (str)
    """
    is_suspicious  = candidate.get("is_suspicious", False)
    suspicion_type = candidate.get("suspicion_type", "none")

    base_solution = random.choice(solution_bank)

    if not is_suspicious:
        # Mutate the solution significantly
        return _mutate_code(base_solution, mutation_rate=0.6)
    elif suspicion_type == "copy_paste_heavy":
        # Nearly identical
        return _mutate_code(base_solution, mutation_rate=0.05)
    elif suspicion_type == "code_similarity":
        return _mutate_code(base_solution, mutation_rate=0.20)
    else:
        return _mutate_code(base_solution, mutation_rate=0.35)


def _mutate_code(code: str, mutation_rate: float) -> str:
    """
    Apply character-level mutations to a code string.
    mutation_rate=0.0 → identical, mutation_rate=1.0 → completely random.

    Strategy:
        - Replace some variable names with random alternatives
        - Add/remove spaces and comments
        - Keep overall structure when rate is low
    """
    lines   = code.split("\n")
    mutated = []

    var_map = {}
    fakes   = ["x", "y", "z", "tmp", "val", "res", "ans", "out", "cur", "ptr"]

    for line in lines:
        if random.random() < mutation_rate:
            # Rename a token in this line
            words = line.split()
            for i, w in enumerate(words):
                if w.isidentifier() and len(w) > 2 and random.random() < 0.5:
                    if w not in var_map:
                        var_map[w] = random.choice(fakes) + str(random.randint(1, 9))
                    words[i] = var_map[w]
            line = " ".join(words)

        mutated.append(line)

    return "\n".join(mutated)


# Quick self-test
if __name__ == "__main__":
    from candidate_simulator import generate_candidates

    cands   = generate_candidates(5)
    sols    = [
        "def solve(arr):\n    arr.sort()\n    return arr[0] + arr[-1]",
        "def find_max(lst):\n    return max(lst)",
    ]

    for c in cands:
        log  = simulate_typing_log(c, duration_minutes=10)
        code = simulate_code_submission(c, sols)
        print(f"{c['name']:<25} events={len(log):3d}  suspicious={c['is_suspicious']}")