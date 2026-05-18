



"""
rabin_karp.py — Rabin-Karp Rolling Hash String Matching
=========================================================
Purpose : Detect copied code snippets by comparing rolling hashes of
          a candidate's submission against a known-solution bank.
 
Time Complexity  : O(n + m) average case  |  O(n * m) worst case (hash collision)
Space Complexity : O(1) extra (beyond input storage)
 
Where used in project:
    - Copy-paste detection page
    - Compares each candidate's code window against solution patterns
"""
 
# ──────────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────────
BASE   = 256        # Number of characters in the alphabet (ASCII)
PRIME  = 101        # A prime number used to reduce hash collisions
 
 
def _compute_hash(text: str, length: int) -> int:
    """
    Compute polynomial rolling hash for the first `length` characters.
 
    hash = (BASE^(length-1) * text[0] + BASE^(length-2) * text[1] + ... + text[length-1]) % PRIME
 
    Args:
        text   : Input string
        length : Window size (pattern length)
 
    Returns:
        Integer hash value in [0, PRIME)
    """
    h = 0
    for i in range(length):
        h = (h * BASE + ord(text[i])) % PRIME
    return h
 
 
def rabin_karp_search(text: str, pattern: str) -> list[int]:
    """
    Find all starting indices where `pattern` occurs in `text`.
 
    Algorithm Steps:
        1. Compute hash of the pattern and the first window of text.
        2. Slide the window one character at a time.
        3. If hashes match → verify character-by-character (avoid false positives).
        4. Update hash using the rolling formula:
               new_hash = (BASE * (old_hash - text[i] * h) + text[i+m]) % PRIME
           where h = BASE^(m-1) % PRIME
 
    Args:
        text    : The full string to search in (candidate's code)
        pattern : The substring to find (solution snippet)
 
    Returns:
        List of starting indices where the pattern was found.
    """
    n = len(text)
    m = len(pattern)
    matches = []
 
    if m > n or m == 0:
        return matches
 
    # h = BASE^(m-1) % PRIME  — the highest-order coefficient
    h = pow(BASE, m - 1, PRIME)
 
    pattern_hash = _compute_hash(pattern, m)
    window_hash  = _compute_hash(text, m)
 
    for i in range(n - m + 1):
        # Step 3: Hash match → character-by-character verification
        if window_hash == pattern_hash:
            if text[i : i + m] == pattern:          # O(m) verification
                matches.append(i)
 
        # Step 4: Roll the hash to the next window
        if i < n - m:
            window_hash = (
                BASE * (window_hash - ord(text[i]) * h) + ord(text[i + m])
            ) % PRIME
 
            # Ensure non-negative hash
            if window_hash < 0:
                window_hash += PRIME
 
    return matches
 
 
def detect_copied_segments(candidate_code: str, solution_bank: list[str],
                            min_match_len: int = 15) -> dict:
    """
    High-level function: check candidate code against multiple solution patterns.
 
    Splits each solution into sub-patterns of length `min_match_len` and
    searches for them inside the candidate's submission.
 
    Args:
        candidate_code : The code submitted by the candidate
        solution_bank  : List of known correct solutions / leaked snippets
        min_match_len  : Minimum substring length to flag as copied
 
    Returns:
        dict with keys:
            'matched_patterns' : list of matched substrings
            'match_positions'  : list of (pattern, [positions]) tuples
            'copy_score'       : float 0–1, fraction of code that is copied
    """
    matched_patterns  = []
    match_positions   = []
    total_chars_found = 0
 
    for solution in solution_bank:
        # Slide a window of min_match_len over the solution
        for start in range(0, len(solution) - min_match_len + 1, min_match_len // 2):
            snippet = solution[start : start + min_match_len]
            positions = rabin_karp_search(candidate_code, snippet)
 
            if positions:
                matched_patterns.append(snippet)
                match_positions.append((snippet, positions))
                total_chars_found += len(snippet) * len(positions)
 
    # Copy score = fraction of candidate code covered by matches (capped at 1.0)
    copy_score = min(total_chars_found / max(len(candidate_code), 1), 1.0)
 
    return {
        "matched_patterns" : matched_patterns,
        "match_positions"  : match_positions,
        "copy_score"       : round(copy_score, 4),
        "num_matches"      : len(matched_patterns),
    }
 
 
# ──────────────────────────────────────────────────────────────
# Quick self-test
# ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    text    = "def binary_search(arr, target): mid = len(arr)//2"
    pattern = "binary_search"
    hits    = rabin_karp_search(text, pattern)
    print(f"Pattern '{pattern}' found at indices: {hits}")
 
    solution = "def binary_search(arr, target): mid = len(arr)//2; return arr[mid]"
    result   = detect_copied_segments(text, [solution], min_match_len=10)
    print("Copy detection result:", result)
 
