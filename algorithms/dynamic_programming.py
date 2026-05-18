"""
dynamic_programming.py — LCS-Based Code Similarity Detection
=============================================================
Purpose : Measure how similar two code submissions are using the
          Longest Common Subsequence (LCS) dynamic programming algorithm.
          High LCS ratio → candidates likely copied from each other.

Time Complexity  : O(m × n)  where m, n = lengths of the two strings
Space Complexity : O(m × n)  for the DP table  (optimised to O(min(m,n)) possible)

Where used in project:
    - Candidate Analysis → Code Comparison section
    - Graph Clustering   → builds similarity edges between candidates
"""


def lcs_length(s1: str, s2: str) -> int:
    """
    Compute the length of the Longest Common Subsequence of s1 and s2.

    DP Recurrence:
        dp[i][j] = dp[i-1][j-1] + 1          if s1[i-1] == s2[j-1]
                 = max(dp[i-1][j], dp[i][j-1]) otherwise

    Args:
        s1, s2 : Two strings to compare

    Returns:
        Integer length of the LCS
    """
    m = len(s1)
    n = len(s2)

    # Build (m+1) × (n+1) DP table initialised to 0
    dp = [[0] * (n + 1) for _ in range(m + 1)]

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if s1[i - 1] == s2[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1       # Characters match
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])  # Take best without one char

    return dp[m][n]


def lcs_similarity(s1: str, s2: str) -> float:
    """
    Return a normalised similarity score in [0, 1].

    similarity = LCS_length / max(len(s1), len(s2))

    A score of 1.0 means the strings are identical (or one is a subsequence of the other).
    A score > 0.7 is flagged as suspiciously similar in this project.

    Args:
        s1, s2 : Code strings to compare

    Returns:
        Float similarity score in [0.0, 1.0]
    """
    if not s1 or not s2:
        return 0.0
    length = lcs_length(s1, s2)
    return round(length / max(len(s1), len(s2)), 4)


def lcs_reconstruct(s1: str, s2: str) -> str:
    """
    Reconstruct the actual LCS string (not just its length).
    Useful for highlighting common code blocks in the UI.

    Algorithm:
        Build the dp table, then trace back from dp[m][n]
        following the path that led to each max value.

    Time Complexity: O(m × n) for table + O(m + n) for traceback

    Args:
        s1, s2 : Two code strings

    Returns:
        The LCS string itself
    """
    m = len(s1)
    n = len(s2)

    # Build full DP table
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if s1[i - 1] == s2[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])

    # Traceback from dp[m][n]
    lcs_chars = []
    i, j = m, n
    while i > 0 and j > 0:
        if s1[i - 1] == s2[j - 1]:
            lcs_chars.append(s1[i - 1])
            i -= 1
            j -= 1
        elif dp[i - 1][j] > dp[i][j - 1]:
            i -= 1
        else:
            j -= 1

    return "".join(reversed(lcs_chars))


def pairwise_similarity_matrix(codes: list[str]) -> list[list[float]]:
    """
    Compute all-pairs similarity matrix for a list of code strings.
    Used by the graph clustering algorithm to build edges.

    Time Complexity: O(n^2 × m × k) where n = candidates, m,k = avg code length

    Args:
        codes : List of code strings (one per candidate)

    Returns:
        n × n matrix of similarity scores (symmetric, diagonal = 1.0)
    """
    n      = len(codes)
    matrix = [[0.0] * n for _ in range(n)]

    for i in range(n):
        for j in range(n):
            if i == j:
                matrix[i][j] = 1.0
            elif j < i:
                matrix[i][j] = matrix[j][i]  # Symmetric — reuse computed value
            else:
                matrix[i][j] = lcs_similarity(codes[i], codes[j])

    return matrix


def edit_distance(s1: str, s2: str) -> int:
    """
    Bonus DP: Levenshtein edit distance between two strings.
    Lower distance → more similar → more suspicious.

    Recurrence:
        dp[i][j] = 0                               if i==0 or j==0
                 = dp[i-1][j-1]                    if s1[i]==s2[j]  (no cost)
                 = 1 + min(dp[i-1][j],             insertion
                           dp[i][j-1],             deletion
                           dp[i-1][j-1])           substitution

    Time Complexity: O(m × n)

    Args:
        s1, s2 : Strings to compare

    Returns:
        Integer edit distance
    """
    m = len(s1)
    n = len(s2)

    dp = [[0] * (n + 1) for _ in range(m + 1)]

    # Base cases: transform empty string
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if s1[i - 1] == s2[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                dp[i][j] = 1 + min(dp[i - 1][j], dp[i][j - 1], dp[i - 1][j - 1])

    return dp[m][n]


# ──────────────────────────────────────────────────────────────
# Quick self-test
# ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    a = "def solve(arr): return sorted(arr)"
    b = "def solve(arr): return sorted(arr)  # optimised"

    print("LCS length  :", lcs_length(a, b))
    print("Similarity  :", lcs_similarity(a, b))
    print("LCS string  :", lcs_reconstruct(a, b))
    print("Edit distance:", edit_distance(a, b))