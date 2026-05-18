"""
trie_detector.py — Trie-Based Keyword Frequency Tracker
=========================================================
Purpose : Build a Trie of "suspicious keywords" (e.g., identifiers that
          appear in well-known online solutions) and count how many times
          each keyword appears in a candidate's code submission.
          High keyword frequency → candidate may have copied from a reference.

Time Complexity  : O(L) per insert / search  where L = length of the keyword
Space Complexity : O(A × N)  where A = alphabet size (26+), N = total characters

Where used in project:
    - Candidate Analysis → Keyword Tracker section
    - Algorithm Visualizer → Trie step-through
"""

from __future__ import annotations


class TrieNode:
    """A single node in the Trie."""

    def __init__(self) -> None:
        self.children  : dict[str, TrieNode] = {}   # child character → TrieNode
        self.is_end    : bool                = False # True if this node ends a keyword
        self.frequency : int                 = 0    # how many times this keyword was found
        self.word      : str                 = ""   # the complete keyword (for easy retrieval)


class Trie:
    """
    A Trie (prefix tree) that stores suspicious coding keywords.

    Operations:
        insert(word)   : O(L) — add a keyword
        search(word)   : O(L) — check if keyword exists
        starts_with(p) : O(L) — check if any keyword starts with prefix p
        count_in_text  : O(T × L) — count all keyword occurrences in a text
    """

    def __init__(self) -> None:
        self.root = TrieNode()

    # ── Insert ────────────────────────────────────────────────
    def insert(self, word: str) -> None:
        """
        Insert a keyword into the Trie.
        Traverse existing nodes or create new ones character by character.

        Time: O(L)
        """
        node = self.root
        for ch in word.lower():
            if ch not in node.children:
                node.children[ch] = TrieNode()
            node = node.children[ch]
        node.is_end  = True
        node.word    = word.lower()

    # ── Search ────────────────────────────────────────────────
    def search(self, word: str) -> bool:
        """
        Return True if `word` exists in the Trie.

        Time: O(L)
        """
        node = self.root
        for ch in word.lower():
            if ch not in node.children:
                return False
            node = node.children[ch]
        return node.is_end

    # ── Prefix check ──────────────────────────────────────────
    def starts_with(self, prefix: str) -> bool:
        """
        Return True if any keyword in the Trie starts with `prefix`.

        Time: O(L)
        """
        node = self.root
        for ch in prefix.lower():
            if ch not in node.children:
                return False
            node = node.children[ch]
        return True

    # ── Count in text ─────────────────────────────────────────
    def count_in_text(self, text: str) -> dict[str, int]:
        """
        Count occurrences of every Trie keyword found in `text`.

        Strategy:
            For each position i in text, try to follow the Trie
            starting from that character. When we reach an end node,
            record a hit and increment the frequency counter.

        Time: O(T × L) where T = len(text), L = max keyword length

        Args:
            text : The code submission string

        Returns:
            dict mapping keyword → count_of_occurrences
        """
        text_lower = text.lower()
        counts: dict[str, int] = {}

        for i in range(len(text_lower)):
            node = self.root
            j    = i
            while j < len(text_lower) and text_lower[j] in node.children:
                node = node.children[text_lower[j]]
                j   += 1
                if node.is_end:
                    # Ensure we matched a whole "token" (not a sub-word)
                    end = j
                    next_ok = (end >= len(text_lower) or
                               not text_lower[end].isalnum() and text_lower[end] != "_")
                    if next_ok and (i == 0 or
                                    not text_lower[i - 1].isalnum() and text_lower[i - 1] != "_"):
                        kw = node.word
                        counts[kw] = counts.get(kw, 0) + 1
                        node.frequency += 1

        return counts

    # ── All words ─────────────────────────────────────────────
    def all_words(self) -> list[str]:
        """Return all keywords stored in the Trie via DFS traversal."""
        results: list[str] = []
        self._dfs(self.root, "", results)
        return results

    def _dfs(self, node: TrieNode, current: str, results: list[str]) -> None:
        if node.is_end:
            results.append(current)
        for ch, child in node.children.items():
            self._dfs(child, current + ch, results)

    # ── Visual structure ──────────────────────────────────────
    def get_structure(self, max_depth: int = 5) -> list[dict]:
        """
        Return a list of nodes for visualisation purposes.
        Each entry: {'label': str, 'depth': int, 'is_end': bool}
        """
        structure: list[dict] = []
        self._collect_structure(self.root, "", 0, max_depth, structure)
        return structure

    def _collect_structure(self, node: TrieNode, prefix: str, depth: int,
                            max_depth: int, out: list[dict]) -> None:
        if depth > max_depth:
            return
        for ch, child in node.children.items():
            out.append({
                "label"  : prefix + ch,
                "depth"  : depth + 1,
                "is_end" : child.is_end,
            })
            self._collect_structure(child, prefix + ch, depth + 1, max_depth, out)


# ──────────────────────────────────────────────────────────────
# Pre-built suspicious keyword list (common in online solutions)
# ──────────────────────────────────────────────────────────────
SUSPICIOUS_KEYWORDS = [
    # Common algorithmic identifiers from LeetCode/GeeksForGeeks solutions
    "heapq", "bisect", "lru_cache", "functools", "defaultdict",
    "counter", "sortedcontainers", "deque", "heappush", "heappop",
    "sys.stdin", "input().split", "map(int", "enumerate",
    "zip(", "itertools", "combinations", "permutations",
    "binary_search", "merge_sort", "quick_sort", "dfs", "bfs",
    "memoize", "tabulation", "knapsack", "dijkstra", "bellman",
    "floyd", "prims", "kruskal", "topological", "union_find",
    "segment_tree", "fenwick", "sparse_table",
]


def build_suspicious_trie() -> Trie:
    """
    Build and return a Trie pre-loaded with all suspicious keywords.

    Returns:
        Trie instance ready for use.
    """
    trie = Trie()
    for kw in SUSPICIOUS_KEYWORDS:
        trie.insert(kw)
    return trie


def analyse_code_keywords(code: str) -> dict:
    """
    High-level: analyse a code submission for suspicious keyword usage.

    Args:
        code : Candidate's source code

    Returns:
        dict with:
            'hits'         : {keyword: count} of found suspicious keywords
            'total_hits'   : int total matches
            'keyword_score': float 0–1 suspicion from keywords
            'top_keywords' : list of top-5 most frequent suspicious keywords
    """
    trie = build_suspicious_trie()
    hits = trie.count_in_text(code)

    total_hits    = sum(hits.values())
    # Score: more than 5 unique suspicious keywords → very suspicious
    keyword_score = min(len(hits) / 5.0, 1.0)

    top_keywords  = sorted(hits.items(), key=lambda x: x[1], reverse=True)[:5]

    return {
        "hits"         : hits,
        "total_hits"   : total_hits,
        "keyword_score": round(keyword_score, 4),
        "top_keywords" : top_keywords,
    }


# ──────────────────────────────────────────────────────────────
# Quick self-test
# ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    code_sample = """
import heapq
from collections import defaultdict, deque

def dijkstra(graph, src):
    dist = defaultdict(lambda: float('inf'))
    pq   = []
    heapq.heappush(pq, (0, src))
    while pq:
        d, u = heapq.heappop(pq)
        for v, w in graph[u]:
            if dist[u] + w < dist[v]:
                dist[v] = dist[u] + w
                heapq.heappush(pq, (dist[v], v))
    return dist
"""
    result = analyse_code_keywords(code_sample)
    print("Keyword hits  :", result["hits"])
    print("Total hits    :", result["total_hits"])
    print("Keyword score :", result["keyword_score"])
    print("Top keywords  :", result["top_keywords"])