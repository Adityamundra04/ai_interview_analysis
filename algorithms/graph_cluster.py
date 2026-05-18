"""
graph_cluster.py — Graph-Based Candidate Clustering (BFS)
==========================================================
Purpose : Group candidates into clusters based on code similarity.
          If two candidates have LCS similarity > threshold, an edge is
          drawn between them. BFS finds connected components — each
          component is a "cheating ring".

Time Complexity  : O(V + E)  where V = candidates, E = similar pairs
Space Complexity : O(V + E)  for adjacency list + visited set

Where used in project:
    - Dashboard     → Cluster map
    - Algorithm Visualizer → Graph cluster step-through
"""

from __future__ import annotations
from collections import deque


# ──────────────────────────────────────────────────────────────
# Types
# ──────────────────────────────────────────────────────────────
Graph = dict[int, list[int]]   # adjacency list: node_id → [neighbour_ids]


def build_similarity_graph(similarity_matrix: list[list[float]],
                            threshold: float = 0.60) -> Graph:
    """
    Convert a pairwise similarity matrix into an undirected adjacency list.
    An edge (i, j) exists if similarity_matrix[i][j] >= threshold.

    Args:
        similarity_matrix : n × n matrix of float similarity scores
        threshold         : Minimum similarity to create an edge

    Returns:
        Adjacency list as dict {node_id: [neighbour_ids]}
    """
    n     = len(similarity_matrix)
    graph: Graph = {i: [] for i in range(n)}

    for i in range(n):
        for j in range(i + 1, n):
            if similarity_matrix[i][j] >= threshold:
                graph[i].append(j)
                graph[j].append(i)   # Undirected edge

    return graph


def bfs_connected_components(graph: Graph) -> list[list[int]]:
    """
    Find all connected components in the graph using BFS.
    Each component represents a group of candidates who share similar code.

    BFS Algorithm:
        For each unvisited node:
            1. Add to queue.
            2. Mark visited.
            3. While queue not empty:
                a. Dequeue front node u.
                b. Add u to current component.
                c. Enqueue all unvisited neighbours of u.
            4. Append current component to results.

    Time: O(V + E)

    Args:
        graph : Adjacency list

    Returns:
        List of components, each component is a list of node indices.
    """
    visited    : set[int]        = set()
    components : list[list[int]] = []

    for start in graph:
        if start in visited:
            continue

        # ── BFS from `start` ──
        component : list[int]     = []
        queue     : deque[int]    = deque([start])
        visited.add(start)

        while queue:
            node = queue.popleft()
            component.append(node)

            for neighbour in graph[node]:
                if neighbour not in visited:
                    visited.add(neighbour)
                    queue.append(neighbour)

        components.append(component)

    return components


def get_cluster_info(components: list[list[int]],
                     candidate_names: list[str],
                     suspicion_scores: list[float]) -> list[dict]:
    """
    Annotate each cluster with human-readable information.

    Args:
        components       : Output of bfs_connected_components
        candidate_names  : List of candidate names (indexed same as graph nodes)
        suspicion_scores : List of suspicion scores per candidate

    Returns:
        List of cluster dicts with statistics
    """
    cluster_info = []

    for cluster_id, component in enumerate(components):
        names  = [candidate_names[i]  for i in component]
        scores = [suspicion_scores[i] for i in component]

        is_cheating_ring = len(component) > 1  # Singletons are not rings

        cluster_info.append({
            "cluster_id"       : cluster_id,
            "members"          : names,
            "member_ids"       : component,
            "size"             : len(component),
            "avg_score"        : round(sum(scores) / len(scores), 4) if scores else 0.0,
            "max_score"        : round(max(scores), 4) if scores else 0.0,
            "is_cheating_ring" : is_cheating_ring,
        })

    # Sort: largest clusters first
    cluster_info.sort(key=lambda c: c["size"], reverse=True)
    return cluster_info


def compute_graph_stats(graph: Graph) -> dict:
    """
    Compute basic graph statistics for display in the Algorithm Visualizer.

    Returns:
        dict with vertex count, edge count, density, max degree
    """
    num_vertices = len(graph)
    num_edges    = sum(len(neighbours) for neighbours in graph.values()) // 2

    max_degree   = max((len(n) for n in graph.values()), default=0)
    density      = 0.0
    if num_vertices > 1:
        max_possible = num_vertices * (num_vertices - 1) / 2
        density      = round(num_edges / max_possible, 4)

    return {
        "vertices": num_vertices,
        "edges"   : num_edges,
        "density" : density,
        "max_deg" : max_degree,
    }


def full_cluster_pipeline(similarity_matrix: list[list[float]],
                           candidate_names   : list[str],
                           suspicion_scores  : list[float],
                           threshold         : float = 0.60) -> dict:
    """
    Run the complete clustering pipeline in one call.

    Steps:
        1. Build graph from similarity matrix
        2. BFS to find connected components
        3. Annotate clusters with candidate info
        4. Compute graph stats

    Args:
        similarity_matrix : n × n pairwise similarity scores
        candidate_names   : Candidate name list
        suspicion_scores  : Suspicion score per candidate
        threshold         : Edge creation threshold

    Returns:
        dict with 'graph', 'clusters', 'stats'
    """
    graph      = build_similarity_graph(similarity_matrix, threshold)
    components = bfs_connected_components(graph)
    clusters   = get_cluster_info(components, candidate_names, suspicion_scores)
    stats      = compute_graph_stats(graph)

    return {
        "graph"   : graph,
        "clusters": clusters,
        "stats"   : stats,
    }


# ──────────────────────────────────────────────────────────────
# Quick self-test
# ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # 4 candidates: 0-1 are similar, 2-3 are similar, 4 is a loner
    sim = [
        [1.0, 0.85, 0.20, 0.15, 0.10],
        [0.85, 1.0, 0.18, 0.22, 0.05],
        [0.20, 0.18, 1.0, 0.78, 0.12],
        [0.15, 0.22, 0.78, 1.0, 0.08],
        [0.10, 0.05, 0.12, 0.08, 1.0],
    ]
    names  = ["Alice", "Bob", "Carol", "Dave", "Eve"]
    scores = [0.85, 0.82, 0.70, 0.68, 0.10]

    result = full_cluster_pipeline(sim, names, scores, threshold=0.60)
    print("Graph stats:", result["stats"])
    print("\nClusters:")
    for c in result["clusters"]:
        print(f"  Cluster {c['cluster_id']}: {c['members']}  ring={c['is_cheating_ring']}")