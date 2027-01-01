"""
network_analysis.py
-------------------
Computes global network statistics and tests whether the actor collaboration
network exhibits small-world properties.

SMALL-WORLD DEFINITION (Watts & Strogatz, 1998):
    A network is considered 'small-world' if it has:
      1. High clustering coefficient  C >> C_random
      2. Short average path length    L ≈  L_random

    Where C_random and L_random are the values expected for an equivalent
    Erdos-Renyi random graph with the same number of nodes and edges.

    The small-world coefficient sigma is defined as:
        sigma = (C / C_random) / (L / L_random)
    If sigma > 1, the network is small-world.
    Values of sigma >> 1 indicate strong small-world structure.

WHY IT MATTERS:
    Small-world structure in collaboration networks means:
    - Actors tend to form tight local clusters (high C)
    - Despite this, any actor can reach any other in very few steps (low L)
    This is the 'six degrees of separation' phenomenon.
"""

import networkx as nx
import numpy as np
import pandas as pd
import os


def compute_clustering(G: nx.Graph) -> float:
    """
    Average UNWEIGHTED clustering coefficient of the graph.

    The clustering coefficient of a node is the fraction of its neighbours
    that are also connected to each other (i.e. how 'cliquey' its local
    neighbourhood is). We average this over all nodes.

    WHY UNWEIGHTED HERE:
    The standard Watts-Strogatz small-world test uses unweighted clustering.
    NetworkX's weighted version normalises by max edge weight, which
    suppresses the value when weights are small integers (1-8 shared movies)
    and makes the network appear far less clustered than it truly is
    topologically. We report both values for transparency.

    A value close to 1 means every actor's co-stars all know each other.
    A value close to 0 means co-stars rarely share other connections.
    """
    return nx.average_clustering(G)   # unweighted


def compute_avg_path_length(G: nx.Graph) -> float:
    """
    Average shortest path length across all pairs of nodes.

    This is the 'degrees of separation' measure: on average, how many
    steps does it take to get from one actor to any other?

    NOTE: Only valid on a connected graph. Always pass the largest
    connected component (G_lcc) to this function.
    """
    return nx.average_shortest_path_length(G)


def build_random_graph(G: nx.Graph, seed: int = 42) -> nx.Graph:
    """
    Generate an Erdos-Renyi random graph with the same number of nodes
    and the same edge probability as G.

    WHY:
    The random graph is our 'null model' — what would the network look
    like if connections were placed at random? Comparing real metrics
    to the null model tells us how special the real structure is.

    Edge probability p = 2*|E| / (|V| * (|V|-1))
    (i.e. the density of the real graph)
    """
    n = G.number_of_nodes()
    p = nx.density(G)   # density = fraction of possible edges that exist
    return nx.erdos_renyi_graph(n, p, seed=seed)


def compute_small_world_metrics(G: nx.Graph) -> dict:
    """
    Compute the full set of small-world metrics and return as a dict.

    Steps:
        1. Compute C and L for the real graph
        2. Generate 5 random graphs and average their C_rand and L_rand
           (averaging over multiple realisations reduces noise)
        3. Compute sigma = (C / C_rand) / (L / L_rand)

    Returns a dict with all intermediate values so they can all be
    reported in the paper.
    """
    print("Computing small-world metrics ...")

    # ── Real graph ────────────────────────────────────────────────────────────
    print("    [1/3] Clustering coefficient (real graph) ...")
    C_real          = nx.average_clustering(G)            # unweighted (for sigma)
    C_real_weighted = nx.average_clustering(G, weight="weight")  # for reference

    print("    [2/3] Average path length (real graph, may take ~30s) ...")
    L_real = compute_avg_path_length(G)

    # ── Random graph baseline (average over 5 realisations) ──────────────────
    print("    [3/3] Random graph baseline (5 realisations) ...")
    n_trials = 5
    C_rand_list, L_rand_list = [], []

    for i in range(n_trials):
        R = build_random_graph(G, seed=i)

        # The random graph may not be fully connected; use the LCC
        lcc_nodes = max(nx.connected_components(R), key=len)
        R_lcc = R.subgraph(lcc_nodes).copy()

        C_rand_list.append(nx.average_clustering(R_lcc))   # unweighted baseline
        L_rand_list.append(nx.average_shortest_path_length(R_lcc))

    C_rand = float(np.mean(C_rand_list))
    L_rand = float(np.mean(L_rand_list))

    # ── Small-world coefficient ───────────────────────────────────────────────
    sigma = (C_real / C_rand) / (L_real / L_rand)

    results = {
        "nodes"                          : G.number_of_nodes(),
        "edges"                          : G.number_of_edges(),
        "density"                        : round(nx.density(G), 6),
        "clustering_real (unweighted)"   : round(C_real,          4),
        "clustering_real (weighted)"     : round(C_real_weighted,  4),
        "avg_path_length_real"           : round(L_real,           4),
        "clustering_random"              : round(C_rand,           4),
        "avg_path_length_random"         : round(L_rand,           4),
        "clustering_ratio (C/C_r)"       : round(C_real / C_rand,  3),
        "path_length_ratio (L/L_r)"      : round(L_real / L_rand,  3),
        "sigma (small-world coeff)"      : round(sigma,            3),
        "is_small_world"                 : sigma > 1,
    }

    return results


def print_small_world_report(metrics: dict) -> None:
    """Print a formatted report of the small-world analysis."""

    print("\n" + "=" * 55)
    print("  Small-World Analysis Report")
    print("=" * 55)

    for key, value in metrics.items():
        print(f"  {key:<35} {value}")

    print()
    sigma = metrics["sigma (small-world coeff)"]
    C_ratio = metrics["clustering_ratio (C/C_r)"]
    L_ratio = metrics["path_length_ratio (L/L_r)"]

    if sigma > 1:
        print("  VERDICT: Small-world network confirmed (sigma > 1)")
        print(f"  - Clustering is {C_ratio:.1f}x higher than a random graph")
        print(f"  - Path length is only {L_ratio:.2f}x that of a random graph")
        print("  - Actors form tight local clusters but remain globally reachable")
    else:
        print("  VERDICT: Network does not meet small-world criteria (sigma <= 1)")

    print("=" * 55)


def save_small_world_table(metrics: dict, output_dir: str) -> None:
    """Save the metrics dict to results/tables/small_world.csv."""
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, "small_world.csv")
    pd.DataFrame([metrics]).T.rename(columns={0: "value"}).to_csv(path)
    print(f"  -> Saved to {path}")
