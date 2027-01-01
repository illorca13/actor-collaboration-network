"""
centrality.py
-------------
Computes centrality measures for the actor collaboration graph and
returns results as a single ranked DataFrame.

MEASURES COMPUTED:
    degree_centrality    - fraction of other actors this actor is connected to
    weighted_strength    - sum of all edge weights (total collaborations)
    betweenness_centrality - fraction of shortest paths passing through this actor
    pagerank             - iterative importance score based on neighbors

WHY EACH MEASURE:
    Degree is the simplest — how many unique co-stars.
    Weighted strength rewards repeated collaboration, not just breadth.
    Betweenness identifies 'bridge' actors who connect different communities.
    PageRank rewards being connected to other well-connected actors.
    Together they give a multi-dimensional picture of influence.
"""

import networkx as nx
import pandas as pd
import os


def compute_degree_centrality(G: nx.Graph) -> dict:
    """
    Degree centrality = (number of neighbours) / (total nodes - 1)
    Ranges from 0 (isolated) to 1 (connected to everyone).
    """
    return nx.degree_centrality(G)


def compute_weighted_strength(G: nx.Graph) -> dict:
    """
    Weighted strength = sum of edge weights for each node.
    Unlike degree centrality, this counts how many total movie
    collaborations an actor has, not just how many unique co-stars.
    """
    strength = {}
    for node in G.nodes():
        strength[node] = sum(data["weight"] for _, _, data in G.edges(node, data=True))
    return strength


def compute_betweenness_centrality(G: nx.Graph) -> dict:
    """
    Betweenness centrality = fraction of all shortest paths (between
    every pair of nodes) that pass through this node.

    High betweenness = the actor is a 'bridge' or 'broker' — remove them
    and many actors lose their shortest route to each other.

    We use weight as distance here: lower weight = stronger tie = shorter
    path. So we pass weight='weight' with the reciprocal trick below.

    NOTE: For graphs with ~500 nodes this runs in a few seconds.
    For larger graphs (>5000 nodes) this can take minutes.
    """
    # networkx betweenness uses weights as distances (higher = longer path).
    # Our weights mean strength, so we use the reciprocal: 1/weight as distance.
    # This means strong collaborators are treated as "closer together".
    for u, v, data in G.edges(data=True):
        data["distance"] = 1.0 / data["weight"]

    return nx.betweenness_centrality(G, weight="distance", normalized=True)


def compute_pagerank(G: nx.Graph) -> dict:
    """
    PageRank assigns importance scores iteratively.
    An actor scores highly if they are connected to other high-scoring actors.
    Originally designed for web pages (Google), it works well on any network.
    """
    return nx.pagerank(G, weight="weight")


def compute_all_centralities(G: nx.Graph) -> pd.DataFrame:
    """
    Compute all four centrality measures and return a single DataFrame,
    sorted by PageRank (a good all-round importance measure).

    The 'name' column uses the display name stored on each node so the
    table is human-readable.

    Returns
    -------
    df : DataFrame with columns:
         name, degree_centrality, weighted_strength,
         betweenness_centrality, pagerank
    """
    print("Computing centrality measures ...")

    print("    [1/4] Degree centrality ...")
    degree     = compute_degree_centrality(G)

    print("    [2/4] Weighted strength ...")
    strength   = compute_weighted_strength(G)

    print("    [3/4] Betweenness centrality (may take a moment) ...")
    betweenness = compute_betweenness_centrality(G)

    print("    [4/4] PageRank ...")
    pagerank   = compute_pagerank(G)

    # Build one row per actor
    rows = []
    for node in G.nodes():
        rows.append({
            "nconst"               : node,
            "name"                 : G.nodes[node].get("name", node),
            "degree_centrality"    : round(degree[node],      6),
            "weighted_strength"    : strength[node],
            "betweenness_centrality": round(betweenness[node], 6),
            "pagerank"             : round(pagerank[node],     6),
        })

    df = pd.DataFrame(rows)

    # Sort by PageRank descending — good all-round ranking
    df = df.sort_values("pagerank", ascending=False).reset_index(drop=True)
    df.index += 1  # rank starts at 1, not 0

    print(f"    -> Done. {len(df)} actors ranked.")
    return df


def save_centrality_table(df: pd.DataFrame, output_dir: str) -> None:
    """
    Save the centrality DataFrame to results/tables/centrality.csv
    so it can be referenced in the report without re-running the code.
    """
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, "centrality.csv")
    df.to_csv(path, index_label="rank")
    print(f"    -> Saved to {path}")


def print_top_actors(df: pd.DataFrame, top_n: int = 10) -> None:
    """Print a formatted table of the top N actors for each measure."""

    measures = {
        "PageRank (overall influence)": "pagerank",
        "Degree Centrality (most co-stars)": "degree_centrality",
        "Weighted Strength (most collaborations)": "weighted_strength",
        "Betweenness Centrality (bridges)": "betweenness_centrality",
    }

    for label, col in measures.items():
        print(f"\n  Top {top_n} by {label}:")
        top = df.nlargest(top_n, col)[["name", col]]
        for _, row in top.iterrows():
            print(f"    {row['name']:<30} {row[col]:.6f}")
