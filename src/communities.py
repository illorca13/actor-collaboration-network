"""
communities.py
--------------
Detects communities in the actor collaboration graph using the Louvain
algorithm and analyses whether they correspond to genres or franchises.

WHAT IS A COMMUNITY:
    A community is a group of nodes that are more densely connected to
    each other than to the rest of the network. In an actor network,
    communities typically correspond to:
      - A film franchise (e.g. MCU, Fast & Furious)
      - A national cinema (e.g. Bollywood)
      - A genre cluster (e.g. horror, indie drama)
      - A director's recurring cast

THE LOUVAIN ALGORITHM:
    Louvain optimises 'modularity' — a score from -0.5 to 1.0 that
    measures how much better the community structure is compared to a
    random graph with the same degree sequence. Values above 0.3 are
    considered meaningful. The algorithm is fast and works well on
    weighted networks.

    Note: Louvain is non-deterministic. Results may vary slightly between
    runs. Set a random seed for reproducibility.
"""

import community as community_louvain   # python-louvain package
import networkx as nx
import pandas as pd
import os

RANDOM_SEED = 42   # makes Louvain results reproducible


def detect_communities(G: nx.Graph) -> tuple:
    """
    Run the Louvain algorithm on the graph and return community assignments.

    Parameters
    ----------
    G : nx.Graph  (should be the largest connected component)

    Returns
    -------
    partition : dict  {nconst -> community_id}
    modularity : float  quality score of the partition
    """
    print("Detecting communities with Louvain algorithm ...")

    # best_partition returns a dict: {node_id: community_id}
    # weight='weight' tells it to use our collaboration counts
    partition = community_louvain.best_partition(
        G,
        weight="weight",
        random_state=RANDOM_SEED,
    )

    modularity = community_louvain.modularity(partition, G, weight="weight")

    n_communities = len(set(partition.values()))
    print(f"    -> {n_communities} communities found")
    print(f"    -> Modularity score: {modularity:.4f}  "
          f"({'strong' if modularity > 0.3 else 'moderate'} community structure)")

    return partition, modularity


def build_community_dataframe(G: nx.Graph, partition: dict) -> pd.DataFrame:
    """
    Create a DataFrame with one row per actor showing their community
    assignment alongside their display name.

    Also computes community size so we can filter out tiny communities
    when labelling plots.
    """
    rows = []
    for node, comm_id in partition.items():
        rows.append({
            "nconst"      : node,
            "name"        : G.nodes[node].get("name", node),
            "community_id": comm_id,
        })

    df = pd.DataFrame(rows)

    # Add community size as a column (useful for filtering small communities)
    size_map = df["community_id"].value_counts().to_dict()
    df["community_size"] = df["community_id"].map(size_map)

    # Sort so the largest community is community 0
    # (Louvain assigns IDs arbitrarily; renumbering by size is more readable)
    size_order = df.groupby("community_id").size().sort_values(ascending=False)
    id_remap = {old: new for new, old in enumerate(size_order.index)}
    df["community_id"] = df["community_id"].map(id_remap)

    df = df.sort_values(["community_id", "name"]).reset_index(drop=True)
    return df


def summarise_communities(
    community_df: pd.DataFrame,
    centrality_df: pd.DataFrame = None,
    top_n_actors: int = 8,
) -> None:
    """
    Print a human-readable summary of each community.

    If centrality_df is provided, actors are ranked by PageRank within
    their community — so the 'key actors' shown are the most influential
    members, not just alphabetically first.

    If centrality_df is not provided, falls back to alphabetical order.
    """
    print("\nCommunity Summary (top actors per community by PageRank):")
    print("-" * 55)

    # Merge PageRank into community_df if available
    if centrality_df is not None:
        df = community_df.merge(
            centrality_df[["nconst", "pagerank"]],
            on="nconst",
            how="left"
        )
    else:
        df = community_df.copy()
        df["pagerank"] = 0  # fallback: no ranking

    for comm_id in sorted(df["community_id"].unique()):
        members = df[df["community_id"] == comm_id]
        size = len(members)
        label = members["community_label"].iloc[0] if "community_label" in members else str(comm_id)

        # Sort by PageRank descending — most influential first
        top_actors = (members.sort_values("pagerank", ascending=False)
                              ["name"].head(top_n_actors).tolist())
        names_str = ", ".join(top_actors)

        print(f"\n  {label}  ({size} actors)")
        print(f"    {names_str}")


def label_communities(community_df: pd.DataFrame, use_original_labels=False) -> pd.DataFrame:
    """
    Manually assign a human-readable label to each community after
    inspecting the summarise_communities() output.

    Edit the labels dict below once you have seen the summary output.
    This function exists so that your plots and report use descriptive
    labels rather than 'Community 0', 'Community 1', etc.

    HOW TO USE:
    1. Run summarise_communities() and look at the actor names.
    2. Identify what links each group (franchise, genre, nationality).
    3. Add an entry to the dict below: {community_id: "your label"}.
    4. Re-run main.py — labels will appear on all subsequent plots.
    """
    # ── Community labels identified from Louvain output ──────────────────────
    labels = {
        0: "Comedy / Ensemble",
        1: "Crime / Drama / Thriller",
        2: "Prestige Drama / Awards",
        3: "Bollywood",
        4: "Indie / Arthouse",
        5: "DC / Warner Bros",
        6: "MCU / Marvel",
        7: "Hunger Games",
    }
    # ─────────────────────────────────────────────────────────────────────────

    if not use_original_labels:
        labels = {}

    # Default label for any community not yet manually named
    community_df["community_label"] = community_df["community_id"].apply(
        lambda cid: labels.get(cid, f"Community {cid}")
    )
    return community_df


def save_community_table(community_df: pd.DataFrame, output_dir: str) -> None:
    """Save community assignments to results/tables/communities.csv."""
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, "communities.csv")
    community_df.to_csv(path, index=False)
    print(f"    -> Saved to {path}")
