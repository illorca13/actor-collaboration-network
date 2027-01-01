"""
main.py
-------
Entry point for the Actor Collaboration Network project.
Run this file to execute the full pipeline.

Usage:
    python main.py
"""

import argparse
import pandas as pd

from src.load_data import load_all
from src.build_network import build_graph, get_graph_summary, get_largest_component
from src.centrality import compute_all_centralities, save_centrality_table, print_top_actors
from src.communities import (detect_communities, build_community_dataframe,
                              summarise_communities, label_communities,
                              save_community_table)
from src.visualization import generate_all_plots
from src.network_analysis import (compute_small_world_metrics,
                                   print_small_world_report,
                                   save_small_world_table)

# ── Configuration ─────────────────────────────────────────────────────────────
DATA_DIR    = "data"   # relative path to the data folder
TOP_N       = 500      # number of most-active actors to include
# ─────────────────────────────────────────────────────────────────────────────


def demo_data():
    """Synthetic casts, with three clusters and bridge collaborations."""
    actors = [f"actor_{i:02d}" for i in range(36)]
    casts = [actors[i:i+12] for i in range(0, 36, 12)]
    casts += [[actors[0], actors[1], actors[12], actors[13]],
              [actors[12], actors[14], actors[24], actors[25]],
              [actors[0], actors[24], actors[26]], actors[:6]]
    rows = [(f"film_{i}", actor, "actor")
            for i, cast in enumerate(casts) for actor in cast]
    principals = pd.DataFrame(rows, columns=["tconst", "nconst", "category"])
    names = pd.DataFrame({"nconst": actors, "primaryName": actors})
    return principals, names


def main():
    parser = argparse.ArgumentParser(description="Actor collaboration network")
    parser.add_argument("--data-dir", default=DATA_DIR)
    parser.add_argument("--top-n", type=int, default=TOP_N)
    parser.add_argument("--demo", action="store_true", help="Run on synthetic casts")
    parser.add_argument("--original-labels", action="store_true",
                        help="Use manually assigned labels from the original study")
    args = parser.parse_args()
    if args.demo:
        principals, names = demo_data()
    else:
        _, principals, names = load_all(args.data_dir, top_n=args.top_n)

    # Stage 3: Build the graph
    G = build_graph(principals, names)

    # Print basic graph statistics
    summary = get_graph_summary(G)
    print("\nGraph Summary:")
    for key, value in summary.items():
        print(f"    {key:<25} {value}")

    # Extract largest connected component for downstream analysis
    G_lcc = get_largest_component(G)
    print(f"\nLargest connected component: {G_lcc.number_of_nodes()} nodes, "
          f"{G_lcc.number_of_edges()} edges")

    # Show the 5 strongest collaborations (highest edge weight)
    edges_by_weight = sorted(G.edges(data=True), key=lambda x: x[2]["weight"], reverse=True)
    print("\nTop 5 strongest collaborations (most shared movies):")
    for a, b, data in edges_by_weight[:5]:
        name_a = G.nodes[a]["name"]
        name_b = G.nodes[b]["name"]
        print(f"    {name_a} <-> {name_b}  (shared movies: {data['weight']})")

    # Stage 4: Centrality analysis
    print("\n" + "=" * 55)
    centrality_df = compute_all_centralities(G_lcc)
    print_top_actors(centrality_df, top_n=10)
    save_centrality_table(centrality_df, "results/tables")

    # Stage 5: Community detection
    print("\n" + "=" * 55)
    partition, modularity = detect_communities(G_lcc)
    community_df = build_community_dataframe(G_lcc, partition)
    community_df = label_communities(community_df, use_original_labels=args.original_labels and not args.demo)
    summarise_communities(community_df, centrality_df=centrality_df, top_n_actors=5)
    save_community_table(community_df, "results/tables")

    # Stage 6: Visualisations
    print("\n" + "=" * 55)
    generate_all_plots(G_lcc, community_df, centrality_df)

    # Stage 7: Small-world analysis
    print("\n" + "=" * 55)
    sw_metrics = compute_small_world_metrics(G_lcc)
    print_small_world_report(sw_metrics)
    save_small_world_table(sw_metrics, "results/tables")


if __name__ == "__main__":
    main()
