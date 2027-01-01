"""
visualization.py
----------------
All plotting functions for the actor collaboration network analysis.

PLOTS PRODUCED:
    1. network_graph.png       - nodes coloured by community, sized by PageRank
    2. centrality_bars.png     - top 15 actors per centrality measure (4 subplots)
    3. community_sizes.png     - bar chart of how many actors per community
    4. degree_distribution.png - histogram + log-log plot of degree distribution

HOW FIGURES ARE SAVED:
    All figures are saved to results/figures/ at 150 DPI — high enough for
    a report PDF but not so large that the files are huge.
"""

import os
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# Use a clean style for all plots
plt.style.use("seaborn-v0_8-whitegrid")

FIGURES_DIR = "results/figures"

# Colour palette for up to 10 communities
# These colours are distinct and print-friendly
COMMUNITY_COLORS = [
    "#E63946",  # red         - Comedy / Ensemble
    "#457B9D",  # steel blue  - Crime / Drama / Thriller
    "#2A9D8F",  # teal        - Prestige Drama
    "#F4A261",  # orange      - Bollywood
    "#8338EC",  # purple      - Indie / Arthouse
    "#3A86FF",  # blue        - DC / Warner Bros
    "#FB5607",  # deep orange - MCU / Marvel
    "#06D6A0",  # mint green  - Hunger Games
    "#FFBE0B",  # yellow      - spare
    "#8D99AE",  # grey        - spare
]


# ── Helper ────────────────────────────────────────────────────────────────────

def _ensure_dir():
    os.makedirs(FIGURES_DIR, exist_ok=True)


# ── Plot 1: Network Graph ─────────────────────────────────────────────────────

def plot_network(
    G: nx.Graph,
    community_df: pd.DataFrame,
    centrality_df: pd.DataFrame,
    top_label_n: int = 20,
) -> None:
    """
    Draw the full network graph:
      - Node colour   = community
      - Node size     = PageRank (scaled for visibility)
      - Edge thickness = edge weight (capped for readability)
      - Labels        = top_label_n actors by PageRank only
                        (labelling all 500 would be unreadable)

    WHY SPRING LAYOUT:
    The Fruchterman-Reingold 'spring' layout places strongly-connected
    nodes close together and weakly-connected nodes far apart. This
    means communities will naturally cluster visually, even before
    we colour them.

    NOTE: Layout computation for 500 nodes takes ~30–60 seconds.
    """
    _ensure_dir()
    print("  [1/4] Drawing network graph (layout may take ~60s) ...")

    # Build lookup dicts keyed by nconst
    comm_map  = dict(zip(community_df["nconst"], community_df["community_id"]))
    label_map = dict(zip(community_df["nconst"], community_df["community_label"]))
    pr_map    = dict(zip(centrality_df["nconst"], centrality_df["pagerank"]))

    # Assign colour and size to each node
    node_colors = [COMMUNITY_COLORS[comm_map.get(n, 0) % len(COMMUNITY_COLORS)]
                   for n in G.nodes()]
    # Scale PageRank to a visible node size range (50–600)
    pr_values   = np.array([pr_map.get(n, 0) for n in G.nodes()])
    node_sizes  = 50 + (pr_values / pr_values.max()) * 550

    # Edge width scaled by weight, capped at 3 so thick edges don't dominate
    edge_weights = [min(d["weight"], 6) * 0.4 for _, _, d in G.edges(data=True)]

    # Compute layout — seed makes it reproducible
    pos = nx.spring_layout(G, seed=42, k=0.35, iterations=80)

    # Only label the top N actors by PageRank
    top_actors = set(centrality_df.nlargest(top_label_n, "pagerank")["nconst"])
    labels = {n: G.nodes[n].get("name", n) for n in G.nodes() if n in top_actors}

    fig, ax = plt.subplots(figsize=(18, 14))

    nx.draw_networkx_edges(G, pos, ax=ax,
                           width=edge_weights, alpha=0.25, edge_color="#AAAAAA")

    nx.draw_networkx_nodes(G, pos, ax=ax,
                           node_color=node_colors,
                           node_size=node_sizes,
                           alpha=0.90)

    nx.draw_networkx_labels(G, pos, labels, ax=ax,
                            font_size=7, font_weight="bold", font_color="#1a1a1a")

    # Build a legend from the unique community labels in the data
    seen = {}
    for nconst, cid in comm_map.items():
        label = label_map.get(nconst, f"Community {cid}")
        if cid not in seen:
            seen[cid] = label
    legend_patches = [
        mpatches.Patch(color=COMMUNITY_COLORS[cid % len(COMMUNITY_COLORS)], label=lbl)
        for cid, lbl in sorted(seen.items())
    ]
    ax.legend(handles=legend_patches, loc="lower left",
              fontsize=9, title="Community", title_fontsize=10,
              framealpha=0.9)

    ax.set_title("Actor Collaboration Network\n(node size = PageRank, colour = community)",
                 fontsize=15, fontweight="bold", pad=15)
    ax.axis("off")
    plt.tight_layout()

    path = os.path.join(FIGURES_DIR, "network_graph.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"      -> Saved {path}")


# ── Plot 2: Centrality Bar Charts ─────────────────────────────────────────────

def plot_centrality_bars(centrality_df: pd.DataFrame, top_n: int = 15) -> None:
    """
    Four horizontal bar charts showing the top N actors for each
    centrality measure. Laid out as a 2x2 grid.

    WHY HORIZONTAL:
    Actor names are long. Horizontal bars give them space without
    rotating labels.
    """
    _ensure_dir()
    print("  [2/4] Drawing centrality bar charts ...")

    measures = [
        ("pagerank",              "PageRank",                "#3A86FF"),
        ("degree_centrality",     "Degree Centrality",       "#E63946"),
        ("weighted_strength",     "Weighted Strength",       "#2A9D8F"),
        ("betweenness_centrality","Betweenness Centrality",  "#F4A261"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(16, 14))
    axes = axes.flatten()

    for ax, (col, title, color) in zip(axes, measures):
        top = centrality_df.nlargest(top_n, col)[["name", col]].iloc[::-1]
        ax.barh(top["name"], top[col], color=color, alpha=0.85, edgecolor="white")
        ax.set_title(f"Top {top_n} by {title}", fontsize=12, fontweight="bold")
        ax.set_xlabel(title, fontsize=10)
        ax.tick_params(axis="y", labelsize=9)
        ax.spines[["top", "right"]].set_visible(False)

    fig.suptitle("Actor Centrality Rankings", fontsize=16, fontweight="bold", y=1.01)
    plt.tight_layout()

    path = os.path.join(FIGURES_DIR, "centrality_bars.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"      -> Saved {path}")


# ── Plot 3: Community Sizes ───────────────────────────────────────────────────

def plot_community_sizes(community_df: pd.DataFrame) -> None:
    """
    Horizontal bar chart showing how many actors belong to each community.
    Coloured consistently with the network graph.
    """
    _ensure_dir()
    print("  [3/4] Drawing community size chart ...")

    counts = (community_df.groupby(["community_id", "community_label"])
              .size()
              .reset_index(name="count")
              .sort_values("count", ascending=True))

    colors = [COMMUNITY_COLORS[cid % len(COMMUNITY_COLORS)]
              for cid in counts["community_id"]]

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(counts["community_label"], counts["count"],
                   color=colors, alpha=0.88, edgecolor="white")

    # Label each bar with its count
    for bar, count in zip(bars, counts["count"]):
        ax.text(bar.get_width() + 1, bar.get_y() + bar.get_height() / 2,
                str(count), va="center", fontsize=10)

    ax.set_xlabel("Number of Actors", fontsize=11)
    ax.set_title("Community Sizes (Louvain Detection)", fontsize=13, fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()

    path = os.path.join(FIGURES_DIR, "community_sizes.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"      -> Saved {path}")


# ── Plot 4: Degree Distribution ───────────────────────────────────────────────

def plot_degree_distribution(G: nx.Graph) -> None:
    """
    Two subplots:
      Left  - histogram of degree values (how many co-stars each actor has)
      Right - log-log scatter plot to check for power-law behaviour

    WHY LOG-LOG:
    Many real-world networks follow a power-law degree distribution:
    P(k) ~ k^(-gamma). On a log-log plot, a power law appears as a
    straight line. A straight line is suggestive but does not establish a scale-free network
    without formal model comparison.
    """
    _ensure_dir()
    print("  [4/4] Drawing degree distribution ...")

    degrees = sorted([d for _, d in G.degree()], reverse=True)
    degree_counts = pd.Series(degrees).value_counts().sort_index()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Left: histogram
    ax1.hist(degrees, bins=30, color="#457B9D", alpha=0.85, edgecolor="white")
    ax1.set_xlabel("Degree (number of co-stars)", fontsize=11)
    ax1.set_ylabel("Number of Actors", fontsize=11)
    ax1.set_title("Degree Distribution", fontsize=12, fontweight="bold")
    ax1.spines[["top", "right"]].set_visible(False)

    # Right: log-log
    ax2.scatter(degree_counts.index, degree_counts.values,
                color="#E63946", alpha=0.75, s=30, edgecolors="none")
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlabel("Degree k (log scale)", fontsize=11)
    ax2.set_ylabel("Count P(k) (log scale)", fontsize=11)
    ax2.set_title("Degree Distribution (Log-Log Scale)", fontsize=12, fontweight="bold")
    ax2.spines[["top", "right"]].set_visible(False)

    fig.suptitle("Actor Degree Distribution", fontsize=14, fontweight="bold")
    plt.tight_layout()

    path = os.path.join(FIGURES_DIR, "degree_distribution.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"      -> Saved {path}")


# ── Plot 5: Hollywood-only network (Bollywood excluded) ───────────────────────

def plot_network_hollywood_only(
    G: nx.Graph,
    community_df: pd.DataFrame,
    centrality_df: pd.DataFrame,
    exclude_label: str = "Bollywood",
    top_label_n: int = 25,
) -> None:
    """
    Draw the network graph with one community removed.
    By default removes Bollywood so the Hollywood core is clearly visible.

    This gives a cleaner view of which actors are central and influential
    within the Hollywood portion of the network, without the Bollywood
    cluster pulling the layout apart.

    Parameters
    ----------
    exclude_label : community_label string to remove (default "Bollywood")
    top_label_n   : how many actor names to show as labels
    """
    _ensure_dir()
    print(f"  [5/5] Drawing Hollywood-only network (excluding {exclude_label}) ...")

    # Get the nconst IDs of actors to EXCLUDE
    exclude_ids = set(
        community_df[community_df["community_label"] == exclude_label]["nconst"]
    )

    # Build a subgraph with those actors removed
    keep_nodes = [n for n in G.nodes() if n not in exclude_ids]
    G_sub = G.subgraph(keep_nodes).copy()

    # Rebuild lookup dicts for the subgraph only
    sub_community  = community_df[community_df["nconst"].isin(keep_nodes)]
    comm_map   = dict(zip(sub_community["nconst"], sub_community["community_id"]))
    label_map  = dict(zip(sub_community["nconst"], sub_community["community_label"]))

    # Filter centrality to subgraph actors only
    sub_centrality = centrality_df[centrality_df["nconst"].isin(keep_nodes)]
    pr_map     = dict(zip(sub_centrality["nconst"], sub_centrality["pagerank"]))

    # Node colours and sizes
    node_colors = [COMMUNITY_COLORS[comm_map.get(n, 0) % len(COMMUNITY_COLORS)]
                   for n in G_sub.nodes()]
    pr_values   = np.array([pr_map.get(n, 0) for n in G_sub.nodes()])
    if pr_values.max() > 0:
        node_sizes = 60 + (pr_values / pr_values.max()) * 600
    else:
        node_sizes = [100] * len(pr_values)

    edge_weights = [min(d["weight"], 6) * 0.4 for _, _, d in G_sub.edges(data=True)]

    # Recompute layout on the subgraph — nodes spread out more without Bollywood
    pos = nx.spring_layout(G_sub, seed=42, k=0.4, iterations=100)

    # Label the top N actors by betweenness centrality within the subgraph
    # WHY BETWEENNESS: this plot's purpose is to show bridge actors between
    # communities. Betweenness labels exactly those people — the ones
    # sitting visually between clusters in the layout.
    top_actors = set(sub_centrality.nlargest(top_label_n, "betweenness_centrality")["nconst"])
    labels = {n: G_sub.nodes[n].get("name", n) for n in G_sub.nodes() if n in top_actors}

    fig, ax = plt.subplots(figsize=(18, 14))

    nx.draw_networkx_edges(G_sub, pos, ax=ax,
                           width=edge_weights, alpha=0.25, edge_color="#AAAAAA")
    nx.draw_networkx_nodes(G_sub, pos, ax=ax,
                           node_color=node_colors,
                           node_size=node_sizes,
                           alpha=0.90)
    nx.draw_networkx_labels(G_sub, pos, labels, ax=ax,
                            font_size=7.5, font_weight="bold", font_color="#1a1a1a")

    # Legend — exclude the removed community
    seen = {}
    for nconst, cid in comm_map.items():
        lbl = label_map.get(nconst, f"Community {cid}")
        if cid not in seen:
            seen[cid] = lbl
    legend_patches = [
        mpatches.Patch(color=COMMUNITY_COLORS[cid % len(COMMUNITY_COLORS)], label=lbl)
        for cid, lbl in sorted(seen.items())
    ]
    ax.legend(handles=legend_patches, loc="lower left",
              fontsize=9, title="Community", title_fontsize=10,
              framealpha=0.9)

    ax.set_title(
        f"Actor Collaboration Network — Hollywood Core ({exclude_label} excluded)\n"
        "(node size = PageRank, colour = community)",
        fontsize=14, fontweight="bold", pad=15
    )
    ax.axis("off")
    plt.tight_layout()

    path = os.path.join(FIGURES_DIR, "network_hollywood_only.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"      -> Saved {path}")


# ── Master function ───────────────────────────────────────────────────────────

def generate_all_plots(
    G: nx.Graph,
    community_df: pd.DataFrame,
    centrality_df: pd.DataFrame,
) -> None:
    """Run all five plots in sequence."""
    print("\nGenerating visualisations ...")
    plot_network(G, community_df, centrality_df)
    plot_centrality_bars(centrality_df)
    plot_community_sizes(community_df)
    plot_degree_distribution(G)
    if "Bollywood" in set(community_df["community_label"]):
        plot_network_hollywood_only(G, community_df, centrality_df)
    print(f"\n  All plots saved to {FIGURES_DIR}/")
