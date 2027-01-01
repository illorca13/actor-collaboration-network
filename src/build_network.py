"""
build_network.py
----------------
Constructs a weighted, undirected actor collaboration graph from the
filtered IMDb DataFrames produced by load_data.py.

GRAPH DEFINITION:
    Nodes  = actors (identified by nconst, labelled by primaryName)
    Edges  = two actors appeared in the same movie
    Weight = number of movies they appeared in together

WHY WEIGHTED:
    Weight lets us distinguish strong collaborations (e.g. a director's
    regular cast) from accidental one-off co-appearances. Centrality
    measures and community detection both benefit from this signal.
"""

import networkx as nx
import pandas as pd
from itertools import combinations
from tqdm import tqdm


# Cap on how many of our top-N actors we count per movie.
# A movie with 40 actors from our list would create 40*39/2 = 780 edges.
# Capping at 20 keeps things clean and avoids inflating blockbuster movies.
MAX_ACTORS_PER_MOVIE = 20


def build_graph(
    principals_df: pd.DataFrame,
    names_df: pd.DataFrame,
) -> nx.Graph:
    """
    Build and return a weighted undirected NetworkX graph.

    Parameters
    ----------
    principals_df : DataFrame with columns [tconst, nconst, category]
    names_df      : DataFrame with columns [nconst, primaryName]

    Returns
    -------
    G : nx.Graph
        Nodes carry a 'name' attribute (actor's display name).
        Edges carry a 'weight' attribute (number of shared movies).
    """
    print("Building actor collaboration graph ...")

    # Build a lookup dict: nconst -> primaryName
    # This lets us label nodes with real names instead of IDs like 'nm0000115'
    id_to_name = dict(zip(names_df["nconst"], names_df["primaryName"]))

    # Create an empty undirected graph
    G = nx.Graph()

    # Add all actors as nodes with their display name as an attribute
    for nconst, name in id_to_name.items():
        G.add_node(nconst, name=name)

    print(f"    -> {G.number_of_nodes()} nodes added")

    # Group the actor-movie table by movie so we can find co-appearances
    grouped = principals_df.groupby("tconst")["nconst"].apply(list)

    edge_count = 0
    movies_processed = 0

    for tconst, actor_list in tqdm(grouped.items(), desc="    Processing movies", unit="movie"):

        # Only keep actors that are in our graph (safety check)
        # Use dict.fromkeys to deduplicate while preserving order —
        # IMDb occasionally credits the same person twice for one title,
        # which would create a self-loop (actor paired with themselves).
        actor_list = list(dict.fromkeys(a for a in actor_list if a in id_to_name))

        # Skip movies with fewer than 2 of our actors (no edge possible)
        if len(actor_list) < 2:
            continue

        # Cap the list to avoid combinatorial explosion from large ensembles
        actor_list = actor_list[:MAX_ACTORS_PER_MOVIE]

        # Generate every pair (combination of 2) from this movie's cast
        # combinations([A, B, C], 2) -> (A,B), (A,C), (B,C)
        for actor_a, actor_b in combinations(actor_list, 2):
            if G.has_edge(actor_a, actor_b):
                # Edge already exists — increase the weight
                G[actor_a][actor_b]["weight"] += 1
            else:
                # New collaboration — add the edge with weight 1
                G.add_edge(actor_a, actor_b, weight=1)
                edge_count += 1

        movies_processed += 1

    print(f"    -> {movies_processed:,} movies contributed edges")
    print(f"    -> {G.number_of_nodes()} nodes, {G.number_of_edges()} edges in graph")

    return G


def get_graph_summary(G: nx.Graph) -> dict:
    """
    Return a dictionary of basic graph statistics.

    These are the first numbers reported in the 'Setup' section
    of the academic report.
    """
    # The largest connected component (LCC) is the biggest cluster of
    # nodes all reachable from each other. Most analyses focus on the LCC.
    components = list(nx.connected_components(G))
    largest_cc = max(components, key=len)

    summary = {
        "nodes"               : G.number_of_nodes(),
        "edges"               : G.number_of_edges(),
        "connected_components": len(components),
        "largest_cc_size"     : len(largest_cc),
        "density"             : round(nx.density(G), 6),
        "avg_degree"          : round(
            sum(d for _, d in G.degree()) / G.number_of_nodes(), 2
        ),
    }

    return summary


def get_largest_component(G: nx.Graph) -> nx.Graph:
    """
    Return the subgraph of the largest connected component.

    WHY:
    Some centrality algorithms (betweenness) and small-world metrics
    are only well-defined on a connected graph. Using the LCC avoids
    errors and misleading results from isolated nodes.
    """
    largest_cc = max(nx.connected_components(G), key=len)
    # .copy() gives a standalone Graph, not just a view
    return G.subgraph(largest_cc).copy()
