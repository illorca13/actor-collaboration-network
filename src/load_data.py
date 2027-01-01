"""
load_data.py
------------
Loads and filters the four IMDb TSV datasets into a clean DataFrame
that is ready for building the actor collaboration network.

WHY THIS APPROACH:
- title.principals.tsv.gz is huge (~80M+ rows). Loading it all at once
  would likely crash or freeze. We use chunked reading + early filtering.
- We filter to movies only (no TV series, shorts, etc.)
- We filter to a date range and top-N actors to keep the graph manageable.
"""

import os
import pandas as pd
from tqdm import tqdm  # progress bars so we can see what's happening


# ── Constants you can adjust ─────────────────────────────────────────────────
MIN_YEAR       = 2010   # only movies released from this year onward
TOP_N_ACTORS   = 500    # how many of the most prolific actors to keep
CHUNK_SIZE     = 500_000  # rows read at a time from title.principals
MIN_VOTES      = 10000  # minimum IMDb ratings a movie must have to be included
                        # 10k filters out anime dubs, DTV, and obscure low-budget titles
                        # leaving mainstream theatrical releases with real audiences
# ─────────────────────────────────────────────────────────────────────────────


def dataset_path(data_dir: str, name: str) -> str:
    """Accept either the original gzip archive or an extracted TSV."""
    path = os.path.join(data_dir, "raw", name + ".tsv")
    return path if os.path.exists(path) else path + ".gz"


def load_ratings(data_dir: str, min_votes: int = MIN_VOTES) -> set:
    """
    Load title.ratings.tsv and return the set of movie IDs that have
    at least min_votes ratings on IMDb.

    WHY:
    Without this filter, the 'most prolific' actors by raw count are
    often straight-to-video or low-budget actors who appear in hundreds
    of obscure films. Filtering by vote count keeps only movies that
    real audiences have actually watched and rated.
    """
    path = dataset_path(data_dir, "title.ratings")
    print(f"[0/3] Loading ratings filter from {path} ...")

    df = pd.read_csv(
        path,
        sep="\t",
        usecols=["tconst", "numVotes"],
        na_values=["\\N"],
        low_memory=False,
    )

    df = df[df["numVotes"] >= min_votes]
    popular_ids = set(df["tconst"])
    print(f"    -> {len(popular_ids):,} movies have >= {min_votes:,} votes")
    return popular_ids


def load_movies(data_dir: str, popular_ids: set = None) -> pd.DataFrame:
    """
    Load title.basics.tsv and return only theatrical movies after MIN_YEAR.
    If popular_ids is provided, also filter to only those rated movies.

    Columns kept:
        tconst       - unique movie ID (e.g. 'tt0123456')
        titleType    - type of title; we keep only 'movie'
        primaryTitle - the movie's name
        startYear    - release year
        genres       - comma-separated genres string
    """
    path = dataset_path(data_dir, "title.basics")
    print(f"[1/3] Loading movies from {path} ...")

    df = pd.read_csv(
        path,
        sep="\t",
        usecols=["tconst", "titleType", "primaryTitle", "startYear", "genres"],
        na_values=["\\N"],
        dtype={"startYear": "str"},
        low_memory=False,
    )

    # Keep only full-length theatrical movies
    df = df[df["titleType"] == "movie"].copy()

    # Convert year to numeric (rows with missing year become NaN and are dropped)
    df["startYear"] = pd.to_numeric(df["startYear"], errors="coerce")
    df = df.dropna(subset=["startYear"])
    df["startYear"] = df["startYear"].astype(int)

    # Filter to our date range
    df = df[df["startYear"] >= MIN_YEAR].copy()

    # Apply ratings filter if provided
    if popular_ids is not None:
        before = len(df)
        df = df[df["tconst"].isin(popular_ids)].copy()
        print(f"    -> {len(df):,} movies after year + ratings filter (removed {before - len(df):,})")
    else:
        print(f"    -> {len(df):,} movies found after {MIN_YEAR}")

    return df.reset_index(drop=True)


def load_principals(data_dir: str, valid_movie_ids: set) -> pd.DataFrame:
    """
    Load title.principals.tsv.gz in chunks and keep only actors/actresses
    that appear in our filtered movie set.

    WHY CHUNKING:
    This file has 80-90 million rows. Reading it all at once requires
    several GB of RAM. By reading 500k rows at a time and filtering
    immediately, we only ever hold a small slice in memory.

    Columns kept:
        tconst   - movie ID (links back to movies DataFrame)
        nconst   - actor ID (links to name.basics)
        category - role type; we keep 'actor' and 'actress'
    """
    path = dataset_path(data_dir, "title.principals")
    print(f"[2/3] Loading principals from {path} (chunked) ...")

    chunks = []
    total_rows_read = 0

    # pd.read_csv with chunksize returns an iterator — one chunk at a time
    reader = pd.read_csv(
        path,
        sep="\t",
        usecols=["tconst", "nconst", "category"],
        na_values=["\\N"],
        chunksize=CHUNK_SIZE,
        low_memory=False,
    )

    for chunk in tqdm(reader, desc="    Reading chunks", unit="chunk"):
        total_rows_read += len(chunk)

        # Keep only actors/actresses (not directors, writers, etc.)
        chunk = chunk[chunk["category"].isin(["actor", "actress"])]

        # Keep only rows for our filtered movies
        chunk = chunk[chunk["tconst"].isin(valid_movie_ids)]

        if not chunk.empty:
            chunks.append(chunk)

    df = pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame()
    print(f"    -> {total_rows_read:,} rows scanned, {len(df):,} actor-movie pairs kept")
    return df


def filter_top_actors(principals_df: pd.DataFrame, top_n: int = TOP_N_ACTORS) -> pd.DataFrame:
    """
    Keep only the top_n most prolific actors (most movie appearances).

    WHY:
    Using all actors would create a network with millions of nodes and
    edges — impossible to visualise and slow to compute. The most active
    actors form a dense, interesting core of the network.
    """
    # Count how many movies each actor appears in
    movie_counts = principals_df["nconst"].value_counts()

    # Take the top N actor IDs
    top_actor_ids = set(movie_counts.head(top_n).index)

    filtered = principals_df[principals_df["nconst"].isin(top_actor_ids)].copy()
    print(f"    -> Filtered to top {top_n} actors: {len(filtered):,} actor-movie pairs remain")
    return filtered


def load_names(data_dir: str, valid_actor_ids: set) -> pd.DataFrame:
    """
    Load name.basics.tsv.gz and return display names for our actor IDs.

    Columns kept:
        nconst      - actor ID
        primaryName - actor's full name (e.g. 'Tom Hanks')
    """
    path = dataset_path(data_dir, "name.basics")
    print(f"[3/3] Loading actor names from {path} ...")

    df = pd.read_csv(
        path,
        sep="\t",
        usecols=["nconst", "primaryName"],
        na_values=["\\N"],
        low_memory=False,
    )

    df = df[df["nconst"].isin(valid_actor_ids)].copy()
    print(f"    -> {len(df):,} actor names loaded")
    return df.reset_index(drop=True)


def load_all(data_dir: str, top_n: int = TOP_N_ACTORS) -> tuple:
    """
    Master function: runs the full load-and-filter pipeline.

    Returns:
        movies_df     - filtered movies with genre info
        principals_df - actor-movie pairs (only top actors, only our movies)
        names_df      - actor ID -> real name mapping

    HOW TO USE:
        from src.load_data import load_all
        movies, principals, names = load_all("data", top_n=200)
    """
    print("=" * 55)
    print("  IMDb Data Loading Pipeline")
    print("=" * 55)

    # Step 0: ratings filter (keeps only widely-watched movies)
    popular_ids = load_ratings(data_dir, min_votes=MIN_VOTES)

    # Step 1: movies (filtered by year AND ratings)
    movies_df = load_movies(data_dir, popular_ids=popular_ids)
    valid_movie_ids = set(movies_df["tconst"])

    # Step 2: principals (chunked, filtered to our movies)
    principals_df = load_principals(data_dir, valid_movie_ids)

    # Step 3: keep only top N actors
    principals_df = filter_top_actors(principals_df, top_n=top_n)
    valid_actor_ids = set(principals_df["nconst"])

    # Step 4: actor names
    names_df = load_names(data_dir, valid_actor_ids)

    print("\n  Summary")
    print(f"  Movies  : {len(movies_df):,}")
    print(f"  Actors  : {len(names_df):,}")
    print(f"  Pairs   : {len(principals_df):,}")
    print("=" * 55)

    return movies_df, principals_df, names_df
