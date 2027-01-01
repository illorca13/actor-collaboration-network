# Actor Collaboration Network

A network science project from my bachelor's degree, investigating how actors are connected through shared film appearances. I used IMDb metadata to build a weighted graph and study centrality, community structure and small-world properties.

![Synthetic demonstration of the weighted actor collaboration graph](demo-network.png)

*Illustrative graph from the repository's synthetic demo. Node colour indicates a detected community, node size indicates PageRank, and edge thickness reflects shared films.*

## Method

- Filter feature films released from 2010 onward with at least 10,000 IMDb votes.
- Select the 500 most prolific credited actors in that filtered sample.
- Connect actors who share a film; edge weights count shared films.
- Compare degree centrality, weighted strength, betweenness (using reciprocal edge weight as distance) and PageRank.
- Detect communities using weighted Louvain and compare small-world metrics with five density-matched Erdős–Rényi random graphs.

## Results

The original 2026 study reported the following aggregate network statistics:

| Metric | Actor network | Random baseline |
| --- | ---: | ---: |
| Nodes | 500 | 500 |
| Edges | 8,428 | Density-matched |
| Unweighted clustering | 0.2040 | 0.0675 |
| Average shortest path | 2.3038 | 2.0266 |

The reported small-world coefficient was **2.657**. The actor network was about three times more clustered than the random baseline while typical path lengths remained relatively short. This is evidence of small-world structure for the selected sample, not a claim about all actors or film collaborations.

Community interpretations in the original study were assigned manually after inspecting the Louvain partition. The default pipeline uses generic community labels, as the original labels may not generalize to a new data snapshot. Centrality measures describe position in the sampled graph, not objective fame or influence.

## Run

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py --demo
```

The synthetic demo requires no IMDb files and generates the centrality tables, community assignments, network figures and small-world metrics under `results/`.

For the original analysis, acquire the datasets separately from the [IMDb non-commercial datasets](https://developer.imdb.com/non-commercial-datasets/) and place them in `data/raw/`:

- `title.basics.tsv.gz`
- `title.principals.tsv.gz`
- `name.basics.tsv.gz`
- `title.ratings.tsv.gz`

Both compressed and extracted TSV files are supported.

```bash
python main.py --top-n 500
```

Raw IMDb data, per-actor result tables and original data-derived figures are not included. The reported aggregate figures come from the original study; the full IMDb pipeline has not been rerun for publication.

## Code

- `src/load_data.py` — chunked filtering and data preparation.
- `src/build_network.py` — graph construction.
- `src/centrality.py` — node ranking measures.
- `src/communities.py` — community detection.
- `src/network_analysis.py` — small-world comparison.
- `src/visualization.py` — figures.
- `main.py` — analysis pipeline and synthetic demo.
