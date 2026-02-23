# ESB Adoption Analysis

Multi-perspective clustering of U.S. school districts and states to guide EPA Clean School Bus Program ($5B BIL) outreach strategy.

## Perspectives

| Module | Author | Level | Angle |
|---|---|---|---|
| `economic_diversity` | danfy | district | adoption counts, EPA funding flags, income, race |
| `environment_analysis` | Mikhail Benali | state | ozone, asthma rates, fleet % electric |
| `state_analysis` | Maxence Kamionka | state | ESBs per 1k students, ridership, bus-to-student ratios |

## economic_diversity

```
data/ESB_v8.xlsx  (19k districts x 91 cols)
        |
        v
src/preprocessing.py
  slugify  yes/no encoding  Yeo-Johnson  RobustScaler
        |
        +-- run_base.py           8 feat   adoption + equity + funding
        +-- run_socioeco.py      10 feat   + income + hispanic %
        +-- run_demographics.py  14 feat   + poverty + race breakdown
                |
                +-- t-SNE  KMedoids (k=6, manhattan)
                +-- UMAP   HDBSCAN  (validation)
                        |
                        v
                  outputs/  (tsne_*.png  umap_*.png  profiles_*.csv)
```

## environment_analysis and state_analysis

```
data/ESB_v8.xlsx  (state-level + district-level sheets)
        |
        v
StandardScaler
        |
        +-- KMeans / GMM / Agglomerative / DBSCAN  (k sweep 2..10)
                |
                +-- raw features  ----+
                +-- Kernel PCA (rbf) -+-- same 4 algorithms
                +-- t-SNE (perplexity=5, early_exag=14)
                        |
                        v
  scores: Silhouette  Davies-Bouldin  Calinski-Harabasz  Dunn Index
```

Shared helpers for scoring, sweeps and plots live in `src/clustering_utils.py`.

## Quick start

```bash
pip install pandas numpy scikit-learn scipy matplotlib seaborn umap-learn hdbscan scikit-learn-extra openpyxl
python src/run_base.py
```

## Structure

```
src/
  preprocessing.py      economic_diversity: load, clean, feature defs
  clustering_utils.py   shared: scoring, k-sweep, dbscan sweep, plots
  run_base.py
  run_socioeco.py
  run_demographics.py
  run_environment.py
  run_state.py
notebooks/
  scenario_base.ipynb
  scenario_socioeco.ipynb
  scenario_demographics.ipynb
  environment_analysis.ipynb
  state_analysis.ipynb
data/            ESB_v8.xlsx + supplemental files
outputs/         generated plots + cluster profile CSVs
models/          saved checkpoints
old/             archived experiments (not tracked)
```

## Scenarios (economic_diversity)

| Script | Notebook | Features |
|---|---|---|
| `run_base.py` | `scenario_base.ipynb` | committed/operating buses, % electric, low-inc %, EPA flags, % nonwhite |
| `run_socioeco.py` | `scenario_socioeco.ipynb` | + median income, % hispanic |
| `run_demographics.py` | `scenario_demographics.ipynb` | + % poverty, free lunch, % Black, % Asian |

## Data source

Cotterman et al., *Dataset of U.S. Electric School Bus Adoption*, World Resources Institute / Electric School Bus Initiative, v8 (August 2024).

- Dataset: https://electricschoolbusinitiative.org/dataset-us-electric-school-bus-adoption
- Technical note: https://www.wri.org/research/technical-note-dataset-electric-school-bus-adoption-united-states
- EPA Clean School Bus Program: https://www.epa.gov/cleanschoolbus
