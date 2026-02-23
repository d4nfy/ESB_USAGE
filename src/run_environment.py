"""environment analysis: ozone, asthma, fleet % electric — state level"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["LOKY_MAX_CPU_COUNT"] = "4"

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.manifold import TSNE
from sklearn.decomposition import KernelPCA
from sklearn.mixture import GaussianMixture
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering

from clustering_utils import k_sweep, dbscan_sweep, plot_scores, plot_dbscan_sweep, scatter_2d

ROOT     = Path(__file__).resolve().parent.parent
RAW_FILE = ROOT / "data" / "ESB_v8.xlsx"
OUTPUTS  = ROOT / "outputs"
OUTPUTS.mkdir(exist_ok=True)

MISSING_LOGICAL = {"Not applicable"}
MISSING_DATA    = {"Missing value", "Blank cell", "TBD", "N/A", "NA", "", " "}

KEEP_COLS = [
    "0a. Has committed ESBs?",
    "1a. State",
    "1p. Locale broad type (name)",
    "2a. Total number of buses",
    "3a. Number of ESBs committed ",
    "3b. Number of delivered or operating ESBs",
    "3i. Percent of fleet that is electric",
    "5h. Ozone concentration",
    "5l. Average rate of asthma among adults aged 18 and older",
    "5o. EPA 2022 Clean School Bus Rebate Program prioritized school district?",
    "5p. EPA 2023 Clean School Bus Grant & Rebate Programs prioritized school district?",
    "6a. Has any expression of interest in ESBs?",
]

ALGOS = {
    "KMeans":        lambda k: KMeans(n_clusters=k, random_state=42),
    "GMM":           lambda k: GaussianMixture(n_components=k, random_state=42),
    "Agglomerative": lambda k: AgglomerativeClustering(n_clusters=k),
}


def load_data():
    df = (pd.read_excel(RAW_FILE, sheet_name="1. District-level data")
            .replace(list(MISSING_LOGICAL), "logical_na")
            .replace(list(MISSING_DATA), np.nan))

    df = df.loc[:, KEEP_COLS].copy()
    df.columns = [c[4:] for c in df.columns]
    df.columns = df.columns.str.strip().str.replace(" ", "_").str.lower()

    df.dropna(subset=["has_any_expression_of_interest_in_esbs?"], inplace=True)
    df.drop(columns=["number_of_esbs_committed"], inplace=True)

    # impute env cols
    for col in ["percent_of_fleet_that_is_electric",
                "ozone_concentration",
                "average_rate_of_asthma_among_adults_aged_18_and_older"]:
        df[col].fillna(df[col].median(), inplace=True)
    df["total_number_of_buses"].fillna(0.0, inplace=True)

    return df


def run():
    df     = load_data()
    X      = df.select_dtypes(include=[np.number]).values
    states = df["state"].values

    scaler   = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    k_values = range(2, 11)

    # score sweep on raw features
    scores = k_sweep(X_scaled, k_values, ALGOS)
    fig = plot_scores(k_values, scores)
    fig.savefig(OUTPUTS / "env_scores_raw.png", dpi=150); plt.close()

    df_db = dbscan_sweep(X_scaled, np.arange(0.5, 7, 0.2))
    fig   = plot_dbscan_sweep(df_db)
    fig.savefig(OUTPUTS / "env_dbscan_raw.png", dpi=150); plt.close()

    # final clusters on raw
    final = {
        "kmeans": KMeans(n_clusters=4, random_state=42).fit_predict(X_scaled),
        "gmm":    GaussianMixture(n_components=2, random_state=42).fit_predict(X_scaled),
        "agglo":  AgglomerativeClustering(n_clusters=9).fit_predict(X_scaled),
        "dbscan": DBSCAN(eps=4.9, min_samples=3).fit_predict(X_scaled),
    }

    emb = TSNE(2, perplexity=5, early_exaggeration=14, random_state=42).fit_transform(X_scaled)
    for name, labels in final.items():
        fig = scatter_2d(emb, labels, f"t-SNE {name}", annotations=states)
        fig.savefig(OUTPUTS / f"env_tsne_{name}.png", dpi=150); plt.close()

    # kernel pca
    X_kpca = KernelPCA(n_components=2, kernel="rbf", random_state=42).fit_transform(X_scaled)

    scores_k = k_sweep(X_kpca, k_values, ALGOS)
    fig = plot_scores(k_values, scores_k)
    fig.savefig(OUTPUTS / "env_scores_kpca.png", dpi=150); plt.close()

    df_db_k = dbscan_sweep(X_kpca, np.arange(0.01, 0.025, 0.001))
    fig     = plot_dbscan_sweep(df_db_k)
    fig.savefig(OUTPUTS / "env_dbscan_kpca.png", dpi=150); plt.close()

    final_k = {
        "kmeans": KMeans(n_clusters=4, random_state=42).fit_predict(X_kpca),
        "gmm":    GaussianMixture(n_components=4, random_state=42).fit_predict(X_kpca),
        "agglo":  AgglomerativeClustering(n_clusters=3).fit_predict(X_kpca),
        "dbscan": DBSCAN(eps=0.014, min_samples=3).fit_predict(X_kpca),
    }

    for name, labels in final_k.items():
        fig = scatter_2d(X_kpca, labels, f"KPCA {name}", annotations=states)
        fig.savefig(OUTPUTS / f"env_kpca_{name}.png", dpi=150); plt.close()

    emb_k = TSNE(2, perplexity=5, early_exaggeration=14, random_state=42).fit_transform(X_kpca)
    for name, labels in final_k.items():
        fig = scatter_2d(emb_k, labels, f"t-SNE KPCA {name}", annotations=states)
        fig.savefig(OUTPUTS / f"env_tsne_kpca_{name}.png", dpi=150); plt.close()

    print("environment analysis done")


if __name__ == "__main__":
    run()
