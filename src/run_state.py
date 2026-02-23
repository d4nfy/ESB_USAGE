"""state analysis: fleet composition and ridership ratios — state level"""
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
from scipy.cluster.hierarchy import dendrogram, linkage

from clustering_utils import k_sweep, dbscan_sweep, plot_scores, plot_dbscan_sweep, scatter_2d

ROOT     = Path(__file__).resolve().parent.parent
RAW_FILE = ROOT / "data" / "ESB_v8.xlsx"
OUTPUTS  = ROOT / "outputs"
OUTPUTS.mkdir(exist_ok=True)

MISSING_LOGICAL = {"Not applicable"}
MISSING_DATA    = {"Missing value", "Blank cell", "TBD", "N/A", "NA", "", " "}

FEATURES = [
    "Students_riding_ESBs",
    "Percent_mode_school_bus",
    "Total_students",
    "ESBs_per_1000_students",
    "Percent_students_using_ESBs",
    "Students_per_bus",
    "Students_per_ESB",
]

ALGOS = {
    "KMeans":        lambda k: KMeans(n_clusters=k, random_state=42),
    "GMM":           lambda k: GaussianMixture(n_components=k, random_state=42),
    "Agglomerative": lambda k: AgglomerativeClustering(n_clusters=k),
}


def load_data():
    sheet1 = (pd.read_excel(RAW_FILE, sheet_name="1. District-level data")
                .replace(list(MISSING_LOGICAL), "logical_na")
                .replace(list(MISSING_DATA), np.nan))
    sheet3 = (pd.read_excel(RAW_FILE, sheet_name="3. State-level data")
                .replace(list(MISSING_LOGICAL), "logical_na")
                .replace(list(MISSING_DATA), np.nan))

    df = sheet3[[
        "1a. State",
        "3a. Number of committed ESBs",
        "8a. Approximate total number of students riding ESBs",
        "8b. Number of persons, mode to school: school bus",
        "8c. Percent of persons, mode to school: school bus",
    ]].copy()
    df.columns = ["State", "Committed_ESBs", "Students_riding_ESBs",
                  "Persons_mode_school_bus", "Percent_mode_school_bus"]

    # agg buses from district sheet
    buses = (sheet1.groupby("1a. State")["2a. Total number of buses"]
                   .sum().reset_index()
                   .rename(columns={"1a. State": "State", "2a. Total number of buses": "Total_school_buses"}))
    df = df.merge(buses, on="State", how="left")

    # total students by state
    students = (sheet1.groupby("1a. State")["4b. Number of students in district"]
                      .sum().reset_index()
                      .rename(columns={"1a. State": "State",
                                       "4b. Number of students in district": "Total_students"}))
    df = df.merge(students, on="State", how="left")

    # ratio features, guard div by zero
    df["ESBs_per_1000_students"] = np.where(
        df["Total_students"] > 0,
        df["Committed_ESBs"] / df["Total_students"] * 1000, np.nan)

    df["Percent_students_using_ESBs"] = np.where(
        df["Total_students"] > 0,
        df["Students_riding_ESBs"] / df["Total_students"] * 100, np.nan)

    df["Students_per_bus"] = np.where(
        df["Total_school_buses"] > 0,
        df["Total_students"] / df["Total_school_buses"], np.nan)

    df["Students_per_ESB"] = df.apply(
        lambda r: r["Students_riding_ESBs"] / r["Committed_ESBs"]
        if r["Committed_ESBs"] and r["Committed_ESBs"] != 0 else np.nan, axis=1)

    df = df.dropna()
    return df[["State"] + FEATURES]


def run():
    df      = load_data()
    states  = df["State"].values
    X_sel   = df[FEATURES].values

    scaler   = StandardScaler()
    X_scaled = scaler.fit_transform(X_sel)
    k_values = range(2, 11)

    # score sweep on raw features
    scores = k_sweep(X_scaled, k_values, ALGOS)
    fig = plot_scores(k_values, scores)
    fig.savefig(OUTPUTS / "state_scores_raw.png", dpi=150); plt.close()

    df_db = dbscan_sweep(X_scaled, np.arange(0.5, 7, 0.2))
    fig   = plot_dbscan_sweep(df_db)
    fig.savefig(OUTPUTS / "state_dbscan_raw.png", dpi=150); plt.close()

    # final clusters on raw
    final = {
        "kmeans": KMeans(n_clusters=8, random_state=42).fit_predict(X_scaled),
        "gmm":    GaussianMixture(n_components=8, random_state=42).fit_predict(X_scaled),
        "agglo":  AgglomerativeClustering(n_clusters=9).fit_predict(X_scaled),
        "dbscan": DBSCAN(eps=5.7, min_samples=3).fit_predict(X_scaled),
    }

    emb = TSNE(2, perplexity=5, early_exaggeration=14, random_state=42).fit_transform(X_scaled)
    for name, labels in final.items():
        fig = scatter_2d(emb, labels, f"t-SNE {name}", annotations=states)
        fig.savefig(OUTPUTS / f"state_tsne_{name}.png", dpi=150); plt.close()

    # kernel pca
    X_kpca = KernelPCA(n_components=2, kernel="rbf", random_state=42).fit_transform(X_scaled)

    scores_k = k_sweep(X_kpca, k_values, ALGOS)
    fig = plot_scores(k_values, scores_k)
    fig.savefig(OUTPUTS / "state_scores_kpca.png", dpi=150); plt.close()

    df_db_k = dbscan_sweep(X_kpca, np.arange(0.01, 0.25, 0.01))
    fig     = plot_dbscan_sweep(df_db_k)
    fig.savefig(OUTPUTS / "state_dbscan_kpca.png", dpi=150); plt.close()

    final_k = {
        "kmeans": KMeans(n_clusters=10, random_state=42).fit_predict(X_kpca),
        "gmm":    GaussianMixture(n_components=10, random_state=42).fit_predict(X_kpca),
        "agglo":  AgglomerativeClustering(n_clusters=9).fit_predict(X_kpca),
        "dbscan": DBSCAN(eps=0.17, min_samples=3).fit_predict(X_kpca),
    }

    for name, labels in final_k.items():
        fig = scatter_2d(X_kpca, labels, f"KPCA {name}", annotations=states)
        fig.savefig(OUTPUTS / f"state_kpca_{name}.png", dpi=150); plt.close()

    # dendrogram on kpca
    linked = linkage(X_kpca, method="ward")
    fig, ax = plt.subplots(figsize=(12, 6))
    dendrogram(linked, labels=states, leaf_rotation=80, ax=ax)
    ax.set_title("dendrogram after KPCA")
    ax.set_xlabel("states")
    ax.set_ylabel("ward distance")
    plt.tight_layout()
    fig.savefig(OUTPUTS / "state_dendrogram.png", dpi=150); plt.close()

    emb_k = TSNE(2, perplexity=5, early_exaggeration=14, random_state=42).fit_transform(X_kpca)
    for name, labels in final_k.items():
        fig = scatter_2d(emb_k, labels, f"t-SNE KPCA {name}", annotations=states)
        fig.savefig(OUTPUTS / f"state_tsne_kpca_{name}.png", dpi=150); plt.close()

    print("state analysis done")


if __name__ == "__main__":
    run()
