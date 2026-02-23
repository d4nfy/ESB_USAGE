
"""shared scoring, sweeps, and plots for state-level analyses."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.spatial.distance import cdist
from sklearn.cluster import DBSCAN
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score


def dunn_index(X, labels):
    clusters = np.unique(labels)
    inter, intra = [], []
    for i in clusters:
        ci = X[labels == i]
        intra.append(np.max(cdist(ci, ci)))
        for j in clusters:
            if i < j:
                inter.append(np.min(cdist(ci, X[labels == j])))
    return np.min(inter) / np.max(intra)


def score_clusters(X, labels):
    if len(np.unique(labels)) < 2:
        return (np.nan,) * 4
    return (
        silhouette_score(X, labels),
        davies_bouldin_score(X, labels),
        calinski_harabasz_score(X, labels),
        dunn_index(X, labels),
    )


def k_sweep(X, k_values, estimators):
    """score kmeans/gmm/agglo over range of k.

    estimators: {name: fn(k) -> sklearn estimator}
    """
    scores = {n: {"silhouette": [], "davies": [], "calinski": [], "dunn": []}
              for n in estimators}
    for k in k_values:
        for name, fn in estimators.items():
            labels = fn(k).fit_predict(X)
            s, d, c, di = score_clusters(X, labels)
            scores[name]["silhouette"].append(s)
            scores[name]["davies"].append(d)
            scores[name]["calinski"].append(c)
            scores[name]["dunn"].append(di)
    return scores


def dbscan_sweep(X, eps_values, min_samples=3):
    rows = []
    for eps in eps_values:
        labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(X)
        n = len(set(labels)) - (1 if -1 in labels else 0)
        s, d, c, di = score_clusters(X, labels)
        rows.append({"eps": eps, "n_clusters": n,
                     "silhouette": s, "davies": d, "calinski": c, "dunn": di})
    return pd.DataFrame(rows)


def plot_scores(k_values, scores_dict):
    metrics = ["silhouette", "davies", "calinski", "dunn"]
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    for ax, metric in zip(axes.flatten(), metrics):
        for name, sc in scores_dict.items():
            ax.plot(k_values, sc[metric], marker="o", label=name)
        ax.set_title(metric)
        ax.set_xlabel("k")
        ax.legend()
        ax.grid(True)
    plt.tight_layout()
    return fig


def plot_dbscan_sweep(df):
    metrics = ["silhouette", "davies", "calinski", "dunn"]
    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    for ax, m in zip(axes.flatten(), metrics):
        ax.plot(df["eps"], df[m], marker="o")
        ax.set_title(m)
        ax.set_xlabel("eps")
        ax.grid(True)
    plt.tight_layout()
    return fig


def scatter_2d(X2d, labels, title, annotations=None):
    fig, ax = plt.subplots(figsize=(10, 8))
    palette = sns.color_palette("tab10", max(len(np.unique(labels)), 1) + 1)
    for label in np.unique(labels):
        mask = labels == label
        color = "k" if label == -1 else palette[label % len(palette)]
        ax.scatter(X2d[mask, 0], X2d[mask, 1],
                   label="outlier" if label == -1 else f"cluster {label}",
                   color=color, alpha=0.6, edgecolor="k")
        if annotations is not None:
            for i in np.where(mask)[0]:
                ax.text(X2d[i, 0] + 0.05, X2d[i, 1], annotations[i], fontsize=7, alpha=0.8)
    ax.set_title(title)
    ax.legend()
    ax.grid(True)
    plt.tight_layout()
    return fig
