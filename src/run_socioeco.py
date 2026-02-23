"""socioeconomic layer: base + income + hispanic share (10 features)"""
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
from sklearn_extra.cluster import KMedoids
from sklearn.metrics import silhouette_score
import umap.umap_ as umap
import hdbscan

from preprocessing import load_data, build_pipeline, OUTPUTS, SOCIOECO_VARS, SOCIOECO_COLS

OUTPUTS.mkdir(exist_ok=True)


def run():
    df   = load_data()
    feat = df[SOCIOECO_VARS].copy().rename(columns=SOCIOECO_COLS)
    prep, num = build_pipeline(feat)
    X = prep.fit_transform(feat)

    # tsne + kmedoids
    emb = TSNE(2, perplexity=30, init="pca", learning_rate="auto", random_state=42).fit_transform(X)
    km  = KMedoids(6, metric="manhattan", init="k-medoids++", random_state=42).fit(emb)
    sil = silhouette_score(emb, km.labels_, metric="manhattan")
    print(f"tsne sil k=6: {sil:.3f}")

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.scatterplot(x=emb[:,0], y=emb[:,1], hue=km.labels_, palette="Set2", s=60, alpha=.8, ax=ax)
    ax.set_title(f"t-SNE  k=6  sil={sil:.3f}")
    plt.tight_layout()
    fig.savefig(OUTPUTS / "tsne_socioeco.png", dpi=150); plt.close()

    feat["cluster"] = km.labels_
    profiles = feat.groupby("cluster").mean().round(3)
    profiles.to_csv(OUTPUTS / "profiles_socioeco.csv")
    print(profiles.to_string())

    # umap + hdbscan
    um  = umap.UMAP(n_neighbors=25, min_dist=.05, metric="manhattan", random_state=42).fit_transform(X)
    hdb = hdbscan.HDBSCAN(min_cluster_size=60, metric="manhattan").fit(um)
    mask = hdb.labels_ != -1
    if mask.any():
        print(f"umap sil: {silhouette_score(um[mask], hdb.labels_[mask], metric='manhattan'):.3f}")

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.scatterplot(x=um[:,0], y=um[:,1], hue=hdb.labels_, palette="Set2", s=50, alpha=.8, ax=ax)
    ax.set_title("UMAP + HDBSCAN")
    plt.tight_layout()
    fig.savefig(OUTPUTS / "umap_socioeco.png", dpi=150); plt.close()


if __name__ == "__main__":
    run()
