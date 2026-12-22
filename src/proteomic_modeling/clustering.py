import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score

from .preprocessing import pipeline


def cluster_proteins(
    x: pd.DataFrame, k: int = 2, seed: int = 42, umap: bool = False
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Explore protein profiles without using treatment or age labels."""
    z = pipeline().fit_transform(x)
    pca = PCA(2, random_state=seed)
    points = pd.DataFrame(pca.fit_transform(z), index=x.index, columns=["pc1", "pc2"])

    def fit(values, s):
        return KMeans(k, n_init=10, random_state=s).fit(values)

    model = fit(z, seed)
    points["cluster"] = model.labels_
    stability = []
    for s in range(seed + 1, seed + 11):
        sample = x.sample(frac=0.8, random_state=s)
        other = fit(z[x.index.get_indexer(sample.index)], s)
        stability.append(adjusted_rand_score(model.labels_, other.predict(z)))
    if umap:
        from umap import UMAP

        points[["u1", "u2"]] = UMAP(random_state=seed).fit_transform(z)
    return (
        points,
        pd.DataFrame(pca.components_.T, index=x.columns, columns=["pc1", "pc2"]),
        {
            "variance": pca.explained_variance_ratio_,
            "silhouette": silhouette_score(z, model.labels_),
            "stability": stability,
        },
    )
