"""Explore clusters in habit space, then characterize their measured outcomes."""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from src.nhanes.cohort import CONTINUOUS, NAMES, SEED, SEGMENT


def analyze(frame):
    """Cluster complete four-habit profiles and describe outcomes after assignment.

    Returns diagnostics, variable-by-component loadings, aggregate profiles,
    person-by-component scores and aligned labels. PCA supplies the projection;
    KMeans uses all four standardized habit coordinates.
    """
    sample = frame.dropna(subset=SEGMENT).copy()
    values = sample[SEGMENT].to_numpy()
    standard = StandardScaler().fit_transform(values)
    pca = PCA().fit(standard)
    scores = pca.transform(standard)
    loadings = pd.DataFrame(pca.components_.T * np.sqrt(pca.explained_variance_),
                            index=SEGMENT, columns=[f"PC{i+1}" for i in range(len(SEGMENT))])
    rng = np.random.default_rng(SEED)
    # Compare candidate k on the same people. Refit scaling in each 80% draw
    # to include preprocessing in the stability check; ARI is invariant to label IDs.
    evaluate = rng.choice(len(sample), size=min(1500, len(sample)), replace=False)
    partitions, candidates = {}, []
    for k in range(2, 7):
        labels = KMeans(n_clusters=k, n_init=20, random_state=SEED).fit_predict(standard)
        partitions[k] = labels
        stabilities = []
        for seed in (7, 2026, 31415):
            ids = np.random.default_rng(seed).choice(len(values), int(0.8*len(values)), replace=False)
            subsample = StandardScaler().fit_transform(values[ids])
            other = KMeans(n_clusters=k, n_init=20, random_state=seed).fit_predict(subsample)
            stabilities.append(float(adjusted_rand_score(labels[ids], other)))
        candidates.append(dict(k=k, silhouette=float(silhouette_score(standard[evaluate], labels[evaluate])),
                               ari=stabilities, ari_min=min(stabilities), ari_median=float(np.median(stabilities))))
    best = max(candidates, key=lambda row: row["silhouette"])
    # Order nominal group labels by mean symptom score so reported IDs can be interpreted.
    raw_labels = partitions[best["k"]]
    order = sample.groupby(raw_labels).symptoms.mean().sort_values().index
    sample["cluster"] = pd.Series(raw_labels, index=sample.index).map({c: i+1 for i, c in enumerate(order)})
    metrics = {"n": len(sample), "features": SEGMENT, "seed": SEED, "silhouette_n": len(evaluate),
               "candidates": candidates, "selected_k": best["k"], "weak_separation": best["silhouette"] < 0.25,
               "unstable": best["ari_min"] < 0.75, "pca_explained": pca.explained_variance_ratio_.tolist()}
    fields = SEGMENT + CONTINUOUS + ["sleep_trouble"]
    means, sd = sample[fields].mean(), sample[fields].std()
    rows = []
    for label, g in [("all", sample), *sample.groupby("cluster")]:
        for col in fields:
            v = g[col].dropna()
            rows.append(dict(cluster=str(label), cluster_size=len(g), feature=col,
                             role="habit" if col in SEGMENT else "outcome", unit=NAMES[col][1],
                             n=len(v), mean=v.mean(), median=v.median(), overall_mean=means[col],
                             difference=v.mean()-means[col], difference_sd=(v.mean()-means[col])/sd[col]))
    # Coordinates are used in aggregate visualizations only, never exported as participant records.
    return metrics, loadings, pd.DataFrame(rows), scores, sample.cluster.to_numpy()
