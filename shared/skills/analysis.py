"""Statistical and ML operations on declared numeric fields of a single observational table."""
import sys
from pathlib import Path

import numpy as np
from scipy.stats import false_discovery_control, spearmanr
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.inspection import permutation_importance
from sklearn.metrics import adjusted_rand_score, roc_auc_score, root_mean_squared_error, silhouette_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

# The same two methods run in the validated HAB notebook, under its existing src layout.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "works/w1-hab"))
from src.common.methods import population_model, rank_correlations


def statistics(frame, plan):
    target = plan["target"]
    rows, tests = [], []
    for name in plan["features"]:
        pair = frame[[name, target]].dropna()
        row = {"feature": name, "target": target, "n": len(pair), "rho": None, "p": None, "q_bh": None}
        if len(pair) >= 3 and pair.nunique().min() > 1:
            x, y = pair.to_numpy().T
            row["rho"] = float(rank_correlations(x, y))
            if not plan.get("group"):
                row["p"] = float(spearmanr(x, y).pvalue)
                tests.append(row)
        rows.append(row)
    if tests:
        for row, q in zip(tests, false_discovery_control([r["p"] for r in tests])):
            row["q_bh"] = float(q)
    return rows


def fit(frame, plan):
    target, features, group = plan["target"], plan["features"], plan.get("group")
    seed = plan.get("seed", 42)
    data = frame.dropna(subset=[target, *features] + ([group] if group else []))
    y = data[target].to_numpy()
    binary = plan["task"] == "binary"
    if binary and set(y) != {0, 1}:
        raise ValueError("Binary target requires both classes encoded 0 and 1")
    if group:
        splitter = GroupShuffleSplit(n_splits=1, test_size=.25, random_state=seed)
        train, test = next(splitter.split(data, y, data[group]))
    else:
        train, test = train_test_split(np.arange(len(y)), test_size=.25, random_state=seed,
                                       stratify=y if binary else None)
    if binary and (len(set(y[train])) < 2 or len(set(y[test])) < 2):
        raise ValueError("Both classes are required in train and test for AUC")
    x = data[features]
    model = population_model(binary, seed).fit(x.iloc[train], y[train])
    pred = model.predict_proba(x.iloc[test])[:, 1] if binary else model.predict(x.iloc[test])
    metric = roc_auc_score if binary else root_mean_squared_error
    baseline = np.full(len(test), y[train].mean())
    importance = permutation_importance(model, x.iloc[test], y[test], random_state=seed, n_repeats=8,
                                        scoring="roc_auc" if binary else "neg_root_mean_squared_error")
    return {"target": target, "metric": "ROC AUC" if binary else "RMSE", "seed": seed,
            "n": len(data), "n_train": len(train), "n_test": len(test), "group": group,
            "group_overlap": len(set(data[group].iloc[train]) & set(data[group].iloc[test])) if group else None,
            "baseline": float(metric(y[test], baseline)), "model": float(metric(y[test], pred)),
            "permutation_loss_increase": dict(zip(features, map(float, importance.importances_mean)))}


@threadpool_limits.wrap(limits=1)
def cluster(frame, plan):
    names, seed = plan["features"], plan.get("seed", 42)
    sample = frame[names].dropna()
    if len(sample) < 4 or len(sample.drop_duplicates()) < 2:
        raise ValueError("At least four complete rows and two distinct points are required")
    z = StandardScaler().fit_transform(sample)
    pca = PCA().fit(z)
    rows, partitions = [], {}
    ids = np.random.default_rng(seed).choice(len(z), min(1500, len(z)), replace=False)
    for k in range(2, min(6, len(sample.drop_duplicates()), len(z)-1) + 1):
        labels = KMeans(k, n_init=10, random_state=seed).fit_predict(z)
        if not 1 < len(set(labels[ids])) < len(ids):
            continue
        replicate = KMeans(k, n_init=10, random_state=seed+1).fit_predict(z)
        rows.append({"k": k, "silhouette": float(silhouette_score(z[ids], labels[ids])),
                     "restart_ari": float(adjusted_rand_score(labels, replicate))})
        partitions[k] = labels
    if not rows:
        raise ValueError("No evaluable partition")
    best = max(rows, key=lambda r: r["silhouette"])["k"]
    profiles = [{"cluster": int(label), "n": len(g), "means": g.mean().to_dict()}
                for label, g in sample.groupby(partitions[best])]
    return {"features": names, "n": len(z), "seed": seed, "silhouette_n": len(ids), "selected_k": best,
            "candidates": rows, "profiles": profiles, "pca_explained": pca.explained_variance_ratio_.tolist()}
