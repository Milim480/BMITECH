"""Statistical and ML operations on declared numeric fields of a single observational table."""
import sys
from pathlib import Path

import numpy as np
from scipy.stats import false_discovery_control, spearmanr
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, roc_auc_score, root_mean_squared_error, silhouette_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

# The same two methods run in the validated HAB notebook, under its existing src layout.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "works/w1-hab"))
from src.common.methods import linear_block_importance, population_model, rank_correlations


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
    blocks = plan.get("blocks", {col: [col] for col in features})
    if not isinstance(blocks, dict) or any(not isinstance(cols, list) or not cols for cols in blocks.values()):
        raise ValueError("blocks must contain named, nonempty lists of predictors")
    if sorted(col for cols in blocks.values() for col in cols) != sorted(features):
        raise ValueError("blocks must partition all declared predictors exactly once")
    # The original HAB contribution and paired bootstrap, with configurable feature blocks.
    # Row bootstrap requires independent observations; keep grouped results descriptive.
    importance, draws = linear_block_importance(model, x.iloc[test], y[test], binary, seed,
                                                not group, blocks, 16, 200)
    intervals = {} if draws is None else {name: np.quantile(draws[:, i], [.025, .975]).tolist()
                                          for i, name in enumerate(blocks)}
    return {"target": target, "metric": "ROC AUC" if binary else "RMSE", "seed": seed,
            "n": len(data), "n_train": len(train), "n_test": len(test), "group": group,
            "group_overlap": len(set(data[group].iloc[train]) & set(data[group].iloc[test])) if group else None,
            "baseline": float(metric(y[test], baseline)), "model": float(metric(y[test], pred)),
            "blocks": blocks, "bootstrap_repetitions": 0 if group else 200, "block_ci95": intervals,
            "permutation_loss_increase": dict(zip(blocks, map(float, importance)))}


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
            "candidates": rows, "profiles": profiles, "pca_explained": pca.explained_variance_ratio_.tolist(),
            "pca_loadings": dict(zip(names, (pca.components_.T*np.sqrt(pca.explained_variance_)).tolist()))}


def hypotheses(rows, plan):
    by_name = {row["feature"]: row for row in rows}
    decisions = []
    for h in plan.get("hypotheses", []):
        if h["feature"] not in by_name or h["direction"] not in ("positive", "negative"):
            raise ValueError("Hypothesis needs a declared predictor and positive/negative direction")
        alpha, threshold = h.get("alpha", .05), h.get("min_abs_rho", 0.)
        if not 0 < alpha < 1 or not 0 <= threshold <= 1:
            raise ValueError("Invalid hypothesis threshold")
        row = by_name[h["feature"]]
        rho = row["rho"]
        if rho is None or row["q_bh"] is None:
            decision = "insufficient_evidence"
        elif (1 if h["direction"] == "positive" else -1) * rho <= 0:
            decision = "direction_not_met"
        elif abs(rho) >= threshold and row["q_bh"] <= alpha:
            decision = "criterion_met"
        else:
            decision = "threshold_not_met"
        decisions.append({**row, "direction": h["direction"], "min_abs_rho": threshold,
                          "alpha": alpha, "decision": decision})
    if not decisions:
        raise ValueError("Declare at least one hypothesis")
    return decisions
