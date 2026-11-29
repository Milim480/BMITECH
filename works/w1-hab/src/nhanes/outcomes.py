"""Held-out models per outcome, group permutation and paired uncertainty."""
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import mean_absolute_error, roc_auc_score, root_mean_squared_error
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.nhanes.cohort import BINARY, BLOCKS, CONTROLS, FEATURES, OUTCOMES, SEED

ALL = FEATURES + CONTROLS
N_PERM = 64
N_BOOT = 400


def population_model(binary, seed):
    estimator = LogisticRegression(max_iter=2000, random_state=seed) if binary else Ridge(alpha=1.0)
    return make_pipeline(StandardScaler(), estimator)


def loss(y, prediction, binary):
    """Negative AUC or RMSE, over last axis. All permutations share the outcomes."""
    if binary:
        positive = y.astype(bool)
        npos = positive.sum()
        ranks = rankdata(prediction, axis=-1)
        auc = (ranks[..., positive].sum(axis=-1)-npos*(npos+1)/2) / (npos*(len(y)-npos))
        return -auc
    return np.sqrt(np.mean((y - prediction)**2, axis=-1))


def block_drops(parts, score, y, binary, orders):
    base = loss(y, score, binary)
    estimates = []
    for part in parts:
        shuffled = score - part + part[orders]
        estimates.append(loss(y, shuffled, binary).mean() - base)
    return np.array(estimates)


def group_importance(model, X, y, binary, seed, intervals):
    # For the standardized linear predictor, replace each block's joint contribution.
    scaler, fitted = model.steps[0][1], model.steps[1][1]
    coefficients = fitted.coef_.reshape(-1)
    terms = scaler.transform(X) * coefficients
    score = terms.sum(axis=1) + float(np.asarray(fitted.intercept_).item())
    expected = model.decision_function(X) if binary else model.predict(X)
    if not np.allclose(score, expected):
        raise ValueError("Не совпали модель и сумма вкладов")
    parts = np.array([terms[:, [ALL.index(col) for col in cols]].sum(axis=1) for cols in BLOCKS.values()])
    n = len(y)
    rng = np.random.default_rng(seed)
    orders = np.stack([rng.permutation(n) for _ in range(N_PERM)])
    importance = block_drops(parts, score, y, binary, orders)
    if not intervals:
        return importance, None
    sampled = np.empty((N_BOOT, len(parts)))
    positive, negative = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    for i in range(N_BOOT):
        if binary:
            draw = np.r_[rng.choice(positive, len(positive)), rng.choice(negative, len(negative))]
        else:
            draw = rng.integers(n, size=n)
        perm = np.stack([rng.permutation(n) for _ in range(6)])
        sampled[i] = block_drops(parts[:, draw], score[draw], y[draw], binary, perm)
    return importance, sampled


def fit_one(frame, outcome, seed, full):
    binary = outcome in BINARY
    data = frame[ALL + [outcome]].dropna()
    X, y = data[ALL], data[outcome]
    Xtr, Xte, ytr, yte = train_test_split(X, y, random_state=seed, test_size=0.2, stratify=y if binary else None)
    if not Xtr.index.intersection(Xte.index).empty:
        raise ValueError("Один участник попал в train и test")
    model = population_model(binary, seed).fit(Xtr, ytr)
    control = population_model(binary, seed).fit(Xtr[CONTROLS], ytr)
    dummy = (DummyClassifier(strategy="prior") if binary else DummyRegressor(strategy="mean")).fit(Xtr, ytr)
    scores = {}
    for name, estimator, x in [("baseline", dummy, Xte), ("control", control, Xte[CONTROLS]), ("model", model, Xte)]:
        if binary:
            scores[name+"_auc"] = float(roc_auc_score(yte, estimator.predict_proba(x)[:, 1]))
        else:
            pred = estimator.predict(x)
            scores[name+"_rmse"] = float(root_mean_squared_error(yte, pred))
            scores[name+"_mae"] = float(mean_absolute_error(yte, pred))
    metric = "auc" if binary else "rmse"
    result = dict(outcome=outcome, seed=seed, n=len(data), n_train=len(ytr), n_test=len(yte), metric=metric, **scores)
    if binary:
        result["class_balance"] = float(y.mean())
    if full:
        cv = (StratifiedKFold if binary else KFold)(5, random_state=seed, shuffle=True)
        folds = cross_val_score(population_model(binary, seed), Xtr, ytr, cv=cv,
                                scoring="roc_auc" if binary else "neg_root_mean_squared_error")
        folds = folds if binary else -folds
        result.update({f"cv_{metric}_folds": folds.tolist(), f"cv_{metric}_mean": float(folds.mean()),
                       f"cv_{metric}_std": float(folds.std(ddof=1))})
    importance, bootstrap = group_importance(model, Xte, yte.to_numpy(), binary, seed, full)
    coef = pd.Series(model.steps[-1][1].coef_.reshape(-1), index=ALL)
    factors = []
    for idx, (block, cols) in enumerate(BLOCKS.items()):
        signs = np.sign(coef.loc[cols])
        sign = "mixed" if signs.nunique() > 1 else {1: "+", -1: "-", 0: "0"}[signs.iloc[0]]
        row = dict(outcome=outcome, block=block, importance=importance[idx], metric="delta_"+metric,
                   direction=sign, direction_method="signs_of_adjusted_standardized_coefficients",
                   n=len(data), n_test=len(yte), n_features=len(cols))
        if full:
            row["ci_low"], row["ci_high"] = np.quantile(bootstrap[:, idx], [0.025, 0.975])
        factors.append(row)
    if full:
        first, second = np.argsort(-importance)[:2]
        gap = bootstrap[:, first] - bootstrap[:, second]
        lo, hi = np.quantile(gap, [0.025, 0.975])
        result["leader_contrast"] = dict(first=list(BLOCKS)[first], second=list(BLOCKS)[second],
                                         gap=float(importance[first]-importance[second]), ci_low=float(lo), ci_high=float(hi))
    features = [dict(outcome=outcome, block=block, feature=col, coefficient_per_sd=coef[col],
                     direction=int(np.sign(coef[col]))) for block, cols in {**BLOCKS, "control": CONTROLS}.items() for col in cols]
    return result, factors, features


def analyze(frame):
    metrics, factors, features, sensitivity = {}, [], [], []
    for variant, seed, sub in [("primary", SEED, frame[frame.main_range]),
                               ("other_seed", 31415, frame[frame.main_range]), ("wider_energy", SEED, frame)]:
        for outcome in OUTCOMES:
            result, blocks, betas = fit_one(sub, outcome, seed, variant == "primary")
            if variant == "primary":
                metrics[outcome] = result
                factors.extend(blocks)
                features.extend(betas)
            for row in blocks:
                sensitivity.append(dict(variant=variant, seed=seed, outcome=outcome, block=row["block"],
                                        n=result["n"], n_test=result["n_test"], metric=result["metric"],
                                        model_score=result["model_"+result["metric"]], importance=row["importance"]))
    return metrics, pd.DataFrame(factors), pd.DataFrame(features), pd.DataFrame(sensitivity)
