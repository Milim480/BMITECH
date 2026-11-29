"""Dataset-independent methods used by the HAB pipeline and analytical skills."""
import numpy as np
from scipy import stats
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def rank_correlations(x, y):
    """Rank each paired draw along its last axis; constant draws have undefined rho."""
    xr, yr = stats.rankdata(x, axis=-1), stats.rankdata(y, axis=-1)
    xr -= xr.mean(axis=-1, keepdims=True)
    yr -= yr.mean(axis=-1, keepdims=True)
    numerator = np.sum(xr * yr, axis=-1)
    denominator = np.sqrt(np.sum(xr**2, axis=-1) * np.sum(yr**2, axis=-1))
    return np.divide(numerator, denominator, out=np.full_like(numerator, np.nan), where=denominator > 0)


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
    """Return mean loss increase per block for a shared (permutations, people) order matrix.

    Each row of parts is a block's contribution to the linear score of each person.
    Replacing the whole contribution preserves within-block feature combinations.
    """
    base = loss(y, score, binary)
    estimates = []
    for part in parts:
        shuffled = score - part + part[orders]
        estimates.append(loss(y, shuffled, binary).mean() - base)
    return np.array(estimates)


def linear_block_importance(model, X, y, binary, seed, intervals, blocks, n_perm, n_boot):
    """Estimate block importance on held-out X and aligned one-dimensional y.

    The fitted scaler and linear estimator must reconstruct the model score
    (ValueError otherwise). For binary y both classes must occur; AUC uses the
    order of the linear scores. For regression the loss is RMSE in outcome units.
    The first array follows blocks.values() order. When intervals is true the
    second has shape (n_boot, n_blocks), otherwise it is None. Resampling test
    people conditions on the fitted model and does not capture retraining variation.
    """
    scaler, fitted = model.steps[0][1], model.steps[1][1]
    coefficients = fitted.coef_.reshape(-1)
    terms = scaler.transform(X) * coefficients
    score = terms.sum(axis=1) + float(np.asarray(fitted.intercept_).item())
    expected = model.decision_function(X) if binary else model.predict(X)
    if not np.allclose(score, expected):
        raise ValueError("Не совпали модель и сумма вкладов")
    parts = np.array([terms[:, [X.columns.get_loc(col) for col in cols]].sum(axis=1) for cols in blocks.values()])
    n = len(y)
    rng = np.random.default_rng(seed)
    orders = np.stack([rng.permutation(n) for _ in range(n_perm)])
    importance = block_drops(parts, score, y, binary, orders)
    if not intervals:
        return importance, None
    sampled = np.empty((n_boot, len(parts)))
    positive, negative = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    for i in range(n_boot):
        # Keep class counts for AUC and reuse each draw across blocks so that
        # differences between two columns are paired contrasts for the same people.
        if binary:
            draw = np.r_[rng.choice(positive, len(positive)), rng.choice(negative, len(negative))]
        else:
            draw = rng.integers(n, size=n)
        perm = np.stack([rng.permutation(n) for _ in range(6)])
        sampled[i] = block_drops(parts[:, draw], score[draw], y[draw], binary, perm)
    return importance, sampled
