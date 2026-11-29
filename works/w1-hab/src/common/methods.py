"""Dataset-independent methods used by the HAB pipeline and analytical skills."""
import numpy as np
from scipy import stats
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def rank_correlations(x, y):
    xr, yr = stats.rankdata(x, axis=-1), stats.rankdata(y, axis=-1)
    xr -= xr.mean(axis=-1, keepdims=True)
    yr -= yr.mean(axis=-1, keepdims=True)
    numerator = np.sum(xr * yr, axis=-1)
    denominator = np.sqrt(np.sum(xr**2, axis=-1) * np.sum(yr**2, axis=-1))
    return np.divide(numerator, denominator, out=np.full_like(numerator, np.nan), where=denominator > 0)


def population_model(binary, seed):
    estimator = LogisticRegression(max_iter=2000, random_state=seed) if binary else Ridge(alpha=1.0)
    return make_pipeline(StandardScaler(), estimator)
