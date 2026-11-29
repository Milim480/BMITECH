"""Descriptive statistics, rank associations and four historical hypotheses."""
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

from src.ai4food import rank_correlations
from src.nhanes.cohort import BLOCKS, CONTINUOUS, CONTROLS, FEATURES, NAMES, OUTCOMES, SEED

CORR_OUTCOMES = ["sleep_trouble", *CONTINUOUS]


def describe(frame):
    rows = []
    for group, sub in [("all", frame), ("sleep_trouble_yes", frame[frame.sleep_trouble.eq(1)]),
                       ("sleep_trouble_no", frame[frame.sleep_trouble.eq(0)])]:
        for name in FEATURES + CONTROLS + OUTCOMES:
            v = sub[name].dropna()
            q1, median, q3 = v.quantile([0.25, 0.5, 0.75])
            rows.append(dict(group=group, variable=name, unit=NAMES[name][1], total=len(sub), n=len(v),
                             missing=len(sub)-len(v), mean=v.mean(), sd=v.std(), min=v.min(), q1=q1,
                             median=median, q3=q3, max=v.max(),
                             outside_tukey=int((v.lt(q1-1.5*(q3-q1)) | v.gt(q3+1.5*(q3-q1))).sum())))
    return pd.DataFrame(rows)


def correlations(frame):
    """Return Spearman matrix, pairwise counts and ranked feature–outcome estimates.

    Each pair uses its own observed people. Paired resampling retains the
    feature–outcome correspondence and treats participants as independent.
    BH correction covers all tested pairs; ranks compare features within an outcome.
    """
    cols = FEATURES + CORR_OUTCOMES
    x = frame[cols]
    matrix = x.corr(method="spearman")
    observed = x.notna().astype("int64")
    # A cross-product of presence indicators counts shared observations for each cell.
    counts = observed.T @ observed
    rng = np.random.default_rng(SEED)
    rows = []
    for outcome in CORR_OUTCOMES:
        for block, features in BLOCKS.items():
            for feature in features:
                pair = x[[feature, outcome]].dropna().to_numpy()
                rho, p = stats.spearmanr(pair[:, 0], pair[:, 1])
                samples = []
                for _ in range(20):
                    indices = rng.integers(len(pair), size=(20, len(pair)))
                    samples.extend(rank_correlations(pair[indices, 0], pair[indices, 1]))
                low, high = np.nanquantile(samples, [0.025, 0.975])
                rows.append(dict(outcome=outcome, block=block, feature=feature, n=len(pair), rho=rho,
                                 abs_rho=abs(rho), direction=np.sign(rho), ci_low=low, ci_high=high,
                                 p=p, bootstrap_valid=int(np.isfinite(samples).sum())))
    result = pd.DataFrame(rows)
    result["q_bh"] = multipletests(result.p, method="fdr_bh")[1]
    result["rank_abs"] = result.groupby("outcome").abs_rho.rank(ascending=False, method="min").astype(int)
    return matrix, counts, result.sort_values(["outcome", "rank_abs"])


def hypotheses(frame):
    """Fit adjusted OLS contrasts in native units, with HC3 intervals and familywise Holm p."""
    pairs = [("H1", "sleep_wd", "bmi", -1), ("H2", "symptoms", "pulse", 1),
             ("H3", "sedentary", "dbp", 1), ("H4", "fiber_density", "bmi", -1)]
    rows = []
    for h, feature, outcome, sign in pairs:
        predictors = [feature, *CONTROLS]
        if h == "H4":
            predictors.append("energy")
        data = frame[[outcome, *predictors]].dropna()
        model = sm.OLS(data[outcome], sm.add_constant(data[predictors])).fit(cov_type="HC3")
        low, high = model.conf_int().loc[feature]
        rows.append(dict(hypothesis=h, feature=feature, outcome=outcome, expected_sign=sign,
                         controls=",".join(predictors[1:]), n=len(data), beta=model.params[feature],
                         ci_low=low, ci_high=high, p=model.pvalues[feature]))
    results = pd.DataFrame(rows)
    results["p_holm"] = multipletests(results.p, method="holm")[1]
    conclusive = (results.p_holm < 0.05) & ((results.ci_low > 0) | (results.ci_high < 0))
    results["decision"] = np.select([conclusive & (np.sign(results.beta) == results.expected_sign), conclusive],
                                    ["поддержана", "противоречит ожиданию"], default="недостаточно свидетельств")
    return results
