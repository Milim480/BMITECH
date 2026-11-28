"""Воспроизводимая ML-проверка вклада четырёх блоков привычек.

Первая цель — ожирение (BMI >= 30). ИМТ используется только для формирования
целевой переменной и никогда не передаётся модели как признак. Важность блока
определяется как потеря ROC AUC на тестовой выборке, когда все признаки блока
перемешиваются совместно. Это сравнение ассоциаций, а не причинных эффектов.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.nhanes.cleaning import BLOCKS


@dataclass(frozen=True)
class ModelConfig:
    """Фиксированные настройки, необходимые для повторения результата."""

    random_state: int = 42
    test_size: float = 0.25
    permutations: int = 100
    bootstrap_samples: int = 400


def _auc(y: pd.Series, scores: np.ndarray, weights: pd.Series) -> float:
    """ROC AUC с весами; возвращает NaN для невозможной bootstrap-выборки."""
    if pd.Series(y).nunique() < 2:
        return float("nan")
    return float(roc_auc_score(y, scores, sample_weight=weights))


def _predictor_blocks(frame: pd.DataFrame) -> dict[str, list[str]]:
    """Оставляет только реально присутствующие признаки каждого блока."""
    result = {name: [c for c in cols if c in frame.columns] for name, cols in BLOCKS.items()}
    empty = [name for name, cols in result.items() if not cols]
    if empty:
        raise ValueError(f"В аналитической таблице нет признаков блоков: {empty}")
    return result


def _pipeline(features: list[str]) -> Pipeline:
    """Imputer применяется только внутри ML pipeline и не меняет cleaned data."""
    numeric = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", StandardScaler()),
        ]
    )
    preprocess = ColumnTransformer([("numeric", numeric, features)], remainder="drop")
    return Pipeline(
        steps=[
            ("preprocess", preprocess),
            ("model", LogisticRegression(max_iter=2_000, class_weight="balanced", random_state=0)),
        ]
    )


def _permuted_scores(
    pipeline: Pipeline,
    x_test: pd.DataFrame,
    columns: list[str],
    rng: np.random.Generator,
) -> np.ndarray:
    """Совместно перемешивает столбцы блока, сохраняя их связь внутри строки."""
    shuffled = x_test.copy()
    order = rng.permutation(len(shuffled))
    shuffled.loc[:, columns] = shuffled.iloc[order][columns].to_numpy()
    return pipeline.predict_proba(shuffled)[:, 1]


def _block_importance(
    pipeline: Pipeline,
    x_test: pd.DataFrame,
    y_test: pd.Series,
    w_test: pd.Series,
    blocks: dict[str, list[str]],
    config: ModelConfig,
) -> pd.DataFrame:
    """Permutation drop in test ROC AUC and percentile bootstrap 95% CI."""
    rng = np.random.default_rng(config.random_state)
    baseline_scores = pipeline.predict_proba(x_test)[:, 1]
    baseline_auc = _auc(y_test, baseline_scores, w_test)
    rows: list[dict[str, Any]] = []

    for block, columns in blocks.items():
        drops = []
        for _ in range(config.permutations):
            perm_auc = _auc(y_test, _permuted_scores(pipeline, x_test, columns, rng), w_test)
            drops.append(baseline_auc - perm_auc)

        boot_drops = []
        n = len(x_test)
        for _ in range(config.bootstrap_samples):
            sample_idx = rng.integers(0, n, size=n)
            y_b = y_test.iloc[sample_idx]
            w_b = w_test.iloc[sample_idx]
            auc_b = _auc(y_b, baseline_scores[sample_idx], w_b)
            if np.isnan(auc_b):
                continue
            perm_b = _permuted_scores(pipeline, x_test, columns, rng)[sample_idx]
            perm_auc_b = _auc(y_b, perm_b, w_b)
            if not np.isnan(perm_auc_b):
                boot_drops.append(auc_b - perm_auc_b)

        low, high = (np.nan, np.nan)
        if boot_drops:
            low, high = np.quantile(boot_drops, [0.025, 0.975])
        rows.append(
            {
                "factor_block": block,
                "importance_auc_drop": float(np.mean(drops)),
                "importance_ci_95_low": float(low),
                "importance_ci_95_high": float(high),
                "n_features": len(columns),
                "n_permutations": config.permutations,
                "n_bootstrap_valid": len(boot_drops),
            }
        )
    return pd.DataFrame(rows).sort_values("importance_auc_drop", ascending=False)


def fit_obesity_model(
    analytic: pd.DataFrame,
    config: ModelConfig = ModelConfig(),
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Обучает модель ожирения и возвращает метрики и вклады четырёх блоков.

    Строки с помеченными экстремумами не участвуют в этой первой модели. Это не
    удаление из cleaned data: флаг и число исключённых строк сохраняются в метриках.
    """
    required = {"bmi", "w", "flag_extreme"}
    absent = required.difference(analytic.columns)
    if absent:
        raise KeyError(f"В analytic отсутствуют обязательные колонки: {sorted(absent)}")

    blocks = _predictor_blocks(analytic)
    features = [column for columns in blocks.values() for column in columns]
    model_df = analytic.loc[
        (analytic["flag_extreme"] == 0) & analytic["bmi"].notna() & (analytic["w"] > 0),
        features + ["bmi", "w"],
    ].copy()
    model_df["obesity"] = (model_df["bmi"] >= 30).astype(int)
    if model_df["obesity"].nunique() != 2:
        raise ValueError("После фильтрации у целевой переменной должен быть оба класса")

    x = model_df[features]
    y = model_df["obesity"]
    weights = model_df["w"]
    x_train, x_test, y_train, y_test, w_train, w_test = train_test_split(
        x, y, weights,
        test_size=config.test_size,
        random_state=config.random_state,
        stratify=y,
    )
    pipeline = _pipeline(features)
    pipeline.fit(x_train, y_train, model__sample_weight=w_train)
    probabilities = pipeline.predict_proba(x_test)[:, 1]
    labels = (probabilities >= 0.5).astype(int)

    roc_auc = _auc(y_test, probabilities, w_test)
    metrics: dict[str, Any] = {
        "target": "obesity: BMI >= 30 kg/m²",
        "scope": "NHANES 2017–March 2020; weighted logistic regression",
        "n_before_model_filter": int(len(analytic)),
        "n_model": int(len(model_df)),
        "n_train": int(len(x_train)),
        "n_test": int(len(x_test)),
        "prevalence_train": float(y_train.mean()),
        "prevalence_test": float(y_test.mean()),
        "seed": config.random_state,
        "roc_auc_test": roc_auc,
        "roc_auc_baseline_test": 0.5,
        "balanced_accuracy_test": float(balanced_accuracy_score(y_test, labels, sample_weight=w_test)),
        "model": "median imputation + missingness indicators + scaling + weighted logistic regression",
        "warning": "Permutation importance measures predictive association on this test split, not causality.",
    }
    return metrics, _block_importance(pipeline, x_test, y_test, w_test, blocks, config)
