"""
Модуль валидации данных и расчёта показателей качества.
"""
from typing import Dict, Any, List
import pandas as pd
import numpy as np


def audit_table_quality(df: pd.DataFrame, id_col: str = None) -> Dict[str, Any]:
    """
    Проводит базовый аудит качества таблицы:
    - число строк и колонок;
    - дубликаты по идентификатору;
    - процент пропусков;
    - типы данных.
    """
    total_rows = len(df)
    unique_ids = df[id_col].nunique() if id_col and id_col in df.columns else total_rows
    dup_ids = total_rows - unique_ids if id_col and id_col in df.columns else int(df.duplicated().sum())

    missing_by_col = df.isna().mean().to_dict()
    dtypes_summary = df.dtypes.astype(str).value_counts().to_dict()

    return {
        "total_rows": total_rows,
        "unique_ids": unique_ids,
        "duplicated_ids": dup_ids,
        "missing_rate_overall": float(df.isna().mean().mean()),
        "missing_rate_by_col": missing_by_col,
        "dtypes": dtypes_summary,
    }


def compute_distribution_summary(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    """
    Формирует статистическую сводку непрерывных признаков:
    count, missing_pct, min, 1%, 25%, 50%, 75%, 99%, max, skewness, iqr_outliers.
    """
    rows = []
    for c in cols:
        if c not in df.columns:
            continue
        s = pd.to_numeric(df[c], errors="coerce")
        n = s.notna().sum()
        if n == 0:
            continue
        q25, q50, q75 = s.quantile([0.25, 0.5, 0.75])
        iqr = q75 - q25
        lower_bound = q25 - 1.5 * iqr
        upper_bound = q75 + 1.5 * iqr
        outliers_count = int(((s < lower_bound) | (s > upper_bound)).sum())

        rows.append({
            "variable": c,
            "count": int(n),
            "missing_pct": round(float(s.isna().mean() * 100), 2),
            "min": round(float(s.min()), 2),
            "p01": round(float(s.quantile(0.01)), 2),
            "p25": round(float(q25), 2),
            "median": round(float(q50), 2),
            "p75": round(float(q75), 2),
            "p99": round(float(s.quantile(0.99)), 2),
            "max": round(float(s.max()), 2),
            "skew": round(float(s.skew()), 2),
            "iqr_outliers": outliers_count,
        })
    return pd.DataFrame(rows)
