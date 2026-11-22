"""
Модуль объединения таблиц NHANES по ключу SEQN и формирования аналитической выборки.
"""
from pathlib import Path
from typing import Dict, Any, Tuple
import pandas as pd
import json

from src.common.io import read_sas_xpt, save_csv
from src.common.paths import NHANES_RAW, NHANES_PROCESSED, OUT_DIR
from src.nhanes.variables import RAW_FILES, FEATURE_BLOCKS, OUTCOMES, COVARIATES
from src.nhanes.cleaning import clean_nhanes_records


def build_nhanes_analytic_dataset() -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Основной пайплайн сборки аналитической таблицы NHANES:
    1. Загрузка 7 сырых файлов XPT.
    2. Проверка уникальности ключа SEQN в каждом файле.
    3. Применение правил очистки и фильтрации.
    4. Аудит кардинальности слияния (1:1).
    5. Подсчёт доступности наблюдений по каждому исходу и по 4 блокам одновременно.
    6. Сохранение итогового файла nhanes_analytic.csv.
    """
    print("=== 1. Загрузка исходных файлов NHANES ===")
    raw_tables = {}
    file_stats = {}
    for name in RAW_FILES:
        path = NHANES_RAW / f"{name}.xpt"
        df = read_sas_xpt(path)
        raw_tables[name] = df
        file_stats[name] = {
            "rows": len(df),
            "columns": len(df.columns),
            "unique_seqn": int(df["SEQN"].nunique()),
            "is_seqn_unique": bool(df["SEQN"].nunique() == len(df)),
        }
        print(f"  {name:10s}: {len(df):5d} строк, {len(df.columns):3d} колонок | SEQN уникален: {file_stats[name]['is_seqn_unique']}")

    print("\n=== 2. Очистка и расчёт признаков ===")
    analytic_df, cleaning_log = clean_nhanes_records(raw_tables)
    print(f"  Исходно в P_DEMO: {cleaning_log['n_initial_participants']} чел.")
    print(f"  Взрослых (>= 20 лет): {cleaning_log['n_adults_ge20']} чел.")
    print(f"  Исключено беременных: {cleaning_log['excluded_pregnancy']} чел.")
    print(f"  Итоговая когорта: {len(analytic_df)} чел.")
    print(f"  Обнулён блок активности (физиологически невозможные >960 мин/д): {cleaning_log['n_invalid_activity_days_masked']} чел.")
    print(f"  Помечено экстремальных значений (флаг): {cleaning_log['n_flagged_extreme_observations']} чел.")

    # 3. Аудит объединения и заполненности
    all_factors = []
    for b_cols in FEATURE_BLOCKS.values():
        all_factors.extend(b_cols)
    
    # Убираем дубли в списке факторов
    all_factors = list(dict.fromkeys(all_factors))

    complete_factors = analytic_df[all_factors].notna().all(axis=1)
    complete_cases_all = analytic_df[all_factors + OUTCOMES].notna().all(axis=1)

    outcome_coverage = {}
    for out in OUTCOMES:
        n_available = int(analytic_df[all_factors + [out]].dropna().shape[0])
        n_clean = int(analytic_df[(analytic_df["flag_extreme"] == 0) & analytic_df[all_factors + [out]].notna().all(axis=1)].shape[0])
        outcome_coverage[out] = {
            "total_with_all_factors": n_available,
            "clean_without_extremes": n_clean,
        }

    audit_summary = {
        "file_stats": file_stats,
        "cleaning_log": cleaning_log,
        "total_analytic_rows": len(analytic_df),
        "total_analytic_cols": len(analytic_df.columns),
        "complete_cases_factors_count": int(complete_factors.sum()),
        "complete_cases_factors_pct": round(float(complete_factors.mean() * 100), 2),
        "outcome_coverage": outcome_coverage,
    }

    # 4. Сохранение артефактов
    out_csv = NHANES_PROCESSED / "nhanes_analytic.csv"
    save_csv(analytic_df, out_csv)
    print(f"\n=== 3. Аналитическая таблица сохранена: {out_csv} ({analytic_df.shape}) ===")

    # Сохраняем журнал объединения в out/
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / "nhanes_merging_log.json", "w", encoding="utf-8") as f:
        json.dump(audit_summary, f, indent=2, ensure_ascii=False)

    return analytic_df, audit_summary


if __name__ == "__main__":
    build_nhanes_analytic_dataset()
