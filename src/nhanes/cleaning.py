"""
Модуль очистки, фильтрации и преобразования признаков NHANES.
"""
from typing import Dict, Any, Tuple
import pandas as pd
import numpy as np


def clean_nhanes_records(raw_tables: Dict[str, pd.DataFrame]) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Выполняет полную обоснованную очистку 7 таблиц NHANES:
    1. Фильтрация взрослой когорты (возраст >= 20).
    2. Исключение беременных женщин (RIDEXPRG == 1).
    3. Расчёт гемодинамики (среднее по 3 осциллометрическим замерам САД, ДАД, пульса).
    4. Преобразование шкал сна (маскирование кодов 77/99, бинаризация нарушений).
    5. Расчёт суммарного балла депрессии/стресса PHQ-9 (коды 7/9 в NaN).
    6. Расчёт физической активности в MET-минутах по стандарту GPAQ.
    7. Валидация активности (отсечение физиологически невозможных >960 мин/день).
    8. Маркировка экстремальных значений калоража, воды и ИМТ (flag_extreme).
    """
    cleaning_log = {}

    # 1. Демография
    demo = raw_tables["P_DEMO"].copy()
    n_demo_initial = len(demo)
    
    # Фильтрация взрослых
    adults = demo[demo["RIDAGEYR"] >= 20].copy()
    cleaning_log["n_initial_participants"] = n_demo_initial
    cleaning_log["n_adults_ge20"] = len(adults)
    cleaning_log["excluded_children"] = n_demo_initial - len(adults)

    # Исключение беременных
    n_before_preg = len(adults)
    adults = adults[adults["RIDEXPRG"] != 1].copy()
    cleaning_log["excluded_pregnancy"] = n_before_preg - len(adults)
    cleaning_log["n_non_pregnant_adults"] = len(adults)

    base = adults[["SEQN", "RIDAGEYR", "RIAGENDR", "INDFMPIR", "WTMECPRP", "SDMVPSU", "SDMVSTRA"]].copy()
    base.rename(columns={
        "RIDAGEYR": "age",
        "RIAGENDR": "gender",
        "INDFMPIR": "pir",
        "WTMECPRP": "weight_survey",
    }, inplace=True)

    # 2. Антропометрия (P_BMX)
    bmx = raw_tables["P_BMX"].copy()
    bmx_sub = bmx[["SEQN", "BMXBMI", "BMXWT", "BMXHT", "BMXWAIST"]].copy()
    bmx_sub.rename(columns={
        "BMXBMI": "bmi",
        "BMXWT": "weight_kg",
        "BMXHT": "height_cm",
        "BMXWAIST": "waist_cm",
    }, inplace=True)

    # 3. Артериальное давление и пульс (P_BPXO)
    bpxo = raw_tables["P_BPXO"].copy()
    sbp_cols = [c for c in ["BPXOSY1", "BPXOSY2", "BPXOSY3"] if c in bpxo.columns]
    dbp_cols = [c for c in ["BPXODI1", "BPXODI2", "BPXODI3"] if c in bpxo.columns]
    pls_cols = [c for c in ["BPXOPLS1", "BPXOPLS2", "BPXOPLS3"] if c in bpxo.columns]

    bpxo["sbp"] = bpxo[sbp_cols].mean(axis=1)
    bpxo["dbp"] = bpxo[dbp_cols].mean(axis=1)
    bpxo["pulse"] = bpxo[pls_cols].mean(axis=1)
    bpx_sub = bpxo[["SEQN", "sbp", "dbp", "pulse"]].copy()

    # 4. Сон (P_SLQ)
    slq = raw_tables["P_SLQ"].copy()
    # Длительность сна: 77/99 -> NaN
    slq["sleep_hours"] = slq["SLD012"].mask(slq["SLD012"].isin([77, 99]), np.nan)
    # Нарушения сна: SLQ050 (1=Да, 2=Нет, 7/9=NaN)
    slq["sleep_trouble"] = slq["SLQ050"].map({1: 1.0, 2: 0.0})
    slq["sleep_disorder"] = slq["sleep_trouble"]
    slq_sub = slq[["SEQN", "sleep_hours", "sleep_trouble", "sleep_disorder"]].copy()

    # 5. Стресс / Депрессия (P_DPQ: PHQ-9)
    dpq = raw_tables["P_DPQ"].copy()
    phq_items = [f"DPQ0{i}0" for i in range(1, 10)]
    valid_items = []
    for item in phq_items:
        if item in dpq.columns:
            # 7 (Refused) и 9 (Don't know) -> NaN
            dpq[item] = dpq[item].mask(dpq[item].isin([7, 9]), np.nan)
            valid_items.append(item)
    
    dpq["phq9_score"] = dpq[valid_items].sum(axis=1, min_count=7) # Допускается не более 2 пропусков
    dpq["stress_daily"] = dpq["DPQ010"].mask(dpq["DPQ010"].isin([7, 9]), np.nan)
    dpq_sub = dpq[["SEQN", "phq9_score", "stress_daily"]].copy()

    # 6. Физическая активность (P_PAQ)
    paq = raw_tables["P_PAQ"].copy()
    
    def calc_met(active_flag, days_col, min_col, factor):
        act = (paq[active_flag] == 1)
        days = paq[days_col].fillna(0).clip(0, 7)
        mins = paq[min_col].mask(paq[min_col].isin([7777, 9999]), np.nan).fillna(0)
        return np.where(act, days * mins * factor, 0.0)

    met_work_vig = calc_met("PAQ605", "PAQ610", "PAD615", 8.0)
    met_work_mod = calc_met("PAQ620", "PAQ625", "PAD630", 4.0)
    paq["met_work"] = met_work_vig + met_work_mod

    met_trans = calc_met("PAQ635", "PAQ640", "PAD645", 4.0)
    paq["met_transport"] = met_trans

    met_rec_vig = calc_met("PAQ650", "PAQ655", "PAD660", 8.0)
    met_rec_mod = calc_met("PAQ665", "PAQ670", "PAD675", 4.0)
    paq["met_leisure"] = met_rec_vig + met_rec_mod

    paq["met_total"] = paq["met_work"] + paq["met_transport"] + paq["met_leisure"]

    # Время сидячего поведения
    paq["sedentary_min"] = paq["PAD680"].mask(paq["PAD680"].isin([7777, 9999]), np.nan)

    # Дневные активные минуты для проверки невозможности
    daily_work_min = np.where(paq["PAQ605"] == 1, paq["PAD615"].fillna(0), 0) + \
                     np.where(paq["PAQ620"] == 1, paq["PAD630"].fillna(0), 0)
    daily_trans_min = np.where(paq["PAQ635"] == 1, paq["PAD645"].fillna(0), 0)
    daily_rec_min = np.where(paq["PAQ650"] == 1, paq["PAD660"].fillna(0), 0) + \
                    np.where(paq["PAQ665"] == 1, paq["PAD675"].fillna(0), 0)
    total_active_day = daily_work_min + daily_trans_min + daily_rec_min

    # Физиологический порог: более 960 мин (16 часов) активного движения в день
    bad_activity = total_active_day > 960
    act_cols = ["met_work", "met_transport", "met_leisure", "met_total", "sedentary_min"]
    paq.loc[bad_activity, act_cols] = np.nan
    cleaning_log["n_invalid_activity_days_masked"] = int(bad_activity.sum())

    paq_sub = paq[["SEQN"] + act_cols].copy()

    # 7. Питание (P_DR1TOT)
    dr1 = raw_tables["P_DR1TOT"].copy()
    dr1_sub = dr1[["SEQN", "DR1TKCAL", "DR1TPROT", "DR1TCARB", "DR1TTFAT", "DR1TSUGR", "DR1TFIBE", "DR1_320Z"]].copy()
    dr1_sub.rename(columns={
        "DR1TKCAL": "kcal",
        "DR1TPROT": "protein_g",
        "DR1TCARB": "carb_g",
        "DR1TTFAT": "fat_g",
        "DR1TSUGR": "sugar_g",
        "DR1TFIBE": "fiber_g",
        "DR1_320Z": "water_g",
    }, inplace=True)

    # Объединение всех очищенных секций
    merged = base.merge(dr1_sub, on="SEQN", how="left") \
                 .merge(paq_sub, on="SEQN", how="left") \
                 .merge(slq_sub, on="SEQN", how="left") \
                 .merge(dpq_sub, on="SEQN", how="left") \
                 .merge(bmx_sub, on="SEQN", how="left") \
                 .merge(bpx_sub, on="SEQN", how="left")

    # 8. Флаг экстремальных / неправдоподобных значений
    is_extreme = (
        (merged["kcal"] < 500) | (merged["kcal"] > 5000) |
        (merged["water_g"] > 6000) |
        (merged["bmi"] < 15) | (merged["bmi"] > 70)
    )
    merged["flag_extreme"] = is_extreme.astype(int)
    cleaning_log["n_flagged_extreme_observations"] = int(is_extreme.sum())
    cleaning_log["final_merged_rows"] = len(merged)

    return merged, cleaning_log
