"""Документированные правила очистки NHANES.

Источник правил: разведочный анализ (`analysis.ipynb`, ячейки 67–71).
Сырые XPT не изменяются; преобразования только в памяти / processed.

Правила (кратко):
1. Выборка: взрослые RIDAGEYR >= 18.
2. Исключение: беременные RIDEXPRG == 1 (после кодирования признаков).
3. Питание: DR1TKCAL == 0 → весь блок питания NaN; экстремумы только флаг.
4. Сон: SLQ050 1/2 → 1/0; 7/9 → NaN. Часы сна без перекодировки границ.
5. PHQ-9: коды 7/9 → NaN; сумма только при всех 9 ответах.
6. Активность: дни 77/99, минуты 7777/9999 → NaN; gate=2 → MET 0;
   active_min_day > 960 → весь блок MET в NaN.
7. Давление/пульс: среднее при >= 2 измерениях.
8. Экстремумы (ккал, вода, ИМТ): flag_extreme, без автоудаления.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

NUTRITION_MAP = {
    "DR1TKCAL": "kcal",
    "DR1TPROT": "protein_g",
    "DR1TCARB": "carb_g",
    "DR1TTFAT": "fat_g",
    "DR1TSUGR": "sugar_g",
    "DR1TFIBE": "fiber_g",
    "DR1_320Z": "water_g",
}

PHQ_ITEMS = [f"DPQ0{i}0" for i in range(1, 10)]

BLOCKS = {
    "питание": list(NUTRITION_MAP.values()),
    "сон": ["sleep_wd", "sleep_we", "sleep_diff"],
    "стресс (PHQ-9)": ["phq9"],
    "активность": ["met_work", "met_transport", "met_leisure", "sedentary_min"],
}

COVARS = ["age", "female"]
OUTCOMES = ["bmi", "sbp", "dbp", "pulse", "sleep_disorder"]
ACTIVITY_COLS = ["met_work", "met_transport", "met_leisure", "sedentary_min"]

# Пороги флагов (не автоудаление)
KCAL_LOW, KCAL_HIGH = 500, 5000
WATER_HIGH = 6000
BMI_LOW, BMI_HIGH = 15, 70
ACTIVE_MIN_DAY_LIMIT = 960  # >16 ч/день → блок активности в NaN

PASSPORT_RULES: list[tuple[str, str, str, str, str, str]] = [
    ("age", "поправка", "P_DEMO.RIDAGEYR", "возраст", "лет", "взрослые 18+; 80 = 80 и старше"),
    ("female", "поправка", "P_DEMO.RIAGENDR", "женщина=1", "0/1", ""),
    ("kcal", "питание", "P_DR1TOT.DR1TKCAL", "энергия, 1-й день", "ккал", "0 -> пропуск; <500 и >5000 помечены"),
    ("protein_g", "питание", "DR1TPROT", "белки", "г", ""),
    ("carb_g", "питание", "DR1TCARB", "углеводы", "г", ""),
    ("fat_g", "питание", "DR1TTFAT", "жиры", "г", ""),
    ("sugar_g", "питание", "DR1TSUGR", "сахар", "г", ""),
    ("fiber_g", "питание", "DR1TFIBE", "клетчатка (прокси овощей)", "г", "овощей в файле нет"),
    ("water_g", "питание", "DR1_320Z", "простая вода", "г (~мл)", "0 допустим; >6000 помечено"),
    ("sleep_wd", "сон", "P_SLQ.SLD012", "сон в будни", "часы", "2 = <3 ч, 14 = >=14 ч (границы, не пропуски)"),
    ("sleep_we", "сон", "P_SLQ.SLD013", "сон в выходные", "часы", "то же"),
    ("sleep_diff", "сон", "SLD013-SLD012", "разница выходные-будни", "часы", ""),
    ("phq9", "стресс (PHQ-9)", "P_DPQ.DPQ010-090", "депрессивные симптомы, не прямой стресс", "баллы 0-27", "все 9 ответов; 7/9 -> пропуск"),
    ("met_work", "активность", "P_PAQ", "работа: дни x минуты x MET", "MET-мин/нед", "нет = 0; MET 8 и 4"),
    ("met_transport", "активность", "P_PAQ", "ходьба/велосипед в дороге", "MET-мин/нед", "MET 4"),
    ("met_leisure", "активность", "P_PAQ", "досуг и спорт", "MET-мин/нед", "MET 8 и 4"),
    ("sedentary_min", "активность", "P_PAQ.PAD680", "сидение в день", "мин/день", "7777/9999 -> пропуск"),
    ("bmi", "исход", "P_BMX.BMXBMI", "индекс массы тела", "кг/м2", "беременные исключаются"),
    ("sbp", "исход", "P_BPXO.BPXOSY1-3", "систолическое давление", "мм рт. ст.", "среднее >=2 измерений"),
    ("dbp", "исход", "P_BPXO.BPXODI1-3", "диастолическое давление", "мм рт. ст.", "то же; САД > ДАД"),
    ("pulse", "исход", "P_BPXO.BPXOPLS1-3", "пульс", "уд/мин", "среднее >=2"),
    ("sleep_disorder", "исход", "P_SLQ.SLQ050", "говорил врачу о проблемах со сном", "0/1", "7/9 -> пропуск"),
    ("w", "вес", "P_DR1TOT.WTDRD1PP", "вес выборки (питание, 1-й день)", "", "использовать только w>0"),
]


def _met(df: pd.DataFrame, gate: str, days: str, mins: str, mets: float) -> pd.Series:
    dd = df[days].mask(df[days].isin([77, 99]))
    mm = df[mins].mask(df[mins].isin([7777, 9999]))
    value = (dd * mm * mets).where(df[gate] == 1)
    return value.mask(df[gate] == 2, 0)


def _total(*parts: pd.Series) -> pd.Series:
    return pd.concat(parts, axis=1).sum(axis=1, min_count=len(parts))


def _mean_at_least(df: pd.DataFrame, cols: list[str], n_min: int = 2) -> pd.Series:
    x = df[cols]
    return x.mean(axis=1).where(x.notna().sum(axis=1) >= n_min)


def filter_adults(df: pd.DataFrame, min_age: float = 18) -> pd.DataFrame:
    return df.loc[df["RIDAGEYR"] >= min_age].copy()


def exclude_pregnant(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    if "RIDEXPRG" not in df.columns:
        return df.copy(), 0
    mask = df["RIDEXPRG"] == 1
    n = int(mask.sum())
    return df.loc[~mask].copy(), n


def encode_features(df: pd.DataFrame) -> pd.DataFrame:
    """Перекодирует сырые колонки NHANES в аналитические признаки."""
    d = df.copy()

    d["age"] = d["RIDAGEYR"]
    d["female"] = (d["RIAGENDR"] == 2).astype(int)

    for old, new in NUTRITION_MAP.items():
        d[new] = d[old].where(d["DR1TKCAL"] > 0)

    d["sleep_wd"] = d["SLD012"]
    d["sleep_we"] = d["SLD013"]
    d["sleep_diff"] = d["sleep_we"] - d["sleep_wd"]
    d["sleep_disorder"] = d["SLQ050"].map({1: 1, 2: 0})

    items = d[PHQ_ITEMS].mask(d[PHQ_ITEMS].isin([7, 9]))
    d["phq9"] = items.sum(axis=1, min_count=9)

    d["met_work"] = _total(
        _met(d, "PAQ605", "PAQ610", "PAD615", 8),
        _met(d, "PAQ620", "PAQ625", "PAD630", 4),
    )
    d["met_transport"] = _met(d, "PAQ635", "PAQ640", "PAD645", 4)
    d["met_leisure"] = _total(
        _met(d, "PAQ650", "PAQ655", "PAD660", 8),
        _met(d, "PAQ665", "PAQ670", "PAD675", 4),
    )
    d["sedentary_min"] = d["PAD680"].mask(d["PAD680"].isin([7777, 9999]))

    mins_week = _total(
        _met(d, "PAQ605", "PAQ610", "PAD615", 1),
        _met(d, "PAQ620", "PAQ625", "PAD630", 1),
        _met(d, "PAQ635", "PAQ640", "PAD645", 1),
        _met(d, "PAQ650", "PAQ655", "PAD660", 1),
        _met(d, "PAQ665", "PAQ670", "PAD675", 1),
    )
    d["active_min_day"] = mins_week / 7

    d["bmi"] = d["BMXBMI"]
    d["sbp"] = _mean_at_least(d, ["BPXOSY1", "BPXOSY2", "BPXOSY3"])
    d["dbp"] = _mean_at_least(d, ["BPXODI1", "BPXODI2", "BPXODI3"])
    d["pulse"] = _mean_at_least(d, ["BPXOPLS1", "BPXOPLS2", "BPXOPLS3"])
    d["w"] = d["WTDRD1PP"]
    return d


def null_impossible_activity(
    df: pd.DataFrame,
    limit: float = ACTIVE_MIN_DAY_LIMIT,
) -> tuple[pd.DataFrame, int]:
    """Если активность > limit мин/день — обнуляет блок MET (ставит NaN)."""
    d = df.copy()
    bad = d["active_min_day"] > limit
    n = int(bad.sum())
    d.loc[bad, ACTIVITY_COLS] = np.nan
    return d, n


def flag_extremes(df: pd.DataFrame) -> pd.DataFrame:
    """Помечает подозрительные значения без удаления строк."""
    d = df.copy()
    d["flag_extreme"] = (
        (d["kcal"] < KCAL_LOW)
        | (d["kcal"] > KCAL_HIGH)
        | (d["water_g"] > WATER_HIGH)
        | (d["bmi"] < BMI_LOW)
        | (d["bmi"] > BMI_HIGH)
    ).astype(int)
    return d


def quality_checks(df: pd.DataFrame) -> pd.DataFrame:
    """Сводка невозможных / подозрительных значений (для аудита)."""
    checks = {
        "САД <= ДАД": df["sbp"] <= df["dbp"],
        "PHQ-9 вне 0-27": (df["phq9"] < 0) | (df["phq9"] > 27),
        "сидение > 1440 мин/день": df["sedentary_min"] > 1440,
        "активность > 24 ч/день": df["active_min_day"] > 1440,
        "активность > 16 ч/день": df["active_min_day"] > ACTIVE_MIN_DAY_LIMIT,
        "ккал < 500": df["kcal"] < KCAL_LOW,
        "ккал > 5000": df["kcal"] > KCAL_HIGH,
        "вода > 6000 г": df["water_g"] > WATER_HIGH,
        "ИМТ < 15 или > 70": (df["bmi"] < BMI_LOW) | (df["bmi"] > BMI_HIGH),
    }
    if "RIDEXPRG" in df.columns:
        checks["беременные (RIDEXPRG=1)"] = df["RIDEXPRG"] == 1
    return pd.DataFrame(
        [{"check": k, "n": int(v.fillna(False).sum())} for k, v in checks.items()]
    )


def apply_cleaning(
    merged: pd.DataFrame,
    *,
    min_age: float = 18,
    drop_pregnant: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Полный пайплайн очистки после merge по SEQN."""
    meta: dict[str, Any] = {"n_merged": len(merged)}

    d = filter_adults(merged, min_age=min_age)
    meta["n_adults"] = len(d)

    d = encode_features(d)

    if drop_pregnant:
        d, n_preg = exclude_pregnant(d)
        meta["n_excluded_pregnant"] = n_preg
    else:
        meta["n_excluded_pregnant"] = 0

    d, n_act = null_impossible_activity(d)
    meta["n_activity_nulled"] = n_act

    d = flag_extremes(d)
    meta["n_flag_extreme"] = int(d["flag_extreme"].sum())
    meta["n_final"] = len(d)
    meta["n_seqn_dup"] = int(d["SEQN"].duplicated().sum())
    return d, meta


def factor_columns() -> list[str]:
    return sum(BLOCKS.values(), [])


def build_analytic(
    cleaned: pd.DataFrame,
    *,
    include_extreme_flag: bool = True,
) -> pd.DataFrame:
    """Узкая аналитическая таблица для моделирования."""
    cols = ["SEQN", "w", "SDMVPSU", "SDMVSTRA"] + COVARS + factor_columns() + OUTCOMES
    if include_extreme_flag:
        cols.append("flag_extreme")
    return cleaned[cols].copy()


def build_passport(cleaned: pd.DataFrame) -> pd.DataFrame:
    """Паспорт переменных с правилами и описательной статистикой."""
    pas = pd.DataFrame(
        PASSPORT_RULES,
        columns=["variable", "блок", "источник", "смысл", "единицы", "правило"],
    )
    present = [c for c in pas["variable"] if c in cleaned.columns]
    st = cleaned[present].describe().T[["count", "min", "50%", "max"]]
    st["пропусков_%"] = (100 - st["count"] / len(cleaned) * 100).round(1)
    return pas.merge(st.reset_index().rename(columns={"index": "variable"}), on="variable", how="left")
