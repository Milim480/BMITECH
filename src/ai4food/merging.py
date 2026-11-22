"""
Модуль объединения совместимых таблиц AI4FoodDB на уровне участника и визита.
"""
from pathlib import Path
from zipfile import ZipFile
from typing import Dict, Any, Tuple
import pandas as pd
import numpy as np

from src.common.paths import AI4FOOD_RAW, AI4FOOD_PROCESSED
from src.common.io import save_csv


def build_ai4food_analytic_dataset(zip_path: Path = None) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Выполняет строгое методологически обоснованное объединение таблиц AI4FoodDB:
    - Базовые таблицы участника: participant_information.csv, health.csv, lifestyle.csv (ключ: id).
    - Таблицы уровня визита: anthropometrics, biomarkers, IPAQ, Oviedo, DASS-21 (составной ключ: id, visit).
    - Очистка: удаление строк с пустым visit, замена строковых значений с '<' в биомаркерах.
    """
    if zip_path is None:
        zip_path = AI4FOOD_RAW / "AI4FoodDB.zip"
    
    if not zip_path.exists():
        raise FileNotFoundError(f"Архив {zip_path} не найден.")

    merging_stats = {}

    with ZipFile(zip_path) as z:
        # 1. Таблицы уровня участника
        part = pd.read_csv(z.open("participant_information.csv"))
        merging_stats["participants_raw"] = len(part)

        health = pd.read_csv(z.open("DS2_LifestyleHealth/health.csv"))
        lifestyle = pd.read_csv(z.open("DS2_LifestyleHealth/lifestyle.csv"))
        part_merged = part.merge(health, on="id", how="left").merge(lifestyle, on="id", how="left")

        # 2. Таблицы уровня визита
        anthro = pd.read_csv(z.open("DS1_AnthropometricMeasurements/anthropometrics.csv"))
        anthro = anthro.dropna(subset=["visit"]).copy()
        merging_stats["anthropometrics_records"] = len(anthro)

        biomarkers = pd.read_csv(z.open("DS4_Biomarkers/biomarkers.csv"))
        biomarkers = biomarkers.dropna(subset=["visit"]).copy()

        # Очистка биомаркеров от символа '<' (LOD цензурирование)
        for col in ["crp", "ige"]:
            if col in biomarkers.columns:
                biomarkers[f"{col}_num"] = biomarkers[col].astype(str).str.replace("<", "").astype(float)
                biomarkers.loc[biomarkers[col].astype(str).str.contains("<"), f"{col}_num"] *= 0.5

        ipaq = pd.read_csv(z.open("DS7_PhysicalActivity/IPAQ.csv"))
        ipaq = ipaq.dropna(subset=["visit"]).copy()

        oviedo = pd.read_csv(z.open("DS8_SleepActivity/OviedoSleepQuestionnaire.csv"))
        oviedo = oviedo.dropna(subset=["visit"]).copy()

        dass = pd.read_csv(z.open("DS9_EmotionalState/DASS-21.csv"))
        dass = dass.dropna(subset=["visit"]).copy()

    # Пошаговое объединение визитов по составному ключу (id, visit)
    join_key = ["id", "visit"]
    
    visits_merged = anthro.merge(biomarkers, on=join_key, how="outer", suffixes=("", "_bio")) \
                          .merge(ipaq, on=join_key, how="outer", suffixes=("", "_ipaq")) \
                          .merge(oviedo, on=join_key, how="outer", suffixes=("", "_oviedo")) \
                          .merge(dass, on=join_key, how="outer", suffixes=("", "_dass"))

    # Соединение с метаданными участника
    final_ai4food = visits_merged.merge(part_merged, on="id", how="left")

    merging_stats["final_merged_rows"] = len(final_ai4food)
    merging_stats["unique_participants_in_merged"] = int(final_ai4food["id"].nunique())
    merging_stats["final_columns"] = len(final_ai4food.columns)

    # Сохраняем аналитическую таблицу визитов
    AI4FOOD_PROCESSED.mkdir(parents=True, exist_ok=True)
    out_path = AI4FOOD_PROCESSED / "ai4food_analytic_visits.csv"
    save_csv(final_ai4food, out_path)
    print(f"AI4FoodDB аналитическая таблица визитов сохранена: {out_path} ({final_ai4food.shape})")

    return final_ai4food, merging_stats


if __name__ == "__main__":
    build_ai4food_analytic_dataset()
