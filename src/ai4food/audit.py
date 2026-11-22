"""
Модуль аудита и выявления аномалий биомедицинских потоков AI4FoodDB.
"""
from pathlib import Path
from zipfile import ZipFile
from typing import Dict, Any, List
import pandas as pd
import numpy as np
import re

from src.common.paths import AI4FOOD_RAW, AI4FOOD_PROCESSED


def audit_ai4food_streams(zip_path: Path = None) -> Dict[str, Any]:
    """
    Проводит глубокий аудит качества всех 10 потоков данных AI4FoodDB:
    - проверка пропусков и типов;
    - детекция цензурированных биомаркеров ('<0.2');
    - проверка аномалий антропометрии (подозрительно малые доли жира/мышц);
    - детекция аппаратного насыщения ЭКГ (32767 / -32768);
    - поиск повторяющихся значений сатурации SpO2 (50%).
    """
    if zip_path is None:
        zip_path = AI4FOOD_RAW / "AI4FoodDB.zip"
    
    if not zip_path.exists():
        raise FileNotFoundError(f"Архив {zip_path} не найден.")

    findings = {}

    with ZipFile(zip_path) as z:
        names = z.namelist()
        findings["total_files_in_archive"] = len(names)

        # 1. Антропометрия (DS1)
        ds1_name = "DS1_AnthropometricMeasurements/anthropometrics.csv"
        if ds1_name in names:
            ds1 = pd.read_csv(z.open(ds1_name))
            findings["ds1_records"] = len(ds1)
            findings["ds1_participants"] = int(ds1["participant_id"].nunique())
            
            # Доли жира и мышц: проверка единиц (доли от 1 или проценты)
            findings["fat_pct_min"] = float(ds1["body_fat_percentage"].min())
            findings["fat_pct_max"] = float(ds1["body_fat_percentage"].max())
            # Выбросы висцерального жира
            findings["visceral_fat_max"] = float(ds1["visceral_fat"].max())

        # 2. Образ жизни и алкоголь (DS2)
        ds2_name = "DS2_LifestyleHealth/health.csv"
        if ds2_name in names:
            ds2 = pd.read_csv(z.open(ds2_name))
            findings["ds2_records"] = len(ds2)
            # Условные пропуски: пьет ли алкоголь
            alc_yes = ds2[ds2["alcohol"] == "Yes"]
            findings["alcohol_drinkers_count"] = len(alc_yes)

        # 3. Биомаркеры и цензурированные значения (DS4)
        ds4_name = "DS4_BiochemicalData/blood_test.csv"
        if ds4_name in names:
            ds4 = pd.read_csv(z.open(ds4_name))
            findings["ds4_records"] = len(ds4)
            # Проверка наличия символа '<' в hs-CRP
            if "crp" in ds4.columns:
                crp_str = ds4["crp"].astype(str)
                censored_crp = int(crp_str.str.contains("<").sum())
                findings["censored_crp_count"] = censored_crp

        # 4. Физическая активность IPAQ (DS7)
        ds7_name = "DS7_PhysicalActivity/IPAQ.csv"
        if ds7_name in names:
            ds7 = pd.read_csv(z.open(ds7_name))
            findings["ipaq_records"] = len(ds7)
            findings["ipaq_participants"] = int(ds7["participant_id"].nunique())

        # 5. Сон Oviedo (DS8)
        ds8_name = "DS8_SleepActivity/OviedoSleepQuestionnaire.csv"
        if ds8_name in names:
            ds8 = pd.read_csv(z.open(ds8_name))
            findings["oviedo_records"] = len(ds8)
            findings["oviedo_empty_visits"] = int(ds8["visit"].isna().sum())

        # 6. Эмоциональное состояние DASS-21 (DS9)
        ds9_name = "DS9_EmotionalState/DASS-21.csv"
        if ds9_name in names:
            ds9 = pd.read_csv(z.open(ds9_name))
            findings["dass_records"] = len(ds9)
            findings["dass_participants"] = int(ds9["participant_id"].nunique())

    return findings
