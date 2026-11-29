"""Visit-specific AI4FoodDB analysis from the team notebook (d4c8abb)."""
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy import stats

from src.common.values import direction, from_code, keep_range
from src.inputs import MANIFEST

N_BOOT_SPEARMAN = 5000

AI_FILES = {
    "lifestyle": "DS2_LifestyleHealth/lifestyle.csv",
    "bmi": "DS1_AnthropometricMeasurements/anthropometrics.csv",
    "vitals": "DS6_VitalSigns/vital_signs.csv",
    "dass": "DS9_EmotionalState/DASS-21.csv",
    "ipaq": "DS7_PhysicalActivity/IPAQ.csv",
    "osq": "DS8_SleepActivity/OviedoSleepQuestionnaire.csv",
}
AI_FIELDS = [
    ("lifestyle", "id", "ключ", "Идентификатор участника", "пустой или повторяющийся ID"),
    ("lifestyle", "water_ml", "мл/сут", "Самоотчёт потребления воды", "отрицательные · >10000 — фильтр проекта"),
    ("lifestyle", "sleep_weekdays", "ч/ночь", "Самоотчёт продолжительности сна в будни", "≤0 или >24"),
    ("lifestyle", "stress", "0/1", "Сообщил о наличии стресса", "вне {0, 1}"),
    ("lifestyle", "exercise", "упорядоченная категория", "Частота тренировок за неделю", "вне 0, 1, 2, 3, 4–5, >5"),
    ("lifestyle", "insomnia", "0/1", "Самоотчёт о бессоннице", "вне {0, 1}"),
    ("bmi", "bmi_kg_m2", "кг/м²", "ИМТ по осмотру", "≤0 · >100 — фильтр проекта"),
    ("vitals", "systolic_blood_pressure_mmhg", "мм рт. ст.", "Систолическое АД", "вне 50–300 — грубый QC"),
    ("vitals", "dyastolic_blood_pressure_mmhg", "мм рт. ст.", "Диастолическое АД · опечатка в оригинале", "вне 30–180 или ДАД ≥ САД — грубый QC"),
    ("vitals", "heart_rate_bpm", "уд/мин", "Пульс на осмотре", "вне 20–250 — грубый QC"),
    ("dass", "stress_score", "баллы 0–21", "Неудвоенная сумма 7 пунктов стресса DASS‑21", "вне 0–21"),
    ("ipaq", "total_met", "MET‑мин/нед.", "Суммарная активность IPAQ по самоотчёту", "отрицательное значение"),
    ("osq", "insomnia_score", "баллы 9–45", "Подшкала бессонницы Oviedo Sleep Questionnaire", "вне 9–45"),
]

def rank_correlations(x, y):
    xr, yr = stats.rankdata(x, axis=-1), stats.rankdata(y, axis=-1)
    xr -= xr.mean(axis=-1, keepdims=True)
    yr -= yr.mean(axis=-1, keepdims=True)
    numerator = np.sum(xr * yr, axis=-1)
    denominator = np.sqrt(np.sum(xr**2, axis=-1) * np.sum(yr**2, axis=-1))
    return np.divide(numerator, denominator, out=np.full_like(numerator, np.nan), where=denominator > 0)

def spearman_boot(frame, predictor, outcome, seed):
    pairs = frame[[predictor, outcome]].dropna()
    n = len(pairs)
    if n < 10 or pairs.nunique().min() < 2:
        return {"n": n, "status": "too_few_or_constant"}
    x, y = pairs.to_numpy(dtype=float).T
    rho = float(rank_correlations(x, y))
    assert np.isclose(rho, stats.spearmanr(x, y).statistic)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(N_BOOT_SPEARMAN, n))
    sampled = rank_correlations(x[idx], y[idx])
    valid = sampled[np.isfinite(sampled)]
    if len(valid) < 0.9 * len(sampled):
        return {"n": n, "rho": rho, "direction": direction(rho), "n_boot_valid": len(valid),
                "status": "bootstrap_degenerate"}
    low, high = np.quantile(valid, [0.025, 0.975])
    return {"n": n, "rho": rho, "ci_low": low, "ci_high": high, "direction": direction(rho),
            "n_boot_valid": len(valid), "status": "estimated"}


def analyze(paths, seed):
    ai_tables = {}
    source_rows, missing_keys = {}, {}
    with ZipFile(paths["AI4FoodDB.zip"]) as archive:
        for table, filename in AI_FILES.items():
            keys = ["id"] if table == "lifestyle" else ["id", "visit"]
            columns = list(dict.fromkeys(keys + [col for name, col, *_ in AI_FIELDS if name == table]))
            with archive.open(filename) as source:
                data = pd.read_csv(source, usecols=columns)
            source_rows[table] = len(data)
            missing_keys[table] = int(data[keys].isna().any(axis=1).sum())
            data = data.dropna(subset=keys)
            if data.duplicated(keys).any():
                raise ValueError(f"Повтор ключа в {filename}")
            ai_tables[table] = data
    ai_passport = pd.DataFrame(AI_FIELDS, columns=["table", "variable", "unit", "meaning", "invalid_or_qc"])
    additional_keys = pd.DataFrame([(key, col, unit, meaning, invalid)
                                    for key in AI_FILES if key != "lifestyle"
                                    for col, unit, meaning, invalid in [
                                        ("id", "ключ", "Идентификатор участника", "пустой или повтор в выбранном визите"),
                                        ("visit", "код визита", "Визит V0/V2 для осмотров · V2 для доп. анкет", "пустой или не совпадает с выбранным визитом")]],
                                   columns=ai_passport.columns)
    ai_passport = pd.concat([ai_passport, additional_keys], ignore_index=True)
    ai_passport["n_source"] = ai_passport.table.map(source_rows)
    ai_passport["unlinked_missing_key"] = ai_passport.table.map(missing_keys)
    ai_passport["file"] = ai_passport.table.map(AI_FILES)
    ai_passport["sha256_csv"] = ai_passport.file.map(MANIFEST)
    ai_passport["sha256_archive"] = MANIFEST["AI4FoodDB.zip"]
    ai_passport["dataset_license"] = "CC BY-NC-ND 4.0 (LICENSE.md авторов)"
    ai_passport["article_license"] = "CC BY 4.0 (DOI 10.1093/database/baad049)"
    ai_passport["license_source"] = "https://github.com/AI4Food/AI4FoodDB/blob/master/LICENSE.md"
    def at_visit(table, visit):
        data = ai_tables[table]
        subset = data.loc[data.visit.eq(visit)].drop(columns="visit")
        assert subset.id.is_unique
        return subset

    def ai_clinical(visit):
        measurements = at_visit("bmi", visit).merge(at_visit("vitals", visit), on="id", validate="one_to_one")
        fields = {
            "bmi_kg_m2": ("bmi", 0.1, 100),
            "systolic_blood_pressure_mmhg": ("sbp", 50, 300),
            "dyastolic_blood_pressure_mmhg": ("dbp", 30, 180),
            "heart_rate_bpm": ("pulse", 20, 250),
        }
        output = measurements[["id"]].copy()
        for field, (name, low, high) in fields.items():
            output[name] = keep_range(measurements[field], low, high)
        output["dbp"] = output.dbp.mask(output.dbp.ge(output.sbp))
        return output

    lifestyle = ai_tables["lifestyle"].copy()
    lifestyle["water_ml"] = keep_range(lifestyle.water_ml, 0, 10000)
    lifestyle["sleep_weekdays"] = keep_range(lifestyle.sleep_weekdays, 0.01, 24)
    lifestyle["stress"] = from_code(lifestyle.stress, {0: 0, 1: 1})
    lifestyle["insomnia"] = from_code(lifestyle.insomnia, {0: 0, 1: 1})
    lifestyle["exercise_rank"] = lifestyle.exercise.astype("string").str.strip().map(
        {"0": 0, "1": 1, "2": 2, "3": 3, "4-5": 4, ">5": 5})
    ai0 = lifestyle.merge(ai_clinical(0), on="id", how="left", validate="one_to_one")
    ai2 = ai_clinical(2)
    for key in ("dass", "ipaq", "osq"):
        ai2 = ai2.merge(at_visit(key, 2), on="id", how="left", validate="one_to_one")
    ai2["stress_score"] = keep_range(ai2.stress_score, 0, 21)
    ai2["total_met"] = ai2.total_met.where(ai2.total_met.ge(0))
    ai2["insomnia_score"] = keep_range(ai2.insomnia_score, 9, 45)
    ai_specs = [
        ("V0", ai0, {"diet": "water_ml", "sleep": "sleep_weekdays", "stress": "stress",
                     "activity": "exercise_rank"}, ["bmi", "sbp", "dbp", "pulse", "insomnia"]),
        ("V2", ai2, {"stress": "stress_score", "activity": "total_met"}, ["bmi", "sbp", "dbp", "pulse", "insomnia_score"]),
    ]
    ai_rows = []
    for visit, data, predictors, outcomes in ai_specs:
        for block, predictor in predictors.items():
            for outcome in outcomes:
                ai_rows.append({"visit": visit, "block": block, "factor": predictor, "outcome": outcome,
                                **spearman_boot(data, predictor, outcome, seed + len(ai_rows))})
    ai_associations = pd.DataFrame(ai_rows)
    return ai_passport, ai_associations
