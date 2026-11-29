"""One row per NHANES participant, linked to same-day USDA food equivalents."""
import numpy as np
import pandas as pd
import pyreadstat

from src.common.values import keep_range
from src.inputs import SAS
from src.nhanes.cleaning import PHQ_ITEMS
from src.nhanes.merging import TABLE_NAMES, merge_tables

SEED = 42
BLOCKS = {
    "diet": ["energy", "protein_pct", "fat_pct", "carb_pct", "sugar_pct", "fiber_density", "water", "vegetables"],
    "sleep": ["sleep_wd", "sleep_diff"],
    "stress": ["symptoms"],
    "activity": ["log_met", "sedentary"],
}
FEATURES = sum(BLOCKS.values(), [])
CONTROLS = ["age", "male"]
CONTINUOUS = ["bmi", "sbp", "dbp", "pulse"]
BINARY = ["sleep_trouble", "obesity", "raised_bp", "pulse80"]
OUTCOMES = [*BINARY, *CONTINUOUS]
SEGMENT = ["vegetables", "sleep_wd", "symptoms", "log_met"]
NAMES = {
    "energy": ("Энергия", "ккал/сут"), "protein_pct": ("Белки", "% энергии"),
    "fat_pct": ("Жиры", "% энергии"), "carb_pct": ("Углеводы", "% энергии"),
    "sugar_pct": ("Сахара", "% энергии"), "fiber_density": ("Клетчатка", "г/1000 ккал"),
    "water": ("Простая вода", "л/сут"), "vegetables": ("Овощи без бобовых", "чаш. экв./сут"),
    "sleep_wd": ("Сон в будни", "ч/ночь"), "sleep_diff": ("Разница длительности сна", "ч"),
    "symptoms": ("Симптомы DPQ без сна", "баллы (0–24)"), "log_met": ("Активность", "ln(1 + MET-мин/нед)"),
    "sedentary": ("Сидячее время", "ч/сут"), "age": ("Возраст", "лет"), "male": ("Мужской пол", "0/1"),
    "sleep_trouble": ("Сообщение врачу о трудностях сна", "0/1"), "obesity": ("ИМТ ≥30", "0/1"),
    "raised_bp": ("САД ≥130 или ДАД ≥80", "0/1"), "pulse80": ("Пульс ≥80", "0/1"),
    "bmi": ("ИМТ", "кг/м²"), "sbp": ("САД", "мм рт. ст."), "dbp": ("ДАД", "мм рт. ст."),
    "pulse": ("Пульс", "уд/мин"),
}
BLOCK_NAMES = {"diet": "Питание", "sleep": "Сон", "stress": "Симптомы DPQ", "activity": "Активность"}
PAQ = [("PAQ605", "PAQ610", "PAD615"), ("PAQ620", "PAQ625", "PAD630"),
       ("PAQ635", "PAQ640", "PAD645"), ("PAQ650", "PAQ655", "PAD660"),
       ("PAQ665", "PAQ670", "PAD675")]


def weekly_minutes(frame, triple):
    """Return minutes/week, preserving the PAQ skip pattern within an activity.

    A reported 'no' bypasses the follow-up questions and represents zero.
    Unknown gate answers or invalid days/duration after 'yes' remain missing.
    """
    gate, days, duration = (frame[name] for name in triple)
    minutes = keep_range(days, 1, 7) * keep_range(duration, 10, 1440)
    return minutes.where(gate.eq(1)).mask(gate.eq(2), 0)


def prepare_cohort(paths):
    """Build one row per reliable adult recall from the component paths.

    Returns the indexed frame (including people outside the main energy range),
    component inventory, nested selection counts, composition table and QC counts.
    The full frame is needed for the energy-filter sensitivity analysis. Outcome
    availability is applied later per model. Raises ValueError for invalid SEQN
    cardinality or a mismatch between same-day dietary participant sets.
    """
    tables = {key: pyreadstat.read_xport(paths[key + ".xpt"])[0] for key in TABLE_NAMES}
    fped, _ = pyreadstat.read_sas7bdat(paths[SAS], usecols=["SEQN", "DR1T_V_TOTAL"])
    if set(fped.SEQN) != set(tables["P_DR1TOT"].SEQN):
        raise ValueError("У USDA FPED и CDC разные участники дня 1")
    tables["FPED"] = fped
    inventory = pd.DataFrame([{"component": key, "n": len(data), "n_columns_read": data.shape[1],
                               "key_missing": data.SEQN.isna().sum(), "key_duplicates": data.SEQN.duplicated().sum()}
                              for key, data in tables.items()])
    if inventory[["key_missing", "key_duplicates"]].to_numpy().any():
        raise ValueError("SEQN отсутствует или повторяется")
    d = merge_tables(tables, names=list(tables)).set_index("SEQN")
    a = pd.DataFrame(index=d.index)
    a["age"] = d.RIDAGEYR
    a["male"] = d.RIAGENDR.map({1: 1, 2: 0})
    a["energy"] = d.DR1TKCAL
    for name, col, multiplier in [("protein_pct", "DR1TPROT", 4), ("fat_pct", "DR1TTFAT", 9),
                                  ("carb_pct", "DR1TCARB", 4), ("sugar_pct", "DR1TSUGR", 4)]:
        a[name] = keep_range(100 * multiplier * d[col] / a.energy.where(a.energy.gt(0)), 0, 100)
    a["fiber_density"] = d.DR1TFIBE.where(d.DR1TFIBE.ge(0)) * 1000 / a.energy.where(a.energy.gt(0))
    a["water"] = d.DR1_320Z.where(d.DR1_320Z.ge(0)) / 1000
    a["vegetables"] = d.DR1T_V_TOTAL.where(d.DR1T_V_TOTAL.ge(0))
    a["sleep_wd"] = keep_range(d.SLD012, 2, 14)
    a["sleep_diff"] = keep_range(d.SLD013, 2, 14) - a.sleep_wd
    # Exclude the sleep item to limit overlap with the sleep outcome. Requiring
    # all eight valid answers prevents refusal codes or partial sums lowering the score.
    symptoms = d[[c for c in PHQ_ITEMS if c != "DPQ030"]]
    a["symptoms"] = symptoms.where(symptoms.isin([0, 1, 2, 3])).sum(axis=1, min_count=8)
    minutes = [weekly_minutes(d, triple) for triple in PAQ]
    vigorous = minutes[0] + minutes[3]
    moderate = minutes[1] + minutes[2] + minutes[4]
    excessive = (vigorous + moderate).gt(16 * 60 * 7)
    a["log_met"] = np.log1p((8 * vigorous + 4 * moderate).mask(excessive))
    a["sedentary"] = keep_range(d.PAD680, 0, 1440) / 60
    a["sleep_trouble"] = d.SLQ050.map({1: 1, 2: 0})
    a["bmi"] = d.BMXBMI.where(d.BMXBMI.gt(0))
    for name, prefix in [("sbp", "SY"), ("dbp", "DI"), ("pulse", "PLS")]:
        measures = d[[f"BPXO{prefix}{i}" for i in (1, 2, 3)]]
        measures = measures.where(measures.gt(0))
        a[name] = measures.mean(axis=1).where(measures.count(axis=1).ge(2))
    reversed_bp = a.sbp.le(a.dbp)
    a.loc[reversed_bp, ["sbp", "dbp"]] = np.nan
    # Restore missing outcomes after thresholding: a comparison with NaN would
    # otherwise silently put an unmeasured participant in the negative class.
    a["obesity"] = a.bmi.ge(30).astype(float).where(a.bmi.notna())
    a["raised_bp"] = (a.sbp.ge(130) | a.dbp.ge(80)).astype(float).where(a[["sbp", "dbp"]].notna().all(axis=1))
    a["pulse80"] = a.pulse.ge(80).astype(float).where(a.pulse.notna())
    adult = a.age.ge(20) & a.male.notna()
    nonpreg = adult & d.RIDEXPRG.ne(1)
    reliable = nonpreg & d.DR1DRSTZ.eq(1)
    energy = ((a.male.eq(1) & a.energy.between(800, 4000)) |
              (a.male.eq(0) & a.energy.between(500, 3500)))
    a["main_range"] = energy
    complete = a[FEATURES + CONTROLS].notna().all(axis=1)
    masks = {"all": pd.Series(True, index=a.index), "age_and_sex": adult, "nonpreg": nonpreg,
             "reliable_recall": reliable, "energy_range": reliable & energy,
             "complete_predictors": reliable & energy & complete}
    flow = pd.DataFrame([{"stage": name, "n": int(mask.sum())} for name, mask in masks.items()])
    flow["lost_from_previous"] = flow.n.shift().sub(flow.n).fillna(0).astype(int)
    chosen = masks["complete_predictors"] & a.sleep_trouble.notna()
    composition = []
    for population, mask in [("adult_eligible", nonpreg), ("model_primary", chosen),
                             ("excluded_from_primary", nonpreg & ~chosen)]:
        g = a.loc[mask]
        composition.append(dict(population=population, n=len(g), mean_age=g.age.mean(),
                                female_share=1-g.male.mean(), symptoms_missing=g.symptoms.isna().mean(),
                                bmi_mean=g.bmi.mean(), bmi_n=g.bmi.count()))
    qc = {"population": "reliable_recall", "n": int(reliable.sum()),
          "energy_zero": int((reliable & a.energy.eq(0)).sum()),
          "energy_outside_primary": int((reliable & ~energy).sum()),
          "activity_over_16h_daily": int((reliable & excessive).sum()),
          "sitting_refused_unknown": int((reliable & d.PAD680.isin([7777, 9999])).sum()),
          "sitting_impossible_nonspecial": int((reliable & d.PAD680.gt(1440) & ~d.PAD680.isin([7777, 9999])).sum()),
          "invalid_bp_order": int((reliable & reversed_bp).sum()),
          "bmi_outside_15_70_flag": int((reliable & (a.bmi.lt(15) | a.bmi.gt(70))).sum()),
          "water_over_6l_flag": int((reliable & a.water.gt(6)).sum())}
    return a.loc[reliable].copy(), inventory, flow, pd.DataFrame(composition), qc
