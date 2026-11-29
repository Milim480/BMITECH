"""BRFSS weighted associations; adapted from Arina’s HAB-01 notebook (d4c8abb)."""
import re

from lxml import html
import numpy as np
import pandas as pd
import pyreadstat
from scipy import stats
from threadpoolctl import threadpool_limits

from src.inputs import BOOK
from src.common.values import direction, from_code, keep_range

BR_MODULE_STATES = {2: "Alaska", 6: "California", 23: "Maine", 26: "Michigan", 27: "Minnesota",
                    35: "New Mexico", 36: "New York", 37: "North Carolina",
                    41: "Oregon", 49: "Utah", 54: "West Virginia"}

def beverage_daily(series):
    return pd.Series(np.select(
        [series.eq(888), series.between(101, 199), series.between(201, 299), series.between(301, 399)],
        [0.0, series - 100, (series - 200) / 7, (series - 300) / 30], default=np.nan),
        index=series.index)

def weighted_slope(design, predictor):
    fields = [predictor, "bmi", "age", "male"]
    sample = design.dropna(subset=fields).copy()
    weights = sample.weight.to_numpy()
    state = sample.state
    weighted = sample[fields].mul(sample.weight, axis=0)
    state_totals = weighted.groupby(state).transform("sum")
    state_weights = sample.weight.groupby(state).transform("sum")
    centered = sample[fields] - state_totals.div(state_weights, axis=0)
    X = centered[[predictor, "age", "male"]].to_numpy()
    y = centered.bmi.to_numpy()
    normal = X.T @ (weights[:, None] * X)
    inv_normal = np.linalg.inv(normal)
    beta = inv_normal @ (X.T @ (weights * y))
    residual = y - X @ beta
    influence = weights * residual * (X @ inv_normal[:, 0])
    keys = ["state", "stratum", "psu"]
    psu = design[keys].drop_duplicates()
    contrib = (sample[keys].assign(influence=influence)
               .groupby(keys, as_index=False).influence.sum())
    psu = psu.merge(contrib, on=keys, how="left", validate="one_to_one").fillna({"influence": 0})
    strata = psu.groupby(keys[:2]).influence.agg(["size", "var"])
    estimable = strata.loc[strata["size"].gt(1)]
    variance_by_stratum = estimable["size"] * estimable["var"]
    variance = float(variance_by_stratum.sum())
    df = int((strata["size"] - 1).sum())
    singleton = int(len(strata) - len(estimable))
    critical = stats.t.ppf(0.975, df)
    delta = critical * np.sqrt(variance)
    delta_alt = critical * np.sqrt(variance + singleton * variance_by_stratum.mean())
    return {"n": len(sample), "jurisdictions": int(state.nunique()), "estimate": beta[0],
            "ci_low": beta[0] - delta, "ci_high": beta[0] + delta, "direction": direction(beta[0]),
            "df": df, "singleton_strata": singleton,
            "ci_sensitivity_low": beta[0] - delta_alt, "ci_sensitivity_high": beta[0] + delta_alt}


def analyze(paths):
    book_path = paths[BOOK]
    codebook = {}
    for table in html.parse(str(book_path)).xpath("//table"):
        for row in table.xpath(".//tr"):
            description = " ".join(" ".join(row.xpath("./td//text()")).split())
            match = re.search(r"SAS\s+Variable\s+Name:\s*([A-Z0-9_]+)\b", description)
            if match:
                label = re.search(r"Label:\s*(.*?)\s*Section Name:", description)
                codebook[match[1]] = label[1] if label else description
                break
    assert len(codebook) >= 290, "HTML не распознан как кодбук BRFSS 2024."
    assert not any(re.search(r"sleep|blood pressure|hypertension|resting pulse|heart rate", label, re.I)
                   for label in codebook.values()), "Обнаружено дополнительное поле: проверьте карту BRFSS."
    choice = [
        ("diet", "SSBSUGR2", "число раз/сут, регулярная сладкая газировка", "Модуль · 11 штатов LLCP2024"),
        ("diet", "SSBFRUT3", "число раз/сут, другие сладкие напитки", "Модуль · 11 штатов LLCP2024"),
        ("sleep", "SLEPTIM1", "часы сна", "Отсутствует в LLCP2024"),
        ("stress", "MENTHLTH", "дни плохого психического самочувствия из 30", "Самоотчёт, прокси стресса"),
        ("activity", "EXERANY2", "активность вне работы за последние 30 дней, 1/2", "Самоотчёт, без длительности"),
        ("outcome_bmi", "_BMI5", "ИМТ по самоотчёту, кг/м² ×100", "Делим на 100"),
        ("outcome_bp", "BPHIGH6", "сообщение о повышенном АД", "Отсутствует · в отдельных циклах это самоотчёт"),
        ("outcome_pulse", "", "пульс, уд/мин", "В кодбуке нет измерения или пригодного прокси"),
        ("outcome_sleep", "", "жалобы или диагноз сна", "В кодбуке нет подходящего вопроса"),
        ("control", "_AGE80", "возраст, годы, 80 = 80+", "Импутирован CDC"),
        ("control", "SEXVAR", "пол, код CDC", "Корректировка"),
        ("design", "_STATE", "штат или территория, код CDC", "Фиксированные эффекты"),
        ("design", "_LLCPWT", "вес CDC", "Основной файл LLCP2024"),
        ("design", "_STSTR", "страта выборки CDC", "Для дисперсии"),
        ("design", "_PSU", "единица выборки CDC", "Для дисперсии"),
    ]
    availability = pd.DataFrame([{"block_or_outcome": role, "variable": variable,
                                  "present_in_2024_codebook": variable in codebook,
                                  "codebook_label": codebook.get(variable, ""), "measurement": measurement,
                                  "restriction": restriction}
                                 for role, variable, measurement, restriction in choice])
    br_cols = availability.loc[availability.present_in_2024_codebook, "variable"].tolist()
    br_raw, _ = pyreadstat.read_xport(paths["LLCP2024.XPT"], encoding="cp1252", usecols=br_cols)
    assert not {"BPHIGH6", "SLEPTIM1"} & set(codebook)
    br = br_raw.rename(columns={"_STATE": "state", "_STSTR": "stratum", "_PSU": "psu",
                                "_LLCPWT": "weight", "_AGE80": "age"}).copy()
    br["bmi"] = keep_range(br._BMI5, 1, 9999) / 100
    br["male"] = from_code(br.SEXVAR, {1: 1, 2: 0})
    br["mental_10days"] = keep_range(br.MENTHLTH.replace(88, 0), 0, 30) / 10
    br["active"] = from_code(br.EXERANY2, {1: 1, 2: 0})
    br["soda_day"] = beverage_daily(br.SSBSUGR2)
    br["other_sugary_day"] = beverage_daily(br.SSBFRUT3)
    br["sugary_total_day"] = br.soda_day + br.other_sugary_day
    br = br.loc[br.state.lt(60) & br.weight.gt(0)].dropna(subset=["state", "stratum", "psu"]).copy()
    br_module = br.loc[br.state.isin(BR_MODULE_STATES)].copy()
    br_jobs = [
        ("diet", "sugary_total_day", "SSBSUGR2 + SSBFRUT3", "1 раз/сут", "module", br_module),
        ("diet", "soda_day", "SSBSUGR2", "1 раз/сут", "module", br_module),
        ("diet", "other_sugary_day", "SSBFRUT3", "1 раз/сут", "module", br_module),
        ("stress", "mental_10days", "MENTHLTH", "10 дней/30", "core", br),
        ("activity", "active", "EXERANY2", "да против нет", "core", br),
        ("stress", "mental_10days", "MENTHLTH", "10 дней/30", "module_sensitivity", br_module),
        ("activity", "active", "EXERANY2", "да против нет", "module_sensitivity", br_module),
    ]
    for block, factor, variables, contrast, label, design in br_jobs[:3]:
        trimmed = design.assign(**{factor: design[factor].where(design[factor].le(20) & design.bmi.between(12, 80))})
        br_jobs.append((block, factor, variables, contrast, "module_qc_sensitivity", trimmed))
    with threadpool_limits(limits=1):
        br_rows = [{"block": block, "factor": factor, "source_variables": variables,
                    "contrast": contrast, "sample": label, "outcome": "_BMI5 / 100",
                    **weighted_slope(design, factor), "status": "estimated"}
                   for block, factor, variables, contrast, label, design in br_jobs]
    br_rows.append({"block": "sleep", "factor": "sleep_duration", "source_variables": "SLEPTIM1",
                    "outcome": "_BMI5 / 100", "status": "unavailable_in_LLCP2024"})
    br_associations = pd.DataFrame(br_rows)
    return availability, br_associations
