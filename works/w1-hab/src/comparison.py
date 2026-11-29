"""Compare measured constructs and sampling domains, without merging people."""
import pandas as pd
from src.nhanes.cohort import BLOCKS

BR = {"diet": ("SSBSUGR2 + SSBFRUT3", "частота/сут", "sugary_total_day", "module"),
      "sleep": ("SLEPTIM1 отсутствует", "—", None, None),
      "stress": ("MENTHLTH", "10 дней плохого самочувствия за 30", "mental_10days", "core"),
      "activity": ("EXERANY2", "любая нагрузка вне работы, 1 против 0", "active", "core")}
AI = {"diet": ("water_ml", "мл/сут"), "sleep": ("sleep_weekdays", "ч/ночь"), "stress": ("stress", "0/1"),
      "activity": ("exercise_rank", "порядковая частота/нед")}


def compare(factors, br, ai):
    rows = []
    for block, names in BLOCKS.items():
        r = factors.loc[(factors.outcome == "bmi") & (factors.block == block)].iloc[0]
        rows.append(dict(source="NHANES + FPED", block=block, variables=", ".join(names),
                         population="США, отобранные взрослые ≥20", health_coverage="ИМТ, САД, ДАД, пульс, SLQ050",
                         comparison_outcome="измеренный ИМТ", method="рост test RMSE при перестановке блока",
                         unit="кг/м²", estimate=r.importance, ci_low=r.ci_low, ci_high=r.ci_high, n=int(r.n_test),
                         direction=r.direction, limitation="Направление по коэффициентам признаков; невзвешенная модель"))
        var, unit, key, domain = BR[block]
        row = dict(source="BRFSS 2024", block=block, variables=var, population="Взрослые, 11 штатов" if domain == "module"
                   else "Взрослые в основных юрисдикциях без территорий", health_coverage="ИМТ из самоотчёта",
                   comparison_outcome="ИМТ по росту и весу из опроса", method="взвешенная регрессия с поправками",
                   unit=f"кг/м² на контраст ({unit})", limitation="Самоотчёт, охват LLCP2024")
        if key:
            v = br.loc[(br.factor == key) & (br["sample"] == domain)].iloc[0]
            row.update(estimate=v.estimate, ci_low=v.ci_low, ci_high=v.ci_high, n=int(v.n), direction=v.direction)
        else:
            row.update(method="недоступно", limitation="Нет вопроса о длительности сна в основном файле")
        rows.append(row)
        var, unit = AI[block]
        v = ai.loc[(ai.visit == "V0") & (ai.outcome == "bmi") & (ai.factor == var)].iloc[0]
        rows.append(dict(source="AI4FoodDB", block=block, variables=var, population="Испания, отобранные участники V0",
                         health_coverage="ИМТ, САД, ДАД, пульс, самоотчёт о бессоннице", comparison_outcome="измеренный ИМТ",
                         method="ρ Спирмена, bootstrap по людям V0", unit=f"ρ; предиктор {unit}",
                         estimate=v.rho, ci_low=v.ci_low, ci_high=v.ci_high, n=int(v.n), direction=v.direction,
                         limitation="Малая интервенционная когорта; питание представлено водой"))
    return pd.DataFrame(rows)
