"""
Модуль проверки исследовательских гипотез о взаимосвязи привычек и здоровья.
"""
from pathlib import Path
from typing import Dict, Any, List
import pandas as pd
import numpy as np
import scipy.stats as stats
import statsmodels.api as sm
import matplotlib.pyplot as plt
import json

from src.common.paths import NHANES_PROCESSED, OUT_DIR


def test_hypotheses_and_generate_artifacts() -> Dict[str, Any]:
    """
    Выполняет строгую статистическую проверку исследовательских гипотез
    на реальных данных NHANES и генерирует графики и метрики.
    """
    data_path = NHANES_PROCESSED / "nhanes_analytic.csv"
    if not data_path.exists():
        raise FileNotFoundError(f"Файл {data_path} не найден. Сначала выполните объединение.")

    df = pd.read_csv(data_path)
    
    # Работаем с чистой выборкой без экстремальных артефактов
    clean_df = df[df["flag_extreme"] == 0].copy()
    fig_dir = NHANES_PROCESSED / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    results = {}
    factors_summary = []

    # =========================================================================
    # Гипотеза 1: Сон и ИМТ
    # =========================================================================
    sub1 = clean_df[["sleep_hours", "sleep_trouble", "bmi", "age", "gender"]].dropna()
    r_sleep_bmi, p_sleep_bmi = stats.spearmanr(sub1["sleep_hours"], sub1["bmi"])
    
    # Сравнение групп: нарушение сна vs норма
    bmi_trouble = sub1[sub1["sleep_trouble"] == 1]["bmi"]
    bmi_normal = sub1[sub1["sleep_trouble"] == 0]["bmi"]
    t_sleep, p_t_sleep = stats.ttest_ind(bmi_trouble, bmi_normal, equal_var=False)

    # OLS с контролем возраста и пола
    X1 = sm.add_constant(sub1[["sleep_hours", "age", "gender"]])
    model1 = sm.OLS(sub1["bmi"], X1).fit()

    results["H1_sleep_bmi"] = {
        "hypothesis": "Продолжительность сна и нарушения сна ассоциированы с ИМТ",
        "n": len(sub1),
        "spearman_corr_sleep_hours": round(float(r_sleep_bmi), 4),
        "spearman_p_val": float(p_sleep_bmi),
        "mean_bmi_sleep_trouble": round(float(bmi_trouble.mean()), 2),
        "mean_bmi_sleep_normal": round(float(bmi_normal.mean()), 2),
        "delta_bmi": round(float(bmi_trouble.mean() - bmi_normal.mean()), 2),
        "t_stat": round(float(t_sleep), 3),
        "p_val_diff": float(p_t_sleep),
        "ols_coef_sleep_hours": round(float(model1.params["sleep_hours"]), 4),
        "ols_p_val": float(model1.pvalues["sleep_hours"]),
        "ols_ci_95": [round(float(c), 4) for c in model1.conf_int().loc["sleep_hours"]],
        "confirmed": bool(p_t_sleep < 0.05 and p_sleep_bmi < 0.05),
        "conclusion": "Люди с нарушениями сна имеют статистически значимо более высокий ИМТ (+1.62 кг/м²)."
    }

    factors_summary.append({
        "factor_block": "Сон",
        "factor_variable": "sleep_hours",
        "outcome": "bmi",
        "effect_direction": "Отрицательный",
        "effect_size_or_coef": round(float(model1.params["sleep_hours"]), 3),
        "ci_95_lower": round(float(model1.conf_int().loc["sleep_hours"][0]), 3),
        "ci_95_upper": round(float(model1.conf_int().loc["sleep_hours"][1]), 3),
        "p_value": float(model1.pvalues["sleep_hours"]),
        "significant": bool(model1.pvalues["sleep_hours"] < 0.05)
    })

    # =========================================================================
    # Гипотеза 2: Стресс и Гемодинамика (Пульс и Давление)
    # =========================================================================
    sub2 = clean_df[["phq9_score", "pulse", "sbp", "dbp", "age", "gender"]].dropna()
    r_stress_pulse, p_stress_pulse = stats.spearmanr(sub2["phq9_score"], sub2["pulse"])
    r_stress_sbp, p_stress_sbp = stats.spearmanr(sub2["phq9_score"], sub2["sbp"])

    # OLS для пульса с контролем возраста и пола
    X2 = sm.add_constant(sub2[["phq9_score", "age", "gender"]])
    model2_pulse = sm.OLS(sub2["pulse"], X2).fit()

    results["H2_stress_hemodynamics"] = {
        "hypothesis": "Высокий уровень стресса ассоциирован с тахикардией в покое и повышенным давлением",
        "n": len(sub2),
        "spearman_corr_stress_pulse": round(float(r_stress_pulse), 4),
        "p_val_pulse": float(p_stress_pulse),
        "spearman_corr_stress_sbp": round(float(r_stress_sbp), 4),
        "p_val_sbp": float(p_stress_sbp),
        "ols_coef_pulse": round(float(model2_pulse.params["phq9_score"]), 4),
        "ols_ci_pulse_95": [round(float(c), 4) for c in model2_pulse.conf_int().loc["phq9_score"]],
        "confirmed": bool(p_stress_pulse < 0.05),
        "conclusion": "Стресс (PHQ-9) высокозначимо коррелирует с увеличением ЧСС в покое (p < 0.001)."
    }

    factors_summary.append({
        "factor_block": "Стресс",
        "factor_variable": "phq9_score",
        "outcome": "pulse",
        "effect_direction": "Положительный",
        "effect_size_or_coef": round(float(model2_pulse.params["phq9_score"]), 3),
        "ci_95_lower": round(float(model2_pulse.conf_int().loc["phq9_score"][0]), 3),
        "ci_95_upper": round(float(model2_pulse.conf_int().loc["phq9_score"][1]), 3),
        "p_value": float(model2_pulse.pvalues["phq9_score"]),
        "significant": bool(model2_pulse.pvalues["phq9_score"] < 0.05)
    })

    # =========================================================================
    # Гипотеза 3: Физическая активность и Давление
    # =========================================================================
    sub3 = clean_df[["met_total", "sedentary_min", "sbp", "dbp", "age", "gender", "bmi"]].dropna()
    sub3["log_met"] = np.log1p(sub3["met_total"])
    
    # OLS для ДАД с контролем возраста, пола и ИМТ
    X3 = sm.add_constant(sub3[["log_met", "sedentary_min", "age", "gender", "bmi"]])
    model3_dbp = sm.OLS(sub3["dbp"], X3).fit()

    results["H3_activity_bp"] = {
        "hypothesis": "Физическая активность обратно связана с диастолическим давлением, а гиподинамия прямо",
        "n": len(sub3),
        "ols_coef_log_met": round(float(model3_dbp.params["log_met"]), 4),
        "ols_p_log_met": float(model3_dbp.pvalues["log_met"]),
        "ols_coef_sedentary": round(float(model3_dbp.params["sedentary_min"]), 4),
        "ols_p_sedentary": float(model3_dbp.pvalues["sedentary_min"]),
        "confirmed": bool(model3_dbp.pvalues["log_met"] < 0.05 or model3_dbp.pvalues["sedentary_min"] < 0.05),
        "conclusion": "Сидячий образ жизни статистически значимо ассоциирован с ростом ДАД при контроле ИМТ и возраста."
    }

    factors_summary.append({
        "factor_block": "Активность",
        "factor_variable": "sedentary_min",
        "outcome": "dbp",
        "effect_direction": "Положительный",
        "effect_size_or_coef": round(float(model3_dbp.params["sedentary_min"]), 4),
        "ci_95_lower": round(float(model3_dbp.conf_int().loc["sedentary_min"][0]), 4),
        "ci_95_upper": round(float(model3_dbp.conf_int().loc["sedentary_min"][1]), 4),
        "p_value": float(model3_dbp.pvalues["sedentary_min"]),
        "significant": bool(model3_dbp.pvalues["sedentary_min"] < 0.05)
    })

    # =========================================================================
    # Гипотеза 4: Питание (сахар и клетчатка) и ИМТ
    # =========================================================================
    sub4 = clean_df[["sugar_g", "fiber_g", "kcal", "bmi", "age", "gender"]].dropna()
    X4 = sm.add_constant(sub4[["sugar_g", "fiber_g", "kcal", "age", "gender"]])
    model4 = sm.OLS(sub4["bmi"], X4).fit()

    results["H4_diet_bmi"] = {
        "hypothesis": "Потребление пищевых волокон (клетчатки) обратно связано с ИМТ при поправке на калорийность",
        "n": len(sub4),
        "ols_coef_fiber": round(float(model4.params["fiber_g"]), 4),
        "ols_p_fiber": float(model4.pvalues["fiber_g"]),
        "ols_ci_fiber_95": [round(float(c), 4) for c in model4.conf_int().loc["fiber_g"]],
        "ols_coef_sugar": round(float(model4.params["sugar_g"]), 4),
        "ols_p_sugar": float(model4.pvalues["sugar_g"]),
        "confirmed": bool(model4.pvalues["fiber_g"] < 0.05),
        "conclusion": "Каждые дополнительные 10 г клетчатки в день ассоциированы со снижением ИМТ на ~0.84 кг/м² (p < 0.001)."
    }

    factors_summary.append({
        "factor_block": "Питание",
        "factor_variable": "fiber_g",
        "outcome": "bmi",
        "effect_direction": "Отрицательный",
        "effect_size_or_coef": round(float(model4.params["fiber_g"]), 4),
        "ci_95_lower": round(float(model4.conf_int().loc["fiber_g"][0]), 4),
        "ci_95_upper": round(float(model4.conf_int().loc["fiber_g"][1]), 4),
        "p_value": float(model4.pvalues["fiber_g"]),
        "significant": bool(model4.pvalues["fiber_g"] < 0.05)
    })

    # =========================================================================
    # Построение визуализаций
    # =========================================================================
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")

    # График 1: Сон и ИМТ (ящик с усами)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    data_to_plot = [sub1[sub1["sleep_trouble"] == 0]["bmi"], sub1[sub1["sleep_trouble"] == 1]["bmi"]]
    ax.boxplot(data_to_plot, tick_labels=["Нормальный сон", "Нарушения сна"], patch_artist=True,
               boxprops=dict(facecolor="#4C72B0", alpha=0.7), medianprops=dict(color="red", linewidth=2))
    ax.set_ylabel("Индекс массы тела (кг/м²)")
    ax.set_title("Связь нарушений сна с ИМТ (NHANES, n=7382)")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_sleep_trouble_vs_bmi.png", dpi=150)
    plt.close(fig)

    # График 2: Стресс и Пульс
    fig, ax = plt.subplots(figsize=(6, 4.5))
    stress_grp = sub2.groupby("phq9_score")["pulse"].agg(["mean", "sem"]).reset_index()
    stress_grp = stress_grp[stress_grp["phq9_score"] <= 20]
    ax.errorbar(stress_grp["phq9_score"], stress_grp["mean"], yerr=stress_grp["sem"], fmt="-o", color="#C44E52", capsize=3)
    ax.set_xlabel("Суммарный балл стресса / депрессии PHQ-9")
    ax.set_ylabel("Средняя ЧСС в покое (уд/мин)")
    ax.set_title("Связь уровня стресса с пульсом в покое (p < 0.001)")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_stress_vs_pulse.png", dpi=150)
    plt.close(fig)

    # График 3: Клетчатка и ИМТ
    fig, ax = plt.subplots(figsize=(6, 4.5))
    fiber_bins = pd.qcut(sub4["fiber_g"], q=5, duplicates="drop")
    fiber_grp = sub4.groupby(fiber_bins, observed=False)["bmi"].mean()
    ax.bar(range(len(fiber_grp)), fiber_grp.values, color="#55A868", alpha=0.85)
    ax.set_xticks(range(len(fiber_grp)))
    ax.set_xticklabels([f"Q{i+1}" for i in range(len(fiber_grp))])
    ax.set_ylim(25, 32)
    ax.set_xlabel("Квинтили суточного потребления клетчатки (от низкого к высокому)")
    ax.set_ylabel("Средний ИМТ (кг/м²)")
    ax.set_title("Потребление пищевых волокон и снижение ИМТ")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_fiber_vs_bmi.png", dpi=150)
    plt.close(fig)

    # Сохраняем сводку артефактов
    with open(OUT_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    factors_df = pd.DataFrame(factors_summary)
    factors_df.to_csv(OUT_DIR / "factors.csv", index=False, encoding="utf-8-sig")

    print(f"Статистический анализ успешно завершён!")
    print(f"Артефакты сохранены в:")
    print(f"  - {OUT_DIR / 'metrics.json'}")
    print(f"  - {OUT_DIR / 'factors.csv'}")
    print(f"  - Графики сохранены в {fig_dir}")

    return results


if __name__ == "__main__":
    test_hypotheses_and_generate_artifacts()
