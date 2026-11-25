"""Build both views of the report from the frozen, aggregate outputs."""
import argparse
import base64
import csv
from html import escape
from io import BytesIO
import json
from pathlib import Path

WORK = Path(__file__).resolve().parents[1]
LABELS = {"diet": "Питание", "sleep": "Сон", "stress": "Стресс (прокси PHQ)", "activity": "Активность"}
SHORT = {"phq8_no_sleep": "Симптомы PHQ без пункта сна", "age": "Возраст", "male": "Пол (код мужчины)",
         "sedentary_h": "Сидячее время", "sleep_weekday_h": "Сон в будни", "sleep_catchup_h": "Разница длительности сна",
         "fiber_g_1000kcal": "Клетчатка на 1000 ккал", "water_l": "Простая вода", "fat_pct": "Доля энергии из жира",
         "sugar_pct": "Доля энергии из сахаров", "activity_log_met": "Физическая активность, log(1+MET)",
         "protein_pct": "Доля энергии из белка", "energy_kcal": "Энергия рациона"}


def read_csv(name):
    with (WORK / "out" / name).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def number(value, digits=3, signed=False):
    pattern = f"{'+' if signed else ''}.{digits}f"
    return format(float(value), pattern).replace(".", ",").replace("-", "−")


def ci(low, high):
    return f"[{number(low)} | {number(high)}]"


def table(headers, rows):
    th = "".join(f'<th scope="col">{escape(str(t))}</th>' for t in headers)
    tb = "".join("<tr>" + "".join(f"<td>{escape(str(t))}</td>" for t in row) + "</tr>"
                 for row in rows)
    return f'<div class="scroll"><table><thead><tr>{th}</tr></thead><tbody>{tb}</tbody></table></div>'


def importance_chart(blocks):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    ordered = sorted(blocks, key=lambda row: float(row["importance"]))
    labels = [LABELS[row["block"]] for row in ordered]
    point = [float(row["importance"]) for row in ordered]
    low = [float(row["ci_low"]) for row in ordered]
    high = [float(row["ci_high"]) for row in ordered]
    fig, ax = plt.subplots(figsize=(7.8, 3.4), layout="constrained")
    fig.patch.set_facecolor("#fff")
    ax.barh(labels, point, height=0.48, color=["#0d766f" if r["block"] == "stress" else "#a6c8c4" for r in ordered])
    ax.hlines(labels, low, high, color="#183630", linewidth=1.5)
    ax.scatter(point, labels, color="#183630", s=18, zorder=3)
    ax.axvline(0, color="#546b66", linewidth=0.8)
    ax.set_xlabel("Падение ROC AUC при перемешивании блока")
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#e1e9e7")
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    with BytesIO() as buf:
        fig.savefig(buf, format="png", dpi=145)
        value = base64.b64encode(buf.getvalue()).decode("ascii")
    plt.close(fig)
    return value


def timing_table(measurement):
    labels = {
        "analysis_without_llm": "Python без LLM · паспорт, вычисления, CSV/JSON",
        "report_build_without_llm": "Python без LLM · обе подачи из готового out/",
        "local_artifact_validation": "Локальная проверка артефактов",
        "opencode_checker": "Проверка OpenCode с моделью",
    }
    if "local_model_checker" in measurement:
        labels["local_model_checker"] = "Проверка локальной моделью · прямой запуск"
    rows = []
    for key, label in labels.items():
        record = measurement.get(key, {})
        elapsed = record.get("seconds")
        counts = record.get("tokens")
        tokens = ("—" if counts is None else
                  f"{counts['input']} входных / {counts['output']} выходных"
                  if isinstance(counts, dict) else str(counts))
        rows.append((label, "—" if elapsed is None else f"{number(elapsed, 2)} с", tokens,
                     record.get("description", "Замер не получен")))
    manual = measurement.get("manual_work_seconds")
    rows.append(("Активное время человека", f"{number(manual, 2)} с" if manual is not None else "—",
                 "0", "Сверка кодбуков, подготовка кода, проверка и редактура без LLM."
                 if manual is not None else "Ручной сценарий с секундомером ещё не проведён."))
    return table(("Этап", "Время", "Токены LLM", "Что измерено"), rows)


def build(measurement):
    m = read_json(WORK / "out/metrics.json")
    factors = read_csv("factors.csv")
    blocks = [r for r in read_csv("nhanes_blocks_by_outcome.csv")
              if r["outcome"] == m["target"] and r["block"] in LABELS]
    if set(LABELS) != {r["block"] for r in blocks} or len(blocks) != len(LABELS):
        raise ValueError("Для основного исхода ожидаются все четыре блока привычек.")
    first = max(blocks, key=lambda r: float(r["importance"]))
    chart = importance_chart(blocks)
    compare = read_csv("source_comparison.csv")
    comparison_table = table(tuple(compare[0]), (tuple(row.values()) for row in compare))
    kpi = (f'<div class="kpis"><div><strong data-metric="model_auc">{number(m["model_auc"])}</strong>ROC AUC на тесте</div>'
           f'<div><strong data-metric="factors">{len(blocks)}</strong>блока привычек</div>'
           f'<div><strong data-metric="class_balance">{number(m["class_balance"] * 100, 1)}%</strong>ответили «да» на SLQ050</div></div>')
    base = (f'На тесте ROC AUC составил {number(m["baseline_auc"])} у baseline и {number(m["control_auc"])}'
            f' у модели с возрастом и полом. Среднее по пяти фолдам train — {number(m["cv_auc_mean"])}'
            f', SD {number(m["cv_auc_std"])}.')
    results = (f'Самый большой вклад у блока «{LABELS[first["block"]]}».'
               f' При его перемешивании ROC AUC уменьшился на {number(first["importance"])}.'
               f' 95% CI {ci(first["ci_low"], first["ci_high"])}. Возраст и пол включены как контрольные переменные.')
    sources = """<p>Общий ориентир — ИМТ. В NHANES исход — измеренный ИМТ ≥30 и интервал блочного ΔAUC.
В BRFSS ИМТ рассчитан по самоотчёту, а интервал относится к взвешенному коэффициенту.
В AI4FoodDB ИМТ измерен на V0, интервал относится к корреляции Спирмена.
Эти оценки отвечают на разные вопросы, поэтому сравнивать величины напрямую нельзя.</p>
<ul><li><b>NHANES.</b> Четыре блока доступны. Результат зависит от исхода и состава модели.</li>
<li><b>BRFSS.</b> Доступны сладкие напитки, дни плохого психического самочувствия и активность.
Сон, измеренное давление и пульс отсутствуют в LLCP2024. Для напитков охвачены 11 штатов,
а величина коэффициента чувствительна к крайним значениям.</li>
<li><b>AI4FoodDB.</b> В архиве нет DS3. В качестве питьевого показателя используется простая вода.
Когорта небольшая, поэтому интервалы широкие. В основном визите CI для четырёх связей с ИМТ включают ноль.</li></ul>"""
    method = """<h3>Традиционный способ</h3>
<p>Аналитик сверяет кодбуки и строит паспорт, очищает данные по правилам полей, затем запускает Python.
После этого проверяет, что таблицы и график собраны из одной версии результатов, и формулирует
ограничения. Расчёт Python, проверка артефактов и запуск OpenCode охватывают разные этапы.
Для сравнения скорости двух подходов нужны замеры одинакового объёма работы.</p>""" + timing_table(measurement)
    factor_rows = []
    for row in factors:
        low, high = float(row["beta_ci_low"]), float(row["beta_ci_high"])
        result = "Положительная связь" if low > 0 else "Отрицательная связь" if high < 0 else "CI β включает ноль"
        factor_rows.append((SHORT[row["factor"]], number(row["coefficient_per_sd"], signed=True),
                            ci(low, high), number(row["importance"], signed=True),
                            ci(row["ci_low"], row["ci_high"]), row["cv_direction"], result))
    factor_table = table(("Признак", "β на 1 SD", "95% CI β", "ΔAUC", "95% CI ΔAUC",
                          "Знак по фолдам", "Вывод"), factor_rows)
    hashes = table(("Вход", "SHA‑256"), m["data_sha256"].items())
    title = ("Блок симптомов PHQ дал наибольший вклад в предсказание сообщения о проблемах со сном"
             if first["block"] == "stress" else f"Блок «{LABELS[first['block']]}» дал наибольший вклад в предсказание")
    return f"""<!doctype html>
<html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>HAB-01 · Привычки и здоровье</title>
<style>
:root{{font:16px/1.55 system-ui,sans-serif;color:#16302d;background:#eff5f2}}
body{{margin:0}} main{{max-width:72rem;margin:auto;padding:2rem 1rem}}
nav{{display:flex;flex-wrap:wrap;gap:1.3rem;margin-bottom:1rem}}
a{{color:#086a63}} a:focus-visible,summary:focus-visible{{outline:3px solid #e2a942}}
section{{padding:clamp(1rem,4vw,3rem);background:white;border:1px solid #b7cdc7;border-radius:1rem;margin-bottom:1.6rem}}
.hero{{background:#103a34;color:#f4fbf9}} .hero h1{{font-size:clamp(1.6rem,4vw,3rem);line-height:1.14;max-width:24ch}}
.hero a{{color:#afe9d4}} h2{{font-size:1.8rem;margin-top:0}} h3{{margin:1.6rem 0 .5rem}}
.kpis{{display:grid;grid-template-columns:repeat(auto-fit,minmax(10rem,1fr));gap:1.1rem;margin:1.6rem 0}}
.kpis div{{border-top:1px solid #76a397;padding:.55rem 0}} .kpis strong{{display:block;font-size:2.25rem;color:#aae6bc}}
figure{{margin:1.2rem 0}} img{{max-width:100%;height:auto;border-radius:.5rem}}
.scroll{{overflow:auto}} table{{width:100%;border-collapse:collapse;font-size:.88rem}}
th,td{{vertical-align:top;text-align:left;padding:.5rem .65rem;border-bottom:1px solid #d0e1dc}}
th{{background:#e4f1eb}} tr:nth-child(even){{background:#f5f9f7}}
.hero th{{background:#26574e}} .hero tr:nth-child(even){{background:#19463e}}
.hero th,.hero td{{border-color:#54786f}} summary{{cursor:pointer;font-weight:650}}
td{{overflow-wrap:anywhere}} @media print{{section{{border:0}} .hero{{background:white;color:#16302d}} .hero .kpis strong,.hero a{{color:#086a63}} .hero th,.hero tr:nth-child(even){{background:#eef5f2}}}}
</style></head><body><main>
<nav aria-label="Подачи отчёта"><a href="#defense">Для защиты</a><a href="#engineering">Инженерная подача</a></nav>
<section id="defense" class="hero">
<p>HAB‑01 · Для защиты</p><h1>{escape(title)}</h1>{kpi}
<figure><img src="data:image/png;base64,{chart}" alt="Падение ROC AUC и доверительные интервалы для четырёх блоков">
<figcaption>{escape(results)}</figcaption></figure>
<p>{escape(base)}</p><p><strong>Причинное влияние не доказано.</strong>
SLQ050 отражает сообщение врачу о проблемах со сном. Блок PHQ — косвенный показатель стресса.</p>
<h3>Сопоставление источников</h3>{sources}
<details><summary>Все 12 строк сопоставления</summary>{comparison_table}</details>
{method}
</section>
<section id="engineering">
<h2>Инженерная подача</h2><p>Версия отчёта 2.2 · версия расчёта {escape(m["artifact_version"])} ·
NHANES 2017 — март 2020 · N = {m["n"]:,} · обучение {m["n_train"]:,} · тест {m["n_test"]:,}.</p>
<p>{escape(base)} {escape(results)}</p>
<p>β — изменение логарифма шансов при увеличении признака на 1 SD при прочих равных. Его CI получен из 1 000
bootstrap-перезапусков на train. CI для ΔAUC оценён отдельно на отложенной выборке.
Знак «±» означает, что направление коэффициента менялось между фолдами.</p>
<h3>Факторы и 95% интервалы</h3>{factor_table}
<h3>Ограничения</h3><p>Данные наблюдательные. Связь не равна причинности. Учитываются самоотчёт,
однодневный рацион и отбор полных случаев. Веса NHANES в модели не применены.
Интервалы точечные, без поправки за множественные сравнения. Внешняя проверка этой модели не проводилась.</p>
<details><summary>Контрольные суммы SHA‑256</summary>{hashes}</details>
<h3>Сопоставление источников</h3>{sources}{comparison_table}
{method}
<p><a href="../out/metrics.json">Метрики</a> · <a href="../out/factors.csv">Факторы</a> ·
<a href="../out/brfss_associations.csv">BRFSS</a> · <a href="../out/ai4food_spearman.csv">AI4FoodDB</a> ·
<a href="../out/source_comparison.csv">CSV сопоставления</a> · <a href="../data/PASSPORT.md">Паспорт</a> ·
<a href="../review/report.json">Проверка</a> · <a href="../review/measurements.json">Журнал замеров</a> ·
<a href="../spec.md">Спецификация</a></p>
</section></main></body></html>"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=WORK / "report/report.html")
    args = parser.parse_args()
    journal = WORK / "review/measurements.json"
    measurements = read_json(journal) if journal.is_file() else {}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(build(measurements), encoding="utf-8")


if __name__ == "__main__":
    main()
