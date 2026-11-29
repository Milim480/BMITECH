"""Render the two HAB audiences from the same verified aggregate tables."""
import argparse
import base64
import io
import json
from html import escape
from pathlib import Path
import sys

import pandas as pd

WORK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK))
from src.nhanes.cohort import BLOCK_NAMES, NAMES

STYLE = """
:root{font:16px/1.55 system-ui,sans-serif;color:#16302d;background:#eff5f2}
body{margin:0} main{max-width:72rem;margin:auto;padding:2rem 1rem}
nav{display:flex;flex-wrap:wrap;gap:1.3rem;margin-bottom:1rem}
a{color:#086a63} a:focus-visible,summary:focus-visible{outline:3px solid #e2a942}
section{padding:clamp(1rem,4vw,3rem);background:white;border:1px solid #b7cdc7;border-radius:1rem;margin-bottom:1.6rem}
.hero{background:#103a34;color:#f4fbf9} .hero h1{font-size:clamp(1.6rem,4vw,3rem);line-height:1.14;max-width:24ch}
.hero a{color:#afe9d4} h2{font-size:1.8rem;margin-top:0} h3{margin:1.6rem 0 .5rem}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(10rem,1fr));gap:1.1rem;margin:1.6rem 0}
.kpis div{border-top:1px solid #76a397;padding:.55rem 0} .kpis strong{display:block;font-size:2.25rem;color:#aae6bc}
figure{margin:1.2rem 0} img{max-width:100%;height:auto;border-radius:.5rem}
.scroll{overflow:auto} table{width:100%;border-collapse:collapse;font-size:.88rem}
th,td{vertical-align:top;text-align:left;padding:.5rem .65rem;border-bottom:1px solid #d0e1dc}
th{background:#e4f1eb} tr:nth-child(even){background:#f5f9f7}
.hero th{background:#26574e} .hero tr:nth-child(even){background:#19463e}
.hero th,.hero td{border-color:#54786f} summary{cursor:pointer;font-weight:650}
td{overflow-wrap:anywhere} @media print{section{border:0} .hero{background:white;color:#16302d} .hero .kpis strong,.hero a{color:#086a63} .hero th,.hero tr:nth-child(even){background:#eef5f2}}
"""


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


def outcome_comparison(factors, sensitivity, metrics):
    from matplotlib.figure import Figure

    blocks = ["diet", "sleep", "stress", "activity"]
    colors = ["#a04d18", "#336b97", "#763e78", "#167363"]
    outcomes = ["sleep_trouble", "obesity", "raised_bp", "pulse80", "bmi", "sbp", "dbp", "pulse"]
    fig = Figure(figsize=(11, 11), layout="constrained")
    axes = fig.subplots(4, 2).flat
    rows, robustness = [], []
    for outcome, ax in zip(outcomes, axes, strict=True):
        group = factors[factors.outcome == outcome].set_index("block").loc[blocks]
        name, unit = NAMES[outcome]
        measure = "падение AUC" if group.metric.iloc[0] == "delta_auc" else f"рост RMSE, {unit}"
        for pos, (block, row) in enumerate(group.iterrows()):
            ax.hlines(pos, row.ci_low, row.ci_high, color=colors[pos], linewidth=2)
            ax.plot(row.importance, pos, "o", color=colors[pos])
        ax.axvline(0, color="#666", linewidth=.8, linestyle="--")
        ax.set_yticks(range(len(blocks)), [BLOCK_NAMES[b] for b in blocks])
        ax.invert_yaxis()
        ax.set_title(name, loc="left", fontweight="bold")
        ax.set_xlabel(measure)
        ax.spines[["top", "right"]].set_visible(False)
        rows.append([name, measure, *(f"{number(r.importance)} {ci(r.ci_low,r.ci_high)}" for r in group.itertuples())])
        gap = metrics["outcomes"][outcome]["leader_contrast"]
        variants = sensitivity[sensitivity.outcome == outcome].groupby("variant")
        leaders = sensitivity.loc[variants.importance.idxmax(), ["variant","block"]].set_index("variant").block
        robustness.append([name, BLOCK_NAMES[gap["first"]], BLOCK_NAMES[gap["second"]],
                           f"{number(gap['gap'])} {ci(gap['ci_low'],gap['ci_high'])}",
                           BLOCK_NAMES[leaders["other_seed"]], BLOCK_NAMES[leaders["wider_energy"]]])
    png = io.BytesIO()
    fig.savefig(png, format="png", dpi=125)
    image = base64.b64encode(png.getvalue()).decode("ascii")
    return (
        "<p>В NHANES лидирующий блок зависит от показателя здоровья. Точка показывает, насколько "
        "ухудшился прогноз на тесте при совместной перестановке признаков одного блока. "
        "Отрезок — 95% bootstrap-интервал для фиксированной модели. Сравнивайте четыре блока "
        "внутри одной панели. Между панелями различаются шкалы, единицы и выборки.</p>"
        f'<figure><img src="data:image/png;base64,{image}" alt="Вклад четырёх блоков по восьми исходам '
        'NHANES с 95% интервалами"><figcaption>Пунктир отмечает нулевое изменение качества. '
        'Числа для всех 32 оценок приведены под рисунком.</figcaption></figure>'
        "<details><summary>Вклад каждого блока и его 95% интервал</summary>" +
        table(["Показатель здоровья","Мера",*(BLOCK_NAMES[b] for b in blocks)], rows) + "</details>"
        "<h2>Насколько устойчив порядок блоков</h2>"
        "<p>Для сообщения врачу о проблемах со сном наибольший вклад дают симптомы DPQ. Для непрерывного ИМТ "
        "и обоих показателей давления первым идёт питание. У ИМТ парный интервал разницы с активностью "
        "включает ноль. Для пульса в уд/мин на первом разбиении лидирует активность, а при смене "
        "разбиения — питание. Это ограничивает вывод о лидере для пульса.</p>"
        "<p>Разрыв — вклад первого блока минус вклад второго в тех же единицах, что на рисунке. "
        "Парный интервал учитывает, что оба блока проверялись на одних людях. "
        "Лидеры выбраны на тесте, поэтому сравнение разведочное. Последние два столбца показывают, "
        "кто вышел первым при смене разбиения и при снятии основного фильтра калорийности.</p>" +
        table(["Исход NHANES","Первый блок","Второй блок","Разрыв [95% CI]","Seed 31415","Без фильтра калорийности"], robustness) +
        "<p>Вклад относится к прогнозу при учёте возраста и пола. Поперечный дизайн и самоотчёт "
        "ограничивают выводы о причинном влиянии привычек. DPQ измеряет депрессивные симптомы. "
        "Жалобы на сон отражают ответ об обращении к врачу.</p><h2>Подробнее о жалобах на сон</h2>")


def defense_focus(focus, factors, contrast_table, out, metrics):
    def unit(row):
        return "падение AUC" if row.metric == "delta_auc" else "рост RMSE, " + NAMES[row.outcome][1]

    if focus is None:
        return ""
    if focus == "sources":
        return "<h2>Что показывает каждый источник</h2>" + contrast_table
    if focus == "limitations":
        return ("<h2>Что позволяют измерить данные</h2><p>В NHANES участники сообщили "
                "о длительности сна и депрессивных симптомах. Для оценки нагрузки использованы "
                "MET-минуты в неделю. Эти измерения ограничивают выводы о качестве сна, "
                "уровне стресса и числе шагов. Поперечные данные позволяют оценить связи.</p>")
    if focus == "outcomes":
        return outcome_comparison(factors, pd.read_csv(out/"model_sensitivity.csv"), metrics)
    selected = factors[factors.outcome == focus].sort_values("importance", ascending=False)
    if selected.empty:
        raise ValueError("Unknown report focus: " + str(focus))
    return (f"<h2>{escape(NAMES[focus][0])}. Сравнение четырёх блоков</h2>" +
            table(["Блок привычек", "Мера", "Вклад", "95% CI"],
                  [(BLOCK_NAMES[r.block], unit(r), number(r.importance), ci(r.ci_low, r.ci_high))
                   for r in selected.itertuples()]))


def build(out, report, executor_calls=None, focus=None, scripted_seconds=None):
    import os
    def link(path):
        return escape(Path(os.path.relpath(path, report.parent)).as_posix(), quote=True)
    def csv(name):
        return pd.read_csv(out / (name + ".csv"))
    metrics = json.loads((out/"metrics.json").read_text())
    clusters = json.loads((out/"clustering_metrics.json").read_text())
    factors = csv("factors")
    main = factors.loc[factors.outcome == metrics["target"]].sort_values("importance", ascending=False)
    first = main.iloc[0]
    title = f"Ведущий блок для сообщения врачу о трудностях сна — {BLOCK_NAMES[first.block]}"
    best = next(r for r in clusters["candidates"] if r["k"] == clusters["selected_k"])
    scores = []
    for target, row in metrics["outcomes"].items():
        key = row["metric"]
        scores.append((NAMES[target][0], row["n_test"], key.upper(), number(row["baseline_"+key]),
                       number(row["control_"+key]), number(row["model_"+key]), number(row["cv_"+key+"_mean"])))
    score_table = table(["Исход", "n теста", "Метрика", "Baseline", "Возраст и пол", "Все признаки", "CV на train"], scores)
    block_table = table(["Блок", "ΔAUC", "95% CI", "Знаки β"], [(BLOCK_NAMES[r.block], number(r.importance),
                        ci(r.ci_low, r.ci_high), r.direction) for r in main.itertuples()])
    contrasts = metrics["leader_contrast"]
    comparison = csv("source_comparison")
    stress = comparison[comparison.block == "stress"]
    contrast_table = table(["Источник", "Поле", "Исход", "Метод", "Оценка", "95% CI", "Единица", "n"],
                           [(r.source, r.variables, r.comparison_outcome, r.method, number(r.estimate),
                             ci(r.ci_low, r.ci_high), r.unit, int(r.n)) for r in stress.itertuples()])
    methods = """<h3>Традиционный способ</h3><p>Аналитик сверяет кодбуки и ключи, программирует преобразования,
проверяет разбиения и пересчитывает таблицы. Второй участник независимо сверяет числа и формулировки.
Ручное время команды не измерялось. Продолжительность вызовов агента и расход токенов для выпуска и проверки приведены в журнале <code>review/skills-run/measurements.json</code>. Сопоставление скорости требует одинаковой задачи и отдельного ручного замера.</p>"""
    if executor_calls is None:
        receipt = out.parent / "review/skills-run/executor.json"
        if receipt.is_file():
            import hashlib
            trace = json.loads(receipt.read_text())
            fingerprint = hashlib.sha256((out/"artifact_sha256.json").read_bytes()).hexdigest()
            if trace.get("manifest_sha256") == fingerprint:
                executor_calls = trace["executor_calls"]
                focus = trace["executor"].get("focus")
                scripted_seconds = trace.get("scripted_seconds")
    if scripted_seconds is not None:
        methods += (f"<p>Сборка HTML с выбранным акцентом из тех же агрегатов и сверка чисел "
                    f"скриптом заняли {number(scripted_seconds)} с и 0 токенов LLM. "
                    "Этот замер покрывает только исполнение кода.</p>")
    if executor_calls:
        duration = sum(call["seconds"] for call in executor_calls)
        steps = [step for call in executor_calls for step in call["steps"]]
        totals = [(step.get("tokens") or {}).get("total") for step in steps]
        token_text = f"{sum(totals)} токенов по данным клиента" if totals and all(isinstance(n,int) for n in totals) else "расход токенов не предоставлен"
        methods += (f"<p>Число сессий executor в OpenCode — {len(executor_calls)}. "
                    f"За {number(duration, 1)} с клиент зарегистрировал {len(steps)} шагов модели. "
                    f"Расход — {token_text}. Это работа с готовыми агрегатами. "
                    "Время ответов человека и последующая независимая проверка учитываются отдельно.</p>")
        loads = sum(call.get("native_skill_loads", []).count("analytical-report") for call in executor_calls)
        if loads:
            methods += (f"<p>Завершённых загрузок analytical-report через инструмент skill — {loads}. "
                        "Они входят в приведённые затраты. Выбор остальных Skills и передача их текстов "
                        "executor зафиксированы в журнале выпуска.</p>")
        if loads > 1:
            methods += ("<p>Повторный вызов Skill расходует контекст. В этом выпуске локальная модель "
                        "повторила загрузку инструкции. Свободная интерпретация модели требует сверки "
                        "с наблюдательным дизайном. Выводы для защиты "
                        "получены из таблиц вкладов, парных интервалов и проверок чувствительности.</p>")
    files = ["metrics.json", "factors.csv", "correlations.csv", "source_comparison.csv", "cluster_profiles.csv",
             "clustering_metrics.json", "hypotheses.csv", "model_sensitivity.csv", "artifact_sha256.json"]
    references = " · ".join(f'<a href="{link(out/name)}">{name}</a>' for name in files)
    img = link(out/"figures/block_importance.png")
    if focus == "outcomes":
        title = "Как меняется ведущий блок привычек для сна, ИМТ, давления и пульса"
    return f"""<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>HAB-01 · Привычки и здоровье</title><style>{STYLE}</style><body><main>
<nav><a href="#defense">Для защиты</a> · <a href="#engineering">Методы и результаты</a></nav>
<section id="defense" class="hero"><p>HAB-01 · результаты исследования</p><h1>{escape(title)}</h1>
{defense_focus(focus, factors, contrast_table, out, metrics)}
<p>NHANES, 2017 — март 2020. Исход — когда-либо сообщал врачу о трудностях со сном. Измерение психического
самочувствия основано на восьми вопросах о депрессивных симптомах. Прямой уровень стресса в модель не входит.</p>
<div class="kpis"><p><b data-metric="model_auc">{number(metrics['model_auc'])}</b> ROC AUC на тесте</p>
<p><b>{metrics['n_test']}</b> участников в тесте</p><p><b>{number(first.importance)}</b> падение AUC при перестановке ведущего блока</p></div>
<img src="{img}" alt="Перестановочная важность четырёх блоков и 95% интервалы"><p>Интервал ведущего блока {ci(first.ci_low,first.ci_high)}.
Разность двух первых блоков {number(contrasts['gap'])}, интервал {ci(contrasts['ci_low'],contrasts['ci_high'])}.</p>
<p>В BRFSS дни плохого психического самочувствия сопоставлены с ИМТ по самоотчёту. В AI4FoodDB связь сообщения
о стрессе с измеренным ИМТ при первом визите неопределённа. У этих сравнений другие шкалы и исходы.</p></section>
<section id="engineering"><h2>Инженерная подача</h2><p>Основная выборка n={metrics['n']}. Seed {metrics['seed']}.
Стандартизация внутри Pipeline, пять фолдов на train. Для регрессий меньшее RMSE означает меньшую ошибку
(ИМТ в кг/м², давление в мм рт. ст., пульс в уд/мин).</p>{score_table}<h3>Блоки в основной модели</h3>{block_table}
<p>Перестановки совместные внутри блока. 95% интервалы получены по {metrics['n_bootstrap']} повторным выборкам test
при фиксированной обученной модели. Mixed означает разные знаки коэффициентов у признаков блока.</p>
<h3>Группы привычек</h3><p>При n={clusters['n']} лучший silhouette {number(best['silhouette'])} при k={best['k']};
минимальный ARI трёх повторов {number(best['ari_min'])}. Исходы использованы для описания готовых групп.</p>
<h3>Сопоставление источников и ограничения</h3><p>В BRFSS анализируются взвешенные связи с ИМТ по самоотчёту,
в AI4FoodDB — ранговые связи по визитам испанской когорты. Шкалы и выборки различаются.
Для NHANES выводы ограничены отобранной выборкой; интервалы не учитывают страты и PSU.
Однодневный рацион, самоотчёты и совпадение измерений по времени ограничивают интерпретацию. Связь не равна причинности.</p>
<h3>Психоэмоциональный блок в трёх выборках</h3>{contrast_table}
{methods}<p>{references}</p><p><a href="{link(WORK/'spec.md')}">Протокол исследования</a> ·
<a href="{link(WORK/'data/PASSPORT.md')}">Паспорта данных</a></p></section></main></body></html>"""


def render(out, report, executor_calls=None, focus=None, scripted_seconds=None):
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(build(out, report, executor_calls, focus, scripted_seconds), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=WORK / "out")
    parser.add_argument("--output", type=Path, default=WORK / "report/report.html")
    args = parser.parse_args()
    render(args.out.resolve(), args.output.resolve())
