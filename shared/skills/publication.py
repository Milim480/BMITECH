"""Build research prompts, figures and two audience views from one aggregate bundle."""
import base64
import hashlib
import io
import json
from html import escape
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nbformat
import pandas as pd
from nbclient import NotebookClient


def ideas(sections):
    qc = sections["quality"]
    proposals = []
    worst = min(qc["columns"], key=lambda key: qc["columns"][key]["usable"])
    usable = qc["columns"][worst]["usable"]
    if usable < qc["rows"]:
        proposals.append({"question": f"Меняется ли состав выборки при отборе по {worst}?",
                          "evidence": f"{worst}: {usable}/{qc['rows']} допустимых значений",
                          "next_test": "Сравнить доступные характеристики строк с измерением и без него.",
                          "limitation": "Причину пропуска нужно сверить с протоколом сбора."})
    measured = [r for r in sections.get("statistics", []) if r["rho"] is not None]
    if measured:
        row = max(measured, key=lambda r: abs(r["rho"]))
        proposals.append({"question": f"Повторяется ли связь {row['feature']} и {row['target']} в другой выборке?",
                          "evidence": f"Парная ρ={row['rho']:.3f}, n={row['n']}.",
                          "next_test": "До измерения зафиксировать знак и протокол проверки на новых наблюдениях.",
                          "limitation": "Пара выбрана после просмотра данных. Нужна независимая проверка."})
    if not proposals:
        proposals.append({"question": "Какое наблюдение и какой исход дадут проверяемое сравнение?",
                          "evidence": f"В таблице {qc['rows']} строк и {len(qc['columns'])} полей.",
                          "next_test": "Согласовать единицу наблюдения, исход и альтернативное объяснение с исследователем.",
                          "limitation": "По структуре таблицы нельзя установить механизм связи."})
    return proposals


def figure(bundle):
    quality = bundle["quality"]
    values = [(key, val["usable"]/quality["rows"]) for key, val in quality["columns"].items()]
    values = sorted(values, key=lambda x: x[1])[:25]
    fig, ax = plt.subplots(figsize=(8, max(2.5, 1.3+.32*len(values))), layout="constrained")
    ax.barh([x[0] for x in values], [x[1] for x in values], color="#336d82")
    ax.invert_yaxis()
    ax.set(xlim=(0, 1), xlabel="Доля допустимых наблюдений", title=f"Покрытие полей · n={quality['rows']}")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=125)
    plt.close(fig)
    return buf.getvalue()


def html(bundle):
    def table(rows):
        return pd.DataFrame(rows).to_html(index=False, escape=True, na_rep="—", border=0)
    m = bundle.get("model")
    summary = (f"{m['metric']} на тесте {m['model']:.3f}, базовый прогноз {m['baseline']:.3f}, "
               f"n теста {m['n_test']}." if m else "В этом протоколе прогностическая модель отсутствует.")
    sections = [("<h2>Для исследователя</h2><p>" + escape(summary) + "</p>"),
                table(bundle["ideas"]), "<h2>Паспорт и методы</h2>",
                f"<p>Единица наблюдения: {escape(str(bundle['passport']['observation'] or 'не указана'))}. "
                f"SHA-256 входа: <code>{bundle['passport']['sha256']}</code>.</p>",
                table(bundle["passport"]["columns"]), "<h3>Контроль качества</h3>",
                table([{"column": k, **v} for k, v in bundle["quality"]["columns"].items()]),
                '<img alt="Доля допустимых значений" src="data:image/png;base64,' +
                base64.b64encode(figure(bundle)).decode() + '">']
    if "statistics" in bundle:
        sections.extend(["<h3>Парные ранговые связи</h3>", table(bundle["statistics"])])
    if "hypotheses" in bundle:
        sections.extend(["<h3>Критерии гипотез</h3>", table(bundle["hypotheses"])])
    if m:
        sections.extend(["<h3>Модель и базовый прогноз</h3>", table([{k: v for k, v in m.items() if not isinstance(v, dict)}]),
                         table([{"block": k, "permutation_loss_increase": v, "CI 95%": m["block_ci95"].get(k)}
                                for k, v in m["permutation_loss_increase"].items()])])
    if "cluster" in bundle:
        c = bundle["cluster"]
        sections.extend([f"<h3>Кластеры · k={c['selected_k']}, n={c['n']}</h3>", table(c["candidates"]),
                         table([{"cluster": p["cluster"], "n": p["n"], **p["means"]} for p in c["profiles"]])])
    return ('<!doctype html><html lang="ru"><meta charset="utf-8"><title>Исследование таблицы</title>'
            '<style>body{max-width:68rem;margin:2rem auto;font:1rem/1.5 system-ui}td,th{padding:.3rem;'
            'text-align:left;border-bottom:1px solid #ccc}img{max-width:100%}</style><h1>Исследование таблицы</h1>'
            + "".join(sections) + "</html>")


def notebook(bundle_path, execution_dir):
    # Embed the aggregate snapshot. An exported notebook can run independently of the CSV.
    payload = bundle_path.read_bytes()
    checksum = hashlib.sha256(payload).hexdigest()
    cells = [nbformat.v4.new_markdown_cell("# Исследование таблицы\nИсполненный обзор агрегатов. "
                                          "Версии исходной таблицы и протокола приведены в паспорте."),
             nbformat.v4.new_code_cell("import hashlib, json\nimport pandas as pd\n"
                                      f"payload = bytes.fromhex({payload.hex()!r})\n"
                                      f"assert hashlib.sha256(payload).hexdigest() == {checksum!r}\n"
                                      "b = json.loads(payload)\nb['passport']['sha256'], b['plan_sha256']")]
    cells[1].metadata["jupyter"] = {"source_hidden": True}
    for title, expression in [
        ("Паспорт", "pd.DataFrame(b['passport']['columns'])"),
        ("Качество и знаменатели", "pd.DataFrame(b['quality']['columns']).T"),
        ("Статистика", "pd.DataFrame(b.get('statistics', []))"),
        ("Критерии гипотез", "pd.DataFrame(b.get('hypotheses', []))"),
        ("Прогноз и контроль", "b.get('model', 'Модель не задана')"),
        ("Кластеры", "b.get('cluster', 'Кластеризация не задана')"),
        ("Вопросы исследователю", "pd.DataFrame(b['ideas'])"),
    ]:
        cells.extend([nbformat.v4.new_markdown_cell("## " + title), nbformat.v4.new_code_cell(expression)])
    book = nbformat.v4.new_notebook(cells=cells)
    NotebookClient(book, timeout=90, kernel_name="python3").execute(cwd=str(execution_dir))
    return nbformat.writes(book)
