"""Check HAB-01 artifacts against the rubric and emit evidence as JSON."""
import argparse
import csv
import json
import math
from pathlib import Path
import re
import statistics

from lxml import html

WORK = Path(__file__).resolve().parents[1]
ROOT = WORK.parents[1]
SKILLS = ROOT / ".opencode/skills"


def read(path):
    return path.read_text(encoding="utf-8-sig")


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def has_ci(record, low, high):
    return all(math.isfinite(float(record[key])) for key in (low, high)) and float(record[low]) <= float(record[high])


def review():
    paths = {
        "spec": WORK / "spec.md", "passport": WORK / "data/PASSPORT.md",
        "manifest": WORK / "data/input_sha256.json", "notebook": WORK / "notebook.ipynb",
        "metrics": WORK / "out/metrics.json", "factors": WORK / "out/factors.csv",
        "nh_factors": WORK / "out/nhanes_factors_by_outcome.csv",
        "nh_blocks": WORK / "out/nhanes_blocks_by_outcome.csv",
        "br": WORK / "out/brfss_associations.csv", "ai": WORK / "out/ai4food_spearman.csv",
        "ai_passport": WORK / "out/ai4food_passport.csv", "comparison": WORK / "out/source_comparison.csv",
        "br_map": WORK / "data/processed/codebook/brfss_availability.csv",
        "html": WORK / "report/report.html", "measurements": WORK / "review/measurements.json",
        "config": ROOT / ".opencode/opencode.json", "rubric": ROOT / "shared/rubric/practice-v1.json",
        "executor": SKILLS / "executor/SKILL.md", "checker": SKILLS / "checker/SKILL.md",
        "runner": WORK / "scripts/run_analysis.py",
    }
    rubric = json.loads(read(paths["rubric"]))
    missing_files = [str(p.relative_to(ROOT)) for p in paths.values() if not p.is_file()]
    if missing_files:
        return {"task": "HAB-01", "rubric": rubric["rubric"],
                "checks": [{"criterion": "входы проверки", "status": "missing",
                            "file": "shared/rubric/practice-v1.json", "quote": '"rubric": "practice-v1"',
                            "missing": ", ".join(missing_files)}],
                "blockers": ["В комплекте отсутствуют входы проверки."], "reviewer": "checker local"}
    texts = {key: read(path) for key, path in paths.items()}
    m = json.loads(texts["metrics"])
    bench = json.loads(texts["measurements"])
    config = json.loads(texts["config"])
    notebook = json.loads(texts["notebook"])
    cells = notebook["cells"]
    cell_source = ["".join(cell["source"]) for cell in cells]
    code = "\n".join(src for src, c in zip(cell_source, cells) if c["cell_type"] == "code")
    doc = html.fromstring(texts["html"])
    complete = {key: rows(paths[key]) for key in (
        "factors", "nh_factors", "nh_blocks", "br", "ai", "ai_passport", "comparison", "br_map")}
    matrix = complete["comparison"]
    h = ("Питание", "Сон", "Стресс", "Активность")
    expected_keys = {(r, b) for r in ("NHANES 2017 — март 2020", "BRFSS 2024", "AI4FoodDB") for b in h}
    nblocks = complete["nh_blocks"]
    factors = complete["factors"]
    selected = [r for r in nblocks if r["outcome"] == m["target"] and r["block"] != "control"]
    top = max(selected, key=lambda row: float(row["importance"]))
    checks, blockers = [], []

    def check(criterion, condition, key, quote, gap, *, status="partial"):
        if quote not in texts[key]:
            condition = False
            quote = next((line.strip() for line in texts[key].splitlines() if line.strip()), "")[:160]
        checks.append({"criterion": criterion, "status": "ok" if condition else status,
                       "file": paths[key].relative_to(ROOT).as_posix(),
                       "quote": quote, "missing": "" if condition else gap})

    manifest = json.loads(texts["manifest"])
    valid_hashes = m["data_sha256"] == manifest and all(re.fullmatch("[0-9a-f]{64}", x) for x in manifest.values())
    check("паспорт и очистка", valid_hashes and "Пропуски средним не заполняются." in texts["passport"] and
          'validate="one_to_one"' in code and "dropna(subset=FEATURES)" in code,
          "passport", "Пропуски средним не заполняются.", "Несогласованный паспорт, хэши или правила очистки.")
    comments = all(i and cell_source[i-1].startswith("**Зачем.") and not any(
        out["output_type"] == "error" for out in cell.get("outputs", []))
        for i, cell in enumerate(cells) if cell["cell_type"] == "code")
    check("статистики и графики", comments and "describe().T" in code and
          len(doc.xpath('//*[@id="defense"]//img[starts-with(@src,"data:image/png;base64,")]')) == 1,
          "html", "Падение ROC AUC и доверительные интервалы для четырёх блоков", "Нужны статистики, график и комментарии к каждой ячейке.")
    check("четыре блока и исходы", len(nblocks) == 20 and len(complete["nh_factors"]) == 52 and
          set(m["outcomes"]) == {"sleep_disorder", "obesity", "hypertension", "high_pulse"},
          "html", "блока привычек", "Нужны четыре блока и четыре исхода NHANES.")
    absent = {r["variable"] for r in complete["br_map"] if r["present_in_2024_codebook"] == "False"}
    check("самостоятельный анализ трёх источников", len(complete["ai"]) == 30 and
          len(complete["ai_passport"]) > 10 and len(complete["br"]) > 5 and
          {"BPHIGH6", "SLEPTIM1"} <= absent and
          all(has_ci(r, "ci_low", "ci_high") for r in complete["br"] if r["status"] == "estimated"),
          "passport", "Bootstrap выполнен по участникам внутри визита.", "Проверь карту доступности, паспорт и таблицы интервалов.")
    metrics_ok = (m["seed"] == 42 and m["n"] == m["n_train"] + m["n_test"] and m["baseline_auc"] == 0.5 and
                  m["cv"]["partition"] == "training_only" and len(m["cv_auc_folds"]) == 5 and
                  math.isclose(statistics.mean(m["cv_auc_folds"]), m["cv_auc_mean"]) and
                  math.isclose(statistics.stdev(m["cv_auc_folds"]), m["cv_auc_std"]) and
                  ".fit(Xtr, ytr)" in code and "splitter.split(Xtr, ytr)" in code and
                  not re.search(r"\.fit\([^\n]*Xte", code))
    check("baseline, seed и fit на train", metrics_ok, "metrics", '"partition": "training_only"',
          "Сверить код train/test, seed и метрики.")
    intervals_ok = len(factors) == 13 and len({f["factor"] for f in factors}) == 13 and all(
        has_ci(f, "ci_low", "ci_high") and has_ci(f, "beta_ci_low", "beta_ci_high")
        and f["direction"] in {"+", "-", "0"} and f["cv_direction"] in {"+", "-", "0", "±"} for f in factors)
    check("важность, направление и устойчивость", intervals_ok and len(selected) == 4 and top["block"] == "stress",
          "html", "Знак «±» означает, что направление коэффициента менялось между фолдами.",
          "Сверить важность, интервалы β и устойчивость знаков.")
    check("ограничения и причинность", all(x in texts["html"] for x in
          ("Причинное влияние не доказано.", "Связь не равна причинности.", "Веса NHANES", "самоотчёт")),
          "html", "Связь не равна причинности.", "Явно описать самоотчёт, веса и границы интерпретации.")
    kpis = doc.xpath('//*[@id="defense"]//strong[@data-metric]/text()')
    target_kpis = [f"{m['model_auc']:.3f}".replace(".", ","), "4",
                   f"{m['class_balance'] * 100:.1f}%".replace(".", ",")]
    all_links_ok = all((paths["html"].parent / url).is_file() for url in doc.xpath('//a[starts-with(@href,"../")]/@href')
                       if not url.endswith("review/report.json"))
    engineering_rows = doc.xpath('//*[@id="engineering"]//table[thead/tr/th[text()="β на 1 SD"]]/tbody/tr')
    def fixed(value, signed=False):
        return format(float(value), "+.3f" if signed else ".3f").replace(".", ",").replace("-", "−")

    def bounds(record, low, high):
        return f"[{fixed(record[low])} | {fixed(record[high])}]"

    expected_values = [[fixed(r["coefficient_per_sd"], True), bounds(r, "beta_ci_low", "beta_ci_high"),
                        fixed(r["importance"], True), bounds(r, "ci_low", "ci_high"), r["cv_direction"]]
                       for r in factors]
    engineering_numbers = [[cell.text_content() for cell in row.xpath("./td")[1:6]]
                           for row in engineering_rows]
    check("две подачи и согласованность чисел", kpis == target_kpis and len(doc.xpath('//*[@id="engineering"]')) == 1
          and str(f"{m['n']:,}") in texts["html"] and valid_hashes and all_links_ok and
          engineering_numbers == expected_values and all(digest in texts["html"] for digest in manifest.values()),
          "html", "Инженерная подача", "Сверить заголовки, N, ROC AUC, хэши и ссылки отчёта.")
    duplicated_tables = []
    for section in ("defense", "engineering"):
        table_text = [[cell.text_content() for cell in tr] for tr in doc.xpath(
            f'//*[@id="{section}"]//table[thead/tr/th[1][text()="источник"]]/tbody/tr')]
        duplicated_tables.append(table_text == [list(row.values()) for row in matrix])
    check("сопоставление источников в обеих подачах", all(duplicated_tables) and len(matrix) == 12 and
          {(r["источник"], r["фактор"]) for r in matrix} == expected_keys,
          "html", "Сопоставление источников", "Вставить одни и те же 12 строк CSV в обе подачи.")
    model_run = bench.get("opencode_checker", {})
    python_run = bench.get("analysis_without_llm", {})
    model_tokens = model_run.get("tokens")
    timing_gaps = []
    if not (isinstance(python_run.get("seconds"), (int, float))
            and python_run["seconds"] > 0 and python_run.get("tokens") == 0):
        timing_gaps.append("Замерить время вычислений Python и указать число токенов LLM.")
    if not (model_run.get("status") == "completed"
            and isinstance(model_run.get("seconds"), (int, float)) and model_run["seconds"] > 0
            and isinstance(model_tokens, dict)
            and all(isinstance(model_tokens.get(key), int) and model_tokens[key] > 0
                    for key in ("input", "output"))):
        timing_gaps.append("Замерить время и токены одного полного запуска OpenCode.")
    manual_seconds = bench.get("manual_work_seconds")
    if not (isinstance(manual_seconds, (int, float)) and manual_seconds > 0):
        timing_gaps.append("Замерить активное время человека при выполнении традиционного сценария.")
    check("традиционный способ, время и токены", not timing_gaps and
          len(doc.xpath('//h3[text()="Традиционный способ"]')) == 2, "html", "Традиционный способ",
          " ".join(timing_gaps) or "Добавить раздел с замерами в обе подачи.")
    skill_configs = config["agent"]
    config_ok = (str(config.get("model","")).count("/") == 1 and
                 skill_configs["checker"]["permission"]["edit"] == "deny" and
                 not re.search(r'(sk-[a-zA-Z0-9_-]{15,}|Bearer\s+[A-Za-z0-9_-]{15,})', texts["config"]))
    check("структура и конфигурация", config_ok and all_links_ok, "config", '"default_agent": "checker"',
          "Сверить структуру, модель, доступ checker и отсутствие ключей.")
    gate_ok = ("preflight(WORK, raw)" in texts["runner"] and
               texts["runner"].index("preflight(WORK, raw)") < texts["runner"].index("exec(compile") and
               "Паспорт неполон" in texts["runner"])
    no_mean = not re.search(r"SimpleImputer|\.fillna\([^\n]*\.mean\(", code)
    check("executor", gate_ok and no_mean and "Причинный вывод" in texts["executor"],
          "executor", "Средним пропуски не заполняй.", "Проверить остановку по паспорту, обработку пропусков и причинность.")
    check("checker", config_ok and skill_configs["checker"]["permission"]["bash"] == "deny"
          and model_run.get("status") in {"completed", "completed_without_usage"},
          "checker", "Только JSON, без балла, итоговой оценки, переписывания или изменения файлов.",
          "Полное выполнение checker через модель OpenCode не подтверждено.")
    consultation = texts["spec"].split("## Решения после консультации", 1)
    confirmed = len(consultation) == 2 and "Ответы преподавателя или организатора ожидаются." not in consultation[1]
    check("решения после консультации", confirmed, "spec", "## Решения после консультации",
          "Заполнить подтверждёнными ответами преподавателя или организатора.", status="missing")
    if not metrics_ok:
        blockers.append("Разбиение или метрики NHANES требуют исправления.")
    if not confirmed:
        blockers.append("Отсутствуют подтверждённые ответы консультации.")
    blockers.extend(timing_gaps)
    required = {name for group in rubric["groups"].values() for name in group}
    if required != {item["criterion"] for item in checks}:
        raise ValueError("Вывод checker не покрывает рубрику.")
    return {"task": "HAB-01", "rubric": rubric["rubric"], "checks": checks,
            "blockers": blockers, "reviewer": "checker local"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = json.dumps(review(), indent=2, ensure_ascii=False) + "\n"
    if args.output:
        args.output.write_text(result, encoding="utf-8")
    else:
        print(result, end="")


if __name__ == "__main__":
    main()
