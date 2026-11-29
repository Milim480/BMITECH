# HAB-01 · Привычки и здоровье

[Ноутбук](notebook.ipynb) отвечает на вопрос о связи питания, сна, психического самочувствия и активности с показателями здоровья. Основной источник — NHANES 2017 — март 2020 с диетическим дополнением USDA FPED по тем же участникам и суткам. BRFSS 2024 и AI4FoodDB рассматриваются на собственных выборках. [Протокол](spec.md) · [Паспорт](data/PASSPORT.md) · [Рабочий отчёт](report/report.html)

## Как повторить

Из корня репозитория перейдите в каталог работы. Проверенное окружение — CPython 3.12.13 на Linux. Активируйте Python 3.12 перед созданием среды.

```bash
cd works/w1-hab
python3.12 -m venv .venv-hab
. .venv-hab/bin/activate
python -m pip install -r requirements.txt
python -m src.inputs
python scripts/execute_notebook.py --offline
python tools/verify_artifacts.py .
```

CLI для расчёта агрегатов без Jupyter — `python scripts/run_analysis.py --offline`; только рабочий HTML — `python scripts/build_report.py`. Отдельный каталог для CLI задаётся `--output-dir`. Ноутбук запускается напрямую из папки работы или корня проекта. Зависимости устанавливаются до запуска. При наличии входов `python -m src.inputs --offline` проверяет все 20 хэшей. Формирование промежуточного XPT BRFSS требует около 1,1 ГБ свободного места сверх исходных ZIP. В настройках запуска поддерживаются `HAB_DATA_DIR` (входы), `HAB_OUTPUT_DIR` и `HAB_REPORT_PATH` (ноутбук). Запись агрегатов начинается после завершения всех вычислений.

В `data/raw/nhanes/` помещаются семь P_*.xpt и исходный контейнер FPED_DR1TOT_1720_sas.EXE (читается как архив). В `data/raw/` — BRFSS_2024_XPT.zip, BRFSS_2024_Codebook.zip и AI4FoodDB.zip. Автозагрузка использует адреса владельцев из `src/inputs.py`. Во время проверки HTTPS-сервер AI4FoodDB не предоставил цепочку сертификатов, принятую локальной средой. Расчёт проверен с локальной командной копией ZIP, подтверждённой SHA-256. При такой ошибке положите оригинальный ZIP с совпадающей контрольной суммой в каталог входов. [Источник AI4FoodDB](https://github.com/AI4Food/AI4FoodDB) · [Контрольные суммы](data/input_sha256.json)

## Где искать ответ

| Вопрос | Артефакт |
|---|---|
| Кто попал в выборку и что изменилось после отбора? | [Стадии](out/selection_flow.csv), [состав](out/selection_composition.csv), [QC](out/quality_checks.json), [статистики и группы](out/descriptives.csv) |
| Как связаны отдельные признаки с измерениями здоровья? | [Ранжирование, n, интервалы и FDR](out/correlations.csv), [матрица](out/correlation_matrix.csv), [проверка H1–H4](out/hypotheses.csv) |
| Что предсказывают четыре блока после учёта возраста и пола? | [Метрики восьми моделей](out/metrics.json), [блочные важности и направления](out/factors.csv), [знаки признаков](out/nhanes_factors_by_outcome.csv), [устойчивость](out/model_sensitivity.csv) |
| Какие профили привычек встречаются? | [PCA](out/pca_loadings.csv), [выбор k и устойчивость](out/clustering_metrics.json), [профили](out/cluster_profiles.csv), [рисунки](out/figures/) |
| Чем различаются три источника? | [Таблица соответствия](out/source_comparison.csv), [BRFSS](out/brfss_associations.csv), [AI4FoodDB](out/ai4food_spearman.csv) |
| Что сохранилось от участников? | [Происхождение артефактов](../../audit/branch_comparison.md), [индивидуальный вклад](../../audit/contributions.md), [результаты ранней взвешенной модели ожирения](out/legacy_obesity/metrics.json) |

В [out/artifact_sha256.json](out/artifact_sha256.json) перечислены артефакты текущего прогона. Каталог `out/legacy_obesity/` содержит побайтно воспроизведённый результат коммита 923d5f3 для другой постановки: отдельное окружение команды, 18+, выборочный вес первого дня, импутация и два seed. После исправления кодировки XPT все четыре исторических файла также побайтно воспроизведены в общем окружении Python 3.12.13. Архивная команда `python -m src.nhanes.run_pipeline` пишет в этот подкаталог. Исходные разведочные ноутбуки и заметки сохранены в notebooks/ и review/. Для сдачи используется notebook.ipynb.

Детерминированная сверка таблиц и HTML запускается через `tools/verify_artifacts.py`. Порядок выпуска отчёта из агрегатов, запуск двух ролей и проверка свидетельств приведены в [инструкции Skills](../../shared/skills/README.md).
