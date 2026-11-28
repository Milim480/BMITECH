# Карта `analysis.ipynb`

Исходник: `notebooks/analysis.ipynb` (245 ячеек). Не изменялся.

Разбиение: **один ноутбук на источник**. Рабочая папка ядра: `works/w1-hab/`.

| Файл | Источник | Ячейки исходника |
|---|---|---|
| `brfss.ipynb` | BRFSS 2024 | 0–62 |
| `nhanes.ipynb` | NHANES | 63–71 |
| `ai4food.ipynb` | AI4FoodDB | 72–243 |
| `00_overview.ipynb` | навигация | — |

Пустая ячейка 244 не переносилась. В `brfss.ipynb` сравнение столбцов с codebook стоит после парсинга `variables` (в монолите это была ячейка 6 до парсинга).

## Зависимости монолита

| Ячейка | Проблема |
|---|---|
| 6 | Использует `variables` до ячеек 7–13 |
| 7 | Импорт `Counter` / BeautifulSoup, дальше на них опирается AI4Food |
| 64–66 | `Path`, `urlretrieve`, `nh` — внутри NHANES |
| 73–74 | Открывают `AI4FoodDB.zip` в `Z` |
| 85 | `PurePosixPath`, `Counter` без локального импорта |
| 93+ | Аудиты читают `Z` и `audit_df` (91–92) |

У `ai4food.ipynb` и `nhanes.ipynb` в начале добавлены импорты, чтобы они запускались без блоков других датасетов.

## BRFSS 2024 — `brfss.ipynb` (ячейки 0–62)

| Ячейки | Назначение | Ключевые объекты |
|---|---|---|
| 0–1 | Пути, список `data/raw` | `PROJECT_DIR`, `RAW_DIR`, `CODEBOOK_PATH` |
| 2–5 | XPT zip, чтение SAS, перечень столбцов | `df`, `matches` |
| 6 | Сравнение столбцов df и codebook | `only_df`, `only_cb` — нужен `variables` |
| 7–13 | Разбор HTML codebook | `variables`, `value_labels` |
| 8–9, 19, 44 | Заметки / пустая markdown | — |
| 14–20 | Пересечение с codebook, артефакт `5.4e-79` | `presence`, `TINY` |
| 21–36 | Кодировка HTML, частоты, спецкоды | `vl`, `spec` |
| 37, 57–59 | Запись справочников и `known_issues` | `known` |
| 38–43, 45–56 | Секции, вес/рост, модули по штатам | `info`, `cands` |
| 60–62 | Таблица доступности | `availability` |

## NHANES — `nhanes.ipynb` (ячейки 63–71)

| Ячейки | Назначение | Ключевые объекты |
|---|---|---|
| 63 | Заголовок | — |
| 64–65 | Скачивание/чтение XPT, кандидаты переменных, SEQN | `nh` |
| 66 | Артефакт нуля, коды, left merge по SEQN | `df` |
| 67–69 | Аналитическая выборка, паспорт | `final`, `pas` |
| 70–71 | Графики, `nhanes_analytic.csv` | `fig_dir` |

## AI4FoodDB — `ai4food.ipynb` (ячейки 72–243)

| Ячейки | Назначение | Ключевые объекты |
|---|---|---|
| 72–84 | Архив, участники, анкеты | `Z`, `participants` |
| 85–92 | Файлы, схемы CSV, `audit_df` | `audit_df` |
| 87, 89 | Markdown: таблицы и карта DS1–DS10 | — |
| 93–122 | DS6: пульс и ЭКГ | `hr_audit_df`, `ecg_records_df` |
| 123–152 | DS4: глюкоза и биомаркеры | `glucose_audit_df`, `biomarkers` |
| 153–165 | Участники, DS1 антропометрия, DS2 lifestyle | `suspect`, `health` |
| 166–181 | DS7: активность, VO₂, IPAQ | `ipaq` |
| 182–221 | DS8: сон, HRV, кислород, температура | `oviedo`, `minute_oxygen` |
| 222–243 | DS9 DASS/EDA/стресс, DS10 SUS | `dass`, `sus_numeric` |
