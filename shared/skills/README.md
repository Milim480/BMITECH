# Библиотека исследовательских Skills

Запускайте команды из корня репозитория. Для Python используйте окружение из [инструкции HAB](../../works/w1-hab/README.md), зависимости перечислены в [requirements.txt](../../works/w1-hab/requirements.txt). Библиотека читает CSV в UTF-8 с заголовком и разделителем-запятой. Имена полей и состав блоков задаёт исследователь.

## Работа с новой таблицей

```bash
python -m shared.skills profile table.csv
python -m shared.skills passport table.csv --plan plan.json
python -m shared.skills quality table.csv --plan plan.json
python -m shared.skills bundle table.csv --plan plan.json -o bundle.json
python -m shared.skills figure bundle.json -o coverage.png
python -m shared.skills notebook bundle.json -o findings.ipynb
python -m shared.skills html bundle.json -o report.html
```

Пример плана для исследования оборудования. В наборе одна строка на изделие. Для повторных визитов укажите составной `key` и `group` с идентификатором изделия. Это исключает пересечение изделий между train/test. В таком режиме инструмент пропускает выводы о значимости и интервалы, предполагающие независимость строк.

```json
{
  "source": "Журнал измерений стенда",
  "observation": "изделие",
  "key": ["serial"],
  "features": ["vibration", "heat"],
  "target": "wear",
  "task": "regression",
  "seed": 42,
  "blocks": {"mechanical": ["vibration"], "thermal": ["heat"]},
  "columns": {
    "vibration": {"unit": "мм/с", "meaning": "амплитуда датчика", "range": [0, null]},
    "heat": {"unit": "°C", "missing_codes": [999]},
    "wear": {"unit": "мкм", "meaning": "износ после испытания"}
  },
  "hypotheses": [{"feature": "vibration", "direction": "positive", "min_abs_rho": 0.2, "alpha": 0.05}]
}
```

Для бинарного исхода используйте `task: "binary"` и значения 0/1. Без исхода доступны структура, QC, вопросы и кластеризация. При `"cluster": false` команда bundle пропускает кластеризацию. Отдельные команды `statistics`, `hypotheses`, `model`, `cluster`, `ideas` принимают те же CSV и план. Для поиска по каталогу метаданных используйте `python -m shared.skills search catalog.csv "ключевые слова"`. Для поиска по публичному каталогу DOI используйте `python -m shared.skills discover "water quality" --limit 5`. Отправляются только слова поиска. [Документация DataCite](https://support.datacite.org/docs/api-queries)

Обязательные колонки локального каталога — name, description, url, license, observation.

| Задача | Skills в OpenCode | Что проверить |
|---|---|---|
| Постановка вопроса и поиск материалов | research-ideas, hypothesis-design, dataset-discovery, dataset-explore | Популяция, кодбук, критерий опровержения и дата фиксации плана |
| Паспорт и контроль качества | data-passport, data-quality | Контрольная сумма, ключ, коды пропуска и причины изменения n |
| Разведка, проверка и прогноз | statistical-analysis, predictive-modeling, uncertainty-analysis | Парный n и FDR, базовый прогноз, независимость теста, единицы вклада блока и CI |
| PCA и сегментация | cluster-analysis | Нагрузки и доли дисперсии, silhouette по k, размеры и ARI при повторной инициализации |
| Графики и выдача результатов | analysis-visualization, research-notebook, analytical-report | PNG, исполненный ноутбук по снимку агрегатов, инженерная и короткая подача |
| Работа с человеком и проверка | executor, workflow-comparison, checker | Ответ исследователя, источник каждого вывода, измеренные затраты и пробелы |

Парные связи используют все доступные пары. Модель и кластеризация используют полные значения в требуемых полях. Вклад блока оценивается совместной перестановкой на отложенной четверти выборки. 95% интервал по 200 парным bootstrap-репликам относится к фиксированной модели. Для географически, временно или иерархически зависимых наблюдений согласуйте дизайн проверки отдельно. Выбор гипотезы после просмотра оставляет её разведочной.

## Демонстрация HAB-01 преподавателю

1. Активируйте окружение Python и установите OpenCode. Выполните `opencode debug skill` из корня. Инструкции хранятся в [.opencode/skills](../../.opencode/skills/). Для живого диалога откройте `opencode --agent executor`, передайте наборы данных, задачу и известные ограничения. Executor уточнит только существенное предпочтение и подберёт методы самостоятельно.
2. Выполните `python -m shared.skills.hab verify`. Команда проверяет сохранённые результаты исследования и ноутбук. Для выпуска HTML без вызовов модели используйте `python -m shared.skills.hab release`.
3. Для нового ограниченного эксперимента используйте `python -m shared.skills.hab llm --interactive`. Executor выбирает Skills и спрашивает, какой результат показать на защите. После ответа он получает историю реплик и при необходимости задаёт следующий вопрос. Для выпуска ему передаются тексты выбранных Skills, паспорт, QC и агрегаты. Действие модели `render_verified_report` вызывает проверенный рендерер с выбранным акцентом. Отдельная сессия checker получает рубрику и пакет доказательств. Без `--interactive` вопрос остаётся открытым. По умолчанию используется настроенная модель проекта. Для вызова конкретного бинарника укажите `--opencode /path/to/opencode`.
4. Ключ OpenCode берётся из `OPENCODE_API_KEY`, `BMITECH_API_KEY` или локального игнорируемого `.env`. Значение введите через защищённое хранилище OpenCode или приватный редактор файла с правами 0600. В репозитории хранится пустой `.env.example`. Для просмотра результатов шага 3 ключ не нужен.
5. Откройте [HTML](../../works/w1-hab/report/report.html) и [рубрику](../rubric/practice-v1.json). Запустите `python -m shared.skills.hab check-review` для сверки report.json с ответом модели, цитатами и текущей версией отчёта. Журнал вызовов хранится в works/w1-hab/review/skills-run/. При исчерпании квоты можно показать сохранённый эксперимент. Повторный успешный LLM-прогон заменит комплект свидетельств.

При исчерпанной квоте облака можно воспроизвести демонстрацию через локальный OpenAI-совместимый llama.cpp. На этом компьютере использовались Qwen3-4B-Q4_K_M и сервер на loopback. Для запуска сервера и клиента в двух терминалах:

```bash
llama-server -m Qwen3-4B-Q4_K_M.gguf --alias Qwen3-4B --host 127.0.0.1 --port 18643 -c 24576 -np 1 --reasoning off --jinja
python -m shared.skills.hab llm --model local/Qwen3-4B --interactive
```

Локальный маршрут не получает ключ OpenCode. Опция `--checkpoint /путь/к/частному/каталогу` сохраняет завершённые вызовы при совпадении модели, инструкции роли и запроса. Введённый ответ и длительность ожидания сохраняются в этом же частном каталоге и восстанавливаются только для того же контекста и вопроса. [Модель Qwen](https://huggingface.co/Qwen/Qwen3-4B-GGUF) · [Сервер llama.cpp](https://github.com/ggml-org/llama.cpp)

При продолжении после перезапуска передайте тот же каталог в `--checkpoint`. Параметр `--answer-file ответ.txt` принимает дословную реплику, полученную вне терминала. Время такого ожидания остаётся неизвестным. Если новый вопрос уже разобран, оператор вводит `/covered 1`, где число — номер предыдущей реплики. Журнал сохраняет ссылку на неё и оставляет поле нового ответа пустым.

Проверка на независимой синтетической задаче доступна через `python -m unittest -v shared.skills.test_cli`. Она не использует API или исходные данные HAB.

## Инженерные Skills

В проекте 32 инструкции OpenCode: 16 исследовательских (таблица выше) и 16 инженерных. Выберите одну по задаче. Для технических задач в клиенте используйте обычного агента plan (просмотр) или build (правки). Проектные executor и checker настроены для выпуска HAB и имеют собственные ограничения.

| Skill | Когда вызвать |
|---|---|
| presentation-builder | Собрать слайды и заметки по артефактам в официальном шаблоне, проверить рендер |
| code-documentation | Пояснить контракт и нетривиальные решения в исходниках, проверить сохранение вычислений |
| git-audit | Установить, откуда пришло изменение и чем расходятся снимки веток |
| git-integration | Согласовать план объединения и проверить сохранение контрактов обеих сторон |
| repository-hygiene | Найти лишние артефакты, дубли, проблемы игнорирования и признаки секретов |
| contribution-audit | Подтвердить индивидуальный вклад с привязкой к файлам и ревизиям |
| reproducibility-check | Сопоставить среду, входы и выходы с эталоном по хэшам или численному допуску |
| requirements-audit | Составить матрицу требований с доказательствами и пробелами |
| methodology-review | Проверить измерения, разделение выборок, допущения и границы выводов |
| dependency-management | Разобрать конфликт версий или проверить переносимую установку |
| code-review | Найти дефекты, привязать их к строкам, условиям и последствиям |
| code-refactoring | Упростить реализацию с сохранением наблюдаемого поведения |
| test-generation | Проверить контракт, граничный случай и чувствительность теста к ошибке |
| project-documentation | Актуализировать README, описание архитектуры и инструкции запуска |
| research-handoff | Передать проверяемое состояние и точку продолжения следующему исполнителю |
| llm-provider-management | Проверить маршрут к модели, вызов инструмента и измеренный usage |

Обнаружение без вызова модели: из корня выполните `opencode debug skill`. В диалоге явным запросом будет, например, «Используй skill git-audit, покажи общую базу указанных веток и происхождение файла». Для локального запуска поднимите llama.cpp по команде выше; если локального провайдера ещё нет в клиенте, задайте его только для процесса оболочки:

```bash
export OPENCODE_CONFIG_CONTENT='{"enabled_providers":["local"],"small_model":"local/Qwen3-4B","provider":{"local":{"npm":"@ai-sdk/openai-compatible","name":"Local llama.cpp","options":{"baseURL":"http://127.0.0.1:18643/v1"},"models":{"Qwen3-4B":{"name":"Qwen3-4B","limit":{"context":24576,"output":2048}}}}}}'
opencode --agent plan --model local/Qwen3-4B
```

Пример цепочки при расхождении веток: git-audit → git-integration → reproducibility-check. При изменении реализации: code-review → code-refactoring → test-generation. Для защиты: requirements-audit → methodology-review → presentation-builder. Для передачи: code-documentation → project-documentation → research-handoff. Каждый следующий шаг зависит от обнаруженного пробела.

Документационный diff проверяется отдельно: `python -m shared.skills.doccheck --base REV path/to/module.py`. Для регрессий библиотеки: `python -m unittest -v shared.skills.test_cli shared.skills.test_doccheck`.
