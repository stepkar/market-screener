# Workflow

## 3 декабря 2026

Каркас и `core/` готовы. `make check` зелёный: ruff, `mypy --strict`, 184 теста, покрытие 99.7%. Один коммит `b8a53b3` в ветке `main`.

## Каркас

- `pyproject.toml`: зависимости разделены на runtime, train (`torch`, `optuna`, `mlflow`, `onnx` — пока не ставились) и dev. Там же настройки ruff, mypy, pytest и покрытия.
- `uv.lock`, `Makefile` (`check`, `check-all`, `format`, `serve`, `docker-*`), pre-commit, CI на GitHub Actions.
- `Dockerfile` без torch, `docker-compose.yml` и mock-consumer для тестового контура.
- Пустые пакеты по структуре из плана, CLI `ms-trend version`.

## core/

- `types.py`: перечисления `Timeframe`, `Direction`, `ReversalType`, `Task`, `Device`, `Profile`, `SignalLabel`.
- `domain.py`: `AnalyticSignal` — неизменяемый, с проверкой вероятностей и UTC.
- `schemas.py`: модели API. `Bar` проверяет согласованность OHLC и выравнивание по минуте, `BarsRequest.to_frame()` отдаёт DataFrame. В JSON направление и разворот передаются по имени (`"UP"`, `"TOP"`).
- `config.py`:
  - конфиги разметчиков выбираются по полю `kind`, у каждого есть `lookahead`, из которого берётся purge;
  - `TaskConfig` проверяет, что разметчик подходит к задаче;
  - YAML поддерживает наследование через ключ `extends`;
  - `config_hash` даёт стабильный хэш конфига;
  - `ServiceSettings` читает переменные окружения `MS_*`.
- `protocols.py`: интерфейсы `FeatureBlock`, `Labeler`, `Model`, `Tracker`, `Publisher`.
- `errors.py`, `logging.py`.

В `configs/` лежат `base.yaml`, `signal.yaml`, `direction/1m.yaml`, `reversal/1m.yaml`. Тест проверяет, что все они проходят валидацию.

## Что поменялось относительно плана

- `AnalyticSignal` перенесён в `core/domain.py`, потому что на него ссылается интерфейс `Publisher`. План обновлён.
- ruff 0.17 форматирует и Markdown, поэтому три документа исключены из проверки, иначе он переписал бы их.

## Пока не работает

`make serve` и сборка Docker-образа падают: модуля `ms_trend.inference.service` ещё нет. Он появится при работе над сервисом.

## Дальше

Следующие пункты ядра по плану: `data/` (загрузка, валидация, ресемплинг, разбиения, синтетика), затем `features/` и `labeling/`.

## S0.3 — синтетика (4c9cc83)

`data/synthetic.py`: детерминированный генератор (seed), 3 инструмента × 7000 минут, режимы UP/DOWN/FLAT, причинный `rd_value`, намеренно утечный `signal_barrier`. Дефекты 7 видов с каталогом `fixtures/raw/defects.json` и таблицей в `fixtures/README.md`. Регенерация: `make fixtures-raw`. Тесты: побайтная повторяемость (в т.ч. между процессами), независимый детектор = каталог.

## S0.5 — артефакт, реестр, dummy (47f6d90)

`models/artifact.py`: каталог версии `<task>/<tf>/<version>/`, `model-manifest.json` (поля §10 + `model_format`), `SHA256SUMS`, атомарная запись, `verify_artifact` (состав файлов, хэши, версия = shorthash, хэши feature/label schema, сверка манифеста с side-JSON), `load_artifact` (контракты, хэш схемы → `MODEL_INCOMPATIBLE`, прочее → `MODEL_UNAVAILABLE`; модель из проверенных байтов). `models/registry.py`: атомарный `registry.json`, activate (с verify), rollback по стеку истории. `models/dummy.py`: константные вероятности, формат `dummy-json`. CLI `ms-trend models make-dummy|verify|activate|rollback|list`. Pickle запрещён тестом. Цепочка: sonnet-coder → sonnet-reviewer (APPROVED + 5 minor, исправлены). Загрузчик `lightgbm-text` — в S3.x.

## S0.6 — каталог window-fixtures (faa8e99)

`data/window_fixtures.py` + `fixtures/make_windows.py` (`make fixtures-windows`): 15 DS-конвертов из чистых окон `sample_minutes.csv` (дефекты каталога исключены), `fixtures/windows/EXPECTED.md` (fixture → status/reason, допущения: allowed=BTCUSDT,ETHUSDT, staleness 120 s, единый NOW), потоки `contour.jsonl`, `ready_sequence.jsonl`. Тесты: побайтная регенерация, JSON Schema + pydantic (кроме nan/inf), полнота таблицы, проигрывание ключей идемпотентности. Для S4.1: NaN/Inf режет pydantic — маппить в `NON_FINITE`. Цепочка: grok-coder → grok-reviewer (2 раунда: пара duplicate совпадала по ключу с ready).

## S4.1 — валидатор окна (b74a43d)

`service/validator.py` (`WindowValidator.validate_envelope` → `EnvelopeVerdict`, порядок §11.3: state → SCHEMA → SHAPE → NON_FINITE → INVALID → SYMBOL → GAP → STALE → DUPLICATE-hook; fail-closed, исключения не выходят), `service/clock.py` (System/Fixed/Replay), `service/adapter.py` (`ValidatedWindow` float64 (64,6) read-only). Тесты параметризованы по таблице `EXPECTED.md` (парсится из файла), матрица приоритетов, фаззинг. Цепочка: sonnet-coder → grok-tester → sonnet-reviewer (2 раунда: валидация конфига, `now` один раз на конверт, Mapping, key в ошибках, усиленный фаззинг). Заметки — в temp/plan.md (S4.2/S4.4).

## S1.1 — загрузчик сырых данных и dataset-manifest (56df775)

`data/raw.py` (`load_raw`, `SchemaDiff` с critical-правилами, `infer_dtype`, `lock_raw_dir`, `ensure_not_in_raw`), `data/dataset_manifest.py` (`build_manifest`, `write_manifest` атомарно, отказ перезаписи при изменённом SHA, `verify_raw_unchanged`, `RawDataChangedError`), `core/vcs.py::git_sha`, CLI `ms-trend data manifest|verify|lock`, `make data-manifest`. Raw никогда не пишется, ничего не чинится/сортируется. Цепочка: sonnet-coder → grok-tester → sonnet-reviewer (2 раунда: блокер — int64-overflow timestamp молча терял строку; плюс re.ASCII, регистр .csv/путей, согласованность хэша и парсинга). `make check`: 771 тест, покрытие 98.7%.

## S4.2 — pipeline и состояние (см. git log)

`service/state.py` (SQLite WAL, `idempotency_key` = sha256(symbol|tf|end_ms|task|model_version), `processing_id` = uuid5, `put_if_absent` атомарно, переживает рестарт), `service/pipeline.py` (validate → idempotency → features → model → ms-result.v1; fail-closed, не падает; хранятся только OK; дубль → сохранённый результат, `publish=False`). Цепочка: sonnet-coder → grok-tester (частичный запуск, глобальный cov-gate 80% не применим) → sonnet-reviewer (9 minor, исправлены 1–5,7; 6/8/9 — в заметки плана).

## S1.2 — аудит данных (1de6d2a)

`data/audit.py` (`AuditConfig`, `run_audit` → `DataAudit`, `defects_view`, атомарный `write_audit_json`; сетка = выровненные минуты, первое вхождение; дубли без raw-only колонок; gaps, stale (разрыв рвёт серию), OHLC с приоритетом подтипов, выбросы по MAD, `rd_value`, утечка `signal_barrier` по timestamp-lookup future/past, покрытие и общий период, варианты символов), `data/audit_report.py` (12 разделов, analyst-блоки сохраняются, `signal_barrier` только в разделе 11, графики опционально через matplotlib), CLI `ms-trend data audit`, `make data-audit`. На fixtures — ровно каталог из 30 дефектов, выбросов нет, `leak_risk=HIGH`; отравляющий тест. Цепочка: sonnet-coder → grok-tester → grok-reviewer (APPROVED) + sonnet-reviewer (6 minor → исправлены → APPROVED).

## S3.1 — метрики direction-state (a033951)

`evaluation/direction_metrics.py` (classification report, macro-F1, balanced acc, MCC, log-loss, Brier, confusion; длительности с цензурированием; переключения; ложные переключения 1-к-1 ±tol; задержка начала в окне [−tol, +2H]; reliability/ECE, sweep порогов → NEUTRAL; `evaluate_direction`), `segments.py` (ISO-недели, каузальная σ, терцили по train, `by_segment`), `bootstrap.py` (moving-block CI, парная разница), `_sequences.py`. Golden-тесты с ручными значениями, покрытие 100%. Цепочка: sonnet-coder → grok-tester → grok-reviewer (APPROVED) + sonnet-reviewer (6 minor → исправлены → APPROVED). Общий `make check`: 1058 тестов, покрытие 98.9%.

## S4.3 — FastAPI-приложение (см. git log)

`service/app.py` (`create_app`, `/health /ready /v1/models /v1/windows /metrics`, 200+NO_SIGNAL на плохой payload, 413 по размеру), `service/metrics.py` (Prometheus text, без новых зависимостей), `service/logging_json.py`, `contracts/openapi.json` + тест на совпадение. Цепочка: grok-coder → (tester пропущен, проверки прогнаны оркестратором: ruff/mypy/363 теста) → grok-reviewer APPROVED. Не подключено к cli/Makefile (чужие файлы).

## S4.4 — транспорт (68580c1)

`transport/{retry,publishers,outbox,sources,worker}.py`, `ms-trend serve --source fixture|api`, `make serve-fixture`, openapi подключён к `contracts export|check`. Retry: backoff+full jitter, бюджет по времени, `Retry-After`, 4xx fatal. Outbox: отдельный SQLite v2, ключ `delivery_key` (OK = processing_id, NO_SIGNAL = pid:status:reason), dead-строки после 3 fatal, фоновый flush в сервисе. dry_run = только файл. Цепочка: sonnet-coder → sonnet-reviewer (2 блокера: коллизия MODEL_ERROR→OK, нет ретрая бэклога; исправлены) . `make check`-эквивалент: 1225 тестов, покрытие 92.6%. Открыто: at-most-once разрыв state→outbox (см. plan S4.4→S4.2).

## S1.4 — clean-v1 (см. git log)

`data/clean.py` (`clean_bars`, `build_clean`, `read_clean`, 11 причин исключения по приоритету, `segment_id` по символу, флаги `stale_run`/`outlier`, символы `strip().upper()`), `data/derived_manifest.py` (общий манифест производных датасетов, идемпотентная запись, `verify_outputs`), CLI `ms-trend data clean`, `make data-clean`. На fixtures — ровно каталог дефектов S0.3 (21 исключение из 20777), повторный запуск даёт те же SHA parquet, отравляющий тест (shuffle/noise/garbage/flip/absent) — байт-в-байт. Цепочка: сам (без субагентов). `make check`: 1298 тестов, покрытие 98.1%.

## S1.5 — сэмплер окон (см. git log)

`data/sampling.py` (`build_sample_index`, `sample_symbol`, `SymbolWindows` с zero-copy `view` (N,64,6), `gather` для батча; причины `warmup`/`segment_break`/`stale_run`, учёт сходится со строками). Тесты: hypothesis «ни одно окно не пересекает разрыв/stale», число на fixtures = наивный ручной расчёт. Цепочка: сам (без субагентов). `make check` падает только на чужих `tests/e2e` (ruff); unit+property+integration: 1306 тестов, покрытие 98.1%.
