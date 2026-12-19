# RUNBOOK — справочник администратора и разработчика

Подробная конфигурация сервиса `ms-trend`, управление моделями, Docker-профили, эндпоинты и диагностика. Краткий старт — в [README.md](../README.md).

## 1. Контракты и режимы работы

- **Вход:** JSON-конверт `contractVersion: model-window-64x6-v1` (`contracts/ds-window-envelope.v1.schema.json`), окно `64 × 6` (`rd_value, open, high, low, close, volume`).
- **Выход (`MS_OUTPUT_FORMAT`):**
  - `ms-result.v1` (по умолчанию) — внутренний формат (публикуются `OK` и `NO_SIGNAL`).
  - `mifi-signal.v0` — формат сигналов (`symbol`, `windowEndTimestamp`, `predicted_turn_event`, `event_probabilities`, `predicted_turn_state`, `state_probabilities`, `model_version`, `feature_schema_version` и служебные поля; публикуются только `OK`, `NO_SIGNAL` пропускается).
- **Режимы (`MS_MODE`):** `dry_run` (запись только в `<state>/dry_run_results.jsonl`, без сети) и `shadow` (отправка в `MS_PUBLISHER`).

## 2. Переменные окружения (`MS_*`)

Настройки задаются через `deployment/.env` (шаблон — `deployment/.env.example`) или окружение контейнера. Неизвестные переменные отвергаются. Секреты хранятся как `SecretStr` и никогда не попадают в логи, `repr` и записи ответов.

### Основные настройки сервиса

| Переменная | По умолчанию | Описание |
| --- | --- | --- |
| `MS_MODE` | `dry_run` | `dry_run` (только файл) или `shadow` (отправка в `MS_PUBLISHER`) |
| `MS_ARTIFACTS_DIR` | `artifacts` (`/app/artifacts`) | Каталог с `registry.json` и версиями моделей |
| `MS_STATE_DB` | `state/ms.sqlite` (`/app/state/ms.sqlite`) | SQLite идемпотентности; рядом создаётся `ms.outbox.sqlite` |
| `MS_ENABLED_TASKS` | `direction_state:1m` | Активные задачи через запятую (`<task>:<tf>`) |
| `MS_ALLOWED_SYMBOLS` | пусто (в compose `*`) | Тикеры без суффикса `USDT` (`ASTR,1000PEPE`) или `*` (любой). Пусто без файла → все окна `UNKNOWN_SYMBOL` |
| `MS_ALLOWED_SYMBOLS_FILE` | пусто | Список тикеров из JSON/текста (например `manifests/universe-v1.json`). `MS_ALLOWED_SYMBOLS` приоритетнее |
| `MS_MAX_STALENESS_S` | `900` | Порог `STALE` (сек, строго `>`) от времени открытия последнего бара |
| `MS_CLOCK_SKEW_S` | `0` | Допуск проверки `UNCLOSED_BAR` при расхождении часов (сек) |
| `MS_PUBLISHER` | `file` | `file` / `http` / `null` (`http` только при `MS_MODE=shadow`) |
| `MS_PUBLISHER_URL`, `MS_PUBLISHER_TOKEN` | — | URL и токен получателя (URL без `user:pass@`) |
| `MS_OUTPUT_FORMAT` | `ms-result.v1` | `ms-result.v1` или `mifi-signal.v0` |
| `MS_RETRY_MAX_ATTEMPTS`, `MS_RETRY_MAX_ELAPSED_S` | `5`, `30` | Политика повторов публикации (5xx / 429 / сеть; прочие 4xx не повторяются) |
| `MS_LATENCY_BUDGET_MS` | `100` | Бюджет латентности окна; превышение пишет warning и метрику |
| `MS_LOG_LEVEL`, `MS_LOG_FORMAT` | `INFO`, `json` | Уровень и формат логов |
| `MS_HOST`, `MS_PORT` | `0.0.0.0`, `8000` | Адрес и порт FastAPI-сервиса |

### Клиент live API и статус-сервер воркера

| Переменная | По умолчанию | Описание |
| --- | --- | --- |
| `MS_SOURCE` | `fixture` | Источник окон для воркера: `fixture` или `api` |
| `MS_SOURCE_URL` | — | Полный URL эндпоинта окон (без кредов в URL) |
| `MS_SOURCE_AUTH` | `bearer` | Тип авторизации: `bearer`, `header`, `basic`, `none` |
| `MS_SOURCE_TOKEN` | — | Токен для `bearer` / `header` (`SecretStr`) |
| `MS_SOURCE_AUTH_HEADER` | `X-API-Key` | Имя заголовка для `header` |
| `MS_SOURCE_USER`, `MS_SOURCE_PASSWORD` | — | Логин и пароль для `basic` (`SecretStr`) |
| `MS_SOURCE_READY_ONLY` | `true` | Добавляет query-параметр `readyOnly=true` |
| `MS_SOURCE_PARAMS` | пусто | Доп. query-строка (например `contractVersion=model-window-64x6-v1&lookbackSteps=64`) |
| `MS_SOURCE_POLL_S` | `30` | Интервал опроса API (сек) |
| `MS_SOURCE_TIMEOUT_S` | `20` | Таймаут HTTP-запроса (сек) |
| `MS_SOURCE_MAX_BYTES` | `33554432` | Лимит размера тела ответа (32 MiB) |
| `MS_SOURCE_RECORD_DIR` | `state/api-raw` | Каталог записи сырых ответов по суткам UTC (`api-YYYY-MM-DD.jsonl.gz`); пусто = выкл |
| `MS_STATUS_PORT`, `MS_STATUS_HOST` | выкл, `127.0.0.1` | Read-only статус-сервер воркера (`/live/*`). В compose порт `8100` проброшен только на `127.0.0.1` |

## 3. Профили Docker Compose и образы

Файл: `deployment/docker-compose.yml`. Все сервисы работают от non-root пользователя `app` (`uid/gid 10001`), `HEALTHCHECK` проверяет `GET /health` (при отсутствии модели контейнер остаётся живым и отвечает `/ready = 503`). При bind-mount каталогов `state/` на хосте убедитесь, что они доступны `uid 10001` (`artifacts/` достаточно `:ro`).

| Профиль | Команда `make` | Состав контейнеров |
| --- | --- | --- |
| `contour` | `make up`, `make demo` | `mock-receiver`, `service`, разовый `fixture-source` (state в `tmpfs`) |
| `live` | `make live` | `mock-receiver`, `service`, `api-worker` (постоянный том `live-state` под SQLite и `api-raw`) |
| `live-mock` | `make live-mock` | `mock-api`, `mock-receiver`, `service`, `api-worker-mock` (том `live-mock-state`) |
| `train` | `make docker-train` | Разовый `train` (`Dockerfile.train`, сырые данные `:ro`, выход в `build/train-out/`) |

Сборка мультиархитектурных образов (`linux/amd64` + `linux/arm64`): `make docker-buildx`.

### Особенности live API и реплея

В live-режиме проверки `STALE` / `UNCLOSED_BAR` используют `SystemClock.now()` на момент обработки, а реплей (`RecordedSource`) ставит часы в `receive_ts_ms` из записи. Окна ровно на границе допуска (15 мин от открытия последнего бара или момент закрытия) при реплее могут получить другой статус. Усечённый хвост `.jsonl.gz` при чтении пропускается с предупреждением. Построение отчёта онлайн-эмуляции по записям: `uv run ms-trend research paper-trade --recorded <dir>`.

## 4. Управление моделями: упаковка, обновление, откат

Команды работают одинаково локально (`uv run ms-trend ...`) и внутри контейнера:

```bash
# Упаковка и установка архива модели
make package-artifact VERSION=ds-1m-20261214-b4f13d2e
make install-artifact VERSION=ds-1m-20261214-b4f13d2e

# Проверка целостности и список версий (* = активная)
uv run ms-trend models verify artifacts/direction_state/1m/<version>
uv run ms-trend models list direction_state/1m

# Переключение на новую версию
uv run ms-trend models activate direction_state/1m <version>
docker restart <контейнер сервиса>
curl -s http://127.0.0.1:8000/v1/models
curl -s -w ' %{http_code}\n' http://127.0.0.1:8000/ready   # 200

# Откат на предыдущую версию из history
uv run ms-trend models rollback direction_state/1m
docker restart <контейнер сервиса>
```

Правила реестра:
- Повторный `rollback` подряд возвращает `nothing to roll back` (чтобы откат не циклился); вернуться вперёд — `models activate`.
- Существующие каталоги версий не изменяются на месте (проверяется `SHA256SUMS`); новая версия = новый каталог.
- Ключ идемпотентности включает `model_version`: после смены модели то же окно пересчитывается заново.

## 5. Эндпоинты и мониторинг

| Эндпоинт | Порт | Назначение |
| --- | --- | --- |
| `GET /health` | `:8000` | Liveness (`200 {"status":"ok",...}`) |
| `GET /ready` | `:8000` | Readiness (`200` или `503` с массивом `reasons`) |
| `GET /v1/models` | `:8000` | Активные модели и метаданные манифеста |
| `POST /v1/windows` | `:8000` | Инференс одного JSON-конверта `model-window-64x6-v1` |
| `GET /metrics` | `:8000` | Prometheus-метрики (`ms_windows_total`, `ms_duplicates_total`, `ms_outbox_pending`, `ms_outbox_dead`, `ms_window_latency_ms` и др.) |
| `GET /live/status` | `:8100` | Состояние воркера live API: опросы, задержки, статистика окон |
| `GET /live/recent?limit=50` | `:8100` | Последние обработанные окна и сигналы |
| `GET /live/paper` | `:8100` | Онлайн-эмуляция торгов (PnL, сделки, открытые позиции) |
| `GET /received` | `:9000` | Сводка `mock-receiver`: `count`, `duplicates`, `conflicts`, `rejected`, `items[]` |

Разовый инференс фикстуры из CLI (без `--now` системные часы отклонят её как `STALE`):

```bash
uv run ms-trend infer --window fixtures/windows/ready.json --now 2026-01-01T01:23:00Z
```

## 6. Коды `NO_SIGNAL` и диагностика

Порядок проверок фиксирован; первая непройденная возвращает код причины:

| Код | Причина | Действие |
| --- | --- | --- |
| `WARMUP` / `NOT_READY` | Источник не накопил 64 непрерывные минуты | Штатно, ждать прогрева |
| `SCHEMA_ERROR` | Нарушена JSON-схема, `contractVersion`, порядок колонок или ошибка хука (`pipeline.hook_failure`) | Сверить с `contracts/ds-window-envelope.v1.schema.json` |
| `WRONG_SHAPE` | Матрица `features` не `64 × 6` | Проверить источник |
| `NON_FINITE` | `NaN` / `inf` / нечисловые значения | Дефект входных данных |
| `INVALID_VALUES` | Цена `<= 0`, объём `< 0` или нарушен OHLC | Дефект входных данных |
| `UNKNOWN_SYMBOL` | Тикер не в `MS_ALLOWED_SYMBOLS(_FILE)` | Проверить имя (без `USDT`) и настройки |
| `GAP` | `pointsCollected != 64` или шаг границ `!= 63` мин | Разрыв в окне; прогноз не строится |
| `UNCLOSED_BAR` | `now < windowEnd + 60 с` | Ждать закрытия бара; при рассинхроне часов задать `MS_CLOCK_SKEW_S` |
| `STALE` | `now - windowEnd > MS_MAX_STALENESS_S` | Задержка доставки или системные часы |
| `DUPLICATE` | Окно уже обработано этой версией модели | Штатно, повторно не публикуется |
| `MODEL_UNAVAILABLE` | Нет активной модели или сбой SQLite | Проверить `/ready`, `models list`, права на `/app/state` |
| `MODEL_INCOMPATIBLE` | Не совпал хэш схемы признаков / контракта | `models verify`, выполнить откат |
| `MODEL_ERROR` | Исключение при инференсе (trace в логах) | Разбор лога, откат модели |

### Частые проблемы

- **`/ready` = 503 (`model_unavailable`):** проверить `models list direction_state/1m`, путь `MS_ARTIFACTS_DIR` и права чтения для `uid 10001`.
- **Все окна `UNKNOWN_SYMBOL`:** пустой `MS_ALLOWED_SYMBOLS` либо тикер передаётся с суффиксом `USDT`.
- **Растёт `ms_outbox_pending`:** получатель недоступен или отвечает `5xx` — фоновый flush дошлёт автоматически каждые 5 с и при рестарте.
- **`ms_outbox_dead > 0`:** получатель окончательно отверг сообщение (`4xx`, например неверный токен или схема) — смотреть `last_error` в `ms.outbox.sqlite`.
- **Остановка воркера на `401`/`403`:** в логе `api.auth_failed` — проверить `MS_SOURCE_AUTH` и креды в `deployment/.env`.
- **Рестарт после падения:** при старте `OutboxDispatcher.reconcile` досылает недоставленные `OK` из `ms.sqlite` без дублей (получатель дедуплицирует по `Idempotency-Key`).
