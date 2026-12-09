# RUNBOOK — сервис инференса ms-trend

Сервис принимает DS-окна (`ds-window-envelope.v1`), отдаёт и публикует `ms-result.v1`. Ордеров не отправляет. Режимов «production» нет: `dry_run` (только файл) и `shadow` (тестовый получатель).

Требуется: Docker ≥ 24 с `docker compose`; для сборки артефактов и `make` — Python 3.12 + uv (или тот же образ, см. §3).

## 1. Образ

```bash
docker build -f deployment/Dockerfile -t ms-trend:local .
```

- Пользователь `app`, uid/gid **10001**, не root. `/app/state` (SQLite: идемпотентность + outbox) и `/app/artifacts` принадлежат ему.
- Команда по умолчанию — `uvicorn ms_trend.transport.worker:service_app_from_env --factory`: сервис **с outbox** (досылка после рестарта, сверка state→outbox, фоновый flush). Настройки — только `MS_*`.
- `HEALTHCHECK` = `GET /health` (liveness). `/ready` в healthcheck не используется: без модели контейнер должен жить и отвечать 503, а не перезапускаться.
- Каталоги `state` и `artifacts` на хосте (bind mount), если не тома Docker: должны быть доступны uid 10001 (`chown 10001:10001 <dir>` или `--user "$(id -u):$(id -g)"` для разовых команд). `artifacts` сервису достаточно `:ro`.

## 2. Переменные `MS_*`

Полный пример: `configs/service.example.env`. Пустое значение = «не задано».

| Переменная | По умолчанию | Смысл |
|---|---|---|
| `MS_MODE` | `dry_run` | `dry_run` — результаты только в `<каталог state>/dry_run_results.jsonl`, сеть не используется; `shadow` — в `MS_PUBLISHER` |
| `MS_ARTIFACTS_DIR` | `artifacts` (в образе `/app/artifacts`) | каталог с `registry.json` и версиями моделей |
| `MS_STATE_DB` | `state/ms.sqlite` (в образе `/app/state/ms.sqlite`) | идемпотентность; рядом `ms.outbox.sqlite` |
| `MS_ENABLED_TASKS` | `direction_state:1m` | через запятую `<task>:<tf>` |
| `MS_ALLOWED_SYMBOLS` | пусто | инструменты **без суффикса**: `ASTR,1000PEPE,0G`. Пусто и нет файла → все окна `UNKNOWN_SYMBOL` |
| `MS_ALLOWED_SYMBOLS_FILE` | пусто | список из файла: JSON (`["A","B"]`, `{"symbols":[...]}`, `{"universe":[{"symbol":"A"}]}`) или текст (запятые/строки, `#` — комментарий). Явный `MS_ALLOWED_SYMBOLS` приоритетнее. Боевой список — `manifests/universe-v1.json` (после S1.7; до этого в примере 5 реальных имён) |
| `MS_MAX_STALENESS_S` | `120` | порог `STALE` |
| `MS_SOURCE`, `MS_SOURCE_URL`, `MS_SOURCE_TOKEN` | `fixture`, —, — | `api` — заглушка (`NotImplementedError`) до выдачи API |
| `MS_PUBLISHER` | `file` | `file` / `http` / `null`; `http` только вместе с `shadow` |
| `MS_PUBLISHER_URL`, `MS_PUBLISHER_TOKEN` | —, — | получатель; токен — секрет (в логи не попадает); URL без `user:pass@` |
| `MS_RETRY_MAX_ATTEMPTS`, `MS_RETRY_MAX_ELAPSED_S` | `5`, `30` | retry публикации (5xx/429/сеть; прочие 4xx — без повтора) |
| `MS_LATENCY_BUDGET_MS` | `100` | бюджет латентности окна; превышение — метрика + warning |
| `MS_LOG_LEVEL`, `MS_LOG_FORMAT` | `INFO`, `json` | |
| `MS_HOST`, `MS_PORT` | `0.0.0.0`, `8000` | |

`MS_PROFILE` не существует; неизвестные поля настроек отвергаются.

Реальные символы без `USDT` (`ASTR`, `1000PEPE`). `BTCUSDT/ETHUSDT` остаются только в fixtures и e2e (синтетика).

## 3. Модели: подготовка, обновление, откат

Команды CLI одинаково работают на хосте (`uv run ms-trend ...`) и в образе. Для образа (zsh/bash):

```bash
msctl() { docker run --rm --user "$(id -u):$(id -g)" -v "$PWD/artifacts:/app/artifacts" ms-trend:local ms-trend "$@"; }
```

Перед боевым запуском должна быть активная версия `direction_state/1m`. Для проверки контура без обученной модели — dummy-артефакты:

```bash
mkdir -p artifacts
msctl models make-dummy --created-at 2026-12-01T10:00:00Z --probs 0.2,0.2,0.6 --activate
```

**Обновление** (каталог новой версии `artifacts/direction_state/1m/<version>/` уже на месте):

```bash
msctl models verify /app/artifacts/direction_state/1m/<version>   # OK <version> или FAIL <ReasonCode>
msctl models activate direction_state/1m <version>                # атомарная запись registry.json
msctl models list direction_state/1m                              # * = активная
docker restart <контейнер сервиса>                                # модели читаются при старте
curl -s localhost:8000/v1/models                                  # проверить version
curl -s -w ' %{http_code}\n' localhost:8000/ready                 # 200
```

**Откат** (проверен вручную на двух dummy-артефактах `ds-1m-20261201-3bb46771` → `ds-1m-20261202-5b8ac345`):

```bash
# 1. что активно (до отката: звёздочка на 20261202)
msctl models list direction_state/1m
# 2. откат на предыдущую версию из history
msctl models rollback direction_state/1m          # active direction_state/1m: ds-1m-20261201-3bb46771
# 3. сервис пока держит старую модель в памяти (curl /v1/models покажет 20261202)
# 4. рестарт
docker restart <контейнер сервиса>
# 5. проверка
curl -s localhost:8000/v1/models                  # version = ds-1m-20261201-3bb46771
curl -s -w ' %{http_code}\n' localhost:8000/ready # {"ready":true,"reasons":[]} 200
```

- Второй `rollback` подряд: `nothing to roll back` (откат не «качается» туда-сюда). Вернуться вперёд — `models activate <task/tf> <version>`.
- `registry.json` и `history` не удалять вручную. Версии не менять на месте (хэши в `SHA256SUMS`): новая версия = новый каталог.
- Идемпотентность привязана к `model_version`: после смены версии то же окно считается заново и публикуется как новый результат (другой `processing_id`).
- Битый/несовместимый артефакт сервис не грузит: `/ready` = 503 (`model_unavailable:…` / `model_incompatible:…`), окна получают `NO_SIGNAL`. Процесс не падает.

## 4. Запуск тестового контура (mock-receiver + service + fixture-source)

```bash
export MS_E2E_ARTIFACTS="$PWD/artifacts"     # каталог с активной моделью (§3); по умолчанию .e2e/artifacts
export MS_RECEIVER_PORT=9000                 # порт получателя на хосте (по умолчанию 9000)
dc() { docker compose -f deployment/docker-compose.yml "$@"; }

dc up -d --build mock-receiver service
curl -s -w ' %{http_code}\n' localhost:8000/ready          # 200 {"ready":true,...}
dc run --rm fixture-source                                 # проигрывает fixtures/streams/contour.jsonl
# processed=9 items=12 published=11 duplicates=1 no_signal=8 pending=0
curl -s localhost:9000/received                            # count=9, duplicates=0, conflicts=0, rejected=0
dc down -v
```

Автоматически (поднимает контур сам, ~1 мин): `make e2e`. Без Docker: тот же сценарий in-process входит в `make check`.

Свой запрос к сервису: `curl -s -X POST localhost:8000/v1/windows --data-binary @окно.json`. Окна fixtures датированы 1 января 2026 (часы replay подстраиваются под них) — на системных часах дадут `STALE`; это штатно.

Контейнеры контура пишут state в tmpfs (`/state`, uid 10001): рестарт контейнера теряет state; для постоянной работы смонтируйте том на `/app/state`.

## 5. Диагностика

Быстрый порядок: `/health` → `/ready` → `/metrics` → `GET /received` у получателя → JSON-логи сервиса (`docker logs`).

| Endpoint | Что значит |
|---|---|
| `GET /health` | процесс жив (200 `{"status":"ok","version":...}`) |
| `GET /ready` | 200 — все модели загружены, SQLite отвечает; 503 + `reasons`: `state_unavailable`, `model_unavailable:<task>/1m`, `model_incompatible:<task>/1m` |
| `GET /v1/models` | активные модели и манифест (без путей и секретов); пусто — моделей нет |
| `GET /metrics` | Prometheus: `ms_windows_total{status,reason}`, `ms_duplicates_total`, `ms_published_total`, `ms_publish_errors_total`, `ms_outbox_pending`, `ms_outbox_dead`, `ms_models_loaded`, `ms_service_faults_total`, `ms_window_latency_ms` (гистограмма), `ms_latency_budget_exceeded_total` |
| `GET /received` (mock-receiver) | `count`, `duplicates`, `conflicts`, `rejected`, `items[]` |

**Коды причин `NO_SIGNAL`** (порядок проверок фиксирован; первая неуспешная даёт код):

| Код | Причина | Что делать |
|---|---|---|
| `NOT_READY` / `WARMUP` | окно не готово у источника | ждать; для 1m нужно 64 закрытых бара |
| `SCHEMA_ERROR` | конверт не по схеме, порядок `featureColumns`, неподдерживаемый `timeframe`, невалидный JSON; **также** сбой хука дубликатов/часов (ищите в логах `pipeline.hook_failure`, `ms_service_faults_total` > 0) | сверить с `contracts/ds-window-envelope.v1.schema.json` |
| `WRONG_SHAPE` | форма `features` ≠ 64×6 | источник шлёт не то окно |
| `NON_FINITE` | NaN/inf/нечисла | дефект источника |
| `INVALID_VALUES` | цена ≤ 0, объём < 0, нарушен OHLC | дефект данных источника |
| `UNKNOWN_SYMBOL` | инструмент не в `MS_ALLOWED_SYMBOLS(_FILE)` | проверить имя (без `USDT`) и список |
| `GAP` | `pointCount ≠ 64` или границы ≠ 63 мин | разрыв в данных; прогноз не строится |
| `STALE` | `now − windowEnd > MS_MAX_STALENESS_S` | задержка источника или часы сервера |
| `DUPLICATE` | окно уже обработано (та же модель); не публикуется повторно | штатно |
| `MODEL_UNAVAILABLE` | нет активной модели **или сбой SQLite-состояния** | `/ready`, `models list`, права на `/app/state` |
| `MODEL_INCOMPATIBLE` | хэш схемы признаков/версии контрактов не совпали | `models verify`, откат (§3) |
| `MODEL_ERROR` | исключение инференса (stack trace в логе, без данных окна) | откат модели, разбор лога |

**Типовые ситуации**

- `/ready` 503, `model_unavailable`: `msctl models list direction_state/1m` (пусто → нет активной версии), права на `artifacts` для uid 10001, путь `MS_ARTIFACTS_DIR`.
- Все окна `UNKNOWN_SYMBOL`: пустой `MS_ALLOWED_SYMBOLS`, имя с `USDT`, неверный `MS_ALLOWED_SYMBOLS_FILE` (при ошибке файла сервис не стартует — смотрите лог запуска).
- `ms_outbox_pending` растёт: получатель недоступен/5xx; публикатор дошлёт сам (flush каждые 5 с и при старте). `ms_publish_errors_total` растёт вместе с ним.
- `ms_outbox_dead` > 0: получатель отверг результат окончательно (4xx, например 422 схема / 401 токен). Строка остаётся в `ms.outbox.sqlite` (`dead_at`, `last_error`), автоматически не шлётся; исправить причину и разбирать вручную.
- После падения процесса: при старте сервис сверяет state с outbox (`worker.reconciled` в логе) и досылает потерянные OK; уже отправленное не дублируется. Получатель всё равно обязан дедуплицировать по `Idempotency-Key` (at-least-once).
- Процесс жив, контейнер `unhealthy`: `/health` не отвечает — смотреть `docker logs`, порт `MS_PORT`.
- Права: `PermissionError`/`StateError` на старте — каталог state недоступен uid 10001.
