# RUNBOOK — сервис инференса ms-trend

Сервис принимает DS-окна (конверт заказчика `contractVersion: model-window-64x6-v1`; схема — `contracts/ds-window-envelope.v1.schema.json`), отдаёт и публикует `ms-result.v1`. Ордеров не отправляет. Режимов «production» нет: `dry_run` (только файл) и `shadow` (тестовый получатель).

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
| `MS_ALLOWED_SYMBOLS` | пусто (в `configs/service.example.env` — `*`) | инструменты **без суффикса**: `ASTR,1000PEPE,0G`; `*` — любой инструмент (список наблюдения динамический; `*` нельзя смешивать с именами). Пусто и нет файла → все окна `UNKNOWN_SYMBOL` |
| `MS_ALLOWED_SYMBOLS_FILE` | пусто | список из файла: JSON (`["A","B"]`, `{"symbols":[...]}`, `{"universe":[{"symbol":"A"}]}`) или текст (запятые/строки, `#` — комментарий). Явный `MS_ALLOWED_SYMBOLS` приоритетнее. Боевой список — `manifests/universe-v1.json` (после S1.7; до этого в примере 5 реальных имён) |
| `MS_MAX_STALENESS_S` | `900` | порог `STALE`: строго `>` от времени ОТКРЫТИЯ последнего бара (правило заказчика: 15 мин) |
| `MS_CLOCK_SKEW_S` | `0` | допуск проверки `UNCLOSED_BAR` (расхождение часов), секунды |
| `MS_SOURCE`, `MS_SOURCE_URL`, `MS_SOURCE_TOKEN` | `fixture`, —, — | `api` — заглушка (`NotImplementedError`) до выдачи API |
| `MS_PUBLISHER` | `file` | `file` / `http` / `null`; `http` только вместе с `shadow` |
| `MS_PUBLISHER_URL`, `MS_PUBLISHER_TOKEN` | —, — | получатель; токен — секрет (в логи не попадает); URL без `user:pass@` |
| `MS_OUTPUT_FORMAT` | `ms-result.v1` | формат публикуемых сообщений: `ms-result.v1` или черновик `mifi-signal.v0` (поля заказчика; публикуются только `OK`-результаты direction, `NO_SIGNAL` не публикуется). Ключ идемпотентности от формата не зависит. Mock-receiver принимает оба (заголовок `X-Schema-Version`), версия — в `GET /health` |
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

## 4a. Живой API: часы и воспроизведение

Живое решение (STALE/UNCLOSED_BAR) принимается по `SystemClock.now()` в момент обработки, чуть позже чтения тела ответа. Реплей (`RecordedSource`) ставит часы в `receive_ts_ms` записи. Поэтому окно ровно на границе (15 мин от OPEN последнего бара / закрытие бара) в реплее может получить другой статус, чем вживую. Запись ответов: `MS_SOURCE_RECORD_DIR` (`/app/state/api-raw` в томе), файл на сутки UTC. Усечённый хвост gzip при чтении отбрасывается с предупреждением.

## 4. Запуск тестового контура (mock-receiver + service + fixture-source)

Профили compose: `contour` (mock-receiver + service + fixture-source), `live` (mock-receiver + service + api-worker, клиент API заказчика; `make live`), `live-mock` (то же против синтетического mock-api; `make live-mock`), `train` (разовый `make reproduce-part1`). Настройки — `deployment/.env` (копия `deployment/.env.example`, в git не попадает); активный артефакт монтируется read-only из `MS_ARTIFACTS_HOST` (по умолчанию `artifacts/`).

```bash
make demo        # контур на реальной модели: up, проигрыш contour.jsonl, сводка получателя
make up          # только mock-receiver + service (detached, ждёт healthy)
make down        # остановить все профили
make docker-train   # clean-room части 1 в Dockerfile.train: всё пишется в build/train-out, итог в reproduce-check.json (сырые данные read-only, Docker >= 12 GB RAM)
```

Вручную:

```bash
dc() { docker compose --env-file deployment/.env.example -f deployment/docker-compose.yml --profile contour "$@"; }

dc up -d --build mock-receiver service
curl -s -w ' %{http_code}\n' localhost:8000/ready          # 200 {"ready":true,...}
dc run --rm fixture-source                                 # проигрывает fixtures/streams/contour.jsonl
curl -s localhost:9000/received                            # count, duplicates, conflicts, rejected
dc down
```

Упаковка и установка артефакта: `make package-artifact VERSION=<версия>` -> `dist/<версия>.tar.gz` + `.sha256`; `make install-artifact VERSION=<версия>` проверяет хэши и ставит версию в `artifacts/` (активирует). Образы: `ms-trend-service:<git-sha>`, `ms-trend-train:<git-sha>`, `ms-mock-receiver:<версия>`; `make docker-buildx` собирает linux/amd64 + linux/arm64. Протокол чистой сборки: `reports/reproducibility.md`.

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
| `NOT_READY` / `WARMUP` | окно не готово у источника; причина заказчика (`missing_joined_rows`, `gap_detected`, `stale_data`, `not_enough_points`, прочие строки допускаются) — в логе `pipeline.warmup` и в `detail` вердикта; `features` может быть `[]` | ждать; для 1m нужно 64 подряд идущих бара |
| `SCHEMA_ERROR` | конверт не по схеме, `contractVersion` ≠ `model-window-64x6-v1` (отказ всего конверта), порядок `featureColumns`, неподдерживаемый `timeframe`, невалидный JSON; **также** сбой хука дубликатов/часов (ищите в логах `pipeline.hook_failure`, `ms_service_faults_total` > 0) | сверить с `contracts/ds-window-envelope.v1.schema.json` |
| `WRONG_SHAPE` | форма `features` ≠ 64×6 | источник шлёт не то окно |
| `NON_FINITE` | NaN/inf/нечисла | дефект источника |
| `INVALID_VALUES` | цена ≤ 0, объём < 0, нарушен OHLC | дефект данных источника |
| `UNKNOWN_SYMBOL` | инструмент не в `MS_ALLOWED_SYMBOLS(_FILE)` | проверить имя (без `USDT`) и список |
| `GAP` | `pointsCollected ≠ 64` или `expectedPoints ≠ 64` или границы ≠ 63 мин | разрыв в данных; прогноз не строится |
| `UNCLOSED_BAR` | `now < windowEnd + 60 с` (последний бар ещё не закрыт; `now == windowEnd + 60 с` проходит) | дождаться закрытия бара; последнюю строку не отбрасывать; при расхождении часов — `MS_CLOCK_SKEW_S` |
| `STALE` | `now − windowEnd > MS_MAX_STALENESS_S` (от открытия последнего бара) | задержка источника или часы сервера |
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
