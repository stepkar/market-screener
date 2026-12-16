# Интеграция: контракты, контур, сценарии, что не доказано

Версия: S4.6, 9 декабря 2026. Запуск и диагностика — `deployment/RUNBOOK.md`.

## 1. Контракты

| Контракт | Файл | Кто владеет | Проверка |
|---|---|---|---|
| Вход: DS-конверт `model-window-64x6-v1` (`contractVersion`, `featureColumns`, `generatedAt`, `items[]`, `lookbackSteps=64`, `timeframe`) | `contracts/ds-window-envelope.v1.schema.json` | заказчик (форма) / сервис (валидатор) | `ms-trend contracts check`, тест дрейфа схемы |
| Выход: `ms-result.v1` (`processing_id`, `task`, `symbol`, `timeframe`, `window_end_ts`, `status` OK/NO_SIGNAL, `reason`, `prediction`, `model`, `price`, `latency_ms`, …) | `contracts/ms-result.v1.schema.json` | проект | то же + mock-receiver валидирует каждое сообщение |
| HTTP API сервиса | `contracts/openapi.json` | проект | `contracts check` (включает openapi) |
| Транспорт публикации | `POST`, `Idempotency-Key`, `X-Schema-Version: ms-result.v1`, `Authorization: Bearer` при токене | проект | `tests/unit/transport` |

Внешние классы — строго имена ТЗ (`SELL_HOLD/NEUTRAL/BUY_HOLD`). Fail-closed: любое сомнение → `NO_SIGNAL` + код причины (`NOT_READY, WARMUP, SCHEMA_ERROR, WRONG_SHAPE, NON_FINITE, INVALID_VALUES, UNKNOWN_SYMBOL, GAP, UNCLOSED_BAR, STALE, DUPLICATE, MODEL_UNAVAILABLE, MODEL_INCOMPATIBLE, MODEL_ERROR`).

Ключ дедупликации у получателя — `Idempotency-Key`, а не голый `processing_id`: для `OK` он равен `processing_id`, для `NO_SIGNAL` — `processing_id:status:reason` (иначе `MODEL_ERROR` того же окна затёр бы последующий `OK`).

## 2. Контур

```
источник (fixture / ApiSource-заглушка)
   → Pipeline: validate → idempotency (SQLite state) → features → model → postprocess
   → state.put_if_absent (OK)  → outbox.enqueue (SQLite, отдельный файл) → publisher (file | http, retry)
   → получатель (mock-receiver: schema check, журнал, GET /received)
```

- Состояние и outbox — два SQLite-файла рядом (`ms.sqlite`, `ms.outbox.sqlite`), WAL + `synchronous=FULL`.
- Доставка at-least-once; дубли гасит получатель по `Idempotency-Key`.
- Разрыв state→outbox закрыт (S4.6): при старте `OutboxDispatcher.reconcile(StateStore.iter_results())` кладёт в outbox сохранённые `OK`, которых там нет (`INSERT OR IGNORE`; отправленные строки остаются в outbox, повторно не шлются). Работает и в сервисе (`service_app_from_env`), и в воркере (`ms-trend serve --source fixture`).
- Образ: один Dockerfile, non-root uid 10001, `HEALTHCHECK /health`, сервис = `ms_trend.transport.worker:service_app_from_env` (только `MS_*`; нет модели → `/ready` 503, процесс жив).
- Режимы: `dry_run` (только файл), `shadow` (тестовый получатель). Production-режима и ордеров нет.

## 3. Сценарии и результаты

Поток `fixtures/streams/contour.jsonl` (синтетика BTCUSDT/ETHUSDT, dummy-артефакт): ready, warmup, stale, gap, invalid, unknown symbol, ready, duplicate, multi-item.

| Проверка | Результат |
|---|---|
| `make e2e` (docker: mock-receiver + service + fixture-source) | зелёный (1 тест, ~31 с); у получателя 9 сообщений = golden `fixtures/expected/contour_results.jsonl`, `duplicates=0, conflicts=0, rejected=0` |
| Воркер на потоке | `processed=9 items=12 published=11 duplicates=1 no_signal=8 pending=0`; 11 enqueue → 9 доставок (NO_SIGNAL одного окна с одной причиной схлопываются по ключу доставки; `DUPLICATE` не публикуется) |
| In-process контур (`tests/e2e/test_contour_inprocess.py`, в `make check`) | те же 9 payload'ов, привязка к `window_end_ts` |
| In-process контур на обученной модели (`tests/e2e/test_contour_trained.py`, в `make check`) | LightGBM, обученный `reproduce part1 --fixtures`, и активный артефакт из `artifacts/` (если есть): те же статусы и причины, 3 OK без дублей; `model.version` и `feature_schema_hash` — артефакта; вероятности в сумме 1, `confidence` — вероятность выбранного класса; вероятности, класс и `confidence` совпадают с офлайн-головой (`DirectionHead.predict_windows`); второй проход ничего не добавляет |
| Ручной запуск по RUNBOOK §4 (compose up → `run fixture-source` → `/received`) | `count=9, duplicates=0, conflicts=0, rejected=0`; контейнер `healthy`, uid 10001 |
| Откат модели по RUNBOOK §3 (docker, два dummy-артефакта) | `rollback` переключает активную версию; до рестарта сервис держит прежнюю, после рестарта `/v1/models` показывает предыдущую версию, `/ready` 200 |
| Старт без модели (docker) | `/ready` 503 `model_unavailable:direction_state/1m`, `/health` 200, контейнер не перезапускается |
| Рестарт и сверка state→outbox | юнит-тест: результат в state без строки в outbox → доставлен ровно один раз при старте; второй старт не шлёт ничего |
| Падение получателя / 5xx / 4xx | retry с backoff; 4xx без повтора, после 3 отказов строка `dead`; после рестарта бэклог дослан без дублей |

`make check` на момент S4.6: 1469 тестов прошли, покрытие 91.8% (один падающий тест и ошибки mypy — в файлах параллельного шага S1.6 `tests/unit/data/test_audit_s16.py`).

### 3.1 Латентность (S4.7)

`tests/perf/test_latency_p95.py` (маркер `perf`, вне `make check`; запуск `make perf`, цифры в файл — `MS_PERF_REPORT=<file.json>`). Артефакт `ds-1m-20261214-b4f13d2e` (LightGBM, 661 итерация × 3 класса, 56 признаков, `prior_shift`, EMA k=3, tau_conf 0.4), `Pipeline.process` на 1000 разных валидных окон (синтетический ряд, по одному окну в конверте, у каждого свой `window_end_ts` — 1000 разных `processing_id`, 1000 строк в SQLite), перед замером 20 окон прогрева. Машина: Apple M5 Max (arm64, 18 ядер), CPU, Python 3.12.16, LightGBM 4.7.0. Бюджет `MS_LATENCY_BUDGET_MS` = 100 мс (p95).

| Метрика, мс | mean | p50 | p95 | p99 | max |
|---|---|---|---|---|---|
| `process()` целиком (wall) | 1.25 | 1.20 | **1.53** | 2.18 | 3.16 |
| `latency_ms` в результате | 1.16 | 1.11 | 1.39 | 1.96 | 2.86 |
| validate | 0.14 | 0.14 | 0.17 | 0.22 | 0.46 |
| features | 0.75 | 0.73 | 0.82 | 1.18 | 1.92 |
| predict (модель + калибровка) | 0.21 | 0.19 | 0.31 | 0.47 | 1.74 |
| postprocess | 0.030 | 0.028 | 0.039 | 0.058 | 0.175 |
| other (идемпотентность, сборка результата, запись в SQLite) | 0.025 | 0.022 | 0.039 | 0.063 | 0.141 |

p95 = 1.5 мс при бюджете 100 мс (запас ×65). Прогрев: первый вызов (ленивая загрузка артефакта, проверка SHA256, первая сборка LightGBM) 625 мс; следующие 19 вызовов — в среднем 1.30 мс, p95 1.44 мс. Первый вызов в статистику не входит, но он больше бюджета: после старта сервиса `/ready` (загрузка модели) нужно ждать, а не слать окна сразу. Это замер последовательных запросов: не нагрузка, не сеть и не HTTP-слой; конкурентность и холодный диск не измерялись. Модель без лага rd (`ds-1m-20261213-7f55f9f1`) давала p95 1.52 мс.

Стадии есть в JSON-логе `window.processed` (`validate_ms`, `features_ms`, `predict_ms`, `postprocess_ms`, `other_ms` — их сумма равна `latency_ms`; `publish_ms` — вызов `publish_hook`, он после результата и в `latency_ms` не входит) и в метрике `ms_stage_latency_ms{stage=...}` (гистограмма; стадии validate/features/predict/postprocess/other/publish). Только для свежих результатов: у отказов валидатора и дублей стадий нет. `validate_ms` — валидация всего конверта, поэтому в многооконном конверте `latency_ms` окна включает предыдущие окна.

## 4. Что не доказано

1. **Совместимость с реальным потребителем.** Контракт `ms-result.v1` внутренний; формат, аутентификация, ожидаемый способ дедупликации и SLA реального получателя неизвестны. Проверено только против mock-receiver, который написан в проекте.
2. **`ApiSource`** — заглушка (`NotImplementedError`); реальный источник окон, его протокол, переподключение, порядок/задержки не проверялись. Весь контур гонялся на `FixtureSource` и ReplayClock.
3. **Реальные данные в контуре.** Fixtures и e2e — синтетика `BTCUSDT/ETHUSDT`; реальные инструменты (`ASTR`, `1000PEPE`, без `USDT`) в контур не гонялись. Docker-контур и golden-файл — на dummy-артефакте; обученная модель проверена только in-process (`tests/e2e/test_contour_trained.py`) на синтетических окнах.
4. **`rd_value` в API.** В CSV `rd_value` — внутрисуточный кумулятивный индикатор со сбросом в 00:00 UTC; как и по какой формуле его считает боевой API (и сбрасывает ли), неизвестно (вопрос организатору №13). Если считает иначе — обучение/сервис разойдутся (train ≠ serve).
5. **Список инструментов.** `manifests/universe-v1.json` построен по train (S1.7); сервис принимает его через `MS_ALLOWED_SYMBOLS_FILE`. Инструменты вне universe сервис отклоняет как `UNKNOWN_SYMBOL`, хотя модель их оценивает (раздел «вне universe» в `reports/evaluation.md`); расширять список — решение заказчика.
6. **Сбой между публикацией и `mark_sent`** даёт один повтор отправки (at-least-once) — безопасно только при дедупликации у получателя. Падение между `put_if_absent` и `enqueue` закрыто сверкой при старте, но **не** до рестарта: до перезапуска такой результат не доставляется, а повтор окна возвращается как `DUPLICATE` без публикации.
7. **Нагрузка.** Латентность одного окна на обученной модели измерена (раздел 3.1, последовательные запросы); конкурентная нагрузка, HTTP-слой и сеть не измерялись. `enqueue` отправляет синхронно в потоке запроса до `MS_RETRY_MAX_ELAPSED_S`.
8. **Многоинстансный запуск** (два процесса на одних SQLite-файлах) не проверялся; предполагается один инстанс.
9. **Межплатформенный детерминизм** образа (arm64 ↔ x86-64) не проверялся: собирался и запускался только на arm64.
