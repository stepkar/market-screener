# Часть 1 кейса MarketScreener: direction-state на 1m

Классификация направленного состояния криптовалютных инструментов на минутных свечах (`SELL_HOLD / NEUTRAL / BUY_HOLD`), FastAPI-сервис инференса, тестовый Docker-контур, клиент live API, эмуляция торгов и отчёты. Команда №7 **ML Band** (МИФИ).

## 1. Состав сдачи

| Материал | Где находится |
| --- | --- |
| Репозиторий | [github.com/stepkar/market-screener](https://github.com/stepkar/market-screener) |
| Краткий старт и таблица ТЗ | [README.md](../README.md) |
| Справочник эксплуатации и отката | [deployment/RUNBOOK.md](../deployment/RUNBOOK.md) |
| Артефакт финальной модели | `artifacts/direction_state/1m/ds-1m-20261214-b4f13d2e/` (включён в репозиторий) |
| Целостность артефакта | `SHA256SUMS` и `model-manifest.json`; проверка: `uv run ms-trend models verify` |
| Реестр и откат версий | `artifacts/registry.json`, команды в [RUNBOOK](../deployment/RUNBOOK.md) |
| Воспроизведение с нуля | `make docker-train` / `make reproduce-part1`; протокол: [reports/reproducibility.md](../reports/reproducibility.md) |
| Веб-стенд демонстрации | `web/` (локальный запуск: `make web`) |

Исходные CSV-данные в репозиторий не входят (`/data/` в `.gitignore`). В git хранятся код, тесты, конфигурации, манифесты, артефакт модели и отчёты.

## 2. Отчёты

| Отчёт | Содержание |
| --- | --- |
| [reports/data-audit.md](../reports/data-audit.md) | аудит данных: покрытие, разрывы, сброс и опережение `rd_value`, исключение `signal_barrier` |
| [reports/label-parameters.md](../reports/label-parameters.md), [reports/label-sensitivity.md](../reports/label-sensitivity.md) | выбор параметров разметки (`v2`) по train |
| [reports/model-comparison.md](../reports/model-comparison.md) | сравнение шести семейств алгоритмов на `val` |
| [reports/evaluation.md](../reports/evaluation.md) | финальная оценка на `test`: модель против бейзлайнов и контроля `no_rd` |
| [reports/ablation.md](../reports/ablation.md) | ablation: лаг `rd_value`, группы признаков, постобработка |
| [reports/error-analysis.md](../reports/error-analysis.md) | анализ ошибок по типам, границам состояний, режимам и времени |
| [reports/paper-trading.md](../reports/paper-trading.md) | офлайн-эмуляция торгов на `val` и `test`, чувствительность к комиссиям и задержке |
| [reports/model-card.md](../reports/model-card.md) | карточка финальной модели |
| [reports/integration.md](../reports/integration.md) | контракты, тестовый контур, e2e-проверки, замер латентности |
| [reports/reproducibility.md](../reports/reproducibility.md) | протокол чистого воспроизведения (`make docker-train`) |
| [reports/test-access-log.json](../reports/test-access-log.json) | журнал обращений к `test` |

## 3. Результаты на `test`

Финальная модель `ds-1m-20261214-b4f13d2e` (LightGBM, `rd_value` с лагом 5 баров, калибровка `prior_shift`, EMA-сглаживание), отложенная выборка `test`, macro-F1 с 95% CI (панельный блочный bootstrap):

| Предиктор | macro-F1 | 95% CI |
| --- | --- | --- |
| majority | 0.2728 | [0.2708, 0.2746] |
| правило по `rd_value` (лаг 5) | 0.2725 | [0.2651, 0.2792] |
| rule-based | 0.3272 | [0.3216, 0.3325] |
| stratified random | 0.3332 | [0.3322, 0.3341] |
| контроль без `rd_value` (`no_rd`) | 0.3406 | [0.3365, 0.3457] |
| **модель (полная голова)** | **0.4057** | **[0.3974, 0.4156]** |

- Модель минус `rule-based`: `+0.0785` `[+0.0699, +0.0883]`; модель минус `no_rd` (на общих строках): `+0.0653` `[+0.0568, +0.0728]`.
- Log-loss вероятностей: `0.8070` (majority `0.8297`), ECE `0.0118`.
- На инструментах вне обучающего `universe`: macro-F1 `0.4060`.
- Журнал `reports/test-access-log.json` содержит 4 записи: первые две — ранняя модель `ds-1m-20261213-7f55f9f1` без лага `rd_value` (верхняя граница `0.5090`, сохранена в [evaluation-rd-lag0.md](../reports/evaluation-rd-lag0.md)), третья — финальная модель с лагом 5 баров, четвёртая — совместный контрольный прогон с моделью `no_rd`.

## 4. Ограничения

- **Сдвиг и пересчёт `rd_value`:** модель читает `rd_value` с лагом 5 баров; нижняя граница при отсутствии сигнала в `rd_value` — `0.3406` (`no_rd`), верхняя без лага — `0.5090`.
- **Горизонт данных:** один месяц (октябрь 2026), один рыночный режим.
- **Компромисс постобработки:** сглаживание и порог уверенности сокращают ложные переключения до `86.34` на 1000 баров (против `232.90` у сырой модели), пропуская `24.4%` начал движений.
- **Издержки на `1m`:** в офлайн-эмуляции модель даёт положительный валовой результат до комиссий, но при 7.5 б.п./сторона уходит в минус из-за частоты сделок ([paper-trading.md](../reports/paper-trading.md)).

## 5. Чек-лист приёмки (Часть 1)

| Пункт | Статус | Где |
| --- | --- | --- |
| Манифест данных (`5698` файлов, SHA-256 сверены), `universe-v1.json` | выполнено | `manifests/dataset-manifest.json`, `manifests/universe-v1.json` |
| Аудит данных (`rd_value`, разрывы, выбросы) и независимая сверка | выполнено | [data-audit.md](../reports/data-audit.md), `notebooks/audit_crosscheck.py` |
| Генератор меток `v2`, тесты, `signal_barrier` исключён (отравляющий тест) | выполнено | `manifests/label-definition.json`, `src/ms_trend/labels/`, `tests/unit/labels/` |
| Временной сплит до обучения, purge и embargo, журнал `test` | выполнено | `manifests/split-manifest.json`, `reports/test-access-log.json` |
| 56 признаков, тесты каузальности и паритета offline/online | выполнено | `manifests/feature-schema.json`, `tests/unit/features/` |
| Финальная оценка, сравнение с бейзлайнами, анализ ошибок, ablation, model zoo | выполнено | [evaluation.md](../reports/evaluation.md), [model-comparison.md](../reports/model-comparison.md), [error-analysis.md](../reports/error-analysis.md) |
| Офлайн- и онлайн-эмуляция торгов | выполнено | [paper-trading.md](../reports/paper-trading.md), `src/ms_trend/evaluation/paper_trade.py` |
| Артефакт модели, `SHA256SUMS`, реестр и откат | выполнено | `artifacts/`, [RUNBOOK](../deployment/RUNBOOK.md) |
| Сервис инференса (`64 × 6`), fail-closed валидация, идемпотентность, live API | выполнено | `src/ms_trend/service/`, `src/ms_trend/transport/`, [integration.md](../reports/integration.md) |
| Сквозной Docker-контур (`make e2e`, `make demo`), латентность `p95 = 1.53` мс | выполнено | `tests/e2e/`, `tests/perf/`, `deployment/docker-compose.yml` |
| Clean-room воспроизведение в Docker (`make docker-train`, бит-в-бит) | выполнено | `deployment/Dockerfile.train`, `src/ms_trend/reproduce.py`, [reproducibility.md](../reports/reproducibility.md) |
| Документация: README, model card, integration, RUNBOOK | выполнено | [README.md](../README.md), [model-card.md](../reports/model-card.md), [integration.md](../reports/integration.md), [RUNBOOK](../deployment/RUNBOOK.md) |
