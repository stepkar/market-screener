# Документ сдачи, часть 1 (черновик)

Часть 1 кейса MarketScreener: direction-state на минутках (`SELL_HOLD / NEUTRAL / BUY_HOLD`), сервис инференса окон, тестовый контур, отчёты. Это не торговая рекомендация: сервис не отправляет ордера, издержки и исполнение не моделируются.

Статус: **черновик**. Пункты, зависящие от других шагов, помечены «ждёт».

## 1. Что сдаётся

| Что | Где |
| --- | --- |
| Репозиторий | [gitverse.ru/karsakov/market-screener](https://gitverse.ru/karsakov/market-screener) (приватный; доступ по приглашению) |
| Обзор, версии, команды, таблица «пункт ТЗ → путь» | [README.md](../README.md) |
| Артефакт модели | `artifacts/direction_state/1m/ds-1m-20261214-b4f13d2e/` (в git не входит; передаётся отдельным архивом) |
| Целостность артефакта | `SHA256SUMS` и `model-manifest.json` внутри каталога; проверка `uv run ms-trend models verify` |
| Реестр, откат | `artifacts/registry.json`, шаги отката в [RUNBOOK](../deployment/RUNBOOK.md) |
| Инструкция запуска и отката | [deployment/RUNBOOK.md](../deployment/RUNBOOK.md) |
| Воспроизведение | `make reproduce-part1` (см. README); протокол чистого прогона — **ждёт S4.8** |

Данные заказчика в репозиторий не входят. В git лежат только манифесты и отчёты.

## 2. Отчёты

| Отчёт | Содержание |
| --- | --- |
| [reports/data-audit.md](../reports/data-audit.md) | аудит данных, текст аналитика: сброс `rd_value` в 00:00 UTC, опережение rd над доходностями |
| [reports/label-parameters.md](../reports/label-parameters.md), [reports/label-sensitivity.md](../reports/label-sensitivity.md) | выбор параметров разметки по train |
| [reports/evaluation.md](../reports/evaluation.md) | финальная оценка на test: модель против majority и rule-based |
| [reports/error-analysis.md](../reports/error-analysis.md) | анализ ошибок, объяснение результата, ограничения |
| [reports/ablation.md](../reports/ablation.md) | ablation: лаг `rd_value`, группы признаков, постобработка |
| [reports/model-card.md](../reports/model-card.md) | карточка модели |
| [reports/integration.md](../reports/integration.md) | контракты, контур, e2e, латентность, что не доказано |
| [reports/test-access-log.json](../reports/test-access-log.json) | журнал доступа к test |

## 3. Результат

Финальная модель `ds-1m-20261214-b4f13d2e` (`rd_value` с лагом 5 баров, калибровка `prior_shift`), test, macro-F1 с 95% CI (панельный bootstrap по времени):

| предиктор | macro-F1 | 95% CI |
| --- | --- | --- |
| majority | 0.2728 | [0.2708, 0.2746] |
| stratified random | 0.3332 | [0.3322, 0.3341] |
| rule-based | 0.3272 | [0.3216, 0.3325] |
| правило на rd (тот же лаг) | 0.2725 | [0.2651, 0.2792] |
| модель | 0.4057 | [0.3974, 0.4156] |

Модель минус rule-based: +0.0785 [+0.0699, +0.0883]. Log-loss выдаваемых вероятностей 0.8070 (majority 0.8297), ECE 0.0118.

Журнал `reports/test-access-log.json` — три записи. Первые две — модель `ds-1m-20261213-7f55f9f1` без лага rd (вторая — пересборка отчёта с разделом «вне universe»). После них при проверке на train-данных найдено опережение `rd_value` над доходностями следующих минут (`data-audit.md`, раздел 9): модель без лага, по всей видимости, читала будущее. Модель переобучена с лагом 5, выбрана на val (0.3995 против 0.3252 у rule-based) и один раз оценена на test — третья запись. Отчёт старой модели сохранён как [evaluation-rd-lag0.md](../reports/evaluation-rd-lag0.md) (0.5090): это верхняя граница, если rd минуты известен к её закрытию.

## 4. Главное ограничение

Момент доступности `rd_value` организаторы не подтвердили. Модель читает rd с лагом 5 баров. Если боевой API отдаёт rd позже, цифры выше оптимистичны; нижняя граница — модель без `rd_value` (строка `no_rd` в [ablation.md](../reports/ablation.md)). Если rd окончателен к закрытию своего бара — верхняя граница 0.5090.

Остальные ограничения — в [model card](../reports/model-card.md): один месяц данных; голова воздерживается (NEUTRAL) примерно на половине строк и пропускает около четверти начал BUY/SELL; не доказана совместимость с реальным потребителем ([integration.md](../reports/integration.md)).

## 5. Чек-лист приёмки (G1)

| Пункт | Статус | Где |
| --- | --- | --- |
| Манифест данных (5698 файлов, сверен с SHA заказчика: `make data-verify-shipped` — 5698 OK), `universe-v1.json` | выполнено | `manifests/dataset-manifest.json`, `manifests/universe-v1.json` |
| `data-audit.md` с текстом аналитика (сброс и опережение `rd_value`), независимая сверка | выполнено | [data-audit.md](../reports/data-audit.md), `notebooks/audit_crosscheck.py` |
| `label-definition.json`, генератор меток с тестами, `signal_barrier` исключён (отравляющий тест) | выполнено | `manifests/label-definition.json`, `src/ms_trend/labels/`, `tests/unit/labels/`, `tests/unit/data/test_clean.py` |
| `split-manifest.json` до обучения, purge не меньше горизонта, журнал test | выполнено | `manifests/split-manifest.json`, `reports/test-access-log.json` |
| `feature-schema.json`, тесты каузальности и паритета | выполнено | `manifests/feature-schema.json`, `tests/unit/features/test_feature_causality.py`, `tests/unit/features/test_feature_parity.py` |
| `evaluation.md`: против majority и rule-based, по классам, confusion matrix, длительности, ложные переключения, задержка, по периодам, ограничения | выполнено | [evaluation.md](../reports/evaluation.md) |
| Артефакт, `model-manifest.json`, SHA256SUMS, реестр, откат | выполнено | `artifacts/` (вне git), [RUNBOOK](../deployment/RUNBOOK.md) |
| Сервис: окно `[64][6]` → класс и уверенность; `NO_SIGNAL` для warmup, stale, invalid, gap; идемпотентность | выполнено | `src/ms_trend/service/`, [integration.md](../reports/integration.md) |
| e2e: окно → mock-receiver, формат, привязка к концу окна, без дублей; in-process также на обученной LightGBM | выполнено | `tests/e2e/`, [integration.md](../reports/integration.md) |
| `make reproduce-part1` в чистом CPU-окружении, протокол clean-room | **ждёт S4.8** | `deployment/Dockerfile.train`, `src/ms_trend/reproduce.py` |
| README, `model-card.md`, `integration.md`, RUNBOOK | выполнено | [README.md](../README.md), [model-card.md](../reports/model-card.md), [integration.md](../reports/integration.md), [RUNBOOK](../deployment/RUNBOOK.md) |
