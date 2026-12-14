# Документ сдачи, часть 1 (черновик)

Часть 1 кейса MarketScreener: direction-state на минутках (`SELL_HOLD / NEUTRAL / BUY_HOLD`), сервис инференса окон, тестовый контур, отчёты. Это не торговая рекомендация: сервис не отправляет ордера, издержки и исполнение не моделируются.

Статус: **черновик**. Пункты, зависящие от других шагов, помечены «ждёт».

## 1. Что сдаётся

| Что | Где |
| --- | --- |
| Репозиторий | [gitverse.ru/karsakov/market-screener](https://gitverse.ru/karsakov/market-screener) (приватный; доступ по приглашению) |
| Обзор, версии, команды, таблица «пункт ТЗ → путь» | [README.md](../README.md) |
| Артефакт модели | `artifacts/direction_state/1m/ds-1m-20261213-7f55f9f1/` (в git не входит; передаётся отдельным архивом) |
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

Финальная модель `ds-1m-20261213-7f55f9f1`, test, macro-F1 с 95% CI (панельный bootstrap по времени):

| предиктор | macro-F1 | 95% CI |
| --- | --- | --- |
| majority | 0.2728 | [0.2708, 0.2746] |
| rule-based | 0.3272 | [0.3216, 0.3325] |
| модель | 0.5090 | [0.5020, 0.5162] |

Test открывался дважды (журнал `reports/test-access-log.json`), обе записи для одной и той же модели: вторая — пересборка отчёта с разделом «вне universe». Модель после test не менялась.

## 4. Главное ограничение

Прирост над rule-based держится на `rd_value` без лага. С лагом 1, 2 и 5 баров модель сохраняет 81%, 63% и 43% прироста, без `rd_value` — 11% ([reports/ablation.md](../reports/ablation.md)). Организаторы не сообщили, когда `rd_value` доступен относительно своего бара. Итоговое число корректно только если `rd_value` минуты *t* известен к концу минуты *t*; иначе честная цифра — строка ablation с реальным лагом. Утечка будущего через `rd_value` — гипотеза, не вывод. Вопрос организаторам подготовлен, ответа нет.

Остальные ограничения — в [model card](../reports/model-card.md): один месяц данных, слабая калибровка вероятностей, пропуск части начал BUY/SELL, не доказана совместимость с реальным потребителем ([integration.md](../reports/integration.md)).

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
