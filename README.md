# ms-trend — MarketScreener (Часть 1)

Определение устойчивого направленного состояния криптовалютных инструментов на минутных свечах (`SELL_HOLD / NEUTRAL / BUY_HOLD`, таймфрейм `1m`), FastAPI-сервис инференса, Docker-контур доставки, клиент live API, эмуляция торгов и локальный веб-стенд.

Реализована **Часть 1** кейса MarketScreener (команда №7 **ML Band**, МИФИ). Части 2–5 (старшие таймфреймы, детекция разворотов, слой принятия решений) в поставку не входят.

## Результаты (`test`, модель `ds-1m-20261214-b4f13d2e`)

| Предиктор | macro-F1 | 95% CI |
| --- | --- | --- |
| majority | 0.2728 | [0.2708, 0.2746] |
| правило по `rd_value` (лаг 5) | 0.2725 | [0.2651, 0.2792] |
| rule-based (зеркало разметки) | 0.3272 | [0.3216, 0.3325] |
| случайный стратифицированный | 0.3332 | [0.3322, 0.3341] |
| контроль без `rd_value` (`no_rd`) | 0.3406 | [0.3365, 0.3457] |
| **модель (полная голова)** | **0.4057** | **[0.3974, 0.4156]** |

- Прирост над `rule-based`: `+0.0785` `[+0.0699, +0.0883]`; log-loss `0.8070` (majority `0.8297`), ECE `0.0118`; на инструментах вне обучающего списка — `0.4060`.
- Индикатор `rd_value` сдвинут на 5 баров назад (`rd_lag_bars: 5`): верхняя граница без лага — `0.5090` ([reports/evaluation-rd-lag0.md](reports/evaluation-rd-lag0.md)), нижняя без `rd_value` — `0.3406` ([reports/ablation.md](reports/ablation.md)).
- Детали оценки, ошибок и эмуляции торгов: [reports/evaluation.md](reports/evaluation.md), [reports/error-analysis.md](reports/error-analysis.md), [reports/paper-trading.md](reports/paper-trading.md), [reports/model-card.md](reports/model-card.md).

## Требования

- **Python 3.12** и **[uv](https://docs.astral.sh/uv/)** (версии зафиксированы в `uv.lock`; без `uv` — `requirements.txt` / `requirements-train.txt`).
- **macOS:** `brew install libomp` (нужно для LightGBM).
- **Docker ≥ 24** с `docker compose` (для полного обучения в Docker — от 12 ГБ ОЗУ).
- **Node.js ≥ 20** — только для веб-дашборда `web/`.

## Быстрый старт

```bash
git clone https://github.com/stepkar/market-screener.git
cd market-screener

# 1. Зависимости и проверка (ruff + mypy --strict + автотесты)
make install
make check

# 2. Файл настроек Docker (в git не попадает)
cp deployment/.env.example deployment/.env
```

Если нужен режим `make live` (подключение к 2engine live API), пропишите в `deployment/.env`:
`MS_SOURCE_URL`, `MS_SOURCE_AUTH` (`basic` / `bearer` / `header`), креды (`MS_SOURCE_USER` + `MS_SOURCE_PASSWORD` или `MS_SOURCE_TOKEN`) и `MS_OUTPUT_FORMAT=mifi-signal.v0`.

```bash
# 3. Запуск контура в Docker (выберите один сценарий)
make demo        # демо-контур на фикстурах (service + mock-receiver + сводка)
make live-mock   # локальный стенд с имитатором live API (mock-api)
make live        # работа с реальным live API (креды из deployment/.env)

# 4. Локальный веб-дашборд на http://127.0.0.1:5173
make web

# 5. Остановка всех контейнеров
make down
```

### Дополнительные проверки и переобучение с нуля

```bash
make e2e         # сквозной Docker e2e-тест
make perf        # замер p95-латентности на 1000 окон
make model-card  # пересборка reports/model-card.md без чтения test
```

Полное воспроизведение обучения с нуля (исходный архив в `data/` не входит в git):

```bash
ln -s marketscreener-2026-10-v1/raw/marketscreener data/raw
make data-verify-shipped   # сверка SHA-256 архива
make docker-train          # clean-room в Docker -> build/train-out/reproduce-check.json
```

Без Docker (локально на CPU): `make reproduce-part1`. Быстрый прогон всего пайплайна на синтетических фикстурах без архива: `FIXTURES=1 make reproduce-part1`.

## Документация и справочник

- **[deployment/RUNBOOK.md](deployment/RUNBOOK.md)** — справочник администратора и разработчика: все переменные `MS_*`, форматы выхода (`ms-result.v1` / `mifi-signal.v0`), обновление и откат моделей, эндпоинты, коды `NO_SIGNAL` и диагностика.
- **Отчёты (`reports/`):** [data-audit.md](reports/data-audit.md), [label-parameters.md](reports/label-parameters.md), [model-comparison.md](reports/model-comparison.md), [evaluation.md](reports/evaluation.md), [ablation.md](reports/ablation.md), [error-analysis.md](reports/error-analysis.md), [paper-trading.md](reports/paper-trading.md), [integration.md](reports/integration.md), [reproducibility.md](reports/reproducibility.md), [model-card.md](reports/model-card.md), [test-access-log.json](reports/test-access-log.json).

## Пункт ТЗ → путь в репозитории

| Пункт ТЗ | Путь |
| --- | --- |
| Аудит данных | `src/ms_trend/data/audit.py`, `reports/data-audit.md` |
| Манифест данных, universe | `manifests/dataset-manifest.json`, `manifests/universe-v1.json` |
| Разметка | `src/ms_trend/labels/`, `manifests/label-definition.json`, `configs/labels/` |
| Параметры и чувствительность разметки | `reports/label-parameters.md`, `reports/label-sensitivity.md` |
| Признаки | `src/ms_trend/features/`, `manifests/feature-schema.json` |
| Временной сплит и журнал test | `configs/split.yaml`, `manifests/split-manifest.json`, `reports/test-access-log.json` |
| Модели и бейзлайны | `src/ms_trend/models/`, `configs/models/direction_1m.yaml` |
| Сравнение моделей | `reports/model-comparison.md` |
| Оценка на test | `src/ms_trend/evaluation/`, `reports/evaluation.md` |
| Ablation | `src/ms_trend/research/ablation.py`, `reports/ablation.md` |
| Анализ ошибок | `src/ms_trend/research/error_analysis.py`, `reports/error-analysis.md` |
| Эмуляция торгов (офлайн и онлайн) | `src/ms_trend/evaluation/paper_trade.py`, `src/ms_trend/evaluation/online_paper.py`, `reports/paper-trading.md` |
| Карточка модели | `reports/model-card.md` |
| Артефакт модели и реестр | `src/ms_trend/models/artifact.py`, `src/ms_trend/models/registry.py` |
| Сервис инференса и контракты | `src/ms_trend/service/`, `contracts/` |
| Транспорт, live API, mock-receiver | `src/ms_trend/transport/`, `deployment/mock_receiver/`, `deployment/mock_api/` |
| E2E-контур и Docker | `tests/e2e/`, `deployment/docker-compose.yml`, `reports/integration.md` |
| Латентность | `tests/perf/`, `reports/integration.md` |
| Эксплуатация и откат | `deployment/`, `deployment/RUNBOOK.md` |
| Воспроизводимость | `src/ms_trend/reproduce.py`, `deployment/Dockerfile.train`, `reports/reproducibility.md`, `Makefile` |
| Фикстуры | `fixtures/` |
| Веб-дашборд | `web/` |
