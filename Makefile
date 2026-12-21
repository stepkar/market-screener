.PHONY: help up demo down docker-train docker-buildx package-artifact install-artifact model-card install install-train install-research format lint typecheck test test-all check check-all serve docker-build docker-up docker-down serve-fixture clean reproduce-part1 reproduce-part2 reproduce-part3 reproduce-part4 reproduce-part5 e2e perf contracts export-requirements fixtures-raw fixtures-windows data-manifest data-audit data-clean data-universe data-verify-shipped labels-build label-sensitivity features-build web web-data paper-trade live live-mock

.DEFAULT_GOAL := help

RAW_DIR ?= data/raw

help: ## Показать доступные цели
	@grep -E '^[a-zA-Z0-9_-]+:.*##' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*## "}; {printf "%-22s %s\n", $$1, $$2}'

install: ## Установить runtime- и dev-зависимости
	uv sync

install-train: ## Установить зависимости с группой train
	uv sync --extra train

install-research: ## Установить зависимости с группой research
	uv sync --extra research

format: ## Отформатировать код и применить автоисправления ruff
	uv run ruff format . && uv run ruff check --fix .

lint: ## Проверить форматирование и линтер
	uv run ruff format --check . && uv run ruff check .

typecheck: ## Запустить mypy в строгом режиме
	uv run mypy

test: ## Запустить базовый набор тестов
	uv run pytest -m "not slow and not e2e and not perf"

test-all: ## Запустить все тесты
	uv run pytest

check: lint typecheck test ## Линтер, проверка типов и базовые тесты

check-all: lint typecheck test-all ## Линтер, проверка типов и все тесты

serve: ## Запустить inference-сервис с автоперезагрузкой
	uv run uvicorn ms_trend.service.app:create_app --factory --reload --port 8000

serve-fixture: ## Прогнать fixtures/streams/contour.jsonl через воркер (файловый паблишер)
	uv run ms-trend serve --source fixture

GIT_SHA := $(shell git rev-parse --short HEAD 2>/dev/null || echo dev)
RECEIVER_VERSION ?= 2.0
HATCHLING_VERSION := 1.33.0
MS_RECEIVER_PORT ?= 9000
ENV_FILE ?= $(if $(wildcard deployment/.env),deployment/.env,deployment/.env.example)
COMPOSE = MS_IMAGE_TAG=$(GIT_SHA) docker compose --env-file $(ENV_FILE) -f deployment/docker-compose.yml
export MS_RECEIVER_PORT

docker-build: ## Собрать образы контура (профиль contour) с тегом git sha
	$(COMPOSE) --profile contour build

docker-up: ## Запустить контур в foreground (профиль contour)
	$(COMPOSE) --profile contour up --build

docker-down: ## Алиас для `make down`
	$(MAKE) down

up: ## Поднять mock-receiver + service на активном артефакте (в фоне, с ожиданием health)
	$(COMPOSE) --profile contour up --build -d --wait mock-receiver service

demo: ## Контур с реальной моделью: прогнать fixtures/streams/contour.jsonl и вывести сводку приёмника
	$(COMPOSE) --profile contour up --build -d --wait mock-receiver service
	$(COMPOSE) --profile contour run --rm fixture-source
	python3 deployment/demo_summary.py http://127.0.0.1:$(MS_RECEIVER_PORT)/received

down: ## Остановить все профили (именованный том live-state сохраняется)
	$(COMPOSE) --profile contour --profile live --profile live-mock --profile train down --remove-orphans

live: ## API заказчика (профиль live): mock-receiver + service + api-worker; задайте MS_SOURCE_* в deployment/.env
	$(COMPOSE) --profile live up --build -d --wait mock-receiver service
	$(COMPOSE) --profile live up --build -d api-worker

live-mock: ## То же против синтетического mock API (профиль live-mock); запасной демо-режим, не данные заказчика
	$(COMPOSE) --profile live-mock up --build -d --wait mock-api mock-receiver service
	$(COMPOSE) --profile live-mock up --build -d api-worker-mock

MS_TRAIN_UID ?= $(shell u=$$(id -u); [ "$$u" -eq 0 ] && echo 10001 || echo "$$u")
MS_TRAIN_GID ?= $(shell g=$$(id -g); [ "$$g" -eq 0 ] && echo 10001 || echo "$$g")

docker-train: ## Чистый прогон `make reproduce-part1` в Dockerfile.train с выводом в build/train-out (raw read-only; Docker >= 12 ГБ ОЗУ)
	mkdir -p build/train-out
	MS_TRAIN_UID=$(MS_TRAIN_UID) MS_TRAIN_GID=$(MS_TRAIN_GID) $(COMPOSE) --profile train run --rm --build train

docker-buildx: ## Multi-arch (linux/amd64 + linux/arm64) OCI-образы в dist/images/ (медленно под эмуляцией)
	mkdir -p dist/images
	docker buildx build --platform linux/amd64,linux/arm64 -f deployment/Dockerfile \
		-t ms-trend-service:$(GIT_SHA) --output type=oci,dest=dist/images/ms-trend-service-$(GIT_SHA).oci.tar .
	docker buildx build --platform linux/amd64,linux/arm64 -f deployment/Dockerfile.train \
		-t ms-trend-train:$(GIT_SHA) --output type=oci,dest=dist/images/ms-trend-train-$(GIT_SHA).oci.tar .
	docker buildx build --platform linux/amd64,linux/arm64 -f deployment/mock_receiver/Dockerfile \
		-t ms-mock-receiver:$(RECEIVER_VERSION) --output type=oci,dest=dist/images/ms-mock-receiver-$(RECEIVER_VERSION).oci.tar .

KEY ?= direction_state/1m

package-artifact: ## Упаковать артефакт в dist/<VERSION>.tar.gz + .sha256 (VERSION=ds-1m-..., KEY=direction_state/1m)
	@test -n "$(VERSION)" || { echo "usage: make package-artifact VERSION=<version> [KEY=$(KEY)]"; exit 2; }
	uv run ms-trend models package $(KEY) $(VERSION) --out-dir dist

install-artifact: ## Проверить хеши, установить dist/<VERSION>.tar.gz (или ARCHIVE=path) в artifacts/ и активировать
	@test -n "$(or $(ARCHIVE),$(VERSION))" || { echo "usage: make install-artifact VERSION=<version> | ARCHIVE=<path>"; exit 2; }
	uv run ms-trend models install $(or $(ARCHIVE),dist/$(VERSION).tar.gz) --artifacts-dir artifacts

reproduce-part1: ## Воспроизвести часть 1 из RAW_DIR (сплит должен быть заморожен); WORKDIR=dir сохраняет вывод туда; FIXTURES=1 — на фикстурах в чистом build/reproduce-part1
	$(if $(FIXTURES),rm -rf build/reproduce-part1)
	uv run ms-trend reproduce part1 --raw-dir $(RAW_DIR) $(if $(FIXTURES),--fixtures) $(if $(WORKDIR),--workdir $(WORKDIR))

reproduce-part2: ## Воспроизвести часть 2 (заглушка)
	@echo "reproduce-part2: not implemented yet (see temp/plan.md)"; exit 1

reproduce-part3: ## Воспроизвести часть 3 (заглушка)
	@echo "reproduce-part3: not implemented yet (see temp/plan.md)"; exit 1

reproduce-part4: ## Воспроизвести часть 4 (заглушка)
	@echo "reproduce-part4: not implemented yet (see temp/plan.md)"; exit 1

reproduce-part5: ## Воспроизвести часть 5 (заглушка)
	@echo "reproduce-part5: not implemented yet (see temp/plan.md)"; exit 1

e2e: ## Запустить docker e2e-контур (fixture-source -> mock-receiver)
	uv run pytest -m e2e --no-cov tests/e2e

perf: ## Тест задержки p95 на активном артефакте (MS_PERF_REPORT=file.json сохраняет метрики)
	uv run pytest -m perf --no-cov tests/perf

contracts: ## Экспортировать JSON-схемы в contracts/
	uv run ms-trend contracts export

fixtures-raw: ## Перегенерировать fixtures/raw синтетическим генератором
	uv run ms-trend fixtures make-raw

fixtures-windows: ## Перегенерировать оконные и потоковые фикстуры из сырых минуток
	uv run python fixtures/make_windows.py --raw fixtures/raw/sample_minutes.csv --out fixtures

data-manifest: ## Собрать manifests/dataset-manifest.json из RAW_DIR (по умолчанию data/raw)
	uv run ms-trend data manifest --raw-dir $(RAW_DIR)

data-audit: ## Сформировать reports/data-audit.md и data/interim/audit.json из RAW_DIR
	uv run ms-trend data audit --raw-dir $(RAW_DIR)

data-clean: ## Собрать data/interim/clean/v1 и manifests/derived/clean-v1.json из RAW_DIR
	uv run ms-trend data clean --raw-dir $(RAW_DIR)

data-universe: ## Отобрать universe только по train в manifests/universe-v1.json (нужен data-clean)
	uv run ms-trend data universe

data-verify-shipped: ## Сверить RAW_DIR со списком SHA-256 от заказчика (SUMS=path)
	uv run ms-trend data verify-shipped --raw-dir $(RAW_DIR) $(if $(SUMS),--sums $(SUMS))

labels-build: ## Собрать data/labels/direction_state/1m/<version> и манифесты из data/interim/clean/v1
	uv run ms-trend labels build --task direction_state --tf 1m

label-sensitivity: ## Сетка параметров разметки только на train -> reports/label-sensitivity.md (нужны data-clean, data-universe)
	uv run ms-trend research label-sensitivity

features-build: ## Собрать data/features/1m/<version> и манифесты из data/interim/clean/v1
	uv run ms-trend features build --tf 1m

model-card: ## Пересобрать reports/model-card.md из сохранённого evaluation.json (без оценки, доступа к test и записи в runs/)
	uv run python -m ms_trend.reports

paper-trade: ## Офлайн paper trading по сохранённым прогнозам -> reports/paper-trading.md (PART=val|test; по умолчанию val)
	uv run ms-trend research paper-trade --part $(or $(PART),val)

export-requirements: ## Экспортировать requirements.txt, requirements-train.txt и requirements-build.txt (hatchling, с хешами)
	uv export --frozen --no-dev --no-emit-project -o requirements.txt
	uv export --frozen --no-dev --no-emit-project --extra train -o requirements-train.txt
	printf 'hatchling==$(HATCHLING_VERSION)\n' | uv pip compile - --generate-hashes --universal --python-version 3.12 -q -o requirements-build.txt

web-data: ## Экспортировать JSON с отчётами, свечами и фикстурами в web/public/data/
	uv run python web/export_data.py

web: ## Запустить локальный дашборд презентации (http://127.0.0.1:5173; для живых экранов 6–7 нужен `make up`)
	@test -f web/public/data/overview.json || $(MAKE) web-data
	@test -d web/node_modules || (cd web && npm install)
	cd web && npm run dev

clean: ## Удалить кэши и артефакты сборки
	rm -rf .pytest_cache .mypy_cache .ruff_cache .coverage htmlcov dist build
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
