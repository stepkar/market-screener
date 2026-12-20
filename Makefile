.PHONY: help up demo down docker-train docker-buildx package-artifact install-artifact model-card install install-train install-research format lint typecheck test test-all check check-all serve docker-build docker-up docker-down serve-fixture clean reproduce-part1 reproduce-part2 reproduce-part3 reproduce-part4 reproduce-part5 e2e perf contracts export-requirements fixtures-raw fixtures-windows data-manifest data-audit data-clean data-universe data-verify-shipped labels-build label-sensitivity features-build web web-data paper-trade live live-mock

.DEFAULT_GOAL := help

RAW_DIR ?= data/raw

help: ## Show available targets
	@grep -E '^[a-zA-Z0-9_-]+:.*##' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*## "}; {printf "%-22s %s\n", $$1, $$2}'

install: ## Install runtime and dev dependencies
	uv sync

install-train: ## Install dependencies including the train extra
	uv sync --extra train

install-research: ## Install dependencies including the research extra
	uv sync --extra research

format: ## Format code and apply ruff fixes
	uv run ruff format . && uv run ruff check --fix .

lint: ## Check formatting and lint
	uv run ruff format --check . && uv run ruff check .

typecheck: ## Run mypy in strict mode
	uv run mypy

test: ## Run the default test suite
	uv run pytest -m "not slow and not e2e and not perf"

test-all: ## Run every test
	uv run pytest

check: lint typecheck test ## Lint, typecheck, and run the default tests

check-all: lint typecheck test-all ## Lint, typecheck, and run every test

serve: ## Run the inference service with reload
	uv run uvicorn ms_trend.service.app:create_app --factory --reload --port 8000

serve-fixture: ## Replay fixtures/streams/contour.jsonl through the worker (file publisher)
	uv run ms-trend serve --source fixture

GIT_SHA := $(shell git rev-parse --short HEAD 2>/dev/null || echo dev)
RECEIVER_VERSION ?= 2.0
HATCHLING_VERSION := 1.33.0
MS_RECEIVER_PORT ?= 9000
ENV_FILE ?= $(if $(wildcard deployment/.env),deployment/.env,deployment/.env.example)
COMPOSE = MS_IMAGE_TAG=$(GIT_SHA) docker compose --env-file $(ENV_FILE) -f deployment/docker-compose.yml
export MS_RECEIVER_PORT

docker-build: ## Build the contour images (profile contour), tagged with the git sha
	$(COMPOSE) --profile contour build

docker-up: ## Contour in the foreground (profile contour)
	$(COMPOSE) --profile contour up --build

docker-down: ## Alias of `make down`
	$(MAKE) down

up: ## Start mock-receiver + service on the active artifact (detached, waits for health)
	$(COMPOSE) --profile contour up --build -d --wait mock-receiver service

demo: ## Contour with the real model: replay fixtures/streams/contour.jsonl, print the receiver summary
	$(COMPOSE) --profile contour up --build -d --wait mock-receiver service
	$(COMPOSE) --profile contour run --rm fixture-source
	python3 deployment/demo_summary.py http://127.0.0.1:$(MS_RECEIVER_PORT)/received

down: ## Stop every profile (named volume live-state is kept)
	$(COMPOSE) --profile contour --profile live --profile live-mock --profile train down --remove-orphans

live: ## Customer API (profile live): mock-receiver + service + api-worker; set MS_SOURCE_* in deployment/.env
	$(COMPOSE) --profile live up --build -d --wait mock-receiver service
	$(COMPOSE) --profile live up --build -d api-worker

live-mock: ## Same against the synthetic mock API (profile live-mock); demo fallback, not customer data
	$(COMPOSE) --profile live-mock up --build -d --wait mock-api mock-receiver service
	$(COMPOSE) --profile live-mock up --build -d api-worker-mock

MS_TRAIN_UID ?= $(shell u=$$(id -u); [ "$$u" -eq 0 ] && echo 10001 || echo "$$u")
MS_TRAIN_GID ?= $(shell g=$$(id -g); [ "$$g" -eq 0 ] && echo 10001 || echo "$$g")

docker-train: ## Clean-room `make reproduce-part1` in Dockerfile.train into build/train-out (raw read-only; Docker >= 12 GB RAM)
	mkdir -p build/train-out
	MS_TRAIN_UID=$(MS_TRAIN_UID) MS_TRAIN_GID=$(MS_TRAIN_GID) $(COMPOSE) --profile train run --rm --build train

docker-buildx: ## Multi-arch (linux/amd64 + linux/arm64) OCI images into dist/images/ (slow under emulation)
	mkdir -p dist/images
	docker buildx build --platform linux/amd64,linux/arm64 -f deployment/Dockerfile \
		-t ms-trend-service:$(GIT_SHA) --output type=oci,dest=dist/images/ms-trend-service-$(GIT_SHA).oci.tar .
	docker buildx build --platform linux/amd64,linux/arm64 -f deployment/Dockerfile.train \
		-t ms-trend-train:$(GIT_SHA) --output type=oci,dest=dist/images/ms-trend-train-$(GIT_SHA).oci.tar .
	docker buildx build --platform linux/amd64,linux/arm64 -f deployment/mock_receiver/Dockerfile \
		-t ms-mock-receiver:$(RECEIVER_VERSION) --output type=oci,dest=dist/images/ms-mock-receiver-$(RECEIVER_VERSION).oci.tar .

KEY ?= direction_state/1m

package-artifact: ## Pack an artifact into dist/<VERSION>.tar.gz + .sha256 (VERSION=ds-1m-..., KEY=direction_state/1m)
	@test -n "$(VERSION)" || { echo "usage: make package-artifact VERSION=<version> [KEY=$(KEY)]"; exit 2; }
	uv run ms-trend models package $(KEY) $(VERSION) --out-dir dist

install-artifact: ## Verify hashes and install dist/<VERSION>.tar.gz (or ARCHIVE=path) into artifacts/ and activate it
	@test -n "$(or $(ARCHIVE),$(VERSION))" || { echo "usage: make install-artifact VERSION=<version> | ARCHIVE=<path>"; exit 2; }
	uv run ms-trend models install $(or $(ARCHIVE),dist/$(VERSION).tar.gz) --artifacts-dir artifacts

reproduce-part1: ## Reproduce part 1 from RAW_DIR (split must be frozen); WORKDIR=dir keeps outputs there; FIXTURES=1 runs on fixtures in a fresh build/reproduce-part1
	$(if $(FIXTURES),rm -rf build/reproduce-part1)
	uv run ms-trend reproduce part1 --raw-dir $(RAW_DIR) $(if $(FIXTURES),--fixtures) $(if $(WORKDIR),--workdir $(WORKDIR))

reproduce-part2: ## Reproduce part 2 (stub)
	@echo "reproduce-part2: not implemented yet (see temp/plan.md)"; exit 1

reproduce-part3: ## Reproduce part 3 (stub)
	@echo "reproduce-part3: not implemented yet (see temp/plan.md)"; exit 1

reproduce-part4: ## Reproduce part 4 (stub)
	@echo "reproduce-part4: not implemented yet (see temp/plan.md)"; exit 1

reproduce-part5: ## Reproduce part 5 (stub)
	@echo "reproduce-part5: not implemented yet (see temp/plan.md)"; exit 1

e2e: ## Run the docker e2e contour (fixture-source -> mock-receiver)
	uv run pytest -m e2e --no-cov tests/e2e

perf: ## Latency p95 test on the active artifact (MS_PERF_REPORT=file.json writes numbers)
	uv run pytest -m perf --no-cov tests/perf

contracts: ## Export JSON schemas to contracts/
	uv run ms-trend contracts export

fixtures-raw: ## Regenerate fixtures/raw from the synthetic generator
	uv run ms-trend fixtures make-raw

fixtures-windows: ## Regenerate window and stream fixtures from raw minutes
	uv run python fixtures/make_windows.py --raw fixtures/raw/sample_minutes.csv --out fixtures

data-manifest: ## Build manifests/dataset-manifest.json from RAW_DIR (default data/raw)
	uv run ms-trend data manifest --raw-dir $(RAW_DIR)

data-audit: ## Write reports/data-audit.md and data/interim/audit.json from RAW_DIR
	uv run ms-trend data audit --raw-dir $(RAW_DIR)

data-clean: ## Build data/interim/clean/v1 and manifests/derived/clean-v1.json from RAW_DIR
	uv run ms-trend data clean --raw-dir $(RAW_DIR)

data-universe: ## Select the train-only universe into manifests/universe-v1.json (needs data-clean)
	uv run ms-trend data universe

data-verify-shipped: ## Check RAW_DIR against the customer's SHA-256 list (SUMS=path)
	uv run ms-trend data verify-shipped --raw-dir $(RAW_DIR) $(if $(SUMS),--sums $(SUMS))

labels-build: ## Build data/labels/direction_state/1m/<version> and its manifests from data/interim/clean/v1
	uv run ms-trend labels build --task direction_state --tf 1m

label-sensitivity: ## Train-only label parameter grid -> reports/label-sensitivity.md (needs data-clean, data-universe)
	uv run ms-trend research label-sensitivity

features-build: ## Build data/features/1m/<version> and its manifests from data/interim/clean/v1
	uv run ms-trend features build --tf 1m

model-card: ## Rebuild reports/model-card.md from the saved final evaluation.json (no evaluation, no test access, no writes to runs/)
	uv run python -m ms_trend.reports

paper-trade: ## Offline paper trading of saved predictions -> reports/paper-trading.md (PART=val|test; val by default)
	uv run ms-trend research paper-trade --part $(or $(PART),val)

export-requirements: ## Export requirements.txt, requirements-train.txt and requirements-build.txt (hatchling, hashed)
	uv export --frozen --no-dev --no-emit-project -o requirements.txt
	uv export --frozen --no-dev --no-emit-project --extra train -o requirements-train.txt
	printf 'hatchling==$(HATCHLING_VERSION)\n' | uv pip compile - --generate-hashes --universal --python-version 3.12 -q -o requirements-build.txt

web-data: ## Export real reports, candles and fixtures JSON into web/public/data/
	uv run python web/export_data.py

web: ## Run the local presentation dashboard (http://127.0.0.1:5173; start `make up` for live Screens 6-7)
	@test -f web/public/data/overview.json || $(MAKE) web-data
	@test -d web/node_modules || (cd web && npm install)
	cd web && npm run dev

clean: ## Remove caches and build artifacts
	rm -rf .pytest_cache .mypy_cache .ruff_cache .coverage htmlcov dist build
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
