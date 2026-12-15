.PHONY: help model-card install install-train install-research format lint typecheck test test-all check check-all serve docker-build docker-up docker-down serve-fixture clean reproduce-part1 reproduce-part2 reproduce-part3 reproduce-part4 reproduce-part5 e2e perf contracts export-requirements fixtures-raw fixtures-windows data-manifest data-audit data-clean data-universe data-verify-shipped labels-build label-sensitivity features-build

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

docker-build: ## Build docker compose images
	docker compose -f deployment/docker-compose.yml build

docker-up: ## Build and start docker compose
	docker compose -f deployment/docker-compose.yml up --build

docker-down: ## Stop docker compose
	docker compose -f deployment/docker-compose.yml down

reproduce-part1: ## Reproduce part 1 from RAW_DIR (split must be frozen); FIXTURES=1 runs on fixtures in a fresh build/reproduce-part1
	$(if $(FIXTURES),rm -rf build/reproduce-part1)
	uv run ms-trend reproduce part1 --raw-dir $(RAW_DIR) $(if $(FIXTURES),--fixtures)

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

export-requirements: ## Export requirements.txt and requirements-train.txt
	uv export --frozen --no-hashes --no-dev --no-emit-project -o requirements.txt
	uv export --frozen --no-hashes --no-dev --no-emit-project --extra train -o requirements-train.txt

clean: ## Remove caches and build artifacts
	rm -rf .pytest_cache .mypy_cache .ruff_cache .coverage htmlcov dist build
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
