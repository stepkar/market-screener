.PHONY: help install install-train format lint typecheck test test-all check check-all serve docker-build docker-up docker-down clean

.DEFAULT_GOAL := help

help: ## Show available targets
	@grep -E '^[a-zA-Z0-9_-]+:.*##' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*## "}; {printf "%-16s %s\n", $$1, $$2}'

install: ## Install runtime and dev dependencies
	uv sync

install-train: ## Install dependencies including the train extra
	uv sync --extra train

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
	uv run uvicorn ms_trend.inference.service:create_app --factory --reload --port 8000

docker-build: ## Build docker compose images
	docker compose build

docker-up: ## Build and start docker compose
	docker compose up --build

docker-down: ## Stop docker compose
	docker compose down

clean: ## Remove caches and build artifacts
	rm -rf .pytest_cache .mypy_cache .ruff_cache .coverage htmlcov dist build
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
