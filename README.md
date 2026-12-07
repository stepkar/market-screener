# ms-trend

Detect market trend direction and reversals. Service endpoints are WIP.

## Requirements

- [uv](https://docs.astral.sh/uv/) 0.13+
- Python 3.12
- Docker (test contour)

## Setup

```bash
make install
make install-train       # optional extra: matplotlib
make install-research    # optional extra: optuna, torch, catboost, xgboost, mlflow
```

Optional extras: `train` (matplotlib, report figures) and `research` (optuna, torch, catboost, xgboost, mlflow). Research libraries are not runtime dependencies and must not be imported outside `src/ms_trend/research/`.

## Commands

| Target | What it does |
| --- | --- |
| `make install` | `uv sync` (runtime + dev) |
| `make install-train` | `uv sync --extra train` |
| `make install-research` | `uv sync --extra research` |
| `make format` | Ruff format and autofix |
| `make lint` | Ruff format check and lint |
| `make typecheck` | `mypy` strict |
| `make test` | Pytest, excluding slow / e2e / perf |
| `make test-all` | Full pytest |
| `make check` | lint + typecheck + test |
| `make check-all` | lint + typecheck + test-all |
| `make serve` | Uvicorn factory on port 8000 (WIP) |
| `make docker-build` | `docker compose -f deployment/docker-compose.yml build` |
| `make docker-up` | `docker compose -f deployment/docker-compose.yml up --build` |
| `make docker-down` | `docker compose -f deployment/docker-compose.yml down` |
| `make export-requirements` | Write `requirements.txt` and `requirements-train.txt` |
| `make reproduce-part1` … `make reproduce-part5` | Part reproduction (stubs) |
| `make e2e` | Docker e2e contour (stub) |
| `make contracts` | Export JSON schemas (stub) |
| `make clean` | Remove caches and build artifacts |

## Layout

```text
src/ms_trend/     core, data, labels, features, models, evaluation, decision,
                  service, transport, research; train.py, evaluate.py, infer.py, cli.py
tests/            unit, property, integration, e2e, perf
configs/          base, split, labels, features, models, decision, service example
contracts/        generated JSON schemas
manifests/        dataset, split, feature, label, and model manifests
fixtures/         raw/, windows/, streams/, expected/
reports/          data-audit, evaluation, figures/
deployment/       Dockerfile, compose, mock_receiver, RUNBOOK
notebooks/        explorations
```

## Spec → path

| Spec item | Path |
| --- | --- |
| Data audit / clean | `src/ms_trend/data/`, `reports/data-audit.md` |
| Labels | `src/ms_trend/labels/`, `configs/labels/` |
| Features | `src/ms_trend/features/` |
| Split | `configs/split.yaml`, `manifests/split-manifest.json` |
| Models | `src/ms_trend/models/`, `configs/models/` |
| Evaluation | `src/ms_trend/evaluation/`, `reports/evaluation.md` |
| Decision | `src/ms_trend/decision/` |
| Service / contract | `src/ms_trend/service/`, `contracts/` |
| Transport | `src/ms_trend/transport/` |
| Deployment | `deployment/` |
| Reproducibility | `Makefile` targets `reproduce-part1`..`reproduce-part5`, `manifests/` |
| Fixtures | `fixtures/` |

Design notes: [plan_architecture.md](plan_architecture.md) and [likbez.md](likbez.md).
