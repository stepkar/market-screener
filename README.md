# ms-trend

Detect market trend direction and reversals. Service endpoints are WIP.

## Requirements

- [uv](https://docs.astral.sh/uv/) 0.13+
- Python 3.12
- Docker (test contour)

## Setup

```bash
make install
make install-train   # optional: torch, optuna, mlflow, onnx
```

## Commands

| Target | What it does |
| --- | --- |
| `make install` | `uv sync` (runtime + dev) |
| `make install-train` | `uv sync --extra train` |
| `make format` | Ruff format and autofix |
| `make lint` | Ruff format check and lint |
| `make typecheck` | `mypy` strict |
| `make test` | Pytest, excluding slow / e2e / perf |
| `make test-all` | Full pytest |
| `make check` | lint + typecheck + test |
| `make check-all` | lint + typecheck + test-all |
| `make serve` | Uvicorn factory on port 8000 (WIP) |
| `make docker-build` | `docker compose build` |
| `make docker-up` | `docker compose up --build` |
| `make docker-down` | `docker compose down` |
| `make clean` | Remove caches and build artifacts |

## Layout

```text
src/ms_trend/     package (data, features, labeling, models, tuning, tracking,
                  evaluation, signal, inference)
tests/            unit, property, integration, perf
configs/          direction, reversal, models, ensembles
docker/           mock signal consumer
notebooks/        explorations
reports/          generated reports
```

Design notes: [plan_architecture.md](plan_architecture.md) and [likbez.md](likbez.md).
