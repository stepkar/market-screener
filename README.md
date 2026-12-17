# ms-trend

Direction state of crypto instruments on 1-minute bars (`SELL_HOLD / NEUTRAL / BUY_HOLD`), an inference service and a test contour for the MarketScreener case. **Part 1 is implemented** (1m direction state, service, contour, reports). Parts 2-5 (higher timeframes, turn detection, decision) are not done.

**Not a trading recommendation.** The output is a market-state label. The service sends no orders; costs, slippage and execution are not modelled.

## Result of part 1 (test, final model `ds-1m-20261214-b4f13d2e`)

| predictor | macro-F1 | 95% CI |
| --- | --- | --- |
| majority | 0.2728 | [0.2708, 0.2746] |
| stratified random | 0.3332 | [0.3322, 0.3341] |
| rule-based (causal mirror of the labeler) | 0.3272 | [0.3216, 0.3325] |
| rd rule (rd move over H bars, same rd lag) | 0.2725 | [0.2651, 0.2792] |
| model, full head | 0.4057 | [0.3974, 0.4156] |

Model minus rule-based: +0.0785 [+0.0699, +0.0883] (paired bootstrap). Log-loss of the reported probabilities 0.8070 against 0.8297 for majority; ECE 0.0118. Source: [reports/evaluation.md](reports/evaluation.md). Model card: [reports/model-card.md](reports/model-card.md). Where the model errs: [reports/error-analysis.md](reports/error-analysis.md).

## Main limitation: when `rd_value` becomes available

`rd_value` is an opaque customer indicator that resets at 00:00 UTC. In the delivered CSV its steps move with the returns of the next minutes (correlation with returns 1-5 bars ahead while returns themselves are not autocorrelated; [reports/data-audit.md](reports/data-audit.md), section 9), as a centred smoother would. The model therefore reads `rd_value` 5 bars late (`rd_lag_bars: 5`, features v2). The earlier model, which read `rd_value` without a lag, scored 0.5090 on the same test ([reports/evaluation-rd-lag0.md](reports/evaluation-rd-lag0.md)); that is the upper bound if rd of a minute is final at the close of that minute. If the live API publishes rd later than 5 bars, the figures above are optimistic; the floor is the model without `rd_value` ([reports/ablation.md](reports/ablation.md), row `no_rd`). The organisers have not confirmed the moment.

Other limits: one month of data (October 2026) and one market regime; the head abstains (falls back to NEUTRAL) on about half of the rows and misses about a quarter of the BUY/SELL onsets in exchange for fewer false switches; instruments outside the train universe are scored separately in the evaluation (macro-F1 0.4060). Full list: "Limitations" in [reports/model-card.md](reports/model-card.md).

## Requirements and versions

Verified on macOS (arm64) with the versions pinned in `uv.lock`; the final pipeline runs on CPU only.

| Component | Version |
| --- | --- |
| Python | 3.12 (`>=3.12,<3.13`) |
| [uv](https://docs.astral.sh/uv/) | 0.13 |
| LightGBM | 4.7.0 (macOS: `brew install libomp`) |
| numpy / pandas / pyarrow | 2.5.5 / 3.1.2 / 26.0.1 |
| scikit-learn | 1.9.1 |
| FastAPI / pydantic | 0.165.1 / 2.14.4 |
| Docker (test contour, e2e) | 24 or newer, with `docker compose` |

Without uv: `requirements.txt` and `requirements-train.txt` (exported from the lock by `make export-requirements`).

## Setup

```bash
make install
make install-train       # extra: matplotlib (report figures)
make install-research    # extra: optuna, torch, catboost, xgboost, mlflow
```

Research libraries are not runtime dependencies and are imported only inside `src/ms_trend/research/`.

## Data access (no secrets)

The customer delivery is **not in git** (`/data/` is ignored) and is read-only: never write into `data/marketscreener-*`. Put the delivery under `data/` as received and link the raw CSV tree (`YYYY-MM-DD/SYMBOL.csv`, searched recursively):

```bash
ln -s marketscreener-2026-10-v1/raw/marketscreener data/raw   # default RAW_DIR
make data-verify-shipped                                      # compare with the customer's SHA-256 list
make data-manifest data-audit data-clean                      # or RAW_DIR=<dir> make ...
```

No keys or tokens are needed for part 1. Optional service settings (`MS_SOURCE_TOKEN`, `MS_PUBLISHER_TOKEN`) go into an untracked `.env`; `configs/service.example.env` holds placeholders only. Git holds only manifests (`manifests/`) and reports (`reports/`) derived from the data.

## Commands of part 1

| Target | What it does |
| --- | --- |
| `make reproduce-part1` | Data manifest, audit, clean, labels, features, split check, train, evaluate, activate, infer on fixtures (split must be frozen); `FIXTURES=1` runs the same chain on fixtures in a fresh `build/reproduce-part1` |
| `make check` | lint + typecheck + unit and integration tests |
| `make check-all` | lint + typecheck + every test |
| `make e2e` | Docker contour: fixture source, service, mock receiver |
| `make perf` | p95 latency of one window on the active artifact |
| `make data-verify-shipped` | Compare raw files with the customer's SHA-256 list |
| `make data-manifest` | `manifests/dataset-manifest.json` |
| `make data-audit` | `reports/data-audit.md` |
| `make data-clean` | Clean dataset and its manifest |
| `make data-universe` | Train-only universe into `manifests/universe-v1.json` |
| `make labels-build` | Direction-state labels |
| `make label-sensitivity` | Train-only label parameter grid |
| `make features-build` | Feature matrix |
| `make model-card` | Rebuild `reports/model-card.md` from the saved final `evaluation.json` (no test access) |
| `make serve-fixture` | Replay `fixtures/streams/contour.jsonl` through the worker |
| `make docker-build` / `make docker-up` / `make docker-down` | Service contour in Docker |
| `make contracts` | Export JSON schemas to `contracts/` |
| `make export-requirements` | Write `requirements.txt` and `requirements-train.txt` |
| `make install` / `make format` / `make lint` / `make typecheck` / `make test` / `make clean` | Development |

`make reproduce-part2` ... `make reproduce-part5` are stubs (parts 2-5 are not implemented).

One window through the active model (the fixture window ends at 01:22 UTC; without `--now` the wall clock makes it `STALE`):

```bash
uv run ms-trend infer --window fixtures/windows/ready.json --now 2026-01-01T01:23:00Z
```

The result carries the label, the probabilities and `confidence` (the probability of the chosen class). The label is the post-processed decision tuned for macro-F1; the probabilities are calibrated to the class shares (`prior_shift` calibration), so a `BUY_HOLD` label can come with `P(BUY_HOLD)` below `P(NEUTRAL)`: compare it with the share of the class (about 15%), not with 0.5.

Research commands (run by hand, see the reports for what they produced): `uv run ms-trend train`, `uv run ms-trend evaluate`, `uv run ms-trend research ablation`, `uv run ms-trend research error-analysis`.

**`ms-trend evaluate --final` opens the test part and is journaled** in [reports/test-access-log.json](reports/test-access-log.json) (three entries: two for the lag-0 model `ds-1m-20261213-7f55f9f1`, the second rebuilt the report; the third for the current model after the `rd_value` lead was found on train data). Do not run it again; use `make model-card` to rebuild the card.

Running the service and rolling a model back: [deployment/RUNBOOK.md](deployment/RUNBOOK.md). Contracts, contour, what is not proven: [reports/integration.md](reports/integration.md).

## Output format `mifi-signal.v0` (draft)

`MS_OUTPUT_FORMAT=ms-result.v1` (default, internal) or `mifi-signal.v0`: a view with the customer's field names (`symbol`, `windowEndTimestamp`, `predicted_turn_event`, `event_probabilities`, `predicted_turn_state`, `state_probabilities`, `model_version`, `feature_schema_version`, plus `contract_version`, `processing_id`, `generated_at`, `status`). Only `OK` direction results are published in it; `NO_SIGNAL` (warm-up, rejected, failed windows) publishes nothing. `predicted_turn_event` / `event_probabilities` are always `null` (turn detection is not delivered); `predicted_turn_state` is the direction class (`SELL_HOLD|NEUTRAL|BUY_HOLD`). An abstained prediction is published as `NEUTRAL`. The state store, the outbox and the `Idempotency-Key` stay `ms-result.v1`. Schema: `contracts/mifi-signal.v0.schema.json` (draft until the organizer's final contract). Examples (success, skip, error): `contracts/examples/`.

How to reproduce (mock receiver, no Docker): `uv run pytest tests/e2e/test_contour_inprocess.py -k mifi -q`. The mock receiver (`deployment/mock_receiver/`, `GET /health` shows its version and the accepted contract versions) validates every message by `X-Schema-Version`.

## Spec item → path

| Spec item | Path |
| --- | --- |
| Data audit | `src/ms_trend/data/audit.py`, `reports/data-audit.md` |
| Dataset manifest, universe | `manifests/dataset-manifest.json`, `manifests/universe-v1.json` |
| Labels | `src/ms_trend/labels/`, `manifests/label-definition.json`, `configs/labels/` |
| Label parameters and sensitivity | `reports/label-parameters.md`, `reports/label-sensitivity.md` |
| Features | `src/ms_trend/features/`, `manifests/feature-schema.json` |
| Time split and test journal | `configs/split.yaml`, `manifests/split-manifest.json`, `reports/test-access-log.json` |
| Models and baselines | `src/ms_trend/models/`, `configs/models/direction_1m.yaml` |
| Evaluation against baselines | `src/ms_trend/evaluation/`, `reports/evaluation.md` |
| Ablation | `src/ms_trend/research/ablation.py`, `reports/ablation.md` |
| Error analysis | `src/ms_trend/research/error_analysis.py`, `reports/error-analysis.md` |
| Model card | `reports/model-card.md` |
| Model artifact and registry | `src/ms_trend/models/artifact.py`, `src/ms_trend/models/registry.py` |
| Window inference service | `src/ms_trend/service/`, `contracts/` |
| Transport and mock receiver | `src/ms_trend/transport/`, `deployment/mock_receiver/` |
| End-to-end contour | `tests/e2e/`, `deployment/docker-compose.yml`, `reports/integration.md` |
| Latency | `tests/perf/`, `reports/integration.md` |
| Deployment and rollback | `deployment/`, `deployment/RUNBOOK.md` |
| Reproducibility | `src/ms_trend/reproduce.py`, `deployment/Dockerfile.train`, `Makefile` |
| Fixtures | `fixtures/` |
| Submission document, part 1 | `docs/submission-part1.md` |

## Layout

```text
src/ms_trend/     core, data, labels, features, models, evaluation, decision,
                  service, transport, research; train.py, evaluate.py, infer.py, cli.py
tests/            unit, property, integration, e2e, perf
configs/          base, split, labels, features, models, decision, service example
contracts/        generated JSON schemas
manifests/        dataset, split, feature, label, universe manifests
fixtures/         raw/, windows/, streams/, expected/
reports/          audit, evaluation, error analysis, ablation, model card, figures/
deployment/       Dockerfile, compose, mock_receiver, RUNBOOK
notebooks/        explorations
```

Design notes: [likbez.md](likbez.md).
