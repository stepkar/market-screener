# Reproducibility protocol (clean-room, S4.8)

Procedure (fresh clone, Docker >= 24 with buildx, Docker memory >= 12 GB for the real-data run):

1. `git clone <repo> && cd <repo>`; raw data goes to `data/marketscreener-2026-10-v1/` (read-only mount, never copied into an image).
2. `cp deployment/.env.example deployment/.env`
3. `make docker-train` : builds `ms-trend-train:<git-sha>` and runs `make reproduce-part1 WORKDIR=/app/out` on the mounted raw data. Every output (data, manifests, artifacts, runs, reports) goes to `build/train-out/` (`MS_TRAIN_OUT_HOST`); the repository's `manifests/`, `reports/` and `artifacts/` are not mounted, so the frozen split and the active model cannot be overwritten. The frozen split comes from the copy baked into the image (`split freeze --check` must pass). At the end the run writes `build/train-out/reproduce-check.json` and fails if a gating item differs.
4. `MS_ARTIFACTS_HOST=../build/train-out/artifacts make demo` : contour on the rebuilt artifact; prints the receiver summary.
5. Packaging check: `make package-artifact VERSION=<active>`, then `make install-artifact VERSION=<active>` into an empty `artifacts/`.

Pass criteria (`reproduce-check.json`, computed by `ms-trend reproduce part1`): the rebuilt dataset manifest, clean, universe, labels manifests and the label definition equal the committed ones (creation times, commit and upstream-manifest digests ignored); the feature schema hash is equal; val macro-F1 of the rebuilt model is within 0.002 of `manifests/reproduce-reference.json` (0.340514, early-stopping score of `ds-1m-20261214-b4f13d2e`). Reported, not gating: the feature matrix manifest and the full feature schema (float32 outputs may differ in the last bit across CPU architectures) and the model file hash (LightGBM float accumulation differs across architectures; on arm64 it is expected to equal `e7de36d6…`).

## Run log

| Item | Value |
|---|---|
| Host | Apple Silicon (linux/arm64 containers via OrbStack), Docker 29.8.2, buildx 0.37.2 |
| Date | 2026-12-17 |
| Git base | `b2057d4` (working tree with F1-F6 changes) |
| Python in images | 3.12.16 (aarch64) |
| Base image | `python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016` (index: amd64 + arm64) |
| uv image | `ghcr.io/astral-sh/uv:0.13.13@sha256:b22461f453ec935bce4a4c3f81f6a0b108868936a28d19ba268187a561bb27af` |
| Dependencies | `requirements.txt`, `requirements-train.txt` (from `uv.lock`, with hashes, `--require-hashes`) |
| `ms-trend-service:b2057d4` | image id `sha256:06b57e678c35423ad15336458aa0d0d75abaf88cae7b018c2359c5a95842ff47` |
| `ms-trend-train:b2057d4` | image id `sha256:4906f5dbe5f976d08f64880e495d0ab9dd5da8ab37478e346d0c40314c6108c1` (first build ever) |
| `ms-mock-receiver:2.0` | image id `sha256:f2d16802b50cde9da6d957f2cf3db28be7f48884822b774c47d58770beec8f27` |
| Multi-arch | `docker buildx build --platform linux/amd64,linux/arm64 -f deployment/Dockerfile` succeeded (OCI archive, 50 s) |
| Active artifact | `ds-1m-20261214-b4f13d2e` |
| Package | `dist/ds-1m-20261214-b4f13d2e.tar.gz`, sha256 `17e05b22947c6851f09bf9b449d685a26505438a7ad5e87a144b1a4cb8153c52`; installed into an empty directory and activated |
| Feature schema hash (active) | see `artifacts/direction_state/1m/<version>/model-manifest.json` (`feature_schema.hash`) |

## Checks done

| Check | Result |
|---|---|
| `make demo` on the real active artifact | receiver got 9 messages, 0 duplicates, 0 rejected: 4 `OK/SELL_HOLD`, 5 `NO_SIGNAL`; model `ds-1m-20261214-b4f13d2e` |
| `/ready` with the real artifact | 200 `{"ready":true}` |
| `/ready` with an empty artifacts mount | 503 `model_unavailable:direction_state/1m`; `/health` stays 200 |
| `make e2e` (golden contour, `MS_ALLOWED_SYMBOLS=BTCUSDT,ETHUSDT` override) | passed |
| `docker run ms-trend-train` (default command, fixtures chain, no data mounted) | `OK reproduce part1: 13 steps` |
| Hash-tampered package | install refused (`sha256 mismatch`), nothing written |

## Not run

The real-data clean-room (`make docker-train` on 8.2M rows from a fresh clone) was not run in this session: it needs a long, memory-heavy retrain. Run steps 1-5 above and append the time and the content of `build/train-out/reproduce-check.json` here.
