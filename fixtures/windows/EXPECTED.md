# Window fixtures

Assumed settings: `MS_ALLOWED_SYMBOLS=BTCUSDT,ETHUSDT`, `MS_MAX_STALENESS_S=900`, `now=1767230580000`, task `direction_state`, timeframe `1m`.

`NOW_MS` is the `windowEndTimestamp` of `ready` plus 60000 (`1767230580000`). `generatedAt` is that instant as UTC (`2026-01-01T01:23:00Z`), except `duplicate_b` (`2026-01-01T01:23:01Z`).

Timestamp choice: real clean-row timestamps, no rewriting. `ready` is the earliest BTCUSDT clean 64-minute window with end `E` such that a clean BTCUSDT window ends at `NOW - 20 min` and at `NOW`, and at least two clean ETHUSDT windows are closed and fresh at `NOW` (60000 ms <= now - windowEnd <= 900000 ms). A window is stale iff `now - windowEnd > 900 s` (strict; the boundary is fresh; measured from the OPEN time of the last bar). A window is unclosed iff `now < windowEnd + 60 s` (`now == windowEnd + 60 s` passes). Other single-item fixtures mutate that ready window in the intended field only, except `stale` (real window ending at `NOW - 20 min`), `unclosed_bar` (real window ending at `NOW`), `warmup` (last 40 minutes of the ready window, customer reason `not_enough_points`), and `duplicate_a` / `duplicate_b` (earliest other clean BTCUSDT window that is closed, fresh at `NOW` and is not `E`, so the pair is the first idempotency key for that end; `duplicate_b` differs only in `generatedAt`, +1 s). A defect row is a minute covered by `defects.json`: the listed timestamp, every minute of a `stale_run` (`length`), and gap minutes (already absent). Misaligned extra rows are skipped and do not break a 60_000 ms run.

Envelope `contractVersion` is `model-window-64x6-v1`. Correct 64-point span is 3780000 ms (63 minutes). `gap_bounds` sets `windowStartTimestamp` to `windowEnd - 64 min`.

| fixture | item | symbol | state | expected status | expected reason | schema-valid |
|---|---|---|---|---|---|---|
| ready | 0 | BTCUSDT | READY | OK |  | yes |
| warmup | 0 | BTCUSDT | WARMUP | NO_SIGNAL | WARMUP | yes |
| not_ready | 0 | BTCUSDT | NOT_READY | NO_SIGNAL | NOT_READY | yes |
| unclosed_bar | 0 | BTCUSDT | READY | NO_SIGNAL | UNCLOSED_BAR | yes |
| stale | 0 | BTCUSDT | READY | NO_SIGNAL | STALE | yes |
| gap_point_count | 0 | BTCUSDT | READY | NO_SIGNAL | GAP | yes |
| gap_bounds | 0 | BTCUSDT | READY | NO_SIGNAL | GAP | yes |
| nan | 0 | BTCUSDT | READY | NO_SIGNAL | NON_FINITE | no |
| inf | 0 | BTCUSDT | READY | NO_SIGNAL | NON_FINITE | no |
| wrong_shape | 0 | BTCUSDT | READY | NO_SIGNAL | WRONG_SHAPE | yes |
| wrong_columns_order | 0 | BTCUSDT | READY | NO_SIGNAL | SCHEMA_ERROR | yes |
| invalid_ohlc | 0 | BTCUSDT | READY | NO_SIGNAL | INVALID_VALUES | yes |
| unknown_symbol | 0 | DOGEUSDT | READY | NO_SIGNAL | UNKNOWN_SYMBOL | yes |
| duplicate_a | 0 | BTCUSDT | READY | OK |  | yes |
| duplicate_b | 0 | BTCUSDT | READY | NO_SIGNAL | DUPLICATE | yes |
| multi_mixed | 0 | ETHUSDT | READY | OK |  | yes |
| multi_mixed | 1 | BTCUSDT | WARMUP | NO_SIGNAL | WARMUP | yes |
| multi_mixed | 2 | ETHUSDT | READY | NO_SIGNAL | INVALID_VALUES | yes |
| multi_mixed | 3 | DOGEUSDT | READY | NO_SIGNAL | UNKNOWN_SYMBOL | yes |

## Notes

- pydantic rejects NaN/Inf before NON_FINITE check; S4.1 validator must map finite-number errors on `items[*].features` to `NON_FINITE` (not `SCHEMA_ERROR`).
- `nan` writes one `NaN` token and `inf` one `Infinity` token, both at `items[0].features[0][0]`.
- Only `1m` is a supported timeframe for this project.
- `duplicate_a` then `duplicate_b`, same task `direction_state` and the same model: duplicate_b returns the stored result and is not republished. Architecture §11.3: ключ идемпотентности уже обработан: возвращаем сохранённый результат, повторно не публикуем. Architecture §11.4: Повтор возвращает тот же `processing_id` и тот же результат и не публикуется повторно. `idempotency_key = sha256(symbol | timeframe | windowEndTimestamp | task | model_version)`.

## Streams

### `contour.jsonl`

Shared clock `now=NOW_MS`. One envelope per line. Expected result of each item, in file order:

| line | fixture | item | symbol | expected status | expected reason |
|---|---|---|---|---|---|
| 0 | ready | 0 | BTCUSDT | OK |  |
| 1 | warmup | 0 | BTCUSDT | NO_SIGNAL | WARMUP |
| 2 | stale | 0 | BTCUSDT | NO_SIGNAL | STALE |
| 3 | gap_point_count | 0 | BTCUSDT | NO_SIGNAL | GAP |
| 4 | invalid_ohlc | 0 | BTCUSDT | NO_SIGNAL | INVALID_VALUES |
| 5 | unknown_symbol | 0 | DOGEUSDT | NO_SIGNAL | UNKNOWN_SYMBOL |
| 6 | duplicate_a | 0 | BTCUSDT | OK |  |
| 7 | duplicate_b | 0 | BTCUSDT | NO_SIGNAL | DUPLICATE |
| 8 | multi_mixed | 0 | ETHUSDT | OK |  |
| 8 | multi_mixed | 1 | BTCUSDT | NO_SIGNAL | WARMUP |
| 8 | multi_mixed | 2 | ETHUSDT | NO_SIGNAL | INVALID_VALUES |
| 8 | multi_mixed | 3 | DOGEUSDT | NO_SIGNAL | UNKNOWN_SYMBOL |

### `ready_sequence.jsonl`

10 consecutive READY `BTCUSDT` windows sliding by 1 minute from the earliest clean run. Replay clock sets `now = windowEnd + 60 s` for each line. Every item is `OK` with no reason.

| line | symbol | windowEndTimestamp | expected status | expected reason |
|---|---|---|---|---|---|
| 0 | BTCUSDT | 1767229380000 | OK |  |
| 1 | BTCUSDT | 1767229440000 | OK |  |
| 2 | BTCUSDT | 1767229500000 | OK |  |
| 3 | BTCUSDT | 1767229560000 | OK |  |
| 4 | BTCUSDT | 1767229620000 | OK |  |
| 5 | BTCUSDT | 1767229680000 | OK |  |
| 6 | BTCUSDT | 1767229740000 | OK |  |
| 7 | BTCUSDT | 1767229800000 | OK |  |
| 8 | BTCUSDT | 1767229860000 | OK |  |
| 9 | BTCUSDT | 1767229920000 | OK |  |
