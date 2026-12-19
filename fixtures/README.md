# Fixtures

## Purpose

Deterministic synthetic fixtures that mimic the customer's raw minute dataset. They carry
known regimes and injected data defects with an exact, machine-readable catalog, so the
data audit (S1.x), the cleaning pipeline and the poison test can be checked against ground truth.
No real market data is stored here.

## Regenerate

```
make fixtures-raw
```

Output is byte-deterministic for a given seed (default `20260101`). This command also rewrites
the defect table below. A unit test fails if the committed files drift from the generator. The comparison is
byte-exact, so it assumes the pinned platform stack (CPython 3.12, the numpy/pandas versions in
`uv.lock`); a different numpy RNG or float formatting may need a regeneration with `make fixtures-raw`.

## Files in `raw/`

- `sample_minutes.csv`: raw dataset, about 7000 minutes per symbol before defects.
- `defects.json`: generator config and the exact defect catalog (ground truth).
- `regimes.csv`: ground-truth regime segments (`symbol, start_ts_ms, end_ts_ms, regime`);
  `end_ts_ms` is the timestamp of the last minute of the segment. Not part of the raw CSV.

## Schema

`timestamp` (Unix ms, UTC), `symbol`, `rd_value`, `open`, `high`, `low`, `close`, `volume`,
`signal_barrier`.

`rd_value` is causal (EMA of past log-returns plus noise).

`signal_barrier` is leaky BY DESIGN: it is derived from the FUTURE return `close[t+H]` vs
`close[t]` (H = 30, last H rows are 0). `signal_barrier` and `rd_value` are computed on the CLEAN
minute grid before defects are injected, so H is in clean-grid minutes (after a gap, `t+H` rows
in the file is not `t+H` minutes). It exists only for the leakage audit and the poison
test. Never use it as a feature, target, proxy label, sample weight or row filter.

## Windows and streams

`windows/` holds `ds-window-envelope.v1` envelopes (one JSON file per case) and
`windows/EXPECTED.md` (assumed clock, expected status and reason per item).
`streams/contour.jsonl` replays a mixed contour on that shared clock.
`streams/ready_sequence.jsonl` is ten sliding READY BTCUSDT windows; replay sets
`now = windowEnd + 60 s` on each line.

Regenerate (byte-deterministic):

```
make fixtures-windows
```

A unit test fails if the committed windows, streams, or `EXPECTED.md` drift from the generator.

## Defect semantics

`timestamp_ms` in the catalog and the table below means:

- `gap`: first MISSING minute; `missing_minutes` is the number of deleted minutes.
- `stale_run`: timestamp of the first row of the run (the original, not overwritten row);
  `length` counts that row too. All rows of the run share OHLCV and `rd_value`.
- `misaligned_timestamp`: the actual off-grid timestamp. It is an EXTRA row (copy of the row at
  the preceding minute with half the volume) and creates no gap; `offset_ms` is the offset from
  that minute.
- `full_duplicate`, `conflicting_duplicate`: the shared timestamp. The original row comes first
  in file order, the injected copy right after it (the conflicting copy has `close` one tick higher).
- `ohlc_violation`: row timestamp; exactly one rule is broken per row (`subtype`).
- `zero_volume`: row timestamp; the row is otherwise valid.

## Defect catalog

Each kind appears at least once per symbol, in disjoint zones separated by at least 50 minutes.

<!-- defects:begin -->
| kind | symbol | timestamp_ms | iso_utc | details |
|---|---|---|---|---|
| gap | BTCUSDT | 1767233220000 | 2026-01-01T02:07:00.000Z | missing_minutes=9 |
| stale_run | BTCUSDT | 1767300240000 | 2026-01-01T20:44:00.000Z | length=20 |
| ohlc_violation | BTCUSDT | 1767345900000 | 2026-01-02T09:25:00.000Z | subtype=low_above_min_oc |
| ohlc_violation | BTCUSDT | 1767371580000 | 2026-01-02T16:33:00.000Z | subtype=non_positive_price |
| conflicting_duplicate | BTCUSDT | 1767414060000 | 2026-01-03T04:21:00.000Z | - |
| ohlc_violation | BTCUSDT | 1767458400000 | 2026-01-03T16:40:00.000Z | subtype=high_below_max_oc |
| full_duplicate | BTCUSDT | 1767507360000 | 2026-01-04T06:16:00.000Z | - |
| misaligned_timestamp | BTCUSDT | 1767549282248 | 2026-01-04T17:54:42.248Z | offset_ms=42248 |
| gap | BTCUSDT | 1767566460000 | 2026-01-04T22:41:00.000Z | missing_minutes=66 |
| zero_volume | BTCUSDT | 1767621960000 | 2026-01-05T14:06:00.000Z | - |
| zero_volume | ETHUSDT | 1767229800000 | 2026-01-01T01:10:00.000Z | - |
| gap | ETHUSDT | 1767271620000 | 2026-01-01T12:47:00.000Z | missing_minutes=10 |
| stale_run | ETHUSDT | 1767346500000 | 2026-01-02T09:35:00.000Z | length=20 |
| ohlc_violation | ETHUSDT | 1767359280000 | 2026-01-02T13:08:00.000Z | subtype=high_below_max_oc |
| conflicting_duplicate | ETHUSDT | 1767418020000 | 2026-01-03T05:27:00.000Z | - |
| full_duplicate | ETHUSDT | 1767466020000 | 2026-01-03T18:47:00.000Z | - |
| ohlc_violation | ETHUSDT | 1767492900000 | 2026-01-04T02:15:00.000Z | subtype=low_above_min_oc |
| misaligned_timestamp | ETHUSDT | 1767543100275 | 2026-01-04T16:11:40.275Z | offset_ms=40275 |
| gap | ETHUSDT | 1767578160000 | 2026-01-05T01:56:00.000Z | missing_minutes=94 |
| ohlc_violation | ETHUSDT | 1767621120000 | 2026-01-05T13:52:00.000Z | subtype=non_positive_price |
| misaligned_timestamp | SOLUSDT | 1767241531951 | 2026-01-01T04:25:31.951Z | offset_ms=31951 |
| full_duplicate | SOLUSDT | 1767298620000 | 2026-01-01T20:17:00.000Z | - |
| gap | SOLUSDT | 1767326280000 | 2026-01-02T03:58:00.000Z | missing_minutes=45 |
| gap | SOLUSDT | 1767389580000 | 2026-01-02T21:33:00.000Z | missing_minutes=8 |
| ohlc_violation | SOLUSDT | 1767418260000 | 2026-01-03T05:31:00.000Z | subtype=non_positive_price |
| conflicting_duplicate | SOLUSDT | 1767440400000 | 2026-01-03T11:40:00.000Z | - |
| ohlc_violation | SOLUSDT | 1767506700000 | 2026-01-04T06:05:00.000Z | subtype=high_below_max_oc |
| ohlc_violation | SOLUSDT | 1767548940000 | 2026-01-04T17:49:00.000Z | subtype=low_above_min_oc |
| stale_run | SOLUSDT | 1767564720000 | 2026-01-04T22:12:00.000Z | length=20 |
| zero_volume | SOLUSDT | 1767606180000 | 2026-01-05T09:43:00.000Z | - |
<!-- defects:end -->
