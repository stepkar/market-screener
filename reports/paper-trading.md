# Paper trading (offline replay of saved predictions)

> **Not a profitability claim. Offline replay of 5-6 days, idealized execution at the next bar open, fixed costs, no slippage model beyond a constant, no funding, no liquidity limits. Real trading is out of scope (ТЗ).**

## Rules (frozen in `configs/paper_trade.yaml`)

- Position from a signal: BUY_HOLD long, SELL_HOLD short, NEUTRAL flat. One unit notional per symbol, no leverage, no compounding, no allocation across symbols.
- Timing: the window that ends at bar t closes one bar later; the position is held over the bar after the signal bar plus the delay, and enters at its open. Bar return is open to open; a position with no contiguous next bar in the same segment is closed at that bar's close.
- Missing signal = flat. A gap or a segment change closes the position.
- Cost per side = fee 5.5 bps + slippage 2 bps, charged on every position change (a flip pays twice), and on the close at a gap and at the end of the data.
- Simple returns, summed. Portfolio = equal-weight mean over the symbols with a bar at that minute. No Sharpe is shown: a few days are too few to annualise.
- Hit rate: share of closed trades whose gross PnL minus the round-trip cost is positive.
- No funding, no borrow cost; long and short are symmetric. Liquidity terciles are not in the saved predictions, so no tercile table.
- `oracle_label` trades the true labels: an upper bound that uses the future, never a strategy. `flat` is the zero line. `buy_and_hold` closes at gaps and re-enters.

## Part `val`

- Window: 2026-10-17 to 2026-10-22 (UTC, half-open), 5 days with bars: 2026-10-17, 2026-10-18, 2026-10-19, 2026-10-20, 2026-10-21.
- Symbols: 144; bars: 1026618; prediction rows: 1002795, of them on a bar of the window: 1002795.
- Bars without a prediction row (23823) have no signal: missing signal = flat. Signals are never forward-filled.
- `no_rd` rows not scored by the control model (flat): 1764.
- `rule_based`: included (same windows, same rows).

### Main rows: entry delay 0 bars, cost 7.5 bps per side

| strategy | total bps | per day bps | hit rate % | trades | mean trade bars | changes per 1k bars | exposure % | max DD bps | long gross bps | short gross bps | cost bps |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `model` | -4663.01 | -932.60 | 27.75 | 85028 | 4.78 | 165.47 | 39.58 | 4671.52 | 2162.61 | 2114.85 | 8940.48 |
| `model_raw` | -16573.32 | -3314.66 | 22.50 | 204246 | 3.57 | 318.72 | 71.12 | 16575.55 | 2556.43 | 2347.30 | 21477.05 |
| `no_rd` | -12542.35 | -2508.47 | 16.22 | 120473 | 3.31 | 229.64 | 38.82 | 12542.35 | 83.83 | 42.38 | 12668.56 |
| `rule_based` | -5781.30 | -1156.26 | 17.79 | 52766 | 4.27 | 102.80 | 21.94 | 5781.30 | 10.76 | -243.48 | 5548.57 |
| `buy_and_hold` | 116.85 | 23.37 | 51.36 | 294 | 3491.90 | 0.57 | 100.00 | 878.25 | 147.86 | 0.00 | 31.00 |
| `flat` | 0.00 | 0.00 | n/a | 0 | n/a | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| `oracle_label` (ORACLE: uses the future, upper bound) | 11825.93 | 2365.19 | 76.04 | 51722 | 6.16 | 100.70 | 31.04 | 6.16 | 8620.21 | 8644.44 | 5438.72 |

### Entry delay 5 bars (mimics the observed API delivery delay), cost 7.5 bps per side

| strategy | total bps | per day bps | hit rate % | trades | mean trade bars | changes per 1k bars | exposure % | max DD bps | long gross bps | short gross bps | cost bps |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `model` | -6093.49 | -1218.70 | 23.56 | 85028 | 4.78 | 165.47 | 39.58 | 6093.49 | 1418.33 | 1428.75 | 8940.57 |
| `model_raw` | -17998.99 | -3599.80 | 19.96 | 204246 | 3.57 | 318.72 | 71.12 | 17998.99 | 1784.27 | 1694.03 | 21477.29 |
| `no_rd` | -12889.72 | -2577.94 | 16.00 | 120473 | 3.31 | 229.64 | 38.82 | 12889.72 | -122.52 | -98.61 | 12668.59 |
| `rule_based` | -5388.02 | -1077.60 | 20.07 | 52766 | 4.27 | 102.80 | 21.94 | 5388.02 | 84.21 | 76.39 | 5548.62 |
| `buy_and_hold` | 116.85 | 23.37 | 51.36 | 294 | 3491.90 | 0.57 | 100.00 | 878.25 | 147.86 | 0.00 | 31.00 |
| `flat` | 0.00 | 0.00 | n/a | 0 | n/a | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| `oracle_label` (ORACLE: uses the future, upper bound) | 6092.24 | 1218.45 | 54.27 | 51722 | 6.16 | 100.70 | 31.04 | 41.40 | 5804.39 | 5726.63 | 5438.78 |

### Cost sensitivity: total PnL (bps), entry delay 0 bars

| strategy | 0 bps | 2 bps | 5.5 bps | 7.5 bps | 15 bps |
|---|---|---|---|---|---|
| `model` | 4277.46 | 1893.34 | -2278.89 | -4663.01 | -13603.49 |
| `model_raw` | 4903.73 | -823.48 | -10846.10 | -16573.32 | -38050.36 |
| `no_rd` | 126.21 | -3252.07 | -9164.06 | -12542.35 | -25210.90 |
| `rule_based` | -232.73 | -1712.35 | -4301.68 | -5781.30 | -11329.88 |
| `buy_and_hold` | 147.86 | 139.59 | 125.12 | 116.85 | 85.85 |
| `flat` | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| `oracle_label` (ORACLE: uses the future, upper bound) | 17264.65 | 15814.32 | 13276.25 | 11825.93 | 6387.21 |

### PnL by UTC day (bps), entry delay 0 bars, cost 7.5 bps per side

| strategy | 2026-10-17 | 2026-10-18 | 2026-10-19 | 2026-10-20 | 2026-10-21 |
|---|---|---|---|---|---|
| `model` | -758.57 | -938.47 | -1071.88 | -883.13 | -1010.96 |
| `model_raw` | -2900.02 | -3223.15 | -3485.96 | -3386.06 | -3578.12 |
| `no_rd` | -2387.22 | -2365.00 | -2458.05 | -2631.43 | -2700.64 |
| `rule_based` | -1044.59 | -1218.56 | -1224.15 | -1157.15 | -1136.85 |
| `buy_and_hold` | -190.53 | -266.16 | 94.72 | 327.88 | 150.94 |
| `flat` | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| `oracle_label` (ORACLE: uses the future, upper bound) | 2053.77 | 2643.47 | 2085.42 | 2558.28 | 2484.99 |

### Paired differences, cost 7.5 bps per side

Per-minute portfolio PnL differences. Primary CI: block bootstrap over calendar blocks of 60 minutes, all symbols of a block together (as in `reports/evaluation.md`), the sum rescaled to the observed minutes and shown per day. Secondary CI: block bootstrap over UTC days. 2000 resamples, alpha 0.05, seed 42.

| delay bars | pair | days | total diff bps | mean daily diff bps | CI, calendar blocks | CI, UTC-day blocks (secondary) |
|---|---|---|---|---|---|---|
| 0 | `model_vs_buy_and_hold` | 5 | -4779.87 | -955.97 | [-1239.03, -680.14] | [-1183.43, -717.49] (5 дневных блоков, интервал приблизительный) |
| 0 | `model_vs_flat` | 5 | -4663.01 | -932.60 | [-1025.48, -843.14] | [-1021.95, -833.96] (5 дневных блоков, интервал приблизительный) |
| 5 | `model_vs_buy_and_hold` | 5 | -6210.35 | -1242.07 | [-1544.14, -938.80] | [-1505.98, -978.16] (5 дневных блоков, интервал приблизительный) |
| 5 | `model_vs_flat` | 5 | -6093.49 | -1218.70 | [-1325.70, -1099.75] | [-1292.28, -1131.93] (5 дневных блоков, интервал приблизительный) |

![Portfolio equity (cumulative PnL, bps)](figures/paper-trading/equity_val.png)

![Total PnL against cost per side](figures/paper-trading/costs_val.png)

![PnL by UTC day](figures/paper-trading/days_val.png)

## Strategies

| name | kind | description |
|---|---|---|
| `model` | strategy | shipped model (postprocessed) |
| `model_raw` | strategy | model, raw argmax (no postprocess) |
| `no_rd` | strategy | no-rd control model |
| `rule_based` | strategy | rule-based baseline |
| `flat` | reference | flat (always out of the market) |
| `buy_and_hold` | reference | buy and hold |
| `oracle_label` | upper_bound | ORACLE: true labels, uses the future (upper bound) |

Config hash: `4d84d859229396293c1e9a07062f9ba444a8c7a6d0a889a587b20d10cf837e51`.
