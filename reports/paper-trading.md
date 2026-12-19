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

## Part `test`

- Window: 2026-10-22 to 2026-10-28 (UTC, half-open), 6 days with bars: 2026-10-22, 2026-10-23, 2026-10-24, 2026-10-25, 2026-10-26, 2026-10-27.
- Symbols: 144; bars: 1236313; prediction rows: 1183647, of them on a bar of the window: 1183647.
- Bars without a prediction row (52666) have no signal: missing signal = flat. Signals are never forward-filled.
- `no_rd` rows not scored by the control model (flat): 3924.
- `rule_based`: included (same windows, same rows).

### Main rows: entry delay 0 bars, cost 7.5 bps per side

| strategy | total bps | per day bps | hit rate % | trades | mean trade bars | changes per 1k bars | exposure % | max DD bps | long gross bps | short gross bps | cost bps |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `model` | -4238.54 | -706.42 | 30.40 | 98371 | 4.72 | 158.95 | 37.53 | 4261.85 | 2980.36 | 3087.66 | 10306.57 |
| `model_raw` | -17960.76 | -2993.46 | 24.52 | 238027 | 3.50 | 313.97 | 67.42 | 17960.76 | 3346.12 | 3634.12 | 24941.01 |
| `no_rd` | -13724.24 | -2287.37 | 17.54 | 133877 | 3.23 | 212.39 | 34.96 | 13724.24 | 89.02 | 215.13 | 14028.39 |
| `rule_based` | -7157.48 | -1192.91 | 18.64 | 61600 | 4.14 | 99.65 | 20.62 | 7177.30 | -103.73 | -599.88 | 6453.88 |
| `buy_and_hold` | -354.67 | -59.11 | 35.31 | 657 | 1881.75 | 1.06 | 100.00 | 987.50 | -276.74 | 0.00 | 77.93 |
| `flat` | 0.00 | 0.00 | n/a | 0 | n/a | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| `oracle_label` (ORACLE: uses the future, upper bound) | 15192.71 | 2532.12 | 78.07 | 60151 | 6.05 | 97.25 | 29.43 | 4.50 | 10573.70 | 10922.29 | 6303.28 |

### Entry delay 5 bars (mimics the observed API delivery delay), cost 7.5 bps per side

| strategy | total bps | per day bps | hit rate % | trades | mean trade bars | changes per 1k bars | exposure % | max DD bps | long gross bps | short gross bps | cost bps |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `model` | -6398.04 | -1066.34 | 25.62 | 98371 | 4.72 | 158.95 | 37.53 | 6413.37 | 1931.17 | 1978.24 | 10307.45 |
| `model_raw` | -20202.17 | -3367.03 | 21.58 | 238027 | 3.50 | 313.97 | 67.42 | 20202.17 | 2211.84 | 2526.27 | 24940.28 |
| `no_rd` | -14326.67 | -2387.78 | 16.90 | 133877 | 3.23 | 212.39 | 34.96 | 14326.67 | -186.98 | -110.33 | 14029.37 |
| `rule_based` | -6571.21 | -1095.20 | 20.74 | 61600 | 4.14 | 99.65 | 20.62 | 6571.21 | -60.30 | -57.16 | 6453.75 |
| `buy_and_hold` | -354.67 | -59.11 | 35.31 | 657 | 1881.75 | 1.06 | 100.00 | 987.50 | -276.74 | 0.00 | 77.93 |
| `flat` | 0.00 | 0.00 | n/a | 0 | n/a | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| `oracle_label` (ORACLE: uses the future, upper bound) | 7735.66 | 1289.28 | 55.72 | 60151 | 6.05 | 97.25 | 29.43 | 135.27 | 6860.78 | 7177.73 | 6302.84 |

### Cost sensitivity: total PnL (bps), entry delay 0 bars

| strategy | 0 bps | 2 bps | 5.5 bps | 7.5 bps | 15 bps |
|---|---|---|---|---|---|
| `model` | 6068.02 | 3319.61 | -1490.12 | -4238.54 | -14545.10 |
| `model_raw` | 6980.24 | 329.31 | -11309.83 | -17960.76 | -42901.77 |
| `no_rd` | 304.15 | -3436.75 | -9983.33 | -13724.24 | -27752.62 |
| `rule_based` | -703.60 | -2424.64 | -5436.45 | -7157.48 | -13611.37 |
| `buy_and_hold` | -276.74 | -297.52 | -333.89 | -354.67 | -432.60 |
| `flat` | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| `oracle_label` (ORACLE: uses the future, upper bound) | 21495.99 | 19815.12 | 16873.59 | 15192.71 | 8889.43 |

### PnL by UTC day (bps), entry delay 0 bars, cost 7.5 bps per side

| strategy | 2026-10-22 | 2026-10-23 | 2026-10-24 | 2026-10-25 | 2026-10-26 | 2026-10-27 |
|---|---|---|---|---|---|---|
| `model` | -687.37 | -855.97 | -594.06 | -794.76 | -652.49 | -653.90 |
| `model_raw` | -2848.26 | -3189.82 | -2589.29 | -3166.65 | -3114.95 | -3051.80 |
| `no_rd` | -2174.62 | -2393.28 | -2029.73 | -2428.47 | -2435.82 | -2262.32 |
| `rule_based` | -1056.02 | -1230.04 | -1067.54 | -1254.21 | -1196.48 | -1353.20 |
| `buy_and_hold` | -486.52 | -22.32 | -96.04 | -133.71 | 160.19 | 223.72 |
| `flat` | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| `oracle_label` (ORACLE: uses the future, upper bound) | 2324.54 | 2518.07 | 2374.27 | 2421.00 | 2978.31 | 2576.52 |

### Paired differences, cost 7.5 bps per side

Per-minute portfolio PnL differences. Primary CI: block bootstrap over calendar blocks of 60 minutes, all symbols of a block together (as in `reports/evaluation.md`), the sum rescaled to the observed minutes and shown per day. Secondary CI: block bootstrap over UTC days. 2000 resamples, alpha 0.05, seed 42.

| delay bars | pair | days | total diff bps | mean daily diff bps | CI, calendar blocks | CI, UTC-day blocks (secondary) |
|---|---|---|---|---|---|---|
| 0 | `model_vs_buy_and_hold` | 6 | -3883.87 | -647.31 | [-890.33, -400.68] | [-812.55, -454.89] (6 дневных блоков, интервал приблизительный) |
| 0 | `model_vs_flat` | 6 | -4238.54 | -706.42 | [-817.35, -585.60] | [-783.99, -639.29] (6 дневных блоков, интервал приблизительный) |
| 5 | `model_vs_buy_and_hold` | 6 | -6043.37 | -1007.23 | [-1246.20, -771.37] | [-1186.30, -788.58] (6 дневных блоков, интервал приблизительный) |
| 5 | `model_vs_flat` | 6 | -6398.04 | -1066.34 | [-1169.51, -959.19] | [-1170.85, -990.23] (6 дневных блоков, интервал приблизительный) |

![Portfolio equity (cumulative PnL, bps)](figures/paper-trading/equity_test.png)

![Total PnL against cost per side](figures/paper-trading/costs_test.png)

![PnL by UTC day](figures/paper-trading/days_test.png)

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
