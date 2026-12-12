# Measure a strategy in historical crisis windows

Use this check to see what a strategy did in named market crises. Give it the daily returns of the strategy and, if you want a comparison, the daily returns of a benchmark. The function measures both inside each crisis window of a period table.

```python
from backtester.portfolio.crisis_analysis import compute_crisis_analysis

crises = compute_crisis_analysis(strategy_returns, benchmark_returns=benchmark_returns)
for row in crises["summary"]:
    print(row["Period"], row["Days"], row["Return"], row["Max DD"], row["Benchmark"])
print(crises["overlapping_count"], "of", crises["total_defined"], "windows have data")
```

The result is a dictionary. `summary` has one row for each window with data: dates, sessions, return, annualized volatility, maximum drawdown, Sharpe ratio, worst day, benchmark return and excess return. `details` has the full record of each window, which adds the best day, the benchmark volatility and drawdown, and the beta to the benchmark. The module returns numbers only. It draws no chart.

How it works:

- The period table is `backtester/metrics/configs/crisis_periods.json`. It ships with the package. Its `periods` section has 20 crisis windows from 2000 to 2025. Its `regimes` section has 6 broader market regimes; `include_regimes=True` adds them. Each entry has a `start` and an `end`; `category` is optional and defaults to `"other"`. Pass `config_path` to use your own table in the same format.
- A window holds every return with a date from `start` to `end`, both included, after missing values are removed. The return on the start date is the move from the previous close, so it is inside the window.
- Return is the compounded return over the window. Volatility is the sample standard deviation times the square root of 252. The Sharpe ratio is the mean divided by the sample standard deviation, times the square root of 252, with a zero risk-free rate. It is 0.0 when the standard deviation is exactly zero. The test is exact: a constant series of nonzero returns can have a rounding-size standard deviation (1.8e-18 for ten returns of 0.01) and then gives a Sharpe ratio near 1e17.
- Maximum drawdown comes from the growth path inside the window. The first peak is the close of the first session in the window, not the close before it. A loss on the first session is in the return and the worst day, but not in the drawdown.
- Compare both series on identical sessions. The field `excess_return` gives the strategy return minus the benchmark return. For `beta_during`, divide the covariance by the benchmark variance. Beta requires three or more sessions and positive benchmark variance.
- `avg_crisis_return` is the mean window return. `worst_crisis` and `best_crisis` are the windows with the lowest and highest return. `crisis_hit_rate` is the percentage of windows with a positive return. These summaries use every window with data. In the bundled table, this includes `COVID Recovery` (category `recovery`) and windows that overlap: `COVID Crash` and `COVID Recovery` share 7 April 2020, and `Russia-Ukraine` is inside `2022 Rate Shock`.

Coverage rules:

- A window with fewer than two returns in your data is dropped from `summary` and `details` without a warning. Compare `overlapping_count` with `total_defined` to see how many windows were dropped.
- A window that your data covers only in part is measured on the part that has data. Its row keeps the configured dates. Only `Days` shows that it is shorter.
- If the sessions differ after removal of missing values, the strategy result stays available. Benchmark fields, excess return and beta are `None`.
- A `config_path` that does not exist raises `FileNotFoundError`. A string path works as well as a `Path`.

Requirements:

- Daily simple returns as decimals, with a sorted `DatetimeIndex`. A timezone-aware index is accepted: the window dates are read in the timezone of the index. The strategy and the benchmark must both be timezone-aware or both naive.
- Dates at midnight. The end date is read as midnight, so a session time later on the end date falls outside the window.
- The annualization assumes 252 sessions a year. For a window of six or seven sessions, the annualized volatility and Sharpe ratio are very noisy.

The window dates are a choice. Many come from moves of US equity indices, and a portfolio can reach its trough on another date. Check the dates of each window that you report, and keep the period table with the results.

## Sandbox results

[`example_weights_37_crisis_periods.py`](../strategies/example_weights_37_crisis_periods.py) runs the equal-weight basket of 50 US large caps and a variant that holds each stock only while its adjusted close is above its 200-session average. Both use 5 basis points of trading cost and the default 5% cash buffer. The data has 2,514 sessions from 31 October 2016 to 30 October 2026. 11 of the 20 crisis windows have data; the 9 windows before November 2016 are dropped.

In the `COVID Crash` window (35 sessions), the basket returned −21.42% with a maximum drawdown of −34.65%. The trend variant returned −12.93% with a drawdown of −14.63%, and a beta of 0.21 to the basket. Its Sharpe ratio was lower, −4.01 against −1.79, because its volatility fell more than its loss. The trend variant had a smaller drawdown in all 11 windows. It lost less in 7 of the 8 windows in which the basket lost money. It gave up 20.92 percentage points in `COVID Recovery`.

With `include_regimes=True`, 14 of 26 windows have data. `QE Bull Market` is configured from 1 January 2013, but it is measured from 31 October 2016, on 830 sessions. Its row keeps the configured dates.

The focused tests cover the bundled table, hand-computed return, drawdown, Sharpe ratio, volatility, excess return and beta, a timezone-aware index, the first-session drawdown rule, a window partly outside the data, windows fully outside the data, the summary measures and a missing period file. Run `python -m pytest -q tests/test_crisis_analysis.py`.

[Technical reference](../_docs/crisis-analysis.md)
