Tags: backtester, research-toolkit, crisis-analysis, risk
Created: 2026-12-05
Updated: 2026-12-30
ADRs: ADR-431 (related execution correctness constraints)
Repos: quantjourney-bt

# Crisis-period analysis: usage and design

The 0.20.0 source distribution includes this guide.
The module measures a strategy, and optionally a benchmark, inside named market crisis windows.
It lives in `backtester/portfolio/crisis_analysis.py` and reads its windows from a JSON period table.

## What it answers

An average over a full backtest hides the worst months. This module answers one question: what did the strategy do in each named crisis?
For each window it gives the compounded return, the volatility, the maximum drawdown, the Sharpe ratio, the worst and best day and, with a benchmark, the excess return and the beta.
Use it in a strategy review, next to the full-period metrics. Use it to compare a defensive rule with its benchmark in crashes and in rebounds.
Do not use it as a stress test: it shows only crises that are in your data. Do not use it as a significance test: it gives no p-value.

## Module boundaries

| Function, class or file | Responsibility |
|---|---|
| `compute_crisis_analysis` | Load the windows, measure each window, and return the per-window rows and the summary measures. |
| `load_crisis_periods` | Read the JSON period table and return the windows sorted by start date. |
| `CrisisPeriod` | One window: `name`, `start`, `end`, `category`. |
| `CrisisPeriodResult` | The measures of one window; `to_dict()` gives one `details` record. |
| `backtester/metrics/configs/crisis_periods.json` | The bundled period table, shipped as package data: 20 windows in `periods`, 6 in `regimes`. |
| W37 | Run an equal-weight basket and a 200-session trend filter, and print both through the bundled windows. |

The module returns numbers only. It draws no chart and does not log.

## Use it

```python
from backtester.portfolio.crisis_analysis import compute_crisis_analysis

crises = compute_crisis_analysis(
    strategy_returns,                     # daily simple returns, pd.Series
    benchmark_returns=benchmark_returns,  # optional, same index type
    config_path=None,                     # None: the bundled table; or a str or Path
    include_regimes=False,                # True: also the 6 regime windows
)
for row in crises["summary"]:
    print(row["Period"], row["Days"], row["Return"], row["Max DD"], row["Excess"])
```

A custom table uses the same layout as the bundled file:

```json
{"periods": {"My window": {"start": "2020-02-19", "end": "2020-03-23", "category": "market_crash"}}}
```

## How it works

1. `load_crisis_periods` reads the `periods` section, and the `regimes` section when `include_regimes=True`. Other keys are ignored. Each entry needs `start` and `end`. `category` is optional and defaults to `"other"`.
2. For each window, the dates are read as midnight. If the strategy index is timezone-aware, the dates are read in that timezone.
3. The window holds the strategy returns with dates from `start` to `end`, both included, after missing values are removed. A window with fewer than two returns is skipped.
4. The function computes the measures below. It compares the benchmark only when the two series have identical sessions after removal of missing values.
5. The summary measures use every window that was not skipped.

```text
R_W    = prod(1 + r_t, t in W) - 1                      compounded window return
vol_W  = std(r_t, ddof=1) * sqrt(252)                   annualized volatility
SR_W   = mean(r_t) / std(r_t, ddof=1) * sqrt(252)       Sharpe ratio, zero risk-free rate
                                                         (0.0 if std is exactly zero)
G_t    = prod(1 + r_u, u in W, u <= t)                  growth path inside the window
MDD_W  = min_t( G_t / max(G_u, u in W, u <= t) - 1 )    maximum drawdown
excess = R_W(strategy) - R_W(benchmark)                 difference, not a ratio
beta   = cov(r_S, r_B) / var(r_B)                       on common sessions, ddof=1
```

The return on the start date is the move from the previous close, so it is inside the window.
The growth path starts at the first close in the window, not at the close before it.

## Inputs and contracts

- `returns`: a `pd.Series` of daily simple returns as decimals, with a sorted `DatetimeIndex` at midnight.
- `benchmark_returns`: optional. It must have the same timezone type as `returns`: both naive or both timezone-aware.
- `config_path`: `None`, a `str` or a `Path`. The file is read as UTF-8 JSON.
- `include_regimes`: `False` by default.
- The function draws no random numbers and takes no seed.
- The annualization assumes 252 sessions a year.

Errors:

| Condition | Error |
|---|---|
| `config_path` does not exist | `FileNotFoundError` ("crisis period file not found: ...") |
| The file is not valid JSON | `json.JSONDecodeError` |
| An entry has no `start` or no `end` | `KeyError` |
| A date string cannot be parsed | a pandas `DateParseError` (a `ValueError`) |
| Strategy and benchmark have different timezone types | `TypeError` |
| The index is not a `DatetimeIndex` | `TypeError` |
| The index is unsorted and a window bound is not in it | `KeyError` |

## Outputs

`compute_crisis_analysis` returns a dictionary:

- `summary`: a list with one dict for each measured window. Keys: `Period`, `Dates` (`"start → end"`, the configured dates), `Days`, `Return`, `Vol (ann.)`, `Max DD`, `Sharpe`, `Worst Day`, `Benchmark`, `Excess`.
- `details`: a dict keyed by window name. Each record has `name`, `category`, `start`, `end`, `trading_days`, `strategy_return`, `strategy_vol`, `strategy_max_dd`, `strategy_sharpe`, `strategy_worst_day`, `strategy_best_day`, `benchmark_return`, `benchmark_vol`, `benchmark_max_dd`, `excess_return`, `beta_during`. The benchmark fields and the beta are `None` when they are not available.
- `overlapping_count`: the number of measured windows. `total_defined`: the number of windows in the table.
- `avg_crisis_return`: the mean window return. `worst_crisis` and `best_crisis`: the names of the windows with the lowest and highest return. `crisis_hit_rate`: the percentage of windows with a positive return.

Returns, volatility, drawdowns, worst and best days, and excess returns are decimals (0.01 is 1%). `crisis_hit_rate` is a percentage from 0 to 100. The Sharpe ratio and the beta have no unit.

## Limits and silent cases

- A window with fewer than two returns in the data is skipped without a warning. Only `overlapping_count` against `total_defined` shows it.
- A window that the data covers in part is measured on that part. Its row keeps the configured dates. Only `Days` shows that it is shorter.
- A loss on the first session of a window is in the return and the worst day, but not in the maximum drawdown.
- The zero-deviation test is exact. A constant series of nonzero returns can have a rounding-size deviation and then gives a very large Sharpe ratio.
- The beta is `None` when the benchmark deviation is zero or when fewer than three sessions are common. If the sessions differ, the benchmark fields, excess return and beta are `None`.
- The summary measures count every measured window once. In the bundled table, this includes `COVID Recovery` (category `recovery`) and overlapping windows: `COVID Crash` and `COVID Recovery` share 7 April 2020, and `Russia-Ukraine` is inside `2022 Rate Shock`.
- With no measured window, `avg_crisis_return` and `crisis_hit_rate` are `0.0`, and `worst_crisis` and `best_crisis` are `"N/A"`. A table without a `periods` section gives the same empty result.
- An `end` before `start` gives an empty window, which is skipped.
- Window names must be unique. If `periods` and `regimes` use the same name, `details` keeps only the later record, but `summary` and `overlapping_count` count both.
- A session time after midnight on the end date falls outside the window.
- The bundled window dates are definitions. Many follow US index moves, and a portfolio can reach its trough on another date.

## Implementation and runnable examples

- Source: [`backtester/portfolio/crisis_analysis.py`](../backtester/portfolio/crisis_analysis.py)
- Period table: [`backtester/metrics/configs/crisis_periods.json`](../backtester/metrics/configs/crisis_periods.json)
- Example: [W37](../strategies/example_weights_37_crisis_periods.py)
- Tests: [`tests/test_crisis_analysis.py`](../tests/test_crisis_analysis.py)
- Guide and real-data results: [`docs/crisis-analysis.md`](../docs/crisis-analysis.md), section "Sandbox results"

## Changelog

- 2026-12-30 — Confirm that the 0.20.0 source distribution includes this guide — ADR-431.

- 2026-12-12 — Require matching sessions for benchmark comparisons. — ADR-431.

- 2026-12-05 — Add the crisis-period analysis description — owner request; research toolkit addition, unreleased.

## Roadmap

- Add an option to measure the drawdown from the close before the window, so that a first-session loss counts. No delivery date is set.
- Report the first and last measured dates of each window next to the configured dates. No delivery date is set.
- List the skipped windows in the result, or warn about them. No delivery date is set.
- Let the summary measures filter by category, or leave out recovery and overlapping windows. No delivery date is set.
- Use a tolerance for a near-zero standard deviation in the Sharpe ratio and the beta. No delivery date is set.
- Let W37 print a clear message when the data covers no window. No delivery date is set.
