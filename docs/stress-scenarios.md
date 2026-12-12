# Replay stress windows and shock returns

Use these functions when you want to know what a past market episode or a return shock would do to a set of positions. Each function works on a table of per-period returns with one column for each instrument or strategy and a date index. Each one returns the compounded return of every column, `prod(1 + r) - 1`, with one result column for each scenario.

```python
import pandas as pd

from backtester.portfolio.calc.scenario import (
    historical_scenario_analysis,
    stress_test,
    stress_test_vectorized,
)

windows = {"COVID-19 crash": ("2020-02-20", "2020-03-23")}
history = historical_scenario_analysis(returns, windows)  # columns x windows

month = returns.loc["2026-10-01":"2026-10-30"]
every_day = stress_test(month, {"-1% a day": {"AAPL": -0.01}})  # added to EVERY row
one_day = pd.DataFrame({"AAPL": [-0.10]}, index=month.index[:1])  # one row = one date
once = stress_test_vectorized(month, {"-10% once": one_day}, mode="additive")
```

How it works:

- `historical_scenario_analysis` slices `returns.loc[start:end]` for each named window. Both ends are inclusive. It compounds each column over the window.
- `stress_test` adds each shock to every row of its column, so the shock compounds over the whole window. A shock of -0.10 subtracts ten percentage points from each of the 22 daily returns. With zero original returns, the loss is about 90%.
- `stress_test_vectorized` with a Series shock (indexed by column) applies the shock in every row as well. `mode="additive"` gives `r + s` and equals `stress_test`. Any other `mode` gives `(1 + r)(1 + s) - 1`.
- `stress_test_vectorized` with a DataFrame shock applies a shock path. The frame is aligned to the returns by date and column. Missing dates and columns get a zero shock. A frame with one row shocks one date only.

The functions know nothing about portfolio weights. To stress a portfolio, either pass its own return column, or pass its holdings' returns and combine the column results with your weights. For a portfolio that buys at the start of the window and then holds, the portfolio return is the sum of each starting weight times that holding's compounded return.

Behavior to know:

- A window with no rows in the table returns 0.0, not NaN. Check the number of rows in each window.
- Sort the return index first. On an unsorted index, a date-string window raises `KeyError`, and `Timestamp` bounds slice by position without a warning.
- An empty `scenarios` or `shocks` dictionary gives an empty frame.
- pandas skips NaN when it compounds, so a missing return counts as a zero return. A `NaN` shock in the `stress_test` dictionary makes every return of that column `NaN`, so its result is 0.0. A `NaN` in a Series or DataFrame shock acts as a zero shock.
- A shocked column that is not in the table is ignored without a warning.
- A shock date that is not in the return index is dropped without a warning. A time-zone-naive date against a UTC index is such a date.
- `mode` is not validated: a misspelled `"additive"` selects the multiplicative formula.
- Positions do not react to a shock. There is no rebalancing, no stop and no change in correlation.

## Sandbox results

[`example_weights_41_stress_scenarios.py`](../strategies/example_weights_41_stress_scenarios.py) runs a 6-1 month momentum strategy (top 10 of 50 US large caps picked at month-end, equal weights reset every session) and takes its holdings at the close of 30 September 2026: ten stocks at 9.5% each, 95% invested. Bought and held from the start of each window, these holdings would have returned -26.19% in the Q4 2018 sell-off (59 sessions), -36.32% in the COVID-19 crash (23 sessions), -9.79% in the 2022 rate shock (195 sessions) and -18.91% in the 2025 tariff shock (34 sessions). The strategy itself, with the holdings it had at the time, returned -22.85%, -33.14%, -21.18% and -16.50%.

In October 2026 (22 sessions) the holdings returned +2.71% without a shock. A -10% one-day shock on 1 October, as a one-row DataFrame, gave -6.98% (additive) and -7.06% (multiplicative). The same -10% passed to `stress_test`, which adds it to every session, gave -85.34%.

The focused tests cover inclusive windows, an empty window, a missing return, the constant shock compounded over 21 rows, a Series and a DataFrame shock computed by hand in both modes, a shock date outside the index and an unknown `mode`. Run `python -m pytest -q tests/test_scenario.py`.

[Technical reference](../_docs/stress-scenarios.md)
