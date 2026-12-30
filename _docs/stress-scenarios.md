Tags: backtester, research-toolkit, stress-testing, scenarios
Created: 2026-12-05
Updated: 2026-12-30
ADRs: ADR-431 (related execution correctness constraints)
Repos: quantjourney-bt

# Historical stress windows and return shocks

The 0.20.0 source distribution includes this guide.
The scenario functions answer one question: what would a past market window or a chosen return shock do to a set of positions?
They compound the returns of each column over a date window, with or without a shock.
The functions are in `backtester/portfolio/calc/scenario.py`.

## What it answers

A stress scenario is a specific bad period or a specific shock that you apply to positions on purpose.
A historical scenario replays the returns of a past date window. A hypothetical scenario adds a shock that you choose to the returns.

Use these functions to replay past windows on the current holdings, and to compare that replay with the strategy's actual result in the same windows.
Use them to test the effect of a shock on chosen instruments, once or in every period.

Do not use them to estimate the probability of a loss. A scenario gives no probability.
Do not use them to model a reaction. The positions do not trade after a shock, and a shock to one column does not move the other columns.

## Module boundaries

| Function | Responsibility |
|---|---|
| `historical_scenario_analysis(returns, scenarios)` | The compounded return of each column over each named date window. |
| `stress_test(returns, shocks)` | The compounded return of each column after a constant shock is added to every period of the named columns. |
| `stress_test_vectorized(returns, scenarios, *, mode="additive")` | The same with a Series shock (constant in every period) or a DataFrame shock path (date by date), additive or multiplicative. |

The functions know nothing about portfolio weights. They do not choose windows, build shocks or combine columns into a portfolio.

## Use it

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
every_day = stress_test(month, {"-1% a day": {"AAPL": -0.01}})  # added to every row
one_day = pd.DataFrame({"AAPL": [-0.10]}, index=month.index[:1])  # one row, one date
once = stress_test_vectorized(month, {"-10% once": one_day}, mode="additive")
```

## How it works

1. `historical_scenario_analysis` slices `returns.loc[start:end]` for each window. Both ends are inclusive.
2. It compounds each column over the slice.
3. `stress_test` copies the returns, adds each shock to every row of its column, and compounds each column.
4. `stress_test_vectorized` aligns a Series shock to the columns, or a DataFrame shock to the dates and the columns. Missing entries get a zero shock.
5. In `"additive"` mode it adds the shock to the return. In any other mode it multiplies the growth factors.
6. It compounds each column of the shocked returns.

```text
window:         R_i = prod_{t=start..end} (1 + r_i,t) - 1
constant:       R_i = prod_t (1 + r_i,t + s_i) - 1
multiplicative: R_i = prod_t (1 + r_i,t)(1 + s_i) - 1 = (1 + s_i)^T prod_t (1 + r_i,t) - 1
shock path:     R_i = prod_t (1 + r_i,t + s_i,t) - 1, with s_i,t = 0 off the shock dates
```

A constant shock compounds over the whole window. In additive mode, a shock of -0.10 subtracts ten percentage points from each of the 22 daily returns. Use a dated one-row shock for one session.
For one shock on one day, pass a DataFrame with one row.

To get a portfolio result, combine the column results with your weights.
For a book that buys at the start of the window and then holds, with cash at zero return:

```text
R_book = sum_i w_i * R_i
```

## Inputs and contracts

- `returns` is a DataFrame of decimal returns per period, with one column per instrument or strategy and a date index.
- Sort the index first. `historical_scenario_analysis` uses label slicing. On an unsorted date index, pandas raises `KeyError` for date strings. For `Timestamp` labels that are in the index, it slices by position without a warning.
- `scenarios` in `historical_scenario_analysis` maps a name to a `(start, end)` pair of labels. Date strings work on a naive or a UTC index.
- `shocks` in `stress_test` maps a scenario name to a `{column: shock}` dictionary of floats.
- `scenarios` in `stress_test_vectorized` maps a name to a Series indexed by column, or to a DataFrame indexed by date with columns as instruments.
- A DataFrame shock must use dates that are in `returns.index`, with the same time-zone type. Build it from the index itself, for example `month.index[:1]`.
- The functions take no seed. They are deterministic.

Errors:

- `stress_test_vectorized` raises `TypeError` ("Shock must be a Series or DataFrame") for any other shock type.
- `historical_scenario_analysis` raises the pandas `KeyError` for date-string slicing on an unsorted date index.

## Outputs

- Each function returns an N x S DataFrame: one row per column of `returns` and one column per scenario name.
- Each value is a compounded decimal return over all rows of the window or of the input frame, `prod(1 + r) - 1`.
- An empty `shocks` or `scenarios` dictionary gives an empty DataFrame.

## Limits and silent cases

- A window with no rows gives 0.0, not NaN. This also applies when `start` is after `end`.
- pandas skips NaN when it compounds. A missing return counts as a zero return.
- A shocked column that is not in `returns` is ignored without a warning.
- A DataFrame shock date that is not in the index is dropped without a warning. A time-zone-naive date against a UTC index is such a date.
- A NaN shock in a Series or a DataFrame becomes a zero shock.
- A NaN shock in the `stress_test` dictionary makes every return of that column NaN. The column then compounds to 0.0.
- `mode` is not validated. A misspelled `"additive"` selects the multiplicative formula.
- The results are totals only. The functions do not return shocked return paths.
- Holdings do not react: no rebalancing, no stop, no margin call and no change in correlation.

## Implementation and runnable examples

- [`scenario.py`](../backtester/portfolio/calc/scenario.py): the three functions.
- [W41 example](../strategies/example_weights_41_stress_scenarios.py): past windows replayed on a momentum strategy's holdings, and a constant shock compared with a one-day shock.
- [Tests](../tests/test_scenario.py): inclusive windows, an empty window, a missing return, a constant shock compounded by hand, Series and DataFrame shocks in both modes, a shock date outside the index and an unknown `mode`.
- [Guide](../docs/stress-scenarios.md): usage and the real-data results in the section "Sandbox results".

## Changelog

- 2026-12-30 — Confirm that the 0.20.0 source distribution includes this guide — ADR-431.

- 2026-12-12 — Distinguish daily additive shocks from a one-day shock. — ADR-431.

- 2026-12-05 — Add the stress scenarios description — owner request; research toolkit addition, unreleased.

## Roadmap

- Validate `mode` and raise an error for an unknown value. No delivery date is set.
- Warn about an empty window, a shock date outside the index and an unknown shocked column. No delivery date is set.
- Make the treatment of missing returns and NaN shocks explicit. No delivery date is set.
- Add a helper that combines column results with portfolio weights. No delivery date is set.
- Return shocked return paths, not only totals. No delivery date is set.
- Propagate a shock to other instruments through a factor model. No delivery date is set.
