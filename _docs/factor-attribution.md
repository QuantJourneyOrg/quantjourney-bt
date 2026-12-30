Tags: backtester, research-toolkit, factor-attribution, regression
Created: 2026-12-05
Updated: 2026-12-30
ADRs: ADR-431 (related execution correctness constraints)
Repos: quantjourney-bt

# Factor regression and factor contributions

The 0.20.0 source distribution includes this guide.
The factor attribution functions measure how strongly a return series moves with a set of factor return series.
They also split each period's return into an intercept, one contribution per factor and a residual.
The functions are in `backtester/portfolio/calc/attribution.py`.

## What it answers

A factor is a return series that represents one common source of return, for example the market or momentum.
A beta is the sensitivity of a return series to one factor. The alpha is the intercept: the average return that the factors do not explain.

Use these functions when you must know whether a strategy return is a known factor bet.
Use them to see in which periods a factor helped or hurt the strategy.

Do not use them as a significance test. The functions return point estimates only.
Do not use them for point-in-time betas. The betas use the whole sample, including dates after each period.

## Module boundaries

| Function | Responsibility |
|---|---|
| `compute_factor_exposures_ols(returns, factor_returns, *, add_intercept=True)` | Ordinary least squares (OLS) coefficients of each return column on the factors, over the shared dates. |
| `compute_factor_alpha(returns, factor_returns, *, add_intercept=True)` | The `alpha` column of the regression. |
| `compute_factor_attribution(factor_returns, factor_exposures)` | For each date and each exposure row, the sum of beta times factor return over the shared factor names. |
| `compute_performance_attribution(excess_returns)` | The input frame with a `Total` column, the row sum of the columns. |

The functions do not build factors, load factor data, align calendars or compute statistics of the fit.

## Use it

```python
import pandas as pd

from backtester.portfolio.calc.attribution import (
    compute_factor_attribution,
    compute_factor_exposures_ols,
    compute_performance_attribution,
)

# strategy_returns: T x N, factor_returns: T x K, same dates, no NaN.
coefs = compute_factor_exposures_ols(strategy_returns, factor_returns)
row = coefs.loc[["my_strategy"]]
parts = pd.DataFrame(index=factor_returns.index)
parts["alpha"] = row["alpha"].iloc[0]
for name in factor_returns.columns:  # one factor at a time gives one column per factor
    parts[name] = compute_factor_attribution(factor_returns[[name]], row).iloc[:, 0]
parts["residual"] = strategy_returns["my_strategy"] - parts.sum(axis=1)
parts = compute_performance_attribution(parts)
```

## How it works

1. `compute_factor_exposures_ols` keeps only the dates that are in both inputs (an inner join).
2. With `add_intercept=True`, it adds a constant column named `const` before the factor columns.
3. It solves the normal equations with a pseudo-inverse, for each return column separately.
4. It renames `const` to `alpha` in the result.
5. `compute_factor_attribution` multiplies the factor returns by the betas of the shared factor names and sums over the factors.
6. `compute_performance_attribution` adds the row sum of the columns as `Total`.

```text
model:         r_t = alpha + sum_k beta_k * f_k,t + e_t
solution:      b = pinv(X'X) X'y,   X = [1, F],   b = (alpha, beta_1, ..., beta_K)
contribution:  c_k,t = beta_k * f_k,t
residual:      e_t = r_t - alpha - sum_k c_k,t
```

With an intercept, the OLS residuals sum to zero. The sum of alpha, the factor contributions and the residuals over all periods then equals the sum of the returns.
The functions do not compute the residual. Compute it from the return, as in the example above.

## Inputs and contracts

- `returns` and `factor_returns` are DataFrames with a date index. The regression uses the intersection of the two indexes.
- Use the same index type in both inputs. Both indexes must be time-zone-naive, or both must be time-zone-aware.
- Use the same units for both inputs: decimal returns per period. The alpha has the same period as the input.
- For the classic meaning of alpha, use excess returns (returns above a cash rate) on both sides.
- `factor_exposures` in `compute_factor_attribution` has one row per return series and one column per factor. The output of `compute_factor_exposures_ols` is valid input.
- The functions take no seed. They are deterministic.

Errors:

- `compute_factor_exposures_ols` and `compute_factor_alpha` raise `ValueError` when the inputs share no more dates than there are regressors. The intercept counts as one regressor.
- They raise the pandas `TypeError` "Cannot join tz-naive with tz-aware DatetimeIndex" when one index has a time zone and the other has none.
- They raise `numpy.linalg.LinAlgError` ("SVD did not converge") when a factor value on a shared date is NaN.
- `compute_factor_attribution` raises `ValueError` when no factor name is in both frames.

## Outputs

- `compute_factor_exposures_ols`: an N x (K + 1) DataFrame, indexed by the return columns. The columns are `alpha` (per period) and then the factor names. Without an intercept, the frame is N x K and has no `alpha` column. The betas are unitless.
- `compute_factor_alpha`: a Series of the per-period alpha, indexed by the return columns. With `add_intercept=False`, it is 0.0 for every column.
- `compute_factor_attribution`: a T x M DataFrame in return units, with the factor return dates as index and the exposure rows as columns.
- `compute_performance_attribution`: the input columns plus `Total`, in the units of the input.

## Limits and silent cases

- No standard errors, t-statistics, p-values, R-squared or HAC correction. (HAC: a covariance estimate that is robust to heteroskedasticity and autocorrelation.)
- A NaN return on a shared date makes all coefficients of that column NaN. The function does not raise an error.
- Collinear factors do not raise an error. The pseudo-inverse returns the minimum-norm split of the betas between them.
- Two time-zone-aware indexes with different time zones join on the same instants. Midnight dates in two different time zones share no instants, and the function then raises `ValueError`.
- `compute_factor_attribution` ignores columns that are not factor names, for example `alpha`. Its result holds no intercept and no residual.
- `compute_factor_attribution` does not align dates with the betas. The betas are constant over all dates.
- `compute_performance_attribution` skips NaN cells. A row with only NaN cells gets a `Total` of 0.0. It does not compound and does not check that the parts add up to a return.
- The alpha is not annualized. Multiply a daily alpha by 252 for a simple annual figure.

## Implementation and runnable examples

- [`attribution.py`](../backtester/portfolio/calc/attribution.py): the four functions.
- [W38 example](../strategies/example_weights_38_factor_attribution.py): a momentum strategy regressed on three factors built from the same stocks, with an equal-weight basket as a control.
- [Tests](../tests/test_attribution.py): known betas and alpha, a regression computed by hand, collinear factors, NaN inputs, too few shared dates and the reconciliation of the parts.
- [Guide](../docs/factor-attribution.md): usage and the real-data results in the section "Sandbox results".

## Changelog

- 2026-12-30 — Confirm that the 0.20.0 source distribution includes this guide — ADR-431.

- 2026-12-05 — Add the factor attribution description — owner request; research toolkit addition, unreleased.

## Roadmap

- Report standard errors, t-statistics and R-squared, with an optional HAC (Newey–West) covariance. No delivery date is set.
- Estimate rolling or point-in-time betas. No delivery date is set.
- Validate NaN inputs and warn about collinear factors before the regression. No delivery date is set.
- Accept a risk-free rate series to regress excess returns. No delivery date is set.
- Load published factor data, for example daily Fama/French factors, in the local data format. No delivery date is set.
