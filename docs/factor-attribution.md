# Explain a return with factor betas

Use this check when you want to know how much of a strategy's return a set of factors explains. Put the strategy's per-period returns in one table, the factor returns in another, with the same dates in both, and drop warm-up rows with missing values.

```python
import pandas as pd

from backtester.portfolio.calc.attribution import (
    compute_factor_attribution,
    compute_factor_exposures_ols,
    compute_performance_attribution,
)

# strategy_returns: T x N, factor_returns: T x K, same dates, no NaN.
coefs = compute_factor_exposures_ols(strategy_returns, factor_returns)
print(coefs)  # one row per return column: alpha (per period) and one beta per factor

row = coefs.loc[["my_strategy"]]
parts = pd.DataFrame(index=factor_returns.index)
parts["alpha"] = row["alpha"].iloc[0]
for name in factor_returns.columns:  # one factor at a time gives one column per factor
    parts[name] = compute_factor_attribution(factor_returns[[name]], row).iloc[:, 0]
parts["residual"] = strategy_returns["my_strategy"] - parts.sum(axis=1)
parts = compute_performance_attribution(parts)  # adds Total, the row sum
```

How it works:

- `compute_factor_exposures_ols` fits `r = alpha + sum_k beta_k f_k + e` for each return column by ordinary least squares over the whole sample. It uses only the dates in both inputs, and raises `ValueError` when they share no more dates than there are regressors (for example two time-zone-aware indexes with different times or zones). A time-zone-naive index against an aware one raises the pandas `TypeError` before this check. The solution is `pinv(X'X) X'y`.
- `alpha` is in the units of the input, per period. A daily input gives a daily alpha. Multiply by 252 for a simple annual figure.
- `compute_factor_alpha` returns the `alpha` column. Without an intercept it returns 0.0 for every column.
- `compute_factor_attribution` returns, for each date and each exposure row, the sum over the shared factor names of beta times factor return. It ignores `alpha` and other columns that are not factor names. Call it with one factor column at a time to get one column per factor.
- `compute_performance_attribution` appends `Total`, the plain row sum of the columns. It skips NaN cells and does not compound.

What the functions do not return:

- No standard errors, no t-statistics, no p-values and no R-squared. The estimates are point estimates only.
- No HAC (heteroskedasticity- and autocorrelation-robust) correction. Daily strategy returns are often autocorrelated and their volatility changes over time, so do not read a large alpha as significant without a separate test.
- No rolling or point-in-time betas. The betas are full-sample, in-sample estimates.

Requirements and behavior to know:

- All inputs must be finite. A NaN in a return column makes all coefficients of that column NaN. A NaN in a factor makes the SVD fail with `LinAlgError`.
- Collinear factors do not raise an error. The pseudo-inverse silently returns the minimum-norm split of the betas between them. Check the factor correlations first.
- Use excess returns (return above cash) for both sides if you want the classic interpretation of alpha. With raw returns, alpha also contains the cash rate times one minus the market beta.

## Sandbox results

[`example_weights_38_factor_attribution.py`](../strategies/example_weights_38_factor_attribution.py) regresses a 6-1 month momentum strategy (top 10 of 50 US large caps picked at month-end, equal weights reset every session, 5 basis points of trading cost) on three factors built from the same 50 stocks: an equal-weight market basket, a 12-1 month momentum long-short and a low-volatility long-short. Each factor uses signals known at the prior close. These are constructed, in-sample factors from this universe, not published factor data, and the returns are raw, not excess. The regression uses 2,240 sessions from 1 December 2017 to 30 October 2026.

The strategy had a daily alpha of -0.000022 (-0.56% a year as alpha x 252), a market beta of 0.905, a momentum beta of 0.383 and a low-volatility beta of -0.123. R-squared, computed in the example, was 0.875. Summed daily returns were 169.85 percentage points: market 135.76, momentum 23.11, low volatility 15.98, alpha -5.00 and residual 0.00. A control run of the equal-weight basket had a market beta of 0.950 (its invested fraction after the 5% cash buffer) and an R-squared of 1.000, which confirms that the factor returns and the engine's returns use the same dates. The control does not check the signal lag of the momentum and low-volatility factors; their rules use only prices up to the prior close by construction.

The focused tests cover known betas and alpha without noise, a four-point regression computed by hand, the alpha identity, the inner join on dates, collinear factors, NaN inputs, per-factor contributions and the reconciliation of alpha, factor parts and residual. Run `python -m pytest -q tests/test_attribution.py`.

[Technical reference](../_docs/factor-attribution.md)
