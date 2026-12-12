# Correct p-values for a family of strategies

Use this check when you test more than one strategy variant and report the best ones: a parameter grid, an optimizer study, or a list of rules. Put the daily returns of all variants in one table, with one column for each variant and the same dates in each row.

```python
from backtester.validation import romano_wolf_stepdown

active = variants.sub(benchmark, axis=0)  # T x K daily returns above a benchmark
table = romano_wolf_stepdown(active, statistic="sharpe", n_resamples=1999, seed=2026)
print(table[["rank", "statistic_annualized", "p_naive", "p_adjusted"]])
```

The function tests each variant against the null hypothesis that its statistic is zero or less. `p_naive` is the p-value of one variant tested alone. `p_adjusted` controls the familywise error rate: the probability of at least one false discovery in the family. The method is the stepdown procedure of Romano and Wolf (2005). It is less conservative than Bonferroni, because it resamples all variants together and keeps their correlation.

How it works:

- Each resample uses one stationary-bootstrap index sequence for all columns. This keeps the autocorrelation in each column and the correlation between columns.
- The statistic is the per-period Sharpe ratio (`"sharpe"`) or the mean (`"mean"`). The basic, non-studentized variant is used. For an active return, `"sharpe"` is the information ratio. Prefer it when variants have different volatility. With `"mean"`, the most volatile variant dominates the maximum.
- The stepdown starts with the best observed statistic. Each step compares a variant with the maximum of the centered bootstrap statistics over the variants that remain. Adjusted p-values never decrease down the ranking.
- With `"sharpe"`, a variant with zero variance gets `NaN` statistics and p-values, and a warning. With `"mean"`, it is tested like any other variant.

Requirements:

- At least two columns and 20 rows. All values must be finite. Align the variants to one calendar first.
- `n_resamples` of at least 100. The p-value resolution is about `1 / n_resamples`.
- An explicit integer `seed`. The function has no default seed and rejects `None`.
- `expected_block` sets the mean block length. The default is the rounded square root of the number of rows.

The test assumes that you count every variant that you tried. A variant that you dropped before the test still counts. The Deflated Sharpe ratio in `backtester.walkforward.statistics` corrects only the best Sharpe ratio of a search. Romano–Wolf gives an adjusted p-value for each variant.

## Sandbox results

[`example_weights_32_multiple_testing.py`](../strategies/example_weights_32_multiple_testing.py) tests 20 cross-sectional momentum variants against the equal-weight basket of the same 50 stocks. It uses 2,239 sessions from 4 December 2017 to 30 October 2026, 5 basis points of trading cost, 1,999 resamples and seed 2026. The best variant (63-session lookback, top 5 stocks) had an annualized mean active return of 7.63 percentage points and an information ratio of 0.42. Multiply the mean daily return difference by 252. To compare final wealth, compound the two series separately. Its single-test p-value was 0.107. Its adjusted p-value was 0.358. No variant had an adjusted p-value below 0.10. The median correlation between the active returns of two variants was 0.60.

The focused tests cover a pure-noise family, one real variant among noise, identical columns, a zero-variance column, determinism, monotonic adjusted p-values and input validation. Run `python -m pytest -q tests/test_multiple_testing.py`.

[Technical reference](../_docs/multiple-testing.md)
