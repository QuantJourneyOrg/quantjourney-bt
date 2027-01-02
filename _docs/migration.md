Tags: migration, risk, performance, execution
Created: 2027-01-02
Updated: 2027-01-02
ADRs: ADR-431
Repos: quantjourney-bt

# Migrate from 0.21.0

## Check the 0.21.1 source update

Use pandas 2.2 or later for the month, quarter and year end frequency names.
Use NumPy 1.26 or later for the technical indicators. Use SciPy 1.11.1 or later.
The Python 3.11 check used pandas 2.2.0, NumPy 1.26.0, SciPy 1.11.1 and PyArrow 14.0.1.
PyArrow 27 requires NumPy 2. For the minimum NumPy version, use the tested Parquet combination.
Keep the original data, parameters and code revision for a comparison.

### Portfolio

A frozen instrument keeps its units. An unavailable target cannot increase another target.
The remaining budget stays in cash. A frozen position can still exceed its limit after a price change.
The book uses the next observed valuation for the full return across a gap.

For a return series, the opening allocation earns the first return.
For a value series, the first value establishes the base.
Set `allow_short=True` to permit short sleeves. Set `max_total_leverage` for the gross budget.
The default budget is one. The sum of signed weights cannot exceed one.

### Risk controls

Equal risk contribution weights use the current gross target each day.
If covariance fails, the model keeps the last proportions for the same active positions and signs.
With no compatible proportions, it uses the input proportions.
Check `risk_diagnostics` for dates and reasons in `risk_parity_fallback`.
A position limit redistributes exposure only to active names on the same side.
The diagnostics give the largest unmet long and short budgets.

After the initial window, inverse volatility excludes a name until its full return window is available.
The volatility target uses at least 20 returns or the full window if shorter.
During warm-up the scale is at most one. After warm-up, insufficient data cannot increase the previous scale.

### Statistics and fees

Use `trials_raw` for the number of submitted paths.
Use `trials_distinct` for the number of distinct daily return paths.
The selection test also removes duplicates within the equal blocks.
It requires ten distinct paths and 70 valid partitions for headline probability of backtest overfitting.
The expected bootstrap block must be positive and shorter than the sample.
A block longer than one third of the sample causes a warning.

The last commission tier applies to all remaining shares.
The minimum per order is zero for fixed basis points and 0.35 for tiered fees.
Set `min_per_order=1.0` to keep the previous configuration default.
A quarterly cost stress multiplies commissions, spread and impact.
The opening capacity uses average daily volume times participation times `expected_open_volume_fraction`.
The fraction defaults to one.

### Reports

Calendar growth requires 20 sessions. Use `session_annualized_return` for the session estimate.
The constant-path Sortino rule is a reporting policy. It suppresses the ratio for a constant return series.
Win rates omit the initial display zero and empty periods. A missing metric displays as `n/a`.
Crisis periods use the start date as the valuation base. Only later returns enter the calculation.
The default expected count uses weekdays. Exchange holidays can reduce measured coverage.
The default benchmark symbol remains `^GSPC`. An explicit name takes precedence over the symbol label.

## Reference checks

The comparison used the 0.21.0 account paths from commit `0442b36`.
It used the same saved inputs for each pair. The dates differ between strategies.
Of 200 entries, 188 had comparable accounts. Twelve lacked input data.
Only W12 changed by more than one basis point. Its total return changed from 285.12 percent to 188.86 percent.
The first difference occurred on 4 April 2000. Partial rebalancing stopped transferring unused weights to other positions.
The 18 December study accounts matched on every date. These checks do not repeat every parameter search.

## Changelog

- 2027-01-02 — Document the local 0.21.1 candidate and its comparison rules — ADR-431.

## Roadmap

The next source update covers order protection, trial dates and account settings.
