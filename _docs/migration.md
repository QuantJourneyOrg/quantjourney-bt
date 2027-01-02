Tags: migration, risk, performance, execution
Created: 2027-01-02
Updated: 2027-01-02
ADRs: ADR-431
Repos: quantjourney-bt

# Migrate from 0.21.0

## Audit checklist

Use the same price snapshot, cost settings and strategy parameters for each comparison.
The [regression tests](../tests/unit/test_engine_audit.py) cover the cases below.
A passing test checks the specified case. It does not certify the full strategy catalogue.

| Audit item | Changed behavior | Guide |
|---|---|---|
| A1 | Keep unavailable allocations in cash. Record violations for targets, actual positions and frozen positions. | [Rebalancing](rebalancing.md) |
| A2 | Keep the opening return. Freeze a sleeve at its last value until the next observation. | [Strategy book](strategy-book.md) |
| A3, A7–A9 | Apply the current gross target. Keep the two position budgets separate. Report missing estimates. | [Risk controls](risk-management.md) |
| A4 | Reject invalid block lengths. Warn when the block exceeds one third of the sample. | [Bootstrap](monte-carlo-bootstrap.md) |
| A5 | Count distinct return paths before the selection tests. | [Multiple testing](multiple-testing.md) |
| A6 | Apply the final tier to excess quantity. Set minimum fees explicitly. | [Fees](transaction-costs.md) |
| A10 | Check time bases, sample size, benchmark coverage and missing values. | [Metrics](performance-metrics.md), [crises](crisis-analysis.md), [capacity](market-impact.md) |
| A11 | Install pandas 2.2 or later. Check the lower bound separately. | [Package requirements](../pyproject.toml) |
| B1 | Reduce the other exit after a partial fill. Protect opening fills during the same bar. | [Orders](order-execution.md) |
| B2 | Validate order terms, reserve margin, check maintenance and combine impact across fills. | [Contracts](contract-specifications.md), [financing](financing.md), [impact](market-impact.md) |
| B3 | Reject incorrect trial dates. Measure warm starts again. Separate reserved data from research. | [Walk-forward checks](walk-forward-validation.md), [observations](observations.md), [reports](research-report.md) |
| B4 | Withhold combined statistics for independent refits. Check failed draws and the calendar frequency. | [Permutation tests](permutation-test.md), [combinatorial validation](combinatorial-validation.md) |
| C1 | Apply events and financing in the order accounts. Include unpaid claims in account value. | [Equity events](corporate-actions.md), [financing](financing.md) |
| C2 | Declare the price basis. Check stale position values and rejected executions separately. | [Prices](local-csv.md), [valuation](data-validation.md), [reports](research-report.md) |
| C3 | Set costs, margin and leverage. Retain the final account after insolvency. Settle futures in cash. | [Fees](transaction-costs.md), [accounting](portfolio-accounting.md), [contracts](contract-specifications.md) |
| C4 | The complete manifest and checks of historical membership remain open for 0.23.0. | [Research evidence](research-audit.md) |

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

## Check the 0.22.0 source update

1. Read the [order rules](order-execution.md) and [contract checks](contract-specifications.md).
   Check duplicate identifiers, partial exits, expiry and the margin reserve.
2. Check [financing](financing.md), [transaction costs](transaction-costs.md) and [market impact](market-impact.md).
   A gap at the open can start liquidation before the close.
3. Check [observation dates](observations.md) before you load a capitalization file.
4. Save the exchange sessions for [walk-forward validation](walk-forward-validation.md).
   Record the frequency for [combinatorial validation](combinatorial-validation.md).
5. Check every null draw in the [permutation test](permutation-test.md).
6. Set `max_drawdown_floor` in the range from -1 to 0.
   Use [research reports](research-report.md) to reserve and then read a holdout once.
7. Keep this release local until the catalogue and December study comparisons pass.

## Connect the account in phase C

In 0.22.0, `Backtester` accepts `equity_events`, `financing`, `price_basis` and `cash_buffer`.
Use the [local file contract](local-csv.md) for raw equity prices.
Compare the settings for [corporate actions](corporate-actions.md) and [financing](financing.md) with the source data.
Reconcile [cash and claims](portfolio-accounting.md) on each ex-date and each payment date.
A split precedes the dividend. Delisting proceeds settle after the dividend entitlement.

### Update indicator names and execution settings

- Use `SMA_50_adj_close` for an average calculated from `adj_close`.
  A legacy `get_feature("SMA_50_close")` lookup issues a deprecation warning if it needs the alias.
  Use the actual column name when you access the parameters table directly.
- Declare `price_basis` as `raw`, `split_adjusted` or `total_return`.
  Use an order account for raw prices. Fast weights use adjusted units.
- Use [cost settings](transaction-costs.md) to reproduce an earlier zero-fee order account.
- Check the [margin cap](order-execution.md), [target scale](rebalancing.md) and [futures cash balance](contract-specifications.md).
- For a fast account with shorts or leverage, use `allow_leverage=True` only when free financing is acceptable.
- Check [pending liquidation](financing.md) after a reverse split. A residual can remain below the contract minimum.

## Local comparison and limits

The reference is commit `0442b36`. Each of the three full research reports uses 5,030 returns.
The eight instruments have 5,031 price dates from 2007-01-03 through 2026-12-31.
The input file has SHA-256 `fe4d3d92bbd32b80b915e95f9e0e51261ecb3a32b3e3dfe8d4cf79b3e1eed480`.
The runs did not reserve a holdout. They cannot establish performance on unseen data.

| Strategy | Annual growth change from 0.21.0 to 0.21.1, basis points | Headline change from phase A to phase B |
|---|---:|---|
| W02 | +0.00954 | None |
| W05 | +0.01111 | None |
| W19 | +0.01008 | None |

One basis point is 0.01 percentage point. The annual growth change follows the calendar convention.
Total return, volatility, Sharpe ratio and maximum drawdown stayed the same.
The phase C runs also reproduced all three phase B account histories.
Each comparison used the hash of the complete daily account values.
The phase B comparisons use the performance section only.
Check the other sections separately. The capacity checks and the random allocations changed.

## Check price gaps before you rank accounts

1. Supply each exchange calendar in `expected_sessions`.
2. Check the peak exposure across all sessions. The default limit is zero.
3. Inspect the missing execution prices separately. A missed order can occur before a position exists.
4. Keep unverified results for diagnosis only. See [valuation rules](data-validation.md).

## Local checks on 2 January 2027

| Version | Test stage | Passed | Warnings |
|---|---|---:|---:|
| 0.21.1 | A | 672 | 17 |
| 0.22.0 | B | 717 | 19 |
| 0.22.0 | C, including the valuation checks | 768 | 23 |

These counts describe the public source checkout. The stages use the project environment.
The release checks also use a separate Python 3.11 environment with the minimum dependency versions.
The package checks passed for the wheel and source distribution of each local candidate.
These results do not cover the private engine or the website.

## Remaining checks before release

- The 0.23.0 work includes a continuous account across refits, membership history and the run manifest.
- Phase D requires invariant tests, a clean installation with minimum versions and catalogue comparisons.
- Repeat the 18 December studies on their original data. Explain each headline change above one basis point.
- Check the shared private engine and the website after the public engine checks.

## Reference checks for 0.21.1

The comparison used the 0.21.0 account paths from commit `0442b36`.
It used the same saved inputs for each pair. The dates differ between strategies.
Of 200 entries, 188 had comparable accounts. Twelve lacked input data.
Only W12 changed by more than one basis point. Its total return changed from 285.12 percent to 188.86 percent.
The first difference occurred on 4 April 2000. Partial rebalancing stopped transferring unused weights to other positions.
The 18 December study accounts matched on every date. These checks do not repeat every parameter search.

## Reference checks for 0.22.0

The comparison uses unchanged inputs from 0.21.0. There are 103 comparable accounts.
The 12 original data gaps remain. Another 64 configurations lack contract definitions.
The remaining 21 require a financing or leverage decision.

With explicit contract terms and leverage permission where necessary, 65 more accounts matched the reference on every date.
Of these, 35 allowed free financing. These results do not estimate the cost of borrowing.
Fourteen configurations still lacked contract terms. The local equity reader rejected six spot cryptocurrency configurations.
The two checks covered 168 of 200 accounts. These counts exclude the original 12 data gaps.

- W12 retains the change from 0.21.1.
- O12, O13 and O15 use protection during the opening bar. Removing the margin cap did not change those paths.
- O16 and O17 recovered the reference paths when the replay used the previous margin setting and a fixed submission order.

The 18 December study account histories matched. Keep the limits of each comparison with the result.

## Changelog

- 2027-01-02 — Add the valuation limits, insolvency checks and phase C comparisons — ADR-431.

- 2027-01-02 — Map audit items to guides and record the three local comparisons — ADR-431.

- 2027-01-02 — Add the checklist for the 0.22.0 candidate — ADR-431.

- 2027-01-02 — Document the local 0.21.1 candidate and its comparison rules — ADR-431.

## Roadmap

The release date depends on validation of the catalogue and the December studies.
