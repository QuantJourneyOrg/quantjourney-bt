Tags: backtester, research, validation, execution
Created: 2027-01-02
Updated: 2027-01-02
ADRs: ADR-431
Repos: quantjourney-bt

# Check a completed strategy run

Version 0.21.0 adds a research report to a completed daily account.
Use the report to inspect losses, compare portfolios and test changes to execution.
The report uses the account in memory. It does not download prices or make plots.

## Make the first report

Use an existing strategy in an asynchronous function.
Complete the report before you run that strategy object again.

```python
result = await strategy.run_strategy()
if result is None:
    raise RuntimeError("No account is available")
research_config = {"seed": 42, "permutations": 100, "lookback": 63}
report = await result.research(profile="full", config=research_config)
report.export_json("report.json")
print(report.data["performance"])
print(report.data["unavailable"])
```

The example fixes the random seed for repeatable comparisons.
The default seed is zero. The other two values are the defaults.
Changing the seed changes the random tests. Record it before you inspect results.
An existing call that ignores the return value still runs the strategy.
A data retrieval failure can return `None`. A later execution invalidates the first result.

## Check the account and benchmark

Use one positive account value per session, in time order. The annualization factor is 252.
The first value sets the starting balance. A series of N values gives N minus one returns.
Returns and drawdowns use fractions. A loss has a negative sign.
The Sharpe ratio uses daily excess returns and sample volatility.
Annual returns compound the available sessions. The first and last years can be partial.
Each drawdown has a peak, a low and a recovery date. A missing recovery has a null value.
Crisis analysis uses the existing crisis calendar and the available observations.

Supply `benchmark_returns` as a dated Series of returns to override the account benchmark.
Include all return dates. The risk comparison uses the ratio of prior strategy volatility to prior benchmark volatility.
Exposure cannot exceed one. Cash earns zero. The comparison excludes benchmark trading costs.
Check the start date because the volatility calculation needs a history.

## Compare execution and liquidity

Fast weight accounts require fixed basis-point costs and zero cash yield for the replay tests.
The engine first checks the original account against a replay with no changes.
A mismatch stops the report. The tests keep the original trade decisions.
They delay each decision by one, two or three sessions. Decisions after the last date do not execute.
Separate tests multiply the original cost rate by two, three and five. A zero rate stays zero.

For `next_open`, supply a second completed weight account that uses `weight_execution="orders"`.
Use identical signals, parameters, capital, instruments, prices and dates. Check the fill settings yourself.
The engine checks opening fills, matching targets, open prices and adjusted closes.
The order account can also differ because of rounding and fill rules.

Capacity shows the largest implied trade quantity divided by mean volume over the previous 20 sessions.
The half-volume test keeps trade quantities constant. It measures participation only.
It does not estimate fill prices or guarantee execution. Check the count of trades without volume coverage.

## Check portfolio construction

Compare equal weights, inverse volatility and a seeded random reassignment of instrument weights.
These portfolios use the original decision dates after the first active allocation. Inverse volatility needs prior returns.
The random comparison preserves each row of weights and changes the instrument assignment.
One assignment can equal the original allocation.
Risk contributions use the prior return window at each eligible rebalance.
Use the same lookback as the strategy to compare the risk shares with its targets.
See [risk parity](risk-management.md#verify-equal-risk-contributions).

## Test selection and reserve a period

Set `variants` to a dictionary of trial names and completed results. The engine reserves `control` for the original account.
Use separate strategy objects. Include unsuccessful parameter choices to reduce selection bias.
The checks compare sessions, starting capital, currency and adjusted prices.
The deflated Sharpe ratio adjusts for the supplied trials. The probability of backtest overfitting measures selection risk within that set.
These statistics cannot represent trials that you omit. Check duplicate paths and the validity fields.

Each walk-forward test ranks the preceding five calendar years by excess return per unit of volatility.
It excludes the last five sessions from the ranking. The next year uses the selected account path.
A short history can produce no test windows. The comparison excludes switching costs between paths.

Set `holdout_start` before model development. Selection and permutation tests use only earlier dates.
The report shows the reserved period separately. It cannot verify when you first inspected those dates.
Full-period performance and threshold checks still include the reserved period.
The Monte Carlo permutation test compares the weight and return relationship with randomized samples.
It uses gross returns without ledger costs. It cannot detect errors in the sources of the signals.

## Read the decision evidence

Use `thresholds` to set minimum values for `sharpe`, `cagr` and `max_drawdown`.
For example, a minimum drawdown of -0.20 permits a loss of up to 20 percent.
A missing measurement cannot pass. The report does not publish or approve a strategy.
Compare the SHA-256 fingerprints of account values and replay prices before you compare reports.
These fingerprints do not verify the author or the original data provider.

## Changes in 0.21.1

The report records risk diagnostics and limit violations.
Calendar growth requires 20 sessions.
Check the [migration guide](migration.md) before comparing versions.

## Changelog

- 2027-01-02 — Document the calculation and its limits — ADR-431.

- 2027-01-02 — Document the daily research report and its limits in 0.21.0 — ADR-431.

## Roadmap

No further delivery date is set.
