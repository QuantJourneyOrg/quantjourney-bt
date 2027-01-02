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
Both random tests require an explicit integer seed. Without it, the report lists them as unavailable.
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
The engine checks opening fills, matching targets, opening prices, closes and adjusted closes.
It checks the price basis, weight buffer, cash yield, financing and equity events.
A mismatch stops the comparison. Check `metadata.price_basis` and `metadata.cost_profile` before you compare separate reports.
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
The report identifies the start date. It cannot verify when you first inspected those dates.
The engine checks reserved account values at reveal. Invalid reserved values prevent the reveal.
The session index must be valid for the complete run.
All research measurements and threshold checks stop before the reserved period.
The Monte Carlo permutation test compares the weight and return relationship with randomized samples.
It uses gross returns without ledger costs. It cannot detect errors in the sources of the signals.

## Read the decision evidence

Use `thresholds` to set minimum values for `sharpe`, `cagr` and `max_drawdown_floor`.
For example, a minimum drawdown of -0.20 permits a loss of up to 20 percent.
A missing measurement cannot pass. The report does not publish or approve a strategy.
Compare the SHA-256 fingerprints of account values and replay prices before you compare reports.
These fingerprints do not verify the author or the original data provider.

## Changes in 0.21.1

The report records risk diagnostics and limit violations.
Calendar growth requires 20 sessions.
Check the [migration guide](migration.md) before comparing versions.

## Reserved period in 0.22.0

Set `holdout_start` in the first research call. The report uses only earlier sessions.
The limit applies to performance, benchmark, crises, stress, capacity, alternative portfolios and thresholds.
A missing benchmark session makes the comparison unavailable. The other results remain available.
An uncovered trade prevents a capacity pass. A peak that excludes such a trade is a partial measurement.
A random assignment test needs an explicit seed. The report stores the result of each assignment.

```python
report = await result.research(config={"holdout_start": cutoff, "seed": 42})
reserved = result.reveal_holdout()
```

The first report fixes the comparison. The reveal checks the account and returns only the reserved performance.
The last research valuation supplies the opening value for the reserved period.
The guard applies to this completed account in memory. It cannot certify independent use across separate runs.

## Valuation limits in 0.22.0

Read `metadata.max_stale_exposure` and `stale_mark_exposure` before you use `performance`.
A missing price in an earlier session can block the result even if the last close is available.
When the check fails, `performance` is null. Use `diagnostics.performance` only to investigate the run.
The status is `unverified`. A threshold check cannot pass on this result.
The full account keeps the positions, cash, position values and dates.
An insolvent account has a separate liquidation record. Its terminal loss remains in the ledger.
A loss in the reserved period appears only on disclosure.
For a weight account, check `initial_cash_sessions` and `units` before you compare executions.
The initial count ends on the first date with a position. It includes all sessions for a cash-only account.
The report checks [valuation](data-validation.md) separately for research and the reserved period.
The replay check requires complete prices. A report can omit this check when quotes are missing.

## Input evidence in 0.23.0

A completed run keeps a copy of the input manifest. The unrestricted report includes it in `metadata`.
A report with a reserved period omits the full-run manifest. Input changes after the cutoff must not change research evidence.
Check `membership` and the [valuation checks](data-validation.md) before comparing results.

## Study measurements in 0.23.0

The study summary requires at least 20 returns and a positive calendar interval for annual growth.
If either check fails, `cagr` is null and `reason` gives the cause.
A positive account value alone does not permit selection. The study also checks whether stale marks block the valuation.
Compare the original and liquidated accounts separately. See [walk-forward accounting](walk-forward-validation.md#continuous-account-and-checkpoint-checks-in-0230).

## Interpret position units and account settings in 0.23.1

Direct orders ignore the weight buffer. The engine warns about a nonzero request.
The manifest retains the request. The effective buffer and gross scaler are null.
For weight targets, the buffer scales gross exposure. It does not guarantee a cash balance.
Check `positions.attrs["units"]` for fast weights. Adjusted units use adjusted prices and can differ from actual share counts.
A chart with no benchmark name uses `Benchmark`.

## Run separate training and test accounts in 0.24.0

A holdout is a later period that you reserve for a test. Supply two local tables of daily prices.
Use the same symbols and the same price basis. Give each symbol unique, increasing dates at midnight UTC.
Use only `date`, `symbol`, `open`, `high`, `low`, `close`, `adj_close` and `volume`.

```python
from backtester.research.report import run_holdout
from strategies.example_weights_05_monthly_inverse_vol import MonthlyInverseVol

training = await run_holdout(
    MonthlyInverseVol, train_prices, test_prices,
    config={"seed": 42, "permutations": 100},
    execution_mode="weights", cash_buffer=0.05, indicators_config=[],
)
training.export_json("training.json")
test = training.reveal_holdout()
test.export_json("test.json")
```

The engine freezes the training report before it starts a second account. The test starts with fresh capital and its own warm-up.
The engine checks dates, dataset hashes, strategy code and account settings. It allows one reveal per study object.
The engine isolates both runs from ordinary report folders. It checks explicit settings before and after each run. It also checks the effective cash buffer in each weight account.
Training insolvency prevents a test run. Test insolvency remains visible on reveal.
The training export contains no test metrics. Keep the object until you reveal the test.
The function cannot verify external data access or previous parameter selection. Repeating the study can invalidate the holdout.
The older `holdout_start` option slices a completed account. Its independence remains `Not verified`.

## Changelog

- 2027-01-02 — Run separate training and test accounts (0.24.0) — ADR-431.

- 2027-01-02 — Interpret position units and account settings (0.23.1) — ADR-431.

- 2027-01-02 — Document study measurements in the local candidate — ADR-431.

- 2027-01-02 — Document input evidence in the local candidate — ADR-431.

- 2027-01-02 — Document valuation limits in the local candidate — ADR-431.

- 2027-01-02 — Document reserved period in the local candidate — ADR-431.

- 2027-01-02 — Document the calculation and its limits — ADR-431.

- 2027-01-02 — Document the daily research report and its limits in 0.21.0 — ADR-431.

## Roadmap

No further delivery date is set.
