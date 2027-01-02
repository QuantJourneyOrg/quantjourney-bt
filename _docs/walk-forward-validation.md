Tags: backtester, walk-forward-validation
Created: 2026-12-30
Updated: 2027-01-02
ADRs: ADR-431
Repos: quantjourney-bt

# Interpret chronological walk-forward results

Each fold pairs training dates with later test dates. The test dates form the out-of-sample (OOS) window.
Use the [configuration](../backtester/walkforward/config.py) to record the training length, test length, step, seed and optimizer.
The default rolling configuration trains on 24 months and tests on six. The default step equals the test length.

## Prevent leakage

1. Set the forecast horizon before the search. Exclude training labels that use test information.
2. Fit transforms and select parameters on training data only. Keep the candidate list and reasons for rejected trials.
3. Apply the winner to the test dates. Use identical dates and costs for the fixed comparator.
4. Inspect the first and last dates, missing folds and undefined scores before you join returns.

A rolling window moves its start forward. An expanding window adds observations to the training history.
The chronological factory accepts rolling, expanding and anchored schemes.
Use [CPCV](combinatorial-validation.md) separately for combinations of blocks. Some combinations train on later dates.

## Check the aggregation label

Run from the repository root with the development dependencies installed. The inputs are illustrative.

```python
import pandas as pd
from backtester.walkforward.statistics.aggregation import aggregate_oos_returns

bars = pd.read_csv("tests/fixtures/observations/prices_two_years.csv", parse_dates=["date"])
r = bars.loc[bars.symbol == "AAPL"].set_index("date").close.pct_change(fill_method=None).dropna()
joined, nav = aggregate_oos_returns([r.iloc[:20], r.iloc[15:30]])
assert joined.attrs["oos_aggregation"] == "synthetic_overlap_mean"
assert len(nav) == 30
```

The two slices share five dates. The engine averages returns on each shared date and compounds the result.
The warning is expected. Disjoint slices get the label `concatenated_windows`.
Neither method transfers open orders, lots or cash across independently simulated folds.
A continuous account requires one chronological simulation with parameter changes at the decision dates.
Compare costs at each boundary. Keep rolling rank stability separate from [symmetric selection tests](multiple-testing.md#selection-diagnostics).

[Implementation](../backtester/walkforward/statistics/aggregation.py) · [Related checks](../tests/test_walkforward_statistics.py)

## Trial and fold checks in 0.22.0

A trial must return one finite account value for each training session in time order.
The optimizer rejects any date outside that period. It also rejects duplicate or missing dates.
The fold runner supplies the reference calendar. A standalone optimizer uses weekdays unless you give `expected_sessions`.
The same date checks apply to the training and test periods of a refit.
An explicit local input supplies a copy of the rows in the trial window.
The factory receives a `local_data` frame, also for a CSV or Parquet file.
The optimizer limits a supplied benchmark series to the same dates.
The refit receives the training and test rows for its fold.
Keep each signal causal. A custom factory can still read other files or use later rows within the window.

A warm start supplies parameters. The optimizer measures their score again on the current training data.
Check `origin`, `state` and `reason` in each trial. The walk-forward objective maximizes Sharpe.
Failed test candidates receive the lowest rank. Equal failures share the same rank.
Use `walk_forward_top_k_rank_failure_rate`. The deprecated `pbo` property warns and returns `None`.
The expected maximum Sharpe has a floor of zero. The trial count must cover all finite scores.

A fold measures drawdown from the initial capital. Annual growth requires a dated base and 20 sessions.
The synthetic mean of overlapping periods has no headline score, confidence interval or selection probability.
Separate refits cannot prove that one account paid the cost of each switch.
The report withholds the combined headline for these refits. Keep the individual fold results.

## Continuous account and checkpoint checks in 0.23.0

A fold is one training period and its subsequent test period.
A combined score requires a single account across consecutive test periods.

The daily adapter uses long-only USD equities with fixed basis point costs.
It requires daily rebalancing, the same instruments, the same price basis and the same costs.
The last price of each fold must match the next starting price.
Each fold supplies actual targets. A series of account values alone is insufficient.
The adapter starts in cash. It carries the holdings through each parameter change.
It charges the change in positions and sells the remaining holdings at the last close.
Check `continuous_account` for costs, changes at fold boundaries and the closing cash balance.

Independent refits with overlaps, pending orders, financing or incompatible settings do not supply this proof.
Keep those fold results for diagnosis. Do not rank the strategy from an average of overlapping returns.
For a quarterly study, the final sale uses the last open. The instruction uses the preceding close.
For a monthly study, the final sale uses the last close.
The study keeps its original marked account for comparison. Check the separate `continuous_account` result for the final sale.
The monthly replay applies the position limits and uses the benchmark for the tracking error rule.

### Resume an interrupted calculation

Set `checkpoint_dir` before the first run. Use `resume=True` with the same inputs.
The engine stores completed folds in `wf_checkpoint.json`. Each saved row has a checksum.
The check includes the fold dates, account history, supplied trades, model settings and identifiable factory inputs.
A factory is the function that builds the strategy for a fold.
For a bound factory method, the check includes the object state and the class attributes that the method reads.
Use a function with explicit parameters if the object uses slots or contains values that the check cannot record.
A changed input or a damaged checkpoint stops the restart. Use a new directory for changed inputs.
A local checksum cannot certify an external service. Keep a fixed input snapshot for each study.
Set `step_months` to a positive integer. The grid limit applies before the engine builds the parameter combinations.

## Read the verdict

Check the composite out-of-sample Sharpe ratio before you compare folds.
If the ratio is missing, invalid or not finite, three measures have a yellow, unverified verdict.
These measures are the overfit ratio, efficiency and the change in Sharpe across folds.
A verified zero or negative ratio gives a red verdict for these measures.
Only a positive, finite ratio permits the usual thresholds.
The function reads `oos_sharpe` only if you omit `composite_sharpe`.
If you omit both keys, the verdict stays yellow.

## Changelog

- 2027-01-02 — Describe unavailable out-of-sample scores — ADR-431.

- 2027-01-02 — Document continuous account and checkpoint checks in the local candidate — ADR-431.

- 2027-01-02 — Document trial and fold checks in the local candidate — ADR-431.

- 2026-12-30 — Document walk forward validation in source version 0.20.0 — f80bf97.

## Roadmap

No further delivery date is set.
