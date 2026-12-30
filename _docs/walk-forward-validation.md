Tags: backtester, walk-forward-validation
Created: 2026-12-30
Updated: 2026-12-30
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

## Changelog

- 2026-12-30 — Document walk forward validation in source version 0.20.0 — f80bf97.

## Roadmap

No further delivery date is set.
