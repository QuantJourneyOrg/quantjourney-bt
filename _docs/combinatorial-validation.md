Tags: backtester, combinatorial-validation
Created: 2026-12-30
Updated: 2027-01-02
ADRs: ADR-431
Repos: quantjourney-bt

# How stable is a selection rule across different training periods?

Since 0.18.0, `CPCVFoldScheme` supports combinatorial purged cross-validation (CPCV).
It tests a rule on several combinations of historical periods. With the default settings, each period appears in several tests.
With `test_groups=1`, each period appears once.
Use the spread of results to identify dependence on particular dates.

**These paths can train on dates later than the test period.**
Use chronological walk-forward results for a simulation that only trains on the past.
CPCV paths share observations. Do not count them as independent live portfolios.

## Choose the input

| Method | Input | Result |
|---|---|---|
| `generate_folds(dates, label_end=...)` | Increasing unique `DatetimeIndex`, no missing dates | Each split has `train`, `test` and zero-based `groups` |
| `select(returns, annual_rate=...)` | Complete daily net returns, one unique column name per fixed rule | A return series per reconstructed path |
| `evaluate(dates, fit_predict, label_end=...)` | A callback that fits a new model on each split | Same path format, with the callback's test returns |

Use decimal returns. Convert account values with `nav.pct_change(fill_method=None).iloc[1:]`.
Keep all candidate columns on the same calendar. Never fill gaps with zero.
The [selection report](multiple-testing.md#selection-diagnostics) already exports returns in `selection_returns.csv`.

## Read a split

The scheme divides N dates into G consecutive groups. The first N mod G groups each get one extra date.
It selects K groups for each test. There are C(G,K) splits and C(G−1,K−1) paths.
C denotes the number of unordered combinations. Each block's next test occurrence fills the next available path column.

For each test block, the engine removes training observations whose label intervals intersect the test interval.
A label interval starts at the observation and ends at its last outcome date.
Both endpoints count. The test interval ends at the latest label end in the block.
Without `label_end`, each label ends on its observation date.

The engine also removes `purge` rows before the block and `embargo` rows after its last observation.
These are row counts. The embargo starts after the block, even when a label spans more dates.
Use nonnegative integers and 0 < K < G. Each split needs training data after all exclusions.

## Inspect the default schedule

Run from the repository root with the development dependencies installed.
The [reconstruction test](../tests/unit/test_research_audit.py) uses 120 business dates. This example only examines dates.

```python
import pandas as pd
from backtester.walkforward.folds.cpcv import CPCVFoldScheme

dates = pd.bdate_range("2020", periods=120)
scheme = CPCVFoldScheme(groups=6, test_groups=2, purge=5, embargo=5)
folds = list(scheme.generate_folds(dates))
assert len(folds) == 15
assert folds[0].groups == (0, 1)
assert len(folds[0].test) == 40
assert len(folds[0].train) == 75
```

The first split tests the first 40 rows. Five more rows fall in the embargo. That leaves 75 training rows.
Each group occurs in five tests. The result has 120 rows and five columns.

## Compare fixed rules

Run this example on the bundled [price fixture](../tests/fixtures/observations/prices_two_years.csv).
It compares two illustrative lagged filters with zero trading costs. The prices are synthetic test inputs.

```python
import pandas as pd
from backtester.walkforward.folds.cpcv import CPCVFoldScheme

bars = pd.read_csv("tests/fixtures/observations/prices_two_years.csv", parse_dates=["date"])
price = bars.set_index("date").loc[lambda x: x.symbol == "AAPL", "close"]
daily = price.pct_change(fill_method=None)
returns = pd.DataFrame({
    str(n): daily * (price > price.rolling(n).mean()).shift(1).astype(float)
    for n in (5, 20)
}).iloc[20:]
paths = CPCVFoldScheme().select(returns, annual_rate=0.0)
assert paths.shape == (len(returns), 5)
print((1 + paths).prod() - 1)
```

Each split uses the highest training score, (mean daily return − annual_rate / 252) / sample standard deviation.
The engine rounds scores to 12 decimal places. It averages the daily test returns of tied winners.
A constant training series makes the score undefined and stops selection.
The printed values compound each path. The path joins do not simulate trades between winners.
With this fixture, all five totals round to 0.333973. The paths reuse observations.
Do not treat them as five independent experiments.

## Fit a model on each split

Use `evaluate` when labels span several sessions. Supply a Series of end dates indexed exactly like `dates`.
No label may end before its observation. The callback receives training and test dates.
Fit preprocessing and the model only on training rows. Return one finite Series with the exact ordered test index.
The engine checks the index and values. It cannot inspect which data the callback read.
Fixed return series cannot diagnose leakage during an earlier fit.

[Implementation](../backtester/walkforward/folds/cpcv.py) · [Regression cases](../tests/unit/test_research_audit.py)

## Calendar frequency in 0.22.0

Set `periods_per_year` in `CPCVFoldScheme.select` to the number of return periods in a year.
The value must be a positive integer. The default is 252.
The selector divides the annual risk-free rate by this value before it ranks the trials.

## Changelog

- 2027-01-02 — Document calendar frequency in the local candidate — ADR-431.

- 2026-12-30 — Document CPCV split selection and path reconstruction in 0.18.0 — ff3841f.

## Roadmap

No further delivery date is set.
