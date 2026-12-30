Tags: backtester, strategy-book
Created: 2026-12-30
Updated: 2026-12-30
ADRs: ADR-431
Repos: quantjourney-bt

# Combine strategy accounts in one book

A sleeve is one strategy account within a larger portfolio. Supply one time series per sleeve.
The default input is net asset value (NAV). For fractional returns, set `series_kind="returns"`.
For mixed inputs, specify the type by sleeve. Do not infer the type from small values.

## Align the accounts

The book restricts dates to the common observable lifetime. Inside that interval, it carries an absent sleeve observation forward.
This produces a zero return for an absent date after the first common observation. Explicit missing values cause an error.
For return inputs, include a prior baseline date. The first value establishes the starting level and contributes no book return. Check calendars and data outages before you accept that assumption.
A target set at the close applies to the next period. Include costs at the correct level.
A sleeve can already include commissions. A book cost model prices transfers between sleeves.

## Reproduce the static allocation test

Run from the repository root with the development dependencies installed. The inputs are illustrative.

```python
import pandas as pd
from backtester.portfolio import StrategyBook

dates = pd.bdate_range("2024-01-02", periods=3)
book = StrategyBook(
    sleeves={"growth": pd.Series([100, 110, 121], index=dates),
             "stable": pd.Series([100, 100, 100], index=dates)},
    allocations={"growth": 0.5, "stable": 0.5},
    initial_capital=100_000,
).run()
assert book.nav.round(2).tolist() == [100000, 105000, 110250]
```

The regression fixture rebalances to equal weights each period. A ten percent gain in one half adds five percent to the book.
Inspect `target_allocations`, `actual_allocations`, `rebalance_flags`, `cash` and `costs` together.
The book combines series. It cannot infer offsetting orders in the same security from separate NAV histories.

[Implementation](../backtester/portfolio/book.py) · [Related checks](../tests/test_strategy_book.py)

## Changelog

- 2026-12-30 — Document strategy book in source version 0.20.0 — f80bf97.

## Roadmap

No further delivery date is set.
