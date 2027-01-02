Tags: backtester, strategy-book
Created: 2026-12-30
Updated: 2027-01-02
ADRs: ADR-431
Repos: quantjourney-bt

# Combine strategy accounts in one book

A sleeve is one strategy account within a larger portfolio. Supply one time series per sleeve.
The default input is net asset value (NAV). For fractional returns, set `series_kind="returns"`.
For mixed inputs, specify the type by sleeve. Do not infer the type from small values.

## Align the accounts

The book uses the common lifetime. It keeps the last value for accounting when a sleeve has no observation.
The book cannot trade that sleeve until it receives a new value. The next return covers the gap.
For return inputs, the book invests before the first return. Do not remove the first return.
For NAV inputs, the first value establishes the base. Explicit missing values in the source cause an error.
To permit short sleeves, set `allow_short=True`. Set `max_total_leverage` to the approved gross limit.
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

A fixed allocation applies before the first supplied return.
For dated weights, only an earlier instruction can earn the first return.
If the first instruction arrives at the first close, the opening balance stays in cash.
The new allocation applies to the next interval.

## Changelog

- 2027-01-02 — Protect frozen sleeves and the opening return — ADR-431.

- 2026-12-30 — Document strategy book in source version 0.20.0 — f80bf97.

## Roadmap

No further delivery date is set.
