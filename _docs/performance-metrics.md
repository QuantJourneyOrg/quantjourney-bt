Tags: backtester, performance-metrics
Created: 2026-12-30
Updated: 2026-12-30
ADRs: ADR-431
Repos: quantjourney-bt

# Check performance ratios and turnover

Use the same calendar, return basis and periods per year for the strategy and benchmark.
Net asset value (NAV) is the marked account value. A return between adjacent observations equals ending NAV divided by starting NAV minus one.
This calculation assumes no external cash flow.

## Interpret the denominator

- Annualized Sharpe = square root of N × (mean periodic return − annual risk-free rate / N) / sample standard deviation.
  N is the number of periods per year. Use the actual report frequency.
- Drawdown = current wealth divided by its running peak minus one. Record the peak, trough and recovery dates.
- Recovery factor uses net profit divided by the largest monetary peak-to-trough loss on a unit-funded path.
  An account with no loss has no defined recovery factor.
- Calmar compares annual compound growth with absolute maximum percentage drawdown. It uses a different denominator from recovery factor.

## Check a constant return series

Run from the repository root with the development dependencies installed. The inputs are illustrative.

```python
import pandas as pd
from backtester.portfolio.calc.risk import sharpe_ratio

flat = pd.DataFrame({"cash": [0, 0, 0, 0]})
for rate in (0.0, 0.02):
    assert pd.isna(sharpe_ratio(flat, risk_free_rate=rate)["cash"])
```

A flat path has no measurable volatility. Preserve the missing score in comparisons.
A cash yield changes wealth. A risk-free rate changes the hurdle for excess returns.

## Measure trading

Use `compute_advanced_turnover` for half the daily gross traded value divided by pre-trade equity.
If `pre_trade_nav` is absent, the denominator uses `net_asset_value`. Check this field before comparing runs.
The method prefers implied trades when available. Without either source, the result is unavailable.
`compute_half_weight_change` also captures passive drift. The deprecated `compute_turnover` refers to this second measure.
A price move can change weights without any trade. See [exposure and turnover](exposures-turnover.md).

[Implementation](../backtester/portfolio/portf_calc.py) · [Related checks](../tests/test_performance_refactors.py)

## Changelog

- 2026-12-30 — Document performance metrics in source version 0.20.0 — f80bf97.

## Roadmap

No further delivery date is set.
