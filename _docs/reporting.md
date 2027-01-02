Tags: backtester, reporting
Created: 2026-12-30
Updated: 2027-01-02
ADRs: ADR-431
Repos: quantjourney-bt

# Choose a report frequency and save evidence

The report cadence groups observations for display and measurement. It does not change order timing.
Choose daily, weekly, monthly or quarterly reporting. A lower frequency can hide an intraperiod loss.
Retain daily account values for reconciliation and drawdown checks.

## Compare monthly returns with daily observations

Run from the repository root with the development dependencies installed. The inputs are illustrative.

```python
import pandas as pd
from backtester.reporting_frequency import resolve_reporting_frequency, resample_return_series

bars = pd.read_csv("tests/fixtures/observations/prices_two_years.csv", parse_dates=["date"])
price = bars.loc[bars.symbol == "AAPL"].set_index("date").close
daily = price.pct_change(fill_method=None).dropna()
config = resolve_reporting_frequency("monthly", index=daily.index)
monthly = resample_return_series(daily, config)
assert config.periods_per_year == 12
assert abs((1 + monthly).prod() - (1 + daily).prod()) < 1e-10
```

The fixture preserves compounded growth. The first and last months can be incomplete.
Check missing dates before resampling. The return helper drops missing observations.

## Select output

Use `save_text_reports`, `save_portfolio_plots` and `save_instrument_plots` to select files.
The `show_portfolio_plots` and `show_instrument_plots` options control display. Use `theme_plots` for presentation.
Keep the same theme and benchmark for visual comparisons.

The [reporting mixin](../backtester/mixins/reporting.py) provides `save_blotter_csv(output_dir)`.
A blotter is the execution record. The method returns the path to `blotter_trades.csv` or None when no trades are available.
The public package does not generate a separate blotter plot pack.
Keep daily NAV, orders, fills, settings and input fingerprints with each run. A blotter alone cannot reconstruct market marks.
Check `QJ_NO_REPORTS` if files are missing. When active, this setting disables report saves.

[Implementation](../backtester/reporting_frequency.py) · [Related checks](../tests/test_portfolio_plots.py)

## Inspect a completed account

Save the return value from `await strategy.run_strategy()` before you start another run.
Use [the research report](research-report.md) for execution comparisons, selection tests and a JSON export.
This separate calculation also works when you turn off plots.

## Changelog

- 2027-01-02 — Inspect a completed account in 0.21.0 — ADR-431.

- 2026-12-30 — Document reporting in source version 0.20.0 — f80bf97.

## Roadmap

No further delivery date is set.
