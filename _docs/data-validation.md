Tags: backtester, data-validation
Created: 2026-12-30
Updated: 2027-01-02
ADRs: ADR-431
Repos: quantjourney-bt

# Check the input calendar and price basis

Validate the [source file](local-csv.md#csv-format) before you transform it.
The internal price frame uses dates for rows and two column levels for instrument and field.
The schema checks date order, uniqueness, required field names and negative volume.
It accepts dates with or without a time zone. The raw equity event account requires midnight UTC.

## Validate a price frame

Run from the repository root with the development dependencies installed. The inputs are illustrative.

```python
import pandas as pd
from backtester.portfolio.schemas import validate_prices_frame

bars = pd.read_csv("tests/fixtures/observations/prices_two_years.csv")
bars["date"] = pd.to_datetime(bars.date, utc=True)
fields = ["open", "high", "low", "close", "adj_close", "volume"]
frame = bars.set_index(["date", "symbol"])[fields].unstack("symbol").swaplevel(axis=1)
validate_prices_frame(frame.sort_index().astype(float))
```

The fixture passes the structure check. Field names across the frame do not prove complete coverage for each symbol.

## Check economic meaning separately

1. Compare each symbol with its expected trading sessions. Distinguish a holiday, a missing quote and a delisting.
2. Check finite prices, the instrument price rules and the high and low bounds for each bar.
3. Identify which fields include splits or distributions. Use raw prices with the [event ledger](corporate-actions.md).
4. Check when each filing and membership revision became available. Never fill an earlier date with a future observation.
5. Record the source revision, cutoff, time zone and [file fingerprints](research-audit.md). Keep missing data visible.

A schema check cannot establish which securities existed on a historical date.
A missing open cannot supply evidence of an opening trade.

[Implementation](../backtester/portfolio/schemas.py) · [Related checks](../tests/test_multi_asset_data_contract.py)

## Valuation of held positions in 0.22.0

A mark is the price used to value a position. A missing close can leave an earlier mark in the account.
Supply `expected_sessions` as a mapping from each symbol to its ordered exchange sessions.
Use a complete session list for the run. Include each exchange separately.
A missing date between two listed sessions is a scheduled closure.
A date beyond the supplied range has unknown status. The engine cannot verify the calendar source.
If all symbols lack an expected session, the check uses the last recorded holdings and account value.
The check does not add a synthetic ledger entry.

Only a held position can contribute to `stale_mark_exposure`.
For each missing mark, the record includes the symbol, date, last observed date and age in account bars.
A missing mark without a calendar has status `unknown`. It blocks headline metrics.
An observed quote alone does not establish that the exchange was open.
An unchanged closing price alone does not prove a stale quote.

For each session with positive net asset value (NAV), add the absolute market values of affected positions.
Divide that sum by NAV. A short position increases this ratio.
Use contract exposure for futures because daily settlement can reduce their carrying value to zero.
Exclude scheduled closures and positions already removed by a delisting.
A later price recovers the change since the last mark. The gap does not prove a zero economic return.

Set `max_stale_exposure` to a finite nonnegative fraction. The default is zero.
The engine compares the maximum session ratio with the limit. Equality passes the test.
A higher limit cannot verify an unknown calendar.
For nonpositive NAV, the engine records insolvency and omits the ratio for that session.

Inspect `missing_execution_prices` separately. A pending order can lack an execution quote before the account holds any units.
An order without a necessary quote cannot execute on that bar.

## Changelog

- 2027-01-02 — Document valuation of held positions in the local candidate — ADR-431.

- 2026-12-30 — Document data validation in source version 0.20.0 — f80bf97.

## Roadmap

No further delivery date is set.
