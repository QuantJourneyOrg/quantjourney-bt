Tags: backtester, data-validation
Created: 2026-12-30
Updated: 2026-12-30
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

## Changelog

- 2026-12-30 — Document data validation in source version 0.20.0 — f80bf97.

## Roadmap

No further delivery date is set.
