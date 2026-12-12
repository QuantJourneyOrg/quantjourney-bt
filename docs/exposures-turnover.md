# Measure exposure, turnover and volume participation

Use these functions after a run to see how much the book held and how much it traded. Each function takes date × instrument frames: units (signed share quantities), prices and, for participation, volume. The functions do not read the engine state, so they work on the positions of any run.

```python
from backtester.portfolio.calc.exposures import (
    compute_short_long_exposure,
    compute_turnover,
    volume_participation,
)

units = strategy.portfolio_data.positions  # signed units per session
price = strategy.instruments_data.get_feature("adj_close")
volume = strategy.instruments_data.get_feature("volume")
nav = strategy.portfolio_data.net_asset_value

book = compute_short_long_exposure(price, units).div(nav, axis=0)  # Long >= 0, Short <= 0
traded = compute_turnover(units, list(units.columns), add_total=True, prices=price)
print(traded["Total"].sum() / nav.mean())  # traded value over the run, in average account values
rate = volume_participation(units.diff().abs(), volume)  # traded units / session volume
```

What each function returns:

- `compute_exposures(prices_adj_close, units)`: units × price for each instrument and session. It matches columns by label. It matches rows by position, not by date, so give two frames with the same index in the same order.
- `compute_short_long_exposure(prices_adj_close, units)`: two columns. A `NaN` price counts as no exposure (0), not as `NaN`. `Long` is the sum of units × price over positive positions. `Short` is the same sum over negative positions, so it is zero or negative.
- `compute_turnover(units, instruments, add_total=False, prices=None)`: with `prices`, the traded value per session, |Δunits| × price. Buys and sells both count. Without `prices`, a 0/1 flag that says only whether the position changed: any nonzero change gives 1.0, also a change of 10⁻¹¹ units. In both modes the first row has no previous row. With prices it is NaN, so an opening position on the first row is not counted. Without prices it is 1.0 for every column. A missing unit value affects its own row and the next row: NaN with prices, 1.0 without them. Prices are forward-filled. `instruments` selects columns only for MultiIndex columns; for flat columns it is ignored. `add_total` adds a `Total` column, the row sum with NaN skipped.
- `market_cap_participation(units, prices, market_cap, *, trade_value=100_000_000)`: `trade_value` × units × price / market cap. With `trade_value=1` it is the fraction of the company that the position holds. With the default it is that fraction × 10⁸, not a rate. A zero market cap gives NaN.
- `volume_participation(traded_units, volumes, *, trade_value=None)`: traded units divided by volume. Zero volume gives NaN, also when nothing traded. `trade_value` is accepted and ignored. Pass absolute traded units: a negative input gives a negative rate.

Requirements:

- Units, prices and volume on one calendar. `compute_exposures` multiplies by position, so check `price.index.equals(units.index)` first. In `compute_turnover`, a price index that does not match the units (for example another time zone) gives `NaN` traded values and a `Total` of 0.0.
- Numeric volume and market cap. A non-numeric volume gives `NaN` in `volume_participation`. A missing or zero market cap gives `NaN` in `market_cap_participation`.
- In weight mode with the default `weight_execution="fast"`, the engine stores units as the target value divided by `adj_close`. Use `adj_close` as the price: then units × price equals `portfolio_data.exposure_values`.
- Volume in the same share unit as the units. If the units come from adjusted prices and the volume does not, the participation is biased.
- A market cap frame of your own for `market_cap_participation`. The local data format has no market cap column.
- To count trades, use the traded value above a small threshold, not the 0/1 flag. Ledger units change by floating-point noise on sessions without a trade.

Turnover here is two-sided traded value. `PortfolioCalculations.compute_turnover` is a different number: half the sum of absolute weight changes. Weights also change when prices move, so that number includes drift.

## Sandbox results

[`example_weights_39_exposures_turnover.py`](../strategies/example_weights_39_exposures_turnover.py) runs a monthly long/short momentum book on 50 US large caps: long the 10 best and short the 10 worst stocks by 126-session momentum, $10 million, 5 basis points of trading cost. It trades on the session after each monthly choice. The book was invested on 2,346 sessions from 3 July 2017 to 30 October 2026. Units × price matched the engine's exposure values exactly. Each trading session reset both sides to 47.5% of the account value: a 5% target per stock, scaled by the default 5% cash buffer. Long exposure averaged 47.85% of the account value (34.58% to 58.19%), short exposure −47.92% (−61.82% to −35.84%), and net exposure −0.07% (−10.57% to +6.13%). The book traded on 112 sessions. The traded value was 7.78 times the average account value per year, and a median of 62.4% of the account value on a trading session. Without prices, `compute_turnover` flagged 29,614 stock-sessions as changed. Only 2,907 had a traded value above $1. The median trade was 0.047% of the session's volume and the 95th percentile 0.833%. The largest values came from stale AMCR rows before June 2019, with a volume of 40 to 540 shares. Fourteen AMCR trades fell on zero-volume sessions and got NaN.

The price file is a local Yahoo Finance snapshot of today's large caps, so it has survivorship bias. Its `close` equals its `adj_close` in every row, which is consistent with a dividend adjustment. Units are then counted in shares of adjusted prices. For a stock that pays dividends, the early unit counts are larger than the real share counts. If the volume is in real shares, the early participation is then too high.

The focused tests cover position values, label and position alignment, signed short exposure, traded value, the first row, forward-filled prices, the 0/1 flag and its noise, the MultiIndex filter, the `trade_value` scaling and the ignored `trade_value`. Run `python -m pytest -q tests/test_exposures.py`.

[Technical reference](../_docs/exposures-turnover.md)
