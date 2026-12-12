# Measure the liquidity of each holding

Use these functions to see how easily the stocks in a book trade. Each function takes daily series for one instrument and returns one number. Compute them per stock, then weight them by the holdings of a run.

```python
from backtester.portfolio.calc.liquidity import compute_liquidity_summary

feature = strategy.instruments_data.get_feature
close, high, low, volume = feature("close"), feature("high"), feature("low"), feature("volume")
returns = feature("adj_close").pct_change(fill_method=None)

summary = {
    symbol: compute_liquidity_summary(
        returns=returns[symbol],
        volume_proxy=close[symbol] * volume[symbol],  # dollar volume
        high=high[symbol],
        low=low[symbol],
        nav=close[symbol],  # divide the range by the close of the same stock
    )
    for symbol in close.columns
}
```

What each function returns:

- `amihud_illiquidity(returns, volume_proxy)`: the mean of |return| / `volume_proxy` over the dates of both series. Days with zero volume drop out of the mean. The function does not scale the result. The result is per unit of `volume_proxy`: pass dollar volume, close × volume, to get the absolute return per dollar traded, as in Amihud (2002). Multiply by 10¹² for basis points per $100 million.
- `average_daily_range(high, low, nav)`: the mean of (high − low) / `nav` over the dates of all three series. It divides by `nav`, whatever `nav` is. The result is a range ratio only when `nav` is on the scale of `high` and `low`: pass the close of the same stock. With an account value as `nav`, the number has no meaning. A missing input, or no date shared by `high` and `low`, gives `None`. No date shared with `nav` gives NaN. A zero `nav` drops out.
- `zero_return_days_ratio(returns)`: the share of non-missing returns that are exactly zero.
- `compute_liquidity_summary(*, returns, volume_proxy, high=None, low=None, nav=None)`: the three values in one dict, with the keys `amihud_illiquidity`, `avg_daily_range` and `zero_return_days`. `avg_daily_range` is `None` unless you pass `high`, `low` and `nav`.

Requirements:

- One instrument per call. The functions align the series by date and use an inner join.
- Dollar volume from the traded price, not from a dividend-adjusted price, if you have both. A dividend-adjusted close makes the early dollar volume too small and the Amihud value too large.
- A screen for stale data. A day with a few shares of volume can dominate the Amihud mean, and a flat placeholder price adds zero-return days. Amihud (2002) admits a stock-year only with data on more than 200 days.
- The functions use the whole window that you pass. They are descriptive numbers for a review, not point-in-time signals.

The module has no capacity estimate, such as days to liquidate a position at a share of volume.

## Sandbox results

[`example_weights_40_liquidity.py`](../strategies/example_weights_40_liquidity.py) measures the 50 US large caps from 31 October 2016 to 30 October 2026, and the monthly long/short momentum book of W39. The full-period Amihud value was 1.34 basis points per $100 million traded for AAPL, 1.73 for AMZN and 3.90 for GOOGL. The median stock had 64.53. ARES had 2,674.61, from thin trading in its early years in the file. AMCR had 517,855.55, because the file has 655 stale AMCR rows before June 2019: 481 with zero volume, and 174 with a median volume of 320 shares. The same rows gave AMCR the most zero-return days, 23.12%, and the smallest average daily range, 1.58%.

With a stock-year screen of more than 200 sessions with volume, the holdings-weighted Amihud value averaged 90.80 for the long book and 177.89 for the short book over 2017 to 2026. The equal-weight mean of the universe averaged 112.09 and its median 56.79. One stock-year explains nearly all of the gap between the two books: ARES in the 2017 short book. Without ARES, the 2017 short book has 82.03 instead of 947.88, and the ten-year short average becomes 91.31.

The price file is a local Yahoo Finance snapshot of today's large caps, so it has survivorship bias. Its `close` equals its `adj_close` in every row, which is consistent with a dividend adjustment. If the volume is in real shares, close × volume is then too small in the early years for a stock that pays dividends, and its early Amihud values are too large.

The focused tests cover hand-computed Amihud values, zero volume, the unit of the volume proxy, the range with a close or an account value as `nav`, alignment, `None` and NaN results, zero-return days and the summary dict. Run `python -m pytest -q tests/test_liquidity.py`.

[Technical reference](../_docs/liquidity.md)
