# Test the mean return above a benchmark

Use daily net strategy returns and benchmark returns on the same currency and price basis. This test estimates the arithmetic mean daily difference. The null hypothesis is that its population mean equals zero.

```python
from backtester.walkforward.statistics.aggregation import paired_active_return_test

nav = strategy.portfolio_data.net_asset_value
net = nav.div(nav.shift(1, fill_value=strategy.initial_capital)).sub(1)
test = paired_active_return_test(net, matched["benchmark_return"], seed=2026)
print(test)
```

The function draws wrapping blocks of consecutive paired differences. Within each draw, both return streams use the same dates. It centers the differences for the two-sided p-value and calculates a basic bootstrap interval. This is a single prespecified comparison. Parameter searches require separate treatment for selection.

Set `mean_block` to test sensitivity to dependence length. The default is the rounded square root of the number of sessions. Set `draws`, `seed`, and `confidence` explicitly when comparing experiments. Use at least 20 paired sessions. The function reports trimmed endpoints and rejects internal alignment gaps or nonfinite values.

## Sandbox results

The [matched-benchmark replay](exposure-benchmark.md) supplied 253 paired sessions. No dates were dropped. Mean active return was 0.034 basis points per day. The 95% interval was −1.948 to +1.551 basis points per day. The two-sided p-value was 0.9685 from 1,999 draws with expected block length 16 and seed 2026. These data offer little evidence of a positive mean difference.

Identical return streams gave a zero-width interval at zero and a p-value of one. Run `python -m pytest -q tests/test_paired_inference.py` to reproduce the focused checks.
