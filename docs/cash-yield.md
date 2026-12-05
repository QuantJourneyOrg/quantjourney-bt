# Interest on uninvested cash

Set `cash_yield_annual=0.0365` in your strategy constructor to model a flat 3.65% annual deposit rate. This example rate is a research assumption. Supply the rate you could earn during the period. The default is zero.

The engine credits the previous close's cash before the next session's fills. It uses actual calendar days divided by 365. A weekend earns three days of interest. Interest compounds when credited. Use this model for daily, fully funded, long-only equities. Unsupported books raise an error. The model excludes borrowing and stock lending. It leaves the Sharpe calculation's risk-free assumption separate.

```python
strategy = DailySMATrend(**settings, cash_yield_annual=0.0365)
await strategy.run_strategy()
print(strategy.portfolio_data.cash.tail())
print(strategy.portfolio_data.net_asset_value.tail())
```

Use your strategy class and existing constructor arguments in place of `DailySMATrend` and `settings`.

## Sandbox results

The weekend test started with $100,000 on Friday. Each of the three execution paths reported $100,030 on Monday and $100,040.003 on Tuesday. A fully invested portfolio earned zero cash interest. A partially invested portfolio kept its share quantity between rebalances.

A second check used 253 daily adjusted closes for AAPL and ABBV in 2020. Each name received 25% when its close exceeded its 20-session average. Starting capital was $100,000. Terminal values were $127,834.21 at zero interest and $131,223.15 at the example rate. These are scenario results for two selected stocks. The rate is hypothetical.

A separate AAPL replay used 253 sessions in 2020, an 80% target, a 10% drawdown limit, and a three-session pause after each position reduction. Across nine sessions without a rebalance, the share count stayed constant within rounding at annual rates of zero, 1e-9, and 3.65%. At a zero rate, the position held 542.319496 shares before and after the close on March 2. Earlier versions of the weights engine kept a fixed portfolio weight through the pause at a zero rate. This could change the implied number of shares.

Run the focused checks from the candidate checkout with `python -m pytest -q tests/test_cash_yield.py`.
