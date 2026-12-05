# Attribute net equity returns

Choose a fixed reference allocation before the evaluation period. Supply one market return per session and a market beta for every held instrument. Beta measures the sensitivity of an instrument's excess return to the market's excess return. Use betas estimated only with data available before each session.

```python
# history includes the estimation period before the first portfolio session.
asset = history.pct_change(fill_method=None)
market = asset.mean(axis=1)  # Example daily equal-weight research universe.
cash = history.index.to_series().diff().dt.days.mul(0.0365 / 365)
premium = market - cash
betas = asset.sub(cash, axis=0).rolling(60).cov(premium)
betas = betas.div(premium.rolling(60).var(), axis=0).shift(1)

nav = strategy.portfolio_data.net_asset_value
symbols = strategy.portfolio_data.exposure_weights.columns
parts = strategy.alpha_decomposition(
    market.loc[nav.index], betas.loc[nav.index, symbols], reference_exposure=0.5
)
growth_at_open = nav.shift(1, fill_value=strategy.initial_capital) / strategy.initial_capital
print(100 * parts.mul(growth_at_open, axis=0).sum())
```

All daily components use arithmetic returns on opening portfolio value. The cash column gives the return on a fully cash-funded reference. Market and timing use the market return above that cash rate. Market uses the fixed reference allocation. Timing measures the effect of changes in aggregate equity allocation relative to it.

For selection, hold the actual names at equal weights within the invested amount. Split their excess contribution into market-beta tilt and instrument-specific return. Sizing measures the effect of moving from equal weights to the actual position sizes. It uses the same split. Trading costs enter with a negative sign. The residual records unexplained return, including intraday fill timing when applicable.

These are descriptive comparisons. Changing the market, beta model, or reference changes the attribution. A timing contribution alone gives no statistical evidence of timing skill. Inspect the residual before interpreting any component.

## Sandbox results

The [2020 replay](cash-yield.md) used 60 prior sessions for betas, the equal-weight AAPL/ABBV proxy, and 50% fixed reference exposure. Contributions below use opening portfolio value to express each day's profit relative to initial capital.

| Contribution | Percentage points |
|---|---:|
| Cash reference | +4.144 |
| Fixed market exposure | +27.280 |
| Timing | −0.323 |
| Selection from beta tilt | −0.606 |
| Selection specific to the instruments | +0.849 |
| Sizing, both components | 0.000 |
| Trading costs | −0.120 |
| Net portfolio return | +31.223 |

The strategy allocated equal weights to the names it held. Zero sizing contribution is the expected result for this control. The largest absolute daily residual was below 0.000000000001 in decimal return units. A separate unequal-weight test produced nonzero sizing contributions. Run `python -m pytest -q tests/test_return_decomposition.py`.

The [complete offline replay](research-replay.md) includes the strategy, input selection, and all reporting calls.
