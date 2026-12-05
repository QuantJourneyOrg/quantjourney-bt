# Match the benchmark to invested capital

After a daily long-only equity run, supply a total-return market series in decimal units. Use the same price basis, session timestamps, and currency as the strategy. Supply a first-session return if the run has opening exposure. For a run that starts flat, use zero for that first session.

```python
matched = strategy.exposure_adjusted_benchmark(market_returns)
growth = (1 + matched["benchmark_return"]).cumprod()
print(matched[["opening_exposure", "cash_return"]].tail())
```

The benchmark invests the opening equity fraction in the market. The balance earns the strategy's cash rate. Fast weights use the weights that earned each return. Order runs use the previous close's holdings. Open or intraday executions can change actual exposure during the day. The output measures opening exposure only. The reference omits its own trading costs. It rejects missing market observations, short books, and leverage.

## Sandbox results

A 50% opening allocation, a market loss of 10%, and three days of cash accrual at 3.65% produced a benchmark return of −4.985%. A fully invested session earned the market return exactly. The test rejected missing dates and leverage.

The [cash-yield replay](cash-yield.md) had mean opening exposure of 27.69%. A daily equal-weight AAPL/ABBV market proxy with that exposure returned 31.23%. This proxy measures performance against those same two stocks. It cannot measure broad US equity alpha.

Run `python -m pytest -q tests/test_exposure_benchmark.py`.
