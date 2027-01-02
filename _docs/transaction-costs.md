Tags: backtester, transaction-costs
Created: 2026-12-30
Updated: 2027-01-02
ADRs: ADR-431
Repos: quantjourney-bt

# Separate execution price and cash fees

A basis point (bp) is 0.0001 of the reference value.
[Slippage](../backtester/execution/slippage.py) changes the execution price. Commission reduces account cash.
The low-level `FillEngine` uses zero commission and no slippage when you construct it directly.
The `Backtester` constructor supplies its own fee settings. Check the effective fee in the run metadata.

## Choose a commission

- Fixed basis points multiply trade notional by bps / 10,000.
- Per-share fees use the absolute quantity. The scheme applies the cap before the minimum fee.
- Tiered fees apply successive rates to quantity bands. The final rate applies to every share above the last band.
- The minimum is zero for fixed basis points and 0.35 for tiered fees. Set the minimum explicitly to override it.

For partial fills, the engine tracks cumulative quantity, notional and prior charges by order ID.
It charges the incremental fee. A replacement order has a different ID and can incur a new minimum.

## Check the minimum fee

Run from the repository root with the development dependencies installed. The inputs are illustrative.

```python
from backtester.execution.commission import FixedBpsCommission

fee = FixedBpsCommission(bps=1, min_per_order=1)
assert fee.compute(price=100, quantity=1, notional=100) == 1
assert fee.compute(price=100, quantity=200, notional=20000) == 2
```

These illustrative inputs show when the minimum dominates. Check fees separately for purchases and sales.
For a buy, price cost equals quantity × (fill price − reference price).
Reverse the sign for a sale. Apply contract units before comparing money amounts.
Do not deduct price cost again from cash. Compare [market impact](market-impact.md) on the same orders.
The [weight cost model](../backtester/portfolio/weight_cost.py) uses implied trades and cannot reproduce an order minimum for each partial fill.

[Implementation](../backtester/execution/commission.py) · [Related checks](../tests/test_execution_architecture.py)

## Cost input checks in 0.22.0

A negative or nonfinite fee or slippage parameter fails at construction.
Tier thresholds must increase. A final infinite quantity threshold is valid.
The market impact model requires positive average daily volume.

## Cost settings in 0.22.0

The `Backtester` default is one basis point of traded value for each purchase or sale.
The same rate applies to fast weights, weight orders and direct orders.
Order accounts use the fill notional. Fast weights use implied trades.
One rate cannot remove differences in timing, rounding or rejected orders.

Set `cost_profile="zero"` for a comparison without fees or slippage.
A conflicting fixed fee or slippage model causes an error.
For a different schedule, supply the weight cost model or the order commission scheme.
Check `cost_profile` and `bps`. A custom model can have no single rate.

## Commission and fixed slippage in 0.23.0

A zero commission does not always mean a zero execution cost.
For orders with zero commission and positive fixed slippage, use `cost_profile="fixed_bps"`.
For zero commission and zero slippage, use `cost_profile="zero"`.
The order fee field `bps` records commission. The run manifest records slippage separately.
The default commission remains one basis point if you omit the commission scheme and use the standard profile.

## Changelog

- 2027-01-02 — Distinguish paid slippage from zero execution costs — ADR-431.

- 2027-01-02 — Document cost settings in the local candidate — ADR-431.

- 2027-01-02 — Document cost input checks in the local candidate — ADR-431.

- 2027-01-02 — Specify minimum fees and the final tier — ADR-431.

- 2026-12-30 — Document transaction costs in source version 0.20.0 — f80bf97.

## Roadmap

No further delivery date is set.
