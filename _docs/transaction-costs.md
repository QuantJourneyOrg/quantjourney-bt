Tags: backtester, transaction-costs
Created: 2026-12-30
Updated: 2027-01-02
ADRs: ADR-431
Repos: quantjourney-bt

# Separate execution price and cash fees

A basis point (bp) is 0.0001 of the reference value.
[Slippage](../backtester/execution/slippage.py) changes the execution price. Commission reduces account cash.
The default fill engine uses zero commission and no slippage. Set both explicitly for a cost study.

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

## Changelog

- 2027-01-02 — Specify minimum fees and the final tier — ADR-431.

- 2026-12-30 — Document transaction costs in source version 0.20.0 — f80bf97.

## Roadmap

No further delivery date is set.
