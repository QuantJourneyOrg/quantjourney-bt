Tags: backtester, margin-liquidation
Created: 2026-12-30
Updated: 2026-12-30
ADRs: ADR-431
Repos: quantjourney-bt

# Trace a maintenance breach to the next open

From 0.20.0, the optional [financing model](financing.md) checks maintenance after the session's fills and closing valuation.
Pre-trade risk limits still decide whether an order can enter or execute.
A maintenance check acts on the account that already exists.

## Identify a breach

Let E be closing net asset value and G be the sum of absolute position values.
For maintenance fraction m, the trigger is **E < m × G or E ≤ 0**.
Equality with a positive requirement passes. Opposing positions add to G even when their net value is zero.

1. The simulator sets a permanent halt for this run and cancels pending orders.
2. It submits a market order for the full opposite quantity of each open position. The order tag is `maintenance`.
3. The next open applies normal risk, liquidity and fill checks. The engine cannot guarantee an exit.
4. Each later close cancels outstanding orders and submits exits for remaining quantities.
5. The strategy receives no more `on_bar` callbacks. The simulator still invokes `on_fill` for fills.

This is a full exit policy. Recovery above the threshold does not resume trading.
A split rescales pending maintenance quantities. A delisting can settle the position before the opening fill.

## Check the execution price

Run the [liquidation fixture](../tests/unit/test_financing.py) from a source checkout with development dependencies.

```python
from decimal import Decimal as D
from backtester.portfolio.corporate_actions import EquityEvents
from backtester.portfolio.financing import Financing
from tests.unit.test_corporate_actions import replay

terms = Financing(D(0), {}, D("0.4"))
sim, result = replay(EquityEvents("raw"), {0: 15, 3: 1}, [10, 10, 5, 6, 7], terms)
assert result.positions.AAPL.tolist() == [0, 15, 15, 0, 0]
assert result.cash.iloc[-1] == 40
assert result.funding_profile["maintenance_halt"]
assert result.funding_profile["unliquidated"] == {}
```

The fixture permits leverage. Buying 15 shares at 10 leaves −50 cash.
At 5 per share, G = 75 and E = 25. Required equity is 0.4 × 75 = 30.
The breach occurs at the close. Selling at the next open of 6 leaves −50 + 90 = 40.
The later purchase request never runs. This result excludes fees and interest by design.

## Inspect an incomplete exit

Check `result.funding_profile["maintenance_halt"]` and `["unliquidated"]` together.
The latter maps symbols to signed quantity strings. A final-session breach has no following open.
An empty mapping after a halt means the account closed its exposure. It does not erase the breach.
Review `sim.funding_book.history` for submission status and the order records for subsequent fills or rejections.
The model does not simulate intraday calls, collateral transfers or a broker's liquidation priority.

[Trigger and orders](../backtester/portfolio/financing.py) · [Callback timing](../backtester/execution/simulator.py) · [Split during liquidation](../tests/unit/test_corporate_actions.py)

## Changelog

- 2026-12-30 — Document maintenance and forced exits in 0.20.0 — f80bf97.

## Roadmap

No further delivery date is set.
