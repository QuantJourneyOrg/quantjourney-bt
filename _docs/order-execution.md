Tags: backtester, order-execution
Created: 2026-12-30
Updated: 2027-01-02
ADRs: ADR-431
Repos: quantjourney-bt

# Trace an order from decision to settlement

A target describes the position you want. An order requests a change. A fill records the executed part.
Use the [daily simulator example](financing.md#connect-a-daily-order-account) to trace a decision through the next session.

## Read the event sequence

1. Submit an order with a positive quantity and a separate side. Save the order ID.
2. Check the execution event. With next-open execution, a decision at the close cannot trade at that close.
3. Process opening events before later triggers across instruments. Within an event, stops take priority over limits and then market orders.
4. For equal priority, use submission sequence. A prior cancellation must not give a symbol priority.
5. Check risk at the proposed fill. Post each accepted fill before the next check.

Daily bars do not show whether a protective stop or a profit limit triggered first inside a session.
When both are reachable in the same phase, the stop takes priority. A bracket links the exit orders.
Check cancellations before you count a second exit.

## Inspect cancellation

Run from the repository root with the development dependencies installed. The inputs are illustrative.

```python
from backtester.execution.fill_engine import FillEngine
from backtester.execution.order_types import Order, OrderSide

engine = FillEngine(fill_at="open")
order = Order(instrument="AAPL", side=OrderSide.BUY, quantity=1)
identifier = engine.submit(order)
assert order.is_active
assert engine.cancel(identifier)
assert not order.is_active
```

Cancellation removes the remaining request. It cannot reverse a fill.
A missing opening quote or zero capacity can leave an order pending. A partial fill reduces the remaining quantity.
Check the time in force and rejection reason before you retry. Compare cumulative fills with the requested quantity.
See [volume constraints](market-impact.md) and [risk controls](risk-management.md).

[Implementation](../backtester/execution/fill_engine.py) · [Related checks](../tests/unit/test_qj_017_priority.py)

## Order protection in 0.22.0

An entry at the open activates its exits for the price range of that session.
A stop takes priority over a limit in that range. A closing entry activates its exits on the next bar.
A gap through a stop uses the available opening price. Stop prices do not guarantee the fill price.

A partial fill in a one-cancels-other pair reduces the quantity of the other order.
A partial bracket exit leaves the unfilled entry active. Both exits cover the filled entry less all exits.
Each new entry fill updates percentage levels from the average entry price.
`stop_loss()` and `take_profit()` round calculated percentage prices to the nearest contract tick.
An explicit price must already conform to the tick size.
A full exit cancels the opposite leg and any unfilled entry.
Each eligible bar counts toward expiry, including a bar with a partial fill.

A failed fill check can defer a good-till-cancelled limit. Inspect `rejection_reason`.
A rejected protective stop reports the loss of protection.
With a margin limit, pending orders reserve collateral by default.
Earlier submissions have priority at execution. A sale supplies cash only after settlement in the ledger.

## Default margin in 0.22.0

The `Backtester` constructor limits initial margin to account equity in both order modes.
A supplied risk object keeps its explicit limit. The constructor copies the object before it sets a missing limit.
Set `allow_unlimited_margin=True` to permit a missing cap. A specified cap still applies.
Use an explicit gross leverage limit to control exposure independently.
A raw account requires a close price column. In adjusted mode, a missing close column causes a warning.
Inspect `risk_diagnostics` to see whether execution used `adj_close`.

The simulator checks each bracket and counts risk decisions before it submits the batch.
An invalid bracket or a missing or extra decision leaves the order queue unchanged.

## Changelog

- 2027-01-02 — Describe batch validation before submission — ADR-431.

- 2027-01-02 — Explain tick rounding for percentage exits — ADR-431.

- 2027-01-02 — Document default margin in the local candidate — ADR-431.

- 2027-01-02 — Document order protection in the local candidate — ADR-431.

- 2026-12-30 — Document order execution in source version 0.20.0 — f80bf97.

## Roadmap

No further delivery date is set.
