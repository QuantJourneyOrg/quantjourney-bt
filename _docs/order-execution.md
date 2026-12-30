Tags: backtester, order-execution
Created: 2026-12-30
Updated: 2026-12-30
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

## Changelog

- 2026-12-30 — Document order execution in source version 0.20.0 — f80bf97.

## Roadmap

No further delivery date is set.
