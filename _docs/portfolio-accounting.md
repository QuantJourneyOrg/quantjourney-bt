Tags: backtester, portfolio-accounting
Created: 2026-12-30
Updated: 2026-12-30
ADRs: ADR-431
Repos: quantjourney-bt

# Reconcile an equity account

Net asset value (NAV) measures the value of the account at a specified time.
Use executed quantities for an order account. The fast weight account can trade fractional exposure at different times.

## Reconstruct a closing balance

1. Start with prior cash and positions. Apply financing and due corporate events in simulator order.
2. Add purchases to shares and subtract sales. For ordinary equities, subtract signed quantity times fill price from cash.
3. Deduct commissions once. The fill price already includes slippage.
4. Multiply each signed closing position by its mark. Add settled cash and outstanding dividend claims to these values.
5. Compare this total with reported NAV on every session. Explain the first difference before you compare final returns.

A short sale increases cash and creates a negative position value. Margin is a requirement on the account.
Do not deduct the margin amount as a second purchase. Use the contract rules for futures.

## Check a position value

Run from the repository root with the development dependencies installed. The inputs are illustrative.

```python
from backtester.execution.contract_spec import get_contract_spec
from backtester.portfolio.accounting.ledger import PortfolioLedger

ledger = PortfolioLedger(initial_cash=100, instruments=["AAPL"],
                         contract_spec_resolver=get_contract_spec)
assert ledger.signed_position_value("AAPL", -2, 10) == -20
assert ledger.trade_notional("AAPL", -2, 10) == 20
```

This check uses the short position from the [weekend example](financing.md#check-the-friday-to-monday-interval).
Notional measures exposure without the sign.

## Explain realized profit

The ledger tracks average entry price. The [round-trip report](round-trips.md) can match lots in first-in, first-out order.
A partial exit can close parts of several lots. Fill count alone cannot verify realized profit.
Compare closed quantities, remaining lots, realized profit, unrealized profit and fees on the same price basis.
Check [dividend claims and settlements](corporate-actions.md) separately.

[Implementation](../backtester/portfolio/accounting/ledger.py) · [Related checks](../tests/test_execution_architecture.py)

## Changelog

- 2026-12-30 — Document portfolio accounting in source version 0.20.0 — f80bf97.

## Roadmap

No further delivery date is set.
