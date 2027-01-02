Tags: backtester, portfolio-accounting
Created: 2026-12-30
Updated: 2027-01-02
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

## Dividend claims in 0.22.0

For an order account, add the signed value of unsettled claims to cash and position values.
A short dividend liability reduces net asset value. A payment transfers the claim into cash.
Use `portfolio_data.assert_accounting_identity()` to compare the daily totals.

The pre-trade snapshot uses the same net asset value as the ledger.
Subtract positive net claims and used margin to calculate buying power.
A positive claim cannot fund a purchase before the payment date.
Check [corporate actions](corporate-actions.md) for events on the same day.

## Account depletion in 0.22.0

The account stops when its closing net asset value is zero or negative.
The run metadata gives the opening cash period in `initial_cash_sessions`.
The `units` field distinguishes raw units from units on an adjusted price basis.
A position on an adjusted basis does not establish a broker quantity.
The ledger keeps the final cash, positions and loss. A later price increase cannot restore this account.
No new target applies after the loss. Pending orders stop.
The liquidation record does not imply a sale at a price that was unavailable.
Inspect `risk_diagnostics.liquidation` in the run metadata.
See [valuation checks](data-validation.md) for missing prices before insolvency.

## Changelog

- 2027-01-02 — Document account depletion in the local candidate — ADR-431.

- 2027-01-02 — Document dividend claims in the local candidate — ADR-431.

- 2026-12-30 — Document portfolio accounting in source version 0.20.0 — f80bf97.

## Roadmap

No further delivery date is set.
