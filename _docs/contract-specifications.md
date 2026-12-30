Tags: backtester, contract-specifications
Created: 2026-12-30
Updated: 2026-12-30
ADRs: ADR-431
Repos: quantjourney-bt

# Convert instrument quantities to exposure

A contract specification defines the units of an order. Verify the symbol, asset class and settlement currency first.
Use `contract_spec_from_mapping` for external specifications. Inspect the resolved contract before a run.

## Check the units

- A multiplier converts a price move into a change in contract value. A lot size specifies units per lot.
- A tick is a price increment. A quantity step is an executable size increment.
  `round_quantity` rounds toward zero. Check the minimum quantity after rounding.
- Linear notional = absolute quantity × absolute price × multiplier × lot size.
- Linear profit = signed quantity × (exit price − entry price) × multiplier × lot size.
- A positive fixed margin applies per unit. Otherwise the specification uses notional for initial margin.

Use the inverse contract methods for inverse instruments. A positive inverse price enters the denominator.
Do not assume automatic foreign exchange conversion. Check settlement support before combining currencies.

## Verify the sign

Run from the repository root with the development dependencies installed. The inputs are illustrative.

```python
from backtester.execution.contract_spec import ContractSpec

spec = ContractSpec.equity("AAPL")
assert spec.notional(-2, 10) == 20
assert spec.pnl(-2, 10, 9) == 2
assert spec.margin_required(-2, 10) == 20
```

These illustrative prices use the same units as the [accounting example](portfolio-accounting.md).
A short position gains when the price falls. Notional stays positive.
An initial margin requirement does not specify maintenance margin, interest, contract expiry or a futures roll schedule.

[Implementation](../backtester/execution/contract_spec.py) · [Related checks](../tests/test_contract_spec_hardening.py)

## Changelog

- 2026-12-30 — Document contract specifications in source version 0.20.0 — f80bf97.

## Roadmap

No further delivery date is set.
