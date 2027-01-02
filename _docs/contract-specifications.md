Tags: backtester, contract-specifications
Created: 2026-12-30
Updated: 2027-01-02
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

## Order validation in 0.22.0

The lookup rejects an unknown symbol. See `COMMON_SPECS` for registered instruments.
For another instrument, supply a matching `ContractSpec` in `contract_specs`.
Use a unique order ID for each submission. The simulator checks the universe, minimum quantity, step and price tick.
The volume limit rounds a partial fill down to the quantity step. A percentage exit uses the closest valid price tick.
An order needs finite valid prices and positive trailing offsets. A trailing percentage must be less than one.

## Futures settlement in 0.22.0

The ledger keeps futures exposure separate from the cash balance.
Opening a futures position deducts the commission. It does not deduct the contract notional.
A later fill settles the profit or loss on the previous quantity at the fill price.
The daily close settles the difference since the last fill or settlement.
A valuation request alone does not move cash.

Check `cash`, `margin_used` and `exposure_values`. A settled futures contract has zero closing book value.
The margin requirement still reduces buying power.
A fast weight replay uses the calculated account value. It does not reconstruct individual futures fills.

## Declare standard USD stocks in 0.24.0

List each symbol in both `instruments` and `equity_symbols`. Use this option only for standard USD stocks.
For example, `equity_symbols=["BRK.B"]` applies the terms of `ContractSpec.equity("BRK.B")` to this run.
A declaration cannot replace an explicit contract or convert a known derivative to a stock.
The engine rejects conflicting provider terms. Use `contract_specs` for nonstandard terms.
The manifest records the declarations and resolved contracts. The global registry does not change.

## Changelog

- 2027-01-02 — Declare standard USD stocks (0.24.0) — ADR-431.

- 2027-01-02 — Document futures settlement in the local candidate — ADR-431.

- 2027-01-02 — Document order validation in the local candidate — ADR-431.

- 2026-12-30 — Document contract specifications in source version 0.20.0 — f80bf97.

## Roadmap

No further delivery date is set.
