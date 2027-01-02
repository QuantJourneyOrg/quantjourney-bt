Tags: backtester, risk-management
Created: 2026-12-30
Updated: 2027-01-02
ADRs: ADR-431
Repos: quantjourney-bt

# Check target weights and order limits

Use weight models to change the proposed allocation. Use order checks to assess the account after a proposed trade.
A valid target can still produce a rejected order after an opening price change.

## Apply limits in the correct units

- [RiskModelChain](../backtester/risk/base.py) applies models in sequence. Record that sequence.
- [VolTargetModel](../backtester/risk/vol_target.py) scales exposure from historical volatility. Check the lookback and leverage limit.
- [PositionLimitModel](../backtester/risk/position_limit.py) applies position and group limits. Verify the final weights after scaling.
- Gross leverage compares absolute exposure with equity. Margin utilization uses contract margin requirements.
  Equal numeric limits can give different results for futures.

## Check the policy before submission

Run from the repository root with the development dependencies installed. The inputs are illustrative.

```python
from backtester.risk.pre_trade import PreTradeRisk

assert PreTradeRisk().funding_profile()["profile"] == "uncapped"
policy = PreTradeRisk(max_margin_utilization=1.0, max_gross_leverage=1.0,
                      allow_short=False, reserve_pending_orders=True)
profile = policy.funding_profile()
assert profile["profile"] == "limited"
assert not profile["allow_short"]
```

This example inspects a policy. Set `pre_trade_risk=policy` on `ExecutionSimulator` to enforce it.
The defaults allow shorts and impose no universal leverage ceiling.
Reserve pending increases when several orders compete for cash. Inspect projected margin, buying power and leverage on rejection.
A cash buffer reduces target exposure. It cannot guarantee the next opening price.
[Financing charges](financing.md) and [forced exits](margin-liquidation.md) require separate settings.

[Implementation](../backtester/risk/pre_trade.py) · [Related checks](../tests/test_weight_order_execution.py)

## Verify equal risk contributions

The risk parity model uses a common set of complete returns for the active instruments.
It applies each position sign before it estimates covariance. It solves for positive weight magnitudes.
A damped Newton step limits changes to the estimates. The model then restores signs and gross exposure.
For each instrument, divide its contribution to variance by total variance.
Each share must differ from one divided by the instrument count by at most `tol`.
The default tolerance is 0.00000001. It applies to risk shares, not changes in weights.

The solver rejects invalid covariance and failed convergence. The model issues a warning and records the fallback.
It uses the previous proportions only if the active names and signs match. Otherwise, it keeps the input proportions.
It uses the current gross target on each row. Check the [migration guide](migration.md) for missing data rules.
Do not use the last iteration as an allocation. Earlier W19 results can change.
Compare runs on identical prices with the [research report](research-report.md).

## Risk diagnostics in 0.21.1

Read `risk_diagnostics` in the run metadata. A missing estimate can change the allocation.

| Model | Check | Effect |
|---|---|---|
| Risk parity | `risk_parity_fallback` | A date and a reason identify each failed estimate. The current gross target still applies. |
| Position limit | `unrealized_long_exposure`, `unrealized_short_exposure` | Each field records the largest unmet budget on its side. A long reduction cannot increase a short sale. |
| Volatility target | `vol_target_warmup`, `vol_target_fallback` | Check the initial window length and the dates with insufficient returns. |
| Inverse volatility | `inverse_vol_warmup`, `inverse_vol_excluded` | Check the initial window length and the exclusion counts by instrument. |

A position limit redistributes the excess until all eligible names reach the limit or the excess is zero.
An unmet budget can change both gross and net exposure.
The volatility target uses the smaller of the leverage limit and the target divided by measured volatility.
After the initial window, missing estimates cannot increase leverage.
Inverse volatility requires a complete return window after the initial window.
The minimum volatility applies only to a measured estimate.

## Check final target limits in 0.23.1

Volatility scaling starts with 20 complete prior returns. A shorter lookback uses its full window.
Check `vol_target_warmup` for the number of rows before the first estimate.
A missing return can delay that estimate. The current return never enters its own target.
The opening price has no measured return. Use identical ordered dates for weights and returns.
Nested limits also apply to rebalance checks.
After the inverse volatility warm-up, an unavailable instrument keeps its budget in cash.
The chain checks position, sector and gross limits again after scaling. This check can only reduce weights.
It cannot sell a frozen position. Check actual positions separately.

## Changelog

- 2027-01-02 — Check final target limits (0.23.1) — ADR-431.

- 2027-01-02 — Document risk diagnostics in the local candidate — ADR-431.

- 2027-01-02 — Keep current exposure and record missing risk estimates — ADR-431.

- 2027-01-02 — Verify equal risk contributions in 0.21.0 — ADR-431.

- 2026-12-30 — Document risk management in source version 0.20.0 — f80bf97.

## Roadmap

No further delivery date is set.
