Tags: backtester, risk-management
Created: 2026-12-30
Updated: 2026-12-30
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

## Changelog

- 2026-12-30 — Document risk management in source version 0.20.0 — f80bf97.

## Roadmap

No further delivery date is set.
