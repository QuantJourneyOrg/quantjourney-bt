"""
Portfolio Vol-Target Risk Model
===============================

Scales ALL weights by a single scalar so that the *portfolio's*
realised volatility matches a target level.

This is the most common institutional risk overlay — used by
managed-futures funds, risk-parity strategies, and vol-targeting
wrappers.

Extracted from the inline vol-scaling logic that was previously
duplicated in every strategy's ``_compute_weights()``.

Copyright (c) 2026 QuantJourney.
Licensed under the Apache License 2.0.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from backtester.risk.base import RiskModel, _aligned_returns


@dataclass
class VolTargetModel(RiskModel):
    """
    Scale weights so portfolio vol ≈ *target_vol*.

    Parameters
    ----------
    target_vol : float
        Annualised target volatility (e.g. 0.15 for 15%).
    lookback : int
        Rolling window (trading days) for realised vol estimate.
    max_leverage : float
        Hard cap on the scale factor (prevents blowup in low-vol regimes).
    rebalance_freq : str
        How often to recompute the scale factor.
        ``"BMS"`` = first business day of month (default).
        ``"D"`` = every day.
        ``"W-MON"`` = every Monday.
    ann_factor : float
        Annualisation factor (default √252 for daily data).
    """

    target_vol: float = 0.15
    lookback: int = 63
    max_leverage: float = 2.0
    rebalance_freq: str = "BMS"
    ann_factor: float | None = None

    def adjust(
        self,
        weights: pd.DataFrame,
        returns: pd.DataFrame,
        *,
        metadata: dict | None = None,
    ) -> pd.DataFrame:
        if not (
            np.isfinite(self.target_vol)
            and self.target_vol > 0
            and np.isfinite(self.max_leverage)
            and self.max_leverage > 0
            and self.lookback >= 2
        ):
            raise ValueError("Invalid volatility target, leverage scale or lookback")
        n = len(weights)
        if n == 0:
            return weights

        returns = _aligned_returns(weights, returns)
        out = weights.astype(float).copy()
        periods_per_year = int((metadata or {}).get("periods_per_year", 252))
        ann_factor = (
            float(self.ann_factor)
            if self.ann_factor is not None
            else float(np.sqrt(max(periods_per_year, 1)))
        )

        # Detect rescoring dates
        if self.rebalance_freq == "D":
            is_rescore = pd.Series(True, index=weights.index)
        else:
            periods = pd.Series(
                weights.index.to_period(
                    {"BMS": "M", "W-MON": "W", "MS": "M", "QS": "Q"}.get(self.rebalance_freq, "M")
                ),
                index=weights.index,
            )
            is_rescore = periods != periods.shift(1)

        minimum = min(20, self.lookback)
        prev_scale = min(1.0, self.max_leverage)
        out.iloc[:minimum] *= prev_scale
        estimated = False
        if metadata is not None:
            metadata["vol_target_warmup"] = n
            metadata["vol_target_min_periods"] = minimum

        for i in range(minimum, n):
            row_w = weights.iloc[i]
            total_w = row_w.abs().sum()

            if total_w < 1e-8:
                out.iloc[i] = 0.0
                continue

            # Normalise to unit exposure for vol calc
            norm_w = row_w / total_w

            if not estimated or is_rescore.iloc[i]:
                window = returns.iloc[max(0, i - self.lookback) : i]
                active = norm_w.abs() > 1e-12
                port_rets = (window.loc[:, active] * norm_w[active]).sum(
                    axis=1, min_count=int(active.sum())
                )
                realised_vol = port_rets.std() * ann_factor

                if port_rets.count() >= minimum and np.isfinite(realised_vol):
                    if not estimated and metadata is not None:
                        metadata["vol_target_warmup"] = i
                    estimated = True
                    prev_scale = (
                        min(self.target_vol / realised_vol, self.max_leverage)
                        if realised_vol > 0
                        else self.max_leverage
                    )
                else:
                    prev_scale = min(prev_scale, 1.0)
                    if metadata is not None:
                        metadata.setdefault("vol_target_fallback", []).append(str(weights.index[i]))

            out.iloc[i] = row_w * prev_scale

        return out

    def __repr__(self) -> str:
        return (
            f"VolTargetModel(target={self.target_vol:.0%}, "
            f"lookback={self.lookback}, max_lev={self.max_leverage})"
        )
