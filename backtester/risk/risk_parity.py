"""
Risk-Parity (Equal Risk Contribution) Model
============================================

Adjusts weights so that each instrument contributes equally to
total portfolio risk.  Uses a fast iterative approximation
(no optimiser dependency) suitable for backtesting loops.

For *n* instruments with covariance matrix Σ, the risk-parity
solution satisfies::

    w_i * (Σ w)_i  =  constant  ∀ i

The solver uses damped Newton steps on the correlation matrix.
It verifies the normalized risk contributions before returning weights.

Copyright (c) 2026 QuantJourney.
Licensed under the Apache License 2.0.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from backtester.risk.base import RiskModel


@dataclass
class RiskParityModel(RiskModel):
    """
    Equal Risk Contribution weighting.

    Parameters
    ----------
    lookback : int
        Rolling window for covariance estimation.
    max_iter : int
        Maximum iterations for the ERC solver.
    tol : float
        Maximum absolute error in each normalized risk contribution.
    rebalance_freq : str
        How often to recompute (default: monthly).
    """

    lookback: int = 63
    max_iter: int = 50
    tol: float = 1e-8
    rebalance_freq: str = "BMS"

    def __post_init__(self) -> None:
        if self.lookback < 2:
            raise ValueError("lookback must be at least 2")
        if self.max_iter < 1:
            raise ValueError("max_iter must be positive")
        if not np.isfinite(self.tol) or self.tol <= 0:
            raise ValueError("tol must be positive")

    def adjust(
        self,
        weights: pd.DataFrame,
        returns: pd.DataFrame,
        *,
        metadata: dict | None = None,
    ) -> pd.DataFrame:
        n = len(weights)
        if n == 0:
            return weights

        out = weights.astype(float).copy()

        # Detect rescoring dates
        if self.rebalance_freq == "D":
            is_rescore = pd.Series(True, index=weights.index)
        else:
            periods = pd.Series(
                pd.DatetimeIndex(weights.index)
                .tz_localize(None)
                .to_period(
                    {"BMS": "M", "W-MON": "W", "MS": "M", "QS": "Q"}.get(self.rebalance_freq, "M")
                ),
                index=weights.index,
            )
            is_rescore = periods != periods.shift(1)

        prev_rp_weights = None
        prev_signature = None

        weight_values = weights.to_numpy(dtype=float, copy=True)
        output_values = weight_values.copy()
        rescore_values = is_rescore.to_numpy(dtype=bool)

        for i in range(self.lookback, n):
            row_w = weight_values[i]
            active_mask = np.abs(row_w) > 1e-10
            n_active = int(active_mask.sum())
            signature = tuple(np.sign(row_w))

            if n_active < 2:
                # Single or no asset — pass through
                output_values[i] = row_w
                prev_rp_weights = None
                prev_signature = signature
                continue

            if rescore_values[i] or prev_rp_weights is None or signature != prev_signature:
                # Compute new risk-parity weights for active instruments
                window = returns.iloc[max(0, i - self.lookback) : i]
                active_cols = weights.columns[active_mask]
                sub_returns = window[active_cols]

                # ERC solves for positive magnitudes. Transform each return
                # series by the strategy's sign, then restore those signs to
                # the solution. This preserves long/short intent while making
                # risk contributions consistent with the signed portfolio.
                signs = np.sign(row_w[active_mask])
                history = sub_returns.mul(signs, axis=1).dropna()
                try:
                    if len(history) <= n_active:
                        raise ValueError("Insufficient covariance history")
                    cov = history.cov().to_numpy()
                    if np.linalg.matrix_rank(cov) < n_active:
                        raise ValueError("Singular covariance")
                    rp_w = self._solve_erc(cov, n_active)
                except (ValueError, np.linalg.LinAlgError) as exc:
                    import warnings

                    warnings.warn(f"Risk parity fallback: {exc}", RuntimeWarning, stacklevel=2)
                    if metadata is not None:
                        metadata.setdefault("risk_parity_fallback", []).append(
                            {"date": str(weights.index[i]), "reason": str(exc)}
                        )
                    if prev_rp_weights is not None and signature == prev_signature:
                        rp_w = np.abs(prev_rp_weights[active_mask])
                    else:
                        rp_w = np.abs(row_w[active_mask]) / np.abs(row_w[active_mask]).sum()
                prev_rp_weights = np.zeros(len(weights.columns), dtype=float)
                prev_rp_weights[active_mask] = signs * rp_w
                prev_signature = signature

            output_values[i] = prev_rp_weights * np.abs(row_w).sum()

        out.iloc[:] = output_values

        return out

    def _solve_erc(self, cov: np.ndarray, n: int) -> np.ndarray:
        """
        Solve for Equal Risk Contribution weights via iterative method.

        Returns weight vector (sums to 1, all positive).
        """
        cov = np.asarray(cov, dtype=float)
        if (
            n < 1
            or cov.shape != (n, n)
            or not np.isfinite(cov).all()
            or (cov.diagonal() <= 0).any()
        ):
            raise ValueError("ERC requires finite covariance and positive variances")
        vol = np.sqrt(cov.diagonal())
        corr = cov / vol[:, None] / vol[None, :]
        if (
            not np.allclose(corr, corr.T, rtol=0, atol=1e-12)
            or np.linalg.eigvalsh(corr).min() < -1e-10
        ):
            raise ValueError("ERC requires symmetric positive semidefinite covariance")

        # Solve x * (corr @ x) = 1. Scaling by volatility conditions the system.
        x = np.ones(n)
        for step in range(self.max_iter + 1):
            marginal = corr @ x
            contributions = x * marginal
            variance = contributions.sum()
            if variance > 0 and np.max(np.abs(contributions / variance - 1 / n)) <= self.tol:
                w = x / vol
                w /= w.sum()
                realized = w * (cov @ w)
                if (
                    realized.sum() > 0
                    and np.max(np.abs(realized / realized.sum() - 1 / n)) <= self.tol
                ):
                    return w
            if step == self.max_iter or variance <= 0:
                break
            grad = marginal - 1 / x
            delta = np.linalg.solve(corr + np.diag(1 / x**2), grad)
            # Backtrack on the convex log-barrier objective. Keep all holdings positive.
            scale = 1.0
            while scale > 1e-14:
                trial = x - scale * delta
                if (trial > 0).all() and (
                    0.5 * (trial @ corr @ trial - variance) - np.log(trial / x).sum()
                    <= -1e-4 * scale * (grad @ delta) + 1e-14 * n
                ):
                    x = trial
                    break
                scale *= 0.5
            else:
                break
        raise ValueError(
            f"ERC did not converge within {self.max_iter} iterations (tolerance {self.tol})"
        )

    def __repr__(self) -> str:
        return f"RiskParityModel(lookback={self.lookback}, freq={self.rebalance_freq})"
