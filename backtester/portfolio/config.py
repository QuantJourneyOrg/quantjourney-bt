# QuantJourney Backtester
# Copyright (c) 2026 QuantJourney.
# Licensed under the Apache License 2.0.

from __future__ import annotations

import math
import os

from pydantic import BaseModel, Field


class CalcConfig(BaseModel):
    """Central runtime configuration for portfolio calculations."""

    days_per_year: int = Field(252, description="Trading days per year for annualization")
    use_pandera: bool = Field(False, description="Enable strict Pandera validation")
    use_numba: bool = Field(False, description="Enable numba-accelerated rolling reductions")

    risk_free_rate_annual: float | None = Field(
        None, description="Constant annual RF rate to use where a series is not provided"
    )
    calendar: str | None = Field(None, description="Trading calendar identifier (e.g., 'XNYS')")

    @classmethod
    def from_env(cls) -> CalcConfig:
        def _env_bool(name: str, default: bool = False) -> bool:
            v = os.getenv(name)
            if v is None:
                return default
            return v.lower() in ("1", "true", "yes", "on")

        def _env_int(name: str, default: int) -> int:
            try:
                return int(os.getenv(name, str(default)))
            except Exception:
                return default

        def _env_float_opt(name: str) -> float | None:
            v = os.getenv(name)
            if v is None or v == "":
                return None
            return float(v)

        return cls(
            days_per_year=_env_int("QJ_DAYS_PER_YEAR", 252),
            use_pandera=_env_bool("QJ_USE_PANDERA", False),
            use_numba=_env_bool("QJ_USE_NUMBA", False),
            risk_free_rate_annual=_env_float_opt("QJ_RF_RATE_ANNUAL"),
            calendar=os.getenv("QJ_CALENDAR") or None,
        )


def get_default_config() -> CalcConfig:
    """Return a config instance resolved from environment variables."""
    return CalcConfig.from_env()


def resolve_risk_free_rate(rate: float | None = None, portfolio_rate: float | None = None) -> float:
    """Resolve the annual arithmetic hurdle independently of interest credited to cash."""
    if rate is None:
        rate = portfolio_rate
    if rate is None:
        rate = get_default_config().risk_free_rate_annual
    if rate is None:
        return 0.0
    if isinstance(rate, bool) or not math.isfinite(rate):
        raise ValueError("Nonfinite risk-free rate")
    return float(rate)
