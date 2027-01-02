# QuantJourney Backtester
# Copyright (c) 2026 QuantJourney.
# Licensed under the Apache License 2.0.

"""Local data and paired-run I/O for the fundamental examples. Each example owns its allocation."""

from __future__ import annotations

import hashlib
import os
from dataclasses import replace
from pathlib import Path
from typing import Any

import pandas as pd

from backtester.execution.commission import FixedBpsCommission
from backtester.execution.slippage import FixedBpsSlippage
from backtester.observations.fundamentals import FundamentalBacktester, FundamentalData
from backtester.portfolio.rebalance import RebalancePolicy


def quarter_ends(model: FundamentalBacktester) -> pd.DatetimeIndex:
    """Map the last supplied session to the first session of the next quarter."""
    dates = model.universe.dates
    if hasattr(model, "decision_date"):
        return dates[dates == model.decision_date]
    boundary = (dates[:-1].quarter != dates[1:].quarter) | (dates[:-1].year != dates[1:].year)
    decisions = dates[:-1][boundary]
    if decisions.empty:
        raise ValueError("Include at least one quarter boundary")
    if model._rebalance_policy.frequency == "BQS":
        model._rebalance_policy = replace(
            model._rebalance_policy, calendar_dates=list(dates[1:][boundary])
        )
    return decisions


def eligible(panel: dict[str, pd.DataFrame], fields: tuple[str, ...]) -> pd.DataFrame:
    """Use one common set before clipping or ranking any input."""
    valid = panel["eligible"].copy()
    for field in fields:
        valid &= panel[field].notna()
    return valid


def hold_targets(model: FundamentalBacktester) -> pd.DataFrame:
    """Carry selected positions between decisions. Never fill statement values."""
    if (
        not hasattr(model, "decision_date")
        and not model.scores.notna().any().any()
        and model._fundamental_data.source != "empty"
    ):
        raise ValueError(
            f"{model._fundamental_data.source}: no eligible observations for "
            f"{model.required_fields}. Check history, dates and data coverage."
        )
    return model.selection.astype(float).reindex(
        model.universe.dates, method="ffill", fill_value=0.0
    )


def read_archive(path: Path) -> FundamentalData:
    frame = pd.read_csv(path, dtype=str) if path.suffix == ".csv" else pd.read_parquet(path)
    if frame.empty or frame["source"].isna().any() or frame["source"].nunique() != 1:
        raise ValueError("Expected one declared source")
    flags = set(frame["synthetic"].astype(str).str.lower())
    if flags not in ({"true"}, {"false"}):
        raise ValueError("Declare one synthetic status")
    caps_file = path.with_name("market_cap.csv")
    cap = None
    if caps_file.exists():
        records = pd.read_csv(caps_file, dtype=str)
        lineage = {"age_days", "observation_date"}
        if str(frame["source"].iloc[0]).startswith(("EODHD", "FMP")) or lineage.intersection(
            records.columns
        ):
            if not lineage.issubset(records.columns):
                raise ValueError("Weekly capitalization requires observation_date and age_days")
            sessions = pd.to_datetime(records["date"], format="%Y-%m-%d", utc=True)
            receipts = pd.to_datetime(records["observation_date"], format="%Y-%m-%d", utc=True)
            delta = (sessions - receipts).dt.days
            if not (delta.between(1, 10) & delta.eq(pd.to_numeric(records["age_days"]))).all():
                raise ValueError(
                    "Weekly market cap must be 1 to 10 days old with matching age_days"
                )
        cap = records.pivot(index="date", columns="symbol", values="market_cap")
    archive = FundamentalData.from_dataframe(
        frame, source=frame["source"].iloc[0], synthetic=flags == {"true"}, market_cap=cap
    )
    if cap is not None:
        if "observation_date" in records:
            archive.observation_date = records[["date", "symbol", "observation_date"]].to_dict(
                "records"
            )
        archive.digest = hashlib.sha256(
            archive.digest.encode() + records.to_csv(index=False).encode()
        ).hexdigest()
    return archive


async def run_study(
    study: type[Any],
    *,
    archive: Path | None = None,
    prices: Path | None = None,
    membership: pd.DataFrame | None = None,
) -> tuple[FundamentalBacktester, FundamentalBacktester]:
    """Run the rule and its eligible equal-weight reference with the same execution settings."""
    if prices is None:
        prices_env = os.getenv("QJ_DATA_FILE") or os.getenv("QJ_DATA_CSV")
        if prices_env:
            prices = Path(prices_env)
    if archive is None:
        if path := os.getenv("QJ_FUNDAMENTALS_FILE"):
            archive = Path(path)
        elif prices:
            archive = prices.with_name("fundamentals.csv")
    data = read_archive(archive) if archive else FundamentalData.empty_sample()
    if data.synthetic != (prices is None):
        raise ValueError(
            "Use synthetic observations with sample prices and real ones with local prices"
        )
    if prices is None:
        period = {"start": "2024-01-02", "end": "2025-12-31"}
        label = "SYNTHETIC"
    else:
        dates = (
            pd.read_csv(prices, usecols=["date"])
            if prices.suffix.lower() == ".csv"
            else pd.read_parquet(prices, columns=["date"])
        )["date"]
        sessions = pd.to_datetime(dates, utc=True)
        period = {"start": str(sessions.min().date()), "end": str(sessions.max().date())}
        label = (
            "FilingLag"
            if data.source.startswith("FMP Stable")
            else "EODHD_FilingLag"
            if data.source.startswith("EODHD")
            else "Local"
        )
    scope = "dated membership" if membership is not None else "fixed universe"
    print(f"{label} | {scope} | {data.source}")
    runs = []
    for reference in (False, True):
        name = (
            f"{study.study}_{label}"
            + (
                "_zscore"
                if getattr(study, "score_method", "rank") == "zscore"
                and study.study == "W42_Quality"
                else ""
            )
            + ("_Membership" if membership is not None else "")
            + ("_Empty" if not archive else "")
            + ("_EqualWeight" if reference else "")
        )
        model = study(
            fundamental_data=data,
            membership=membership,
            instruments=list(study.symbols),
            backtest_period=period,
            source="local" if prices else "sample",
            local_data=prices,
            strategy_name=name,
            benchmark_symbol="",
            benchmark_name="Eligible equal-weight basket (separate run)",
            strategy_type=f"{label} / {data.source}",
            initial_capital=study.initial_cash,
            execution_mode="weights",
            weight_execution="orders",
            fill_at=study.fill_at_price,
            rebalance_policy=RebalancePolicy(frequency=study.schedule),
            commission_scheme=FixedBpsCommission(bps=study.commission_bps),
            slippage_model=FixedBpsSlippage(bps=study.slippage_bps),
            show_text_reports=False,
            save_text_reports=not data.synthetic,
            save_portfolio_plots=not data.synthetic,
            show_portfolio_plots=False,
            skip_analysis=data.synthetic,
        )
        model.reference = reference
        await model.run_strategy()
        runs.append(model)
    strategy, benchmark = runs
    if not strategy.selection.any().any():
        if benchmark.selection.any().any():
            print("No company passed the screen. The strategy held cash.")
        else:
            print("No eligible observations. Both portfolios held cash.")
    else:
        print(f"{label} | quarterly targets before execution")
        for day, row in strategy.selection.iterrows():
            print(day.date(), ", ".join(row.index[row]) or "cash")
    if os.getenv("QJ_NO_REPORTS", "").lower() not in {"1", "true", "yes", "on"}:
        folder = Path(strategy._reports_directory) / strategy.strategy_name
        strategy.scores.to_csv(folder / "scores.csv")
        for model in runs:
            trade_file = Path(model._reports_directory) / model.strategy_name / "fills.csv"
            if model.blotter is not None and model.blotter.get_trades():
                model.blotter.save_trades_to_csv(str(trade_file))
            else:
                columns = (
                    "TradeID OrderID Timestamp Instrument Side Quantity Price TradeValue "
                    "TransactionCost Slippage TheoreticalPrice FillStatus"
                )
                pd.DataFrame(columns=columns.split()).to_csv(trade_file, index=False)
        pd.DataFrame(
            {
                "strategy": strategy.portfolio_data.net_asset_value,
                "eligible_equal_weight": benchmark.portfolio_data.net_asset_value,
                "cash": strategy.portfolio_data.cash,
            }
        ).to_csv(folder / "comparison.csv")
        print(f"{label} | comparison and decision records: {folder}")
    return strategy, benchmark
