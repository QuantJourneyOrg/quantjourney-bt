# QuantJourney Backtester
# Copyright (c) 2026 QuantJourney.
# Licensed under the Apache License 2.0.

"""
Round-Trip Analyzer — canonical FIFO trade matching engine.

This is the single source of truth for:
  - Round-trip P&L (per trade, per instrument)
  - Holding periods (per round-trip)
  - Turnover (dollar-based, from actual trades)
  - Win/loss statistics at the trade level
  - Trade excursions (MFE / MAE) from the bars held between the two fills
  - Cross-validation checks (trades ↔ volume ↔ turnover consistency)

Supports both long and short positions via signed quantities:
  - BUY  opens/adds to long, closes/reduces short
  - SELL opens/adds to short, closes/reduces long

All metrics flow from the same FIFO matching, ensuring mutual consistency.

Excursions need the fill timing. A fill at the close happens after that
bar's high and low, so the entry bar is not part of the trade. A fill at the
open happens before them, so the exit bar is not part of the trade. The
blotter does not record the timing: pass ``fill_at`` with the prices.

Usage:
    from backtester.portfolio.calc.round_trips import RoundTripAnalyzer

    analyzer = RoundTripAnalyzer(
        trades_df, returns, initial_capital=100_000, prices=prices, fill_at="close"
    )
    summary = analyzer.summary()       # full dict for report
    rt_df   = analyzer.round_trips     # DataFrame of individual round-trips
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, cast

import numpy as np
import pandas as pd

# Quantities are typically derived from weight * capital / price divisions
# upstream; a trade meant to exactly flatten a lot can differ from the lot's
# quantity by float epsilon. Treat anything within this tolerance as equal
# so FIFO matching doesn't leave dust-sized phantom residual lots.
# Absolute dust tolerance only: a relative tolerance would grow with the lot and drop real quantity.
_QTY_EPS = 1e-9

# ── Round-trip record ──────────────────────────────────────────────────


@dataclass(frozen=True, slots=True)
class RoundTrip:
    """Single completed round-trip trade."""

    instrument: str
    direction: str  # "long" or "short"
    quantity: float
    entry_price: float
    exit_price: float
    entry_time: object  # pd.Timestamp
    exit_time: object  # pd.Timestamp
    entry_cost: float  # commission on entry leg
    exit_cost: float  # commission on exit leg
    pnl_gross: float  # qty × (exit - entry) × direction_sign
    pnl_net: float  # gross - total costs
    holding_days: float  # calendar days
    return_pct: float  # pnl_net / entry_notional


@dataclass(frozen=True, slots=True)
class OpenLot:
    """Residual FIFO lot still open at the end of the blotter."""

    instrument: str
    direction: str  # "long" or "short"
    quantity: float
    entry_price: float
    entry_time: object
    entry_cost: float


# ── FIFO Matching Engine ──────────────────────────────────────────────


def _fifo_match_with_open_lots(trades_df: pd.DataFrame) -> tuple[list[RoundTrip], list[OpenLot]]:
    """
    Match trades into round-trips using FIFO.

    Position tracking uses signed quantity:
      positive = long, negative = short.
    A trade that crosses zero creates two round-trips
    (close old + open new).
    """
    df = trades_df.copy()
    df["Timestamp"] = pd.to_datetime(df["Timestamp"])
    # Stable sort: fills with the same timestamp keep their input order for FIFO.
    df = df.sort_values("Timestamp", kind="stable").reset_index(drop=True)

    round_trips: list[RoundTrip] = []
    residual_lots: list[OpenLot] = []

    for instrument in df["Instrument"].unique():
        inst = df[df["Instrument"] == instrument]
        # Queue of open lots: (signed_qty, price, timestamp, cost)
        open_lots: list[list[Any]] = []

        for _, trade in inst.iterrows():
            raw_qty = float(trade["Quantity"])
            price = float(trade["Price"])
            cost = float(trade.get("TransactionCost", 0.0))
            ts = trade["Timestamp"]
            side = str(trade["Side"]).lower()

            # Signed quantity: buy = +, sell = -
            signed_qty = raw_qty if side == "buy" else -raw_qty

            # Determine if this trade closes existing position
            remaining = signed_qty
            trade_cost_remaining = cost

            while abs(remaining) > _QTY_EPS and open_lots:
                lot = open_lots[0]  # FIFO: oldest first
                lot_qty, lot_price, lot_ts, lot_cost = lot

                # Same sign = adding to position, not closing
                if (lot_qty > 0 and remaining > 0) or (lot_qty < 0 and remaining < 0):
                    break

                # How much can we close?
                close_qty = min(abs(remaining), abs(lot_qty))

                if lot_qty > 0:
                    # Closing long position (we're selling)
                    direction = "long"
                    entry_price = lot_price
                    exit_price = price
                    direction_sign = 1.0
                else:
                    # Closing short position (we're buying)
                    direction = "short"
                    entry_price = lot_price
                    exit_price = price
                    direction_sign = -1.0

                pnl_gross = close_qty * (exit_price - entry_price) * direction_sign
                # Allocate costs proportionally
                entry_cost_alloc = lot_cost * (close_qty / abs(lot_qty)) if lot_qty != 0 else 0
                exit_cost_alloc = (
                    trade_cost_remaining * (close_qty / abs(remaining)) if remaining != 0 else 0
                )
                pnl_net = pnl_gross - entry_cost_alloc - exit_cost_alloc

                entry_notional = close_qty * entry_price
                ret_pct = pnl_net / entry_notional if entry_notional > 0 else 0.0
                holding = (ts - lot_ts).days if hasattr(ts - lot_ts, "days") else 0

                round_trips.append(
                    RoundTrip(
                        instrument=instrument,
                        direction=direction,
                        quantity=close_qty,
                        entry_price=entry_price,
                        exit_price=exit_price,
                        entry_time=lot_ts,
                        exit_time=ts,
                        entry_cost=entry_cost_alloc,
                        exit_cost=exit_cost_alloc,
                        pnl_gross=pnl_gross,
                        pnl_net=pnl_net,
                        holding_days=holding,
                        return_pct=ret_pct,
                    )
                )

                # Update lot and remaining
                lot_cost -= entry_cost_alloc
                trade_cost_remaining -= exit_cost_alloc

                if math.isclose(close_qty, abs(lot_qty), rel_tol=0.0, abs_tol=_QTY_EPS):
                    open_lots.pop(0)
                else:
                    lot[0] = lot_qty - (close_qty * (1 if lot_qty > 0 else -1))
                    lot[3] = lot_cost

                if math.isclose(abs(remaining), close_qty, rel_tol=0.0, abs_tol=_QTY_EPS):
                    remaining = 0.0
                elif abs(remaining) > 0:
                    remaining = remaining + (close_qty if remaining < 0 else -close_qty)

            # Any remaining qty opens a new position
            if abs(remaining) > _QTY_EPS:
                open_lots.append([remaining, price, ts, trade_cost_remaining])

        for lot_qty, lot_price, lot_ts, lot_cost in open_lots:
            if abs(lot_qty) <= _QTY_EPS:
                continue
            residual_lots.append(
                OpenLot(
                    instrument=instrument,
                    direction="long" if lot_qty > 0 else "short",
                    quantity=abs(float(lot_qty)),
                    entry_price=float(lot_price),
                    entry_time=lot_ts,
                    entry_cost=float(lot_cost),
                )
            )

    return round_trips, residual_lots


def _coerce_timestamp_to_index(ts: Any, index: pd.Index) -> pd.Timestamp:
    """Align a timestamp-like value to a price index timezone."""
    stamp = pd.Timestamp(ts)
    if isinstance(index, pd.DatetimeIndex):
        if index.tz is not None:
            if stamp.tzinfo is None:
                return stamp.tz_localize(index.tz)
            return stamp.tz_convert(index.tz)
        if stamp.tzinfo is not None:
            return stamp.tz_localize(None)
    return stamp


def _extract_price_frames(
    prices: pd.DataFrame | None,
) -> tuple[pd.DataFrame | None, pd.DataFrame | None, pd.DataFrame | None]:
    """Return close/high/low frames from either MultiIndex OHLC prices or a close-only frame."""
    if prices is None or prices.empty:
        return None, None, None

    if isinstance(prices.columns, pd.MultiIndex) and prices.columns.nlevels >= 2:
        fields = prices.columns.get_level_values(1)

        def _field_frame(field: str) -> pd.DataFrame | None:
            if field not in fields:
                return None
            frame = cast(pd.DataFrame, prices.xs(field, axis=1, level=1))
            return frame.sort_index()

        close = _field_frame("close")
        if close is None:
            close = _field_frame("adj_close")
        high = _field_frame("high")
        low = _field_frame("low")
        if close is None and high is None and low is None:
            return None, None, None
        if close is None:
            # Last-resort fallback keeps excursion metrics available even on
            # degraded datasets; price-path accuracy then matches close-only data.
            close = high if high is not None else low
        if high is None:
            high = close
        if low is None:
            low = close
        return close, high, low

    close = prices.sort_index()
    return close, close, close


# ── Analyzer ──────────────────────────────────────────────────────────


class RoundTripAnalyzer:
    """
    Canonical trade-level analytics from blotter data.

    All metrics (round-trips, holding periods, turnover, win/loss stats)
    come from the same FIFO matching, ensuring mutual consistency.
    """

    def __init__(
        self,
        trades_df: pd.DataFrame | None,
        returns: pd.Series,
        initial_capital: float = 100_000.0,
        prices: pd.DataFrame | None = None,
        *,
        fill_at: str | None = None,
    ):
        """
        Args:
            trades_df: blotter frame with ``Timestamp``, ``Instrument``, ``Side``
                ("buy"/"sell"), ``Quantity`` (unsigned) and ``Price`` (fill price);
                ``TransactionCost`` and ``TradeValue`` are optional.
            returns: per-period portfolio returns (NAV, turnover and day counts).
            initial_capital: starting NAV for the return series.
            prices: bars for the excursions, either MultiIndex columns
                (instrument, field) with ``high``/``low`` or a close-only frame.
                Trade timestamps must be the bar timestamps of this frame.
            fill_at: "open" or "close", when the fills happened inside their bar.
                Required with ``prices``: the analyzer never guesses it.
        """
        if fill_at is not None:
            fill_at = str(fill_at).strip().lower()
            if fill_at not in {"open", "close"}:
                raise ValueError(f"fill_at must be 'open' or 'close', got {fill_at!r}")
        elif prices is not None:
            raise ValueError(
                "fill_at is required with prices: pass 'close' when fills happen at the "
                "bar close and 'open' when they happen at the bar open"
            )
        self._fill_at = fill_at
        self._returns = returns
        self._initial_capital = initial_capital
        self._trades_df = trades_df
        self._prices = prices
        self._price_close, self._price_high, self._price_low = _extract_price_frames(prices)

        # NAV series
        self._nav = (1 + returns).cumprod() * initial_capital

        # FIFO matching
        if trades_df is not None and not trades_df.empty:
            self._raw_trades = trades_df.copy()
            self._raw_trades["Timestamp"] = pd.to_datetime(self._raw_trades["Timestamp"])
            self._raw_trades = self._raw_trades.sort_values("Timestamp", kind="stable")
            self._round_trip_list, self._open_lot_list = _fifo_match_with_open_lots(trades_df)
        else:
            self._raw_trades = pd.DataFrame()
            self._round_trip_list = []
            self._open_lot_list = []

        self._rt_df: pd.DataFrame | None = None
        self._open_lots_df: pd.DataFrame | None = None

    # ── Round-trip DataFrame ──────────────────────────────────────────

    @property
    def round_trips(self) -> pd.DataFrame:
        """DataFrame of all completed round-trips."""
        if self._rt_df is None:
            if not self._round_trip_list:
                self._rt_df = pd.DataFrame(
                    columns=[
                        "instrument",
                        "direction",
                        "quantity",
                        "entry_price",
                        "exit_price",
                        "entry_time",
                        "exit_time",
                        "entry_cost",
                        "exit_cost",
                        "pnl_gross",
                        "pnl_net",
                        "holding_days",
                        "return_pct",
                        "mfe_pct",
                        "mae_pct",
                    ]
                )
            else:
                rt_df = pd.DataFrame(
                    [
                        {
                            "instrument": rt.instrument,
                            "direction": rt.direction,
                            "quantity": rt.quantity,
                            "entry_price": rt.entry_price,
                            "exit_price": rt.exit_price,
                            "entry_time": rt.entry_time,
                            "exit_time": rt.exit_time,
                            "entry_cost": rt.entry_cost,
                            "exit_cost": rt.exit_cost,
                            "pnl_gross": rt.pnl_gross,
                            "pnl_net": rt.pnl_net,
                            "holding_days": rt.holding_days,
                            "return_pct": rt.return_pct,
                        }
                        for rt in self._round_trip_list
                    ]
                )
                self._rt_df = self._attach_excursion_columns(rt_df)
        return self._rt_df

    def _slice_trade_path(
        self,
        frame: pd.DataFrame | None,
        instrument: str,
        entry_time: object,
        exit_time: object,
    ) -> pd.Series:
        """Return the bars of one instrument that lie between the entry and exit fills.

        A close fill comes after its bar's high and low: the entry bar is left out
        and the exit bar is kept. An open fill comes before them: the entry bar is
        kept and the exit bar is left out.
        """
        if frame is None or instrument not in frame.columns:
            return pd.Series(dtype=float)

        series = pd.to_numeric(frame[instrument], errors="coerce").dropna()
        if series.empty:
            return pd.Series(dtype=float)

        start = _coerce_timestamp_to_index(entry_time, series.index)
        end = _coerce_timestamp_to_index(exit_time, series.index)
        if start > end:
            start, end = end, start
        if self._fill_at == "close":
            held = (series.index > start) & (series.index <= end)
        else:
            held = (series.index >= start) & (series.index < end)
        return series.loc[held]

    def _compute_excursion_pair(
        self,
        instrument: str,
        direction: str,
        entry_price: float,
        exit_price: float,
        entry_time: object,
        exit_time: object,
    ) -> tuple[float, float]:
        """Return trade-level MFE/MAE as decimal returns relative to entry price.

        The path is the two fill prices plus the highs and lows of the bars held
        between them. Without bars, only the fill prices remain.
        """
        if not np.isfinite(entry_price) or entry_price <= 0:
            return np.nan, np.nan

        high_path = self._slice_trade_path(self._price_high, instrument, entry_time, exit_time)
        low_path = self._slice_trade_path(self._price_low, instrument, entry_time, exit_time)

        if high_path.empty:
            high_path = low_path
        if low_path.empty:
            low_path = high_path

        # Both fills are prices the position traded at, so the path always holds them.
        fills = [entry_price] + ([exit_price] if np.isfinite(exit_price) else [])
        highest = float(max([*high_path.tolist(), *fills]))
        lowest = float(min([*low_path.tolist(), *fills]))

        if direction == "short":
            mfe_pct = (entry_price - lowest) / entry_price
            mae_pct = (entry_price - highest) / entry_price
        else:
            mfe_pct = (highest - entry_price) / entry_price
            mae_pct = (lowest - entry_price) / entry_price

        return float(mfe_pct), float(mae_pct)

    def _attach_excursion_columns(self, rt_df: pd.DataFrame) -> pd.DataFrame:
        """Attach canonical MFE/MAE columns to completed round trips."""
        if rt_df.empty:
            rt_df["mfe_pct"] = pd.Series(dtype=float)
            rt_df["mae_pct"] = pd.Series(dtype=float)
            return rt_df

        mfe_values: list[float] = []
        mae_values: list[float] = []
        for row in rt_df.itertuples(index=False):
            mfe_pct, mae_pct = self._compute_excursion_pair(
                instrument=cast(str, row.instrument),
                direction=cast(str, row.direction),
                entry_price=float(cast(float, row.entry_price)),
                exit_price=float(cast(float, row.exit_price)),
                entry_time=row.entry_time,
                exit_time=row.exit_time,
            )
            mfe_values.append(mfe_pct)
            mae_values.append(mae_pct)

        enriched = rt_df.copy()
        enriched["mfe_pct"] = mfe_values
        enriched["mae_pct"] = mae_values
        return enriched

    @property
    def open_lots(self) -> pd.DataFrame:
        """DataFrame of residual FIFO lots still open at the end."""
        if self._open_lots_df is None:
            if not self._open_lot_list:
                self._open_lots_df = pd.DataFrame(
                    columns=[
                        "instrument",
                        "direction",
                        "quantity",
                        "entry_price",
                        "entry_time",
                        "entry_cost",
                    ]
                )
            else:
                self._open_lots_df = pd.DataFrame(
                    [
                        {
                            "instrument": lot.instrument,
                            "direction": lot.direction,
                            "quantity": lot.quantity,
                            "entry_price": lot.entry_price,
                            "entry_time": lot.entry_time,
                            "entry_cost": lot.entry_cost,
                        }
                        for lot in self._open_lot_list
                    ]
                )
        return self._open_lots_df

    @staticmethod
    def _bucket_summary(rt: pd.DataFrame) -> dict[str, Any]:
        """Aggregate completed round-trips for one bucket."""
        if rt.empty:
            return {
                "round_trips": 0,
                "gross_profit": 0.0,
                "gross_loss": 0.0,
                "net_profit": 0.0,
                "total_cost": 0.0,
                "profit_factor": 0.0,
                "win_rate": 0.0,
                "avg_trade": 0.0,
                "avg_win": 0.0,
                "avg_loss": 0.0,
                "largest_win": 0.0,
                "largest_loss": 0.0,
                "avg_holding_days": 0.0,
                "total_quantity": 0.0,
            }

        pnl_net = rt["pnl_net"]
        wins = pnl_net[pnl_net > 0]
        losses = pnl_net[pnl_net <= 0]
        gross_profit = float(wins.sum()) if len(wins) else 0.0
        gross_loss = float(losses.sum()) if len(losses) else 0.0
        total_cost = float((rt["entry_cost"] + rt["exit_cost"]).sum())
        return {
            "round_trips": int(len(rt)),
            "gross_profit": gross_profit,
            "gross_loss": gross_loss,
            "net_profit": float(pnl_net.sum()),
            "total_cost": total_cost,
            "profit_factor": (gross_profit / abs(gross_loss))
            if gross_loss != 0
            else (float("inf") if gross_profit > 0 else 0.0),
            "win_rate": float((pnl_net > 0).mean()) if len(rt) else 0.0,
            "avg_trade": float(pnl_net.mean()),
            "avg_win": float(wins.mean()) if len(wins) else 0.0,
            "avg_loss": float(losses.mean()) if len(losses) else 0.0,
            "largest_win": float(wins.max()) if len(wins) else 0.0,
            "largest_loss": float(losses.min()) if len(losses) else 0.0,
            "avg_holding_days": float(rt["holding_days"].mean()) if "holding_days" in rt else 0.0,
            "total_quantity": float(rt["quantity"].sum()) if "quantity" in rt else 0.0,
        }

    def summary_by_direction(self) -> dict[str, dict[str, Any]]:
        """Return MultiCharts-style all/long/short round-trip summaries."""
        rt = self.round_trips
        return {
            "all": self._bucket_summary(rt),
            "long": self._bucket_summary(rt[rt["direction"] == "long"]),
            "short": self._bucket_summary(rt[rt["direction"] == "short"]),
        }

    def instrument_summary(self) -> pd.DataFrame:
        """Per-instrument realized FIFO P&L summary."""
        rt = self.round_trips
        if rt.empty:
            return pd.DataFrame(
                columns=[
                    "instrument",
                    "round_trips",
                    "net_profit",
                    "gross_profit",
                    "gross_loss",
                    "profit_factor",
                    "win_rate",
                    "avg_trade",
                    "avg_holding_days",
                ]
            )

        rows = []
        for instrument, group in rt.groupby("instrument", sort=True):
            stats = self._bucket_summary(group)
            rows.append({"instrument": instrument, **stats})
        return pd.DataFrame(rows)

    # ── NAV-based metrics ─────────────────────────────────────────────

    def _nav_metrics(self) -> dict[str, Any]:
        nav = self._nav
        final = float(nav.iloc[-1]) if len(nav) > 0 else self._initial_capital
        net_profit = final - self._initial_capital
        peak = nav.cummax()
        dd_dollar = nav - peak
        return {
            "net_profit": net_profit,
            "net_profit_pct": net_profit / self._initial_capital if self._initial_capital else 0,
            "max_dd_dollar": float(dd_dollar.min()),
        }

    # ── Trade counts ──────────────────────────────────────────────────

    def _trade_counts(self) -> dict[str, Any]:
        df = self._raw_trades
        if df.empty:
            return {
                "total_trades": 0,
                "total_buy_trades": 0,
                "total_sell_trades": 0,
                "instruments": 0,
            }
        return {
            "total_trades": len(df),
            "total_buy_trades": int((df["Side"].str.lower() == "buy").sum()),
            "total_sell_trades": int((df["Side"].str.lower() == "sell").sum()),
            "instruments": int(df["Instrument"].nunique()),
        }

    # ── Volume & Turnover (dollar-based, from actual trades) ──────────

    def _volume_and_turnover(self) -> dict[str, Any]:
        df = self._raw_trades
        if df.empty:
            return {
                "total_volume": 0.0,
                "total_lots": 0.0,
                "avg_trade_size": 0.0,
                "daily_turnover_pct": 0.0,
                "annualized_turnover_pct": 0.0,
            }

        # Dollar volume from actual fills
        if "TradeValue" in df.columns:
            total_volume = float(df["TradeValue"].abs().sum())
        else:
            total_volume = float((df["Quantity"] * df["Price"]).abs().sum())

        total_lots = float(df["Quantity"].abs().sum())

        # Historical average-NAV convention, kept separate from daily pre-trade turnover.
        avg_nav = float(self._nav.mean())

        # Number of trading days in the period
        n_days = len(self._returns)

        # One-way turnover: total_bought / avg_nav
        # (we use total_volume / 2 because buy+sell are symmetric for round-trips)
        half_volume = total_volume / 2.0

        # Daily turnover rate
        daily_turnover = (half_volume / avg_nav / n_days) if (avg_nav > 0 and n_days > 0) else 0.0

        if isinstance(self._returns.index, pd.DatetimeIndex) and len(self._returns.index) >= 2:
            years = max((self._returns.index[-1] - self._returns.index[0]).days / 365.25, 1e-9)
        else:
            years = n_days / 252.0 if n_days > 0 else 0.0
        annual_turnover = (half_volume / avg_nav / years) if (avg_nav > 0 and years > 0) else 0.0

        return {
            "total_volume": total_volume,
            "total_lots": total_lots,
            "avg_trade_size": total_volume / len(df) if len(df) > 0 else 0.0,
            "daily_turnover_pct": daily_turnover * 100,
            "annualized_turnover_pct": annual_turnover * 100,
            "turnover_basis": "half gross / average NAV / elapsed years",
        }

    # ── Commission ────────────────────────────────────────────────────

    def _commission_stats(self) -> dict[str, Any]:
        df = self._raw_trades
        if df.empty or "TransactionCost" not in df.columns:
            return {"total_commission": 0.0, "commission_pct": 0.0}

        total_comm = float(df["TransactionCost"].sum())
        if "TradeValue" in df.columns:
            total_vol = float(df["TradeValue"].abs().sum())
        else:
            total_vol = float((df["Quantity"] * df["Price"]).abs().sum())
        return {
            "total_commission": total_comm,
            "commission_pct": (total_comm / total_vol * 100) if total_vol > 0 else 0.0,
        }

    # ── Round-trip statistics ─────────────────────────────────────────

    def _round_trip_stats(self) -> dict[str, Any]:
        rt = self.round_trips
        n_rt = len(rt)
        if n_rt == 0:
            return {
                "total_round_trips": 0,
                "win_rate_trade": 0.0,
                "expectancy": 0.0,
                "largest_win": 0.0,
                "largest_loss": 0.0,
                "avg_win_dollar": 0.0,
                "avg_loss_dollar": 0.0,
                "avg_win_pct": 0.0,
                "avg_loss_pct": 0.0,
                "profit_factor_trade": 0.0,
                "avg_gain_loss_ratio_trade": 0.0,
                "avg_pnl_per_trade": 0.0,
                "max_consecutive_wins_trade": 0,
                "max_consecutive_losses_trade": 0,
                "long_round_trips": 0,
                "short_round_trips": 0,
                "long_win_rate": 0.0,
                "short_win_rate": 0.0,
            }

        pnl = rt["pnl_net"]
        wins = pnl[pnl > 0]
        losses = pnl[pnl <= 0]

        long_rt = rt[rt["direction"] == "long"]
        short_rt = rt[rt["direction"] == "short"]

        gross_wins = float(wins.sum()) if len(wins) > 0 else 0.0
        gross_losses = float(losses.sum()) if len(losses) > 0 else 0.0
        avg_win = float(wins.mean()) if len(wins) > 0 else 0.0
        avg_loss = float(losses.mean()) if len(losses) > 0 else 0.0
        if avg_loss < 0:
            avg_gain_loss = avg_win / abs(avg_loss)
        elif avg_win > 0:
            avg_gain_loss = float("inf")
        else:
            avg_gain_loss = 0.0

        ordered = rt.sort_values("exit_time") if "exit_time" in rt.columns else rt
        outcomes = (ordered["pnl_net"] > 0).tolist()

        def _max_consecutive(target: bool) -> int:
            current = 0
            best = 0
            for is_win in outcomes:
                if is_win == target:
                    current += 1
                    best = max(best, current)
                else:
                    current = 0
            return best

        return {
            "total_round_trips": n_rt,
            "win_rate_trade": len(wins) / n_rt if n_rt > 0 else 0.0,
            "expectancy": float(pnl.mean()),
            "largest_win": float(wins.max()) if len(wins) > 0 else 0.0,
            "largest_loss": float(losses.min()) if len(losses) > 0 else 0.0,
            "avg_win_dollar": avg_win,
            "avg_loss_dollar": avg_loss,
            "avg_win_pct": float(rt.loc[pnl > 0, "return_pct"].mean()) if len(wins) > 0 else 0.0,
            "avg_loss_pct": float(rt.loc[pnl <= 0, "return_pct"].mean())
            if len(losses) > 0
            else 0.0,
            "profit_factor_trade": (gross_wins / abs(gross_losses))
            if gross_losses != 0
            else float("inf"),
            "avg_gain_loss_ratio_trade": avg_gain_loss,
            "avg_pnl_per_trade": float(pnl.mean()),
            "max_consecutive_wins_trade": _max_consecutive(True),
            "max_consecutive_losses_trade": _max_consecutive(False),
            "long_round_trips": len(long_rt),
            "short_round_trips": len(short_rt),
            "long_win_rate": float((long_rt["pnl_net"] > 0).mean()) if len(long_rt) > 0 else 0.0,
            "short_win_rate": float((short_rt["pnl_net"] > 0).mean()) if len(short_rt) > 0 else 0.0,
        }

    # ── Holding period statistics ─────────────────────────────────────

    def _holding_period_stats(self) -> dict[str, Any]:
        rt = self.round_trips
        if len(rt) == 0:
            return {
                "avg_holding_days": 0.0,
                "median_holding_days": 0.0,
                "max_holding_days": 0.0,
                "min_holding_days": 0.0,
                "avg_holding_winners": 0.0,
                "avg_holding_losers": 0.0,
            }

        days = rt["holding_days"]
        wins = rt[rt["pnl_net"] > 0]["holding_days"]
        losses = rt[rt["pnl_net"] <= 0]["holding_days"]

        return {
            "avg_holding_days": float(days.mean()),
            "median_holding_days": float(days.median()),
            "max_holding_days": float(days.max()),
            "min_holding_days": float(days.min()),
            "avg_holding_winners": float(wins.mean()) if len(wins) > 0 else 0.0,
            "avg_holding_losers": float(losses.mean()) if len(losses) > 0 else 0.0,
        }

    def _excursion_stats(self) -> dict[str, Any]:
        """Trade excursion metrics computed from intratrade price paths."""
        rt = self.round_trips
        if len(rt) == 0:
            return {
                "avg_mfe_pct": 0.0,
                "median_mfe_pct": 0.0,
                "max_mfe_pct": 0.0,
                "avg_mae_pct": 0.0,
                "median_mae_pct": 0.0,
                "worst_mae_pct": 0.0,
            }

        mfe = pd.to_numeric(cast(pd.Series, rt.get("mfe_pct")), errors="coerce").dropna()
        mae = pd.to_numeric(cast(pd.Series, rt.get("mae_pct")), errors="coerce").dropna()
        if mfe.empty or mae.empty:
            return {
                "avg_mfe_pct": np.nan,
                "median_mfe_pct": np.nan,
                "max_mfe_pct": np.nan,
                "avg_mae_pct": np.nan,
                "median_mae_pct": np.nan,
                "worst_mae_pct": np.nan,
            }

        return {
            "avg_mfe_pct": float(mfe.mean()),
            "median_mfe_pct": float(mfe.median()),
            "max_mfe_pct": float(mfe.max()),
            "avg_mae_pct": float(mae.mean()),
            "median_mae_pct": float(mae.median()),
            "worst_mae_pct": float(mae.min()),
        }

    # ── Consistency cross-checks ──────────────────────────────────────

    def _cross_checks(self) -> dict[str, Any]:
        """
        Cross-validation that the numbers tell a coherent story.

        Checks:
          1. trade coverage vs FIFO lot-level round-trips
          2. sum(round_trip quantities × avg_price) ≈ total_volume / 2
          3. avg_holding_days × round_trips / track record estimates lot overlap
        """
        tc = self._trade_counts()
        rt_stats = self._round_trip_stats()
        vol = self._volume_and_turnover()
        hp = self._holding_period_stats()

        checks: dict[str, Any] = {}

        # Only the conservation checks are actionable. Preserve the legacy count diagnostic.
        def amounts(items: pd.DataFrame, column: str) -> pd.Series:
            return items.groupby(column)["quantity"].sum() if len(items) else pd.Series(dtype=float)

        closed = self.round_trips
        opened = self.open_lots
        raw = self._raw_trades
        totals = raw.groupby("Instrument")["Quantity"].sum() if len(raw) else pd.Series(dtype=float)
        accounted = (2 * amounts(closed, "instrument")).add(
            amounts(opened, "instrument"), fill_value=0
        )
        difference = totals.subtract(accounted, fill_value=0)
        checks["fifo_quantity_consistent"] = bool(
            (
                difference.abs() <= 1e-8 + 1e-10 * totals.reindex(difference.index, fill_value=0)
            ).all()
        )
        paid = raw["TransactionCost"].sum() if "TransactionCost" in raw else 0
        allocated = closed.entry_cost.sum() + closed.exit_cost.sum() + opened.entry_cost.sum()
        checks["fifo_fees_consistent"] = bool(np.isclose(paid, allocated, atol=1e-8, rtol=1e-10))
        checks["count_heuristic_only"] = True
        # Check 1: trade count vs round-trips ratio.
        #
        # One sale may close many lots. This ratio is descriptive only.
        n_trades = tc["total_trades"]
        n_rt = rt_stats["total_round_trips"]
        expected_trades = n_rt * 2
        if n_trades > 0 and n_rt > 0:
            ratio = n_trades / expected_trades
            trades_per_round_trip = n_trades / n_rt
            checks["expected_trade_count_2x_rt"] = int(expected_trades)
            checks["trade_to_rt_ratio"] = round(ratio, 2)
            checks["trades_per_round_trip"] = round(trades_per_round_trip, 2)
            checks["trade_rt_consistent"] = 0.85 <= ratio <= 1.15
            checks["round_trip_granularity"] = "fifo_lot_level"
            checks["round_trip_interpretation"] = (
                "FIFO lot-level matching; weight-based rebalances can create "
                "many partial lot matches from one fill."
            )
        else:
            checks["expected_trade_count_2x_rt"] = 0
            checks["trade_to_rt_ratio"] = 0.0
            checks["trades_per_round_trip"] = 0.0
            checks["trade_rt_consistent"] = n_trades == 0
            checks["round_trip_granularity"] = "fifo_lot_level"
            checks["round_trip_interpretation"] = "No completed FIFO lot round-trips."

        # Check 2: RT notional vs blotter volume
        rt = self.round_trips
        if len(rt) > 0 and vol["total_volume"] > 0:
            rt_notional = float(
                (rt["quantity"] * (rt["entry_price"] + rt["exit_price"]) / 2).sum() * 2
            )
            vol_ratio = rt_notional / vol["total_volume"]
            checks["volume_consistency_ratio"] = round(vol_ratio, 2)
            checks["volume_consistent"] = 0.5 <= vol_ratio <= 2.0
        else:
            checks["volume_consistency_ratio"] = 0.0
            checks["volume_consistent"] = True

        # Check 3: holding period vs track record
        n_days = len(self._returns)
        if n_rt > 0 and n_days > 0 and hp["avg_holding_days"] > 0:
            # With avg_holding × n_rt positions, total position-days = avg_hold × n_rt
            # vs track record = n_days. Ratio > 1 means overlapping positions
            # (ok for multi-instrument)
            overlap = (hp["avg_holding_days"] * n_rt) / n_days
            checks["rt_position_day_load"] = round(overlap, 2)
            checks["position_overlap_ratio"] = checks["rt_position_day_load"]
        else:
            checks["rt_position_day_load"] = 0.0
            checks["position_overlap_ratio"] = 0.0

        return checks

    # ── Full summary ──────────────────────────────────────────────────

    def summary(self) -> dict[str, Any]:
        """
        Complete trade-level analytics dict.

        Flat keys from every section, for example 'net_profit',
        'avg_holding_days', 'annualized_turnover_pct' and 'avg_mfe_pct'.
        """
        result: dict[str, Any] = {}
        result.update(self._nav_metrics())
        result.update(self._trade_counts())
        result.update(self._volume_and_turnover())
        result.update(self._commission_stats())
        result.update(self._round_trip_stats())
        result.update(self._holding_period_stats())
        result.update(self._excursion_stats())
        result.update(self._cross_checks())
        return result

    def holding_periods_list(self) -> list[float]:
        """List of holding periods in days (for histogram plots)."""
        rt = self.round_trips
        if len(rt) == 0:
            return []
        return rt["holding_days"].tolist()

    def pnl_series(self) -> pd.Series:
        """P&L per round-trip as a Series (for distribution plots)."""
        rt = self.round_trips
        if len(rt) == 0:
            return pd.Series(dtype=float)
        return rt["pnl_net"].reset_index(drop=True)

    def pnl_with_timestamps(self) -> pd.DataFrame:
        """P&L per round-trip with exit timestamps (for time-series plots)."""
        rt = self.round_trips
        if len(rt) == 0:
            return pd.DataFrame(columns=["Timestamp", "Instrument", "PnL"])
        return (
            rt[["exit_time", "instrument", "pnl_net"]]
            .rename(
                columns={
                    "exit_time": "Timestamp",
                    "instrument": "Instrument",
                    "pnl_net": "PnL",
                }
            )
            .reset_index(drop=True)
        )
