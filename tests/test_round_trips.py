# QuantJourney Backtester
# Copyright (c) 2026 QuantJourney.
# Licensed under the Apache License 2.0.

"""
Tests for RoundTripAnalyzer — canonical FIFO trade matching engine.

Covers:
  - Simple long round-trips
  - Short round-trips
  - Multiple instruments
  - Partial fills / scaling trades
  - Holding period accuracy
  - Dollar-based turnover
  - Commission allocation
  - Cross-validation checks
  - Edge cases (empty blotter, single trade, zero position)
  - Trade excursions (MFE / MAE) and the fill timing
  - The blotter of the order engine as input
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from backtester.portfolio.calc.round_trips import RoundTripAnalyzer

# ── Helpers ──────────────────────────────────────────────────────────


def _make_trades(records: list[dict]) -> pd.DataFrame:
    """Build a trades DataFrame from a list of dicts."""
    df = pd.DataFrame(records)
    if "TransactionCost" not in df.columns:
        df["TransactionCost"] = 0.0
    if "TradeValue" not in df.columns:
        df["TradeValue"] = df["Quantity"] * df["Price"]
    return df


def _make_returns(n: int = 252, start: str = "2024-01-02") -> pd.Series:
    rng = np.random.default_rng(42)
    dates = pd.bdate_range(start, periods=n, freq="B")
    return pd.Series(rng.normal(0.0005, 0.015, n), index=dates, name="returns")


# ── Basic Long Round-Trips ───────────────────────────────────────────


class TestLongRoundTrips:
    def test_single_buy_sell(self):
        trades = _make_trades(
            [
                {
                    "Timestamp": "2024-01-02",
                    "Instrument": "AAPL",
                    "Side": "buy",
                    "Quantity": 100,
                    "Price": 150.0,
                },
                {
                    "Timestamp": "2024-02-01",
                    "Instrument": "AAPL",
                    "Side": "sell",
                    "Quantity": 100,
                    "Price": 160.0,
                },
            ]
        )
        ret = _make_returns()
        analyzer = RoundTripAnalyzer(trades, ret)

        rt = analyzer.round_trips
        assert len(rt) == 1
        assert rt.iloc[0]["direction"] == "long"
        assert rt.iloc[0]["quantity"] == 100
        assert rt.iloc[0]["entry_price"] == 150.0
        assert rt.iloc[0]["exit_price"] == 160.0
        assert rt.iloc[0]["pnl_gross"] == pytest.approx(1000.0)  # 100 × (160-150)
        assert rt.iloc[0]["holding_days"] == 30  # Jan 2 → Feb 1

    def test_multiple_round_trips(self):
        trades = _make_trades(
            [
                {
                    "Timestamp": "2024-01-02",
                    "Instrument": "AAPL",
                    "Side": "buy",
                    "Quantity": 100,
                    "Price": 150.0,
                },
                {
                    "Timestamp": "2024-01-15",
                    "Instrument": "AAPL",
                    "Side": "sell",
                    "Quantity": 100,
                    "Price": 155.0,
                },
                {
                    "Timestamp": "2024-02-01",
                    "Instrument": "AAPL",
                    "Side": "buy",
                    "Quantity": 50,
                    "Price": 145.0,
                },
                {
                    "Timestamp": "2024-03-01",
                    "Instrument": "AAPL",
                    "Side": "sell",
                    "Quantity": 50,
                    "Price": 148.0,
                },
            ]
        )
        ret = _make_returns()
        analyzer = RoundTripAnalyzer(trades, ret)

        rt = analyzer.round_trips
        assert len(rt) == 2
        assert rt.iloc[0]["pnl_gross"] == pytest.approx(500.0)  # 100 × 5
        assert rt.iloc[1]["pnl_gross"] == pytest.approx(150.0)  # 50 × 3

    def test_scaling_in(self):
        """Buy in two lots, sell all at once → 2 round-trips (FIFO)."""
        trades = _make_trades(
            [
                {
                    "Timestamp": "2024-01-02",
                    "Instrument": "AAPL",
                    "Side": "buy",
                    "Quantity": 50,
                    "Price": 150.0,
                },
                {
                    "Timestamp": "2024-01-10",
                    "Instrument": "AAPL",
                    "Side": "buy",
                    "Quantity": 50,
                    "Price": 155.0,
                },
                {
                    "Timestamp": "2024-02-01",
                    "Instrument": "AAPL",
                    "Side": "sell",
                    "Quantity": 100,
                    "Price": 160.0,
                },
            ]
        )
        ret = _make_returns()
        analyzer = RoundTripAnalyzer(trades, ret)

        rt = analyzer.round_trips
        assert len(rt) == 2  # FIFO: first 50 @ 150, then 50 @ 155
        assert rt.iloc[0]["entry_price"] == 150.0
        assert rt.iloc[0]["pnl_gross"] == pytest.approx(500.0)  # 50 × 10
        assert rt.iloc[1]["entry_price"] == 155.0
        assert rt.iloc[1]["pnl_gross"] == pytest.approx(250.0)  # 50 × 5

    def test_float_epsilon_flatten_leaves_no_phantom_residual_lot(self):
        """A closing trade quantity that differs from the lot by float
        epsilon (e.g. from an upstream weight * capital / price division)
        must fully close the lot, not leave a dust-sized phantom lot open.
        """
        trades = _make_trades(
            [
                {
                    "Timestamp": "2024-01-02",
                    "Instrument": "AAPL",
                    "Side": "buy",
                    "Quantity": 100.0,
                    "Price": 150.0,
                },
                {
                    "Timestamp": "2024-01-10",
                    "Instrument": "AAPL",
                    "Side": "sell",
                    "Quantity": 100.0 + 2**-40,  # epsilon larger than the lot
                    "Price": 155.0,
                },
            ]
        )
        ret = _make_returns()
        analyzer = RoundTripAnalyzer(trades, ret)

        assert len(analyzer.round_trips) == 1
        assert analyzer.round_trips.iloc[0]["quantity"] == pytest.approx(100.0)
        assert analyzer.open_lots.empty

    def test_large_partial_close_keeps_the_real_residual_lot(self):
        """A residual far above dust must stay open, however large the lot.
        math.isclose's default relative tolerance (1e-9) would treat 5 units of
        a 1e10-unit lot as equal and drop them.
        """
        trades = _make_trades(
            [
                {
                    "Timestamp": "2024-01-02",
                    "Instrument": "AAPL",
                    "Side": "buy",
                    "Quantity": 1e10,
                    "Price": 1.0,
                },
                {
                    "Timestamp": "2024-01-10",
                    "Instrument": "AAPL",
                    "Side": "sell",
                    "Quantity": 1e10 - 5,
                    "Price": 1.1,
                },
            ]
        )
        analyzer = RoundTripAnalyzer(trades, _make_returns())

        assert len(analyzer.round_trips) == 1
        assert analyzer.round_trips.iloc[0]["quantity"] == pytest.approx(1e10 - 5, abs=1e-6)
        assert len(analyzer.open_lots) == 1
        assert analyzer.open_lots.iloc[0]["quantity"] == pytest.approx(5.0, abs=1e-6)


# ── Short Round-Trips ────────────────────────────────────────────────


class TestShortRoundTrips:
    def test_single_short(self):
        trades = _make_trades(
            [
                {
                    "Timestamp": "2024-01-02",
                    "Instrument": "AAPL",
                    "Side": "sell",
                    "Quantity": 100,
                    "Price": 160.0,
                },
                {
                    "Timestamp": "2024-02-01",
                    "Instrument": "AAPL",
                    "Side": "buy",
                    "Quantity": 100,
                    "Price": 150.0,
                },
            ]
        )
        ret = _make_returns()
        analyzer = RoundTripAnalyzer(trades, ret)

        rt = analyzer.round_trips
        assert len(rt) == 1
        assert rt.iloc[0]["direction"] == "short"
        assert rt.iloc[0]["pnl_gross"] == pytest.approx(1000.0)  # short: (160-150) × 100

    def test_losing_short(self):
        trades = _make_trades(
            [
                {
                    "Timestamp": "2024-01-02",
                    "Instrument": "TSLA",
                    "Side": "sell",
                    "Quantity": 50,
                    "Price": 200.0,
                },
                {
                    "Timestamp": "2024-01-20",
                    "Instrument": "TSLA",
                    "Side": "buy",
                    "Quantity": 50,
                    "Price": 220.0,
                },
            ]
        )
        ret = _make_returns()
        analyzer = RoundTripAnalyzer(trades, ret)

        rt = analyzer.round_trips
        assert len(rt) == 1
        assert rt.iloc[0]["pnl_gross"] == pytest.approx(-1000.0)  # shorted at 200, covered at 220


# ── Commission Handling ──────────────────────────────────────────────


class TestCommission:
    def test_commission_deducted(self):
        trades = _make_trades(
            [
                {
                    "Timestamp": "2024-01-02",
                    "Instrument": "AAPL",
                    "Side": "buy",
                    "Quantity": 100,
                    "Price": 150.0,
                    "TransactionCost": 5.0,
                },
                {
                    "Timestamp": "2024-02-01",
                    "Instrument": "AAPL",
                    "Side": "sell",
                    "Quantity": 100,
                    "Price": 160.0,
                    "TransactionCost": 5.0,
                },
            ]
        )
        ret = _make_returns()
        analyzer = RoundTripAnalyzer(trades, ret)

        rt = analyzer.round_trips
        assert rt.iloc[0]["pnl_gross"] == pytest.approx(1000.0)
        assert rt.iloc[0]["pnl_net"] == pytest.approx(990.0)  # 1000 - 5 - 5
        assert rt.iloc[0]["entry_cost"] == pytest.approx(5.0)
        assert rt.iloc[0]["exit_cost"] == pytest.approx(5.0)


# ── Multi-Instrument ─────────────────────────────────────────────────


class TestMultiInstrument:
    def test_two_instruments(self):
        trades = _make_trades(
            [
                {
                    "Timestamp": "2024-01-02",
                    "Instrument": "AAPL",
                    "Side": "buy",
                    "Quantity": 100,
                    "Price": 150.0,
                },
                {
                    "Timestamp": "2024-01-02",
                    "Instrument": "MSFT",
                    "Side": "buy",
                    "Quantity": 50,
                    "Price": 300.0,
                },
                {
                    "Timestamp": "2024-02-01",
                    "Instrument": "AAPL",
                    "Side": "sell",
                    "Quantity": 100,
                    "Price": 155.0,
                },
                {
                    "Timestamp": "2024-02-01",
                    "Instrument": "MSFT",
                    "Side": "sell",
                    "Quantity": 50,
                    "Price": 310.0,
                },
            ]
        )
        ret = _make_returns()
        analyzer = RoundTripAnalyzer(trades, ret)

        rt = analyzer.round_trips
        assert len(rt) == 2
        instruments = set(rt["instrument"])
        assert instruments == {"AAPL", "MSFT"}


# ── Structured Report Inputs ─────────────────────────────────────────


class TestReportInputs:
    def test_directional_summary_open_lots_and_instrument_summary(self):
        trades = _make_trades(
            [
                {
                    "Timestamp": "2024-01-02",
                    "Instrument": "AAPL",
                    "Side": "buy",
                    "Quantity": 100,
                    "Price": 100.0,
                    "TransactionCost": 1.0,
                },
                {
                    "Timestamp": "2024-01-10",
                    "Instrument": "AAPL",
                    "Side": "sell",
                    "Quantity": 100,
                    "Price": 110.0,
                    "TransactionCost": 1.0,
                },
                {
                    "Timestamp": "2024-02-01",
                    "Instrument": "MSFT",
                    "Side": "sell",
                    "Quantity": 20,
                    "Price": 200.0,
                    "TransactionCost": 1.0,
                },
                {
                    "Timestamp": "2024-02-10",
                    "Instrument": "MSFT",
                    "Side": "buy",
                    "Quantity": 20,
                    "Price": 190.0,
                    "TransactionCost": 1.0,
                },
                {
                    "Timestamp": "2024-03-01",
                    "Instrument": "NVDA",
                    "Side": "buy",
                    "Quantity": 5,
                    "Price": 700.0,
                    "TransactionCost": 0.5,
                },
            ]
        )
        ret = _make_returns()
        analyzer = RoundTripAnalyzer(trades, ret)

        by_direction = analyzer.summary_by_direction()
        assert by_direction["all"]["round_trips"] == 2
        assert by_direction["long"]["round_trips"] == 1
        assert by_direction["short"]["round_trips"] == 1
        assert by_direction["long"]["net_profit"] == pytest.approx(998.0)
        assert by_direction["short"]["net_profit"] == pytest.approx(198.0)

        open_lots = analyzer.open_lots
        assert len(open_lots) == 1
        assert open_lots.iloc[0]["instrument"] == "NVDA"
        assert open_lots.iloc[0]["direction"] == "long"

        instrument_summary = analyzer.instrument_summary()
        assert set(instrument_summary["instrument"]) == {"AAPL", "MSFT"}


# ── Summary / Statistics ─────────────────────────────────────────────


class TestSummary:
    def test_summary_completeness(self):
        trades = _make_trades(
            [
                {
                    "Timestamp": "2024-01-02",
                    "Instrument": "AAPL",
                    "Side": "buy",
                    "Quantity": 100,
                    "Price": 150.0,
                    "TransactionCost": 5.0,
                },
                {
                    "Timestamp": "2024-02-01",
                    "Instrument": "AAPL",
                    "Side": "sell",
                    "Quantity": 100,
                    "Price": 160.0,
                    "TransactionCost": 5.0,
                },
                {
                    "Timestamp": "2024-03-01",
                    "Instrument": "AAPL",
                    "Side": "buy",
                    "Quantity": 100,
                    "Price": 155.0,
                    "TransactionCost": 5.0,
                },
                {
                    "Timestamp": "2024-04-01",
                    "Instrument": "AAPL",
                    "Side": "sell",
                    "Quantity": 100,
                    "Price": 148.0,
                    "TransactionCost": 5.0,
                },
            ]
        )
        ret = _make_returns()
        analyzer = RoundTripAnalyzer(trades, ret, initial_capital=100_000)
        summary = analyzer.summary()

        # NAV metrics
        assert "net_profit" in summary
        assert "max_dd_dollar" in summary

        # Trade counts
        assert summary["total_trades"] == 4
        assert summary["total_buy_trades"] == 2
        assert summary["total_sell_trades"] == 2
        assert summary["instruments"] == 1

        # Round-trip stats
        assert summary["total_round_trips"] == 2
        assert summary["win_rate_trade"] == 0.5  # 1 win, 1 loss

        # Volume / turnover
        assert summary["total_volume"] > 0
        assert summary["annualized_turnover_pct"] > 0

        # Holding periods
        assert summary["avg_holding_days"] > 0

        # Commission
        assert summary["total_commission"] == 20.0  # 4 × 5

        # Cross-checks
        assert "trade_to_rt_ratio" in summary
        assert "volume_consistent" in summary

    def test_win_rate_correct(self):
        trades = _make_trades(
            [
                {
                    "Timestamp": "2024-01-02",
                    "Instrument": "X",
                    "Side": "buy",
                    "Quantity": 10,
                    "Price": 100.0,
                },
                {
                    "Timestamp": "2024-01-10",
                    "Instrument": "X",
                    "Side": "sell",
                    "Quantity": 10,
                    "Price": 110.0,
                },
                {
                    "Timestamp": "2024-02-01",
                    "Instrument": "X",
                    "Side": "buy",
                    "Quantity": 10,
                    "Price": 105.0,
                },
                {
                    "Timestamp": "2024-02-10",
                    "Instrument": "X",
                    "Side": "sell",
                    "Quantity": 10,
                    "Price": 103.0,
                },
                {
                    "Timestamp": "2024-03-01",
                    "Instrument": "X",
                    "Side": "buy",
                    "Quantity": 10,
                    "Price": 100.0,
                },
                {
                    "Timestamp": "2024-03-10",
                    "Instrument": "X",
                    "Side": "sell",
                    "Quantity": 10,
                    "Price": 120.0,
                },
            ]
        )
        ret = _make_returns()
        analyzer = RoundTripAnalyzer(trades, ret)
        summary = analyzer.summary()

        assert summary["total_round_trips"] == 3
        assert summary["win_rate_trade"] == pytest.approx(2 / 3)  # 2 wins, 1 loss


# ── Holding Periods ──────────────────────────────────────────────────


class TestHoldingPeriods:
    def test_holding_period_days(self):
        trades = _make_trades(
            [
                {
                    "Timestamp": "2024-01-01",
                    "Instrument": "A",
                    "Side": "buy",
                    "Quantity": 10,
                    "Price": 100.0,
                },
                {
                    "Timestamp": "2024-01-11",
                    "Instrument": "A",
                    "Side": "sell",
                    "Quantity": 10,
                    "Price": 105.0,
                },
            ]
        )
        ret = _make_returns(start="2024-01-01")
        analyzer = RoundTripAnalyzer(trades, ret)

        periods = analyzer.holding_periods_list()
        assert len(periods) == 1
        assert periods[0] == 10

    def test_holding_period_list_matches_round_trips(self):
        trades = _make_trades(
            [
                {
                    "Timestamp": "2024-01-01",
                    "Instrument": "A",
                    "Side": "buy",
                    "Quantity": 10,
                    "Price": 100.0,
                },
                {
                    "Timestamp": "2024-01-05",
                    "Instrument": "A",
                    "Side": "sell",
                    "Quantity": 10,
                    "Price": 105.0,
                },
                {
                    "Timestamp": "2024-02-01",
                    "Instrument": "A",
                    "Side": "buy",
                    "Quantity": 20,
                    "Price": 110.0,
                },
                {
                    "Timestamp": "2024-03-01",
                    "Instrument": "A",
                    "Side": "sell",
                    "Quantity": 20,
                    "Price": 115.0,
                },
            ]
        )
        ret = _make_returns(start="2024-01-01")
        analyzer = RoundTripAnalyzer(trades, ret)

        periods = analyzer.holding_periods_list()
        assert len(periods) == 2
        assert periods[0] == 4  # Jan 1 → Jan 5
        assert periods[1] == 29  # Feb 1 → Mar 1


# ── Dollar Turnover ──────────────────────────────────────────────────


class TestTurnover:
    def test_turnover_nonzero(self):
        trades = _make_trades(
            [
                {
                    "Timestamp": "2024-01-02",
                    "Instrument": "AAPL",
                    "Side": "buy",
                    "Quantity": 100,
                    "Price": 150.0,
                },
                {
                    "Timestamp": "2024-06-01",
                    "Instrument": "AAPL",
                    "Side": "sell",
                    "Quantity": 100,
                    "Price": 160.0,
                },
            ]
        )
        ret = _make_returns()
        analyzer = RoundTripAnalyzer(trades, ret, initial_capital=100_000)
        summary = analyzer.summary()

        # Total volume = 15000 + 16000 = 31000
        assert summary["total_volume"] == pytest.approx(31000.0)
        # Annual turnover should be reasonable (not 0.05%)
        assert summary["annualized_turnover_pct"] > 1.0  # at least 1% annualized


# ── Cross-Checks ─────────────────────────────────────────────────────


class TestCrossChecks:
    def test_simple_trades_consistent(self):
        """Perfect 1:1 buy-sell pairs should have trade_to_rt_ratio = 1.0."""
        trades = _make_trades(
            [
                {
                    "Timestamp": "2024-01-02",
                    "Instrument": "X",
                    "Side": "buy",
                    "Quantity": 100,
                    "Price": 100.0,
                },
                {
                    "Timestamp": "2024-01-15",
                    "Instrument": "X",
                    "Side": "sell",
                    "Quantity": 100,
                    "Price": 105.0,
                },
            ]
        )
        ret = _make_returns()
        analyzer = RoundTripAnalyzer(trades, ret)
        summary = analyzer.summary()

        assert summary["trade_to_rt_ratio"] == pytest.approx(1.0)
        assert summary["trade_rt_consistent"] is True
        assert summary["volume_consistent"] is True

    def test_partial_lot_matching_is_not_marked_strict_consistent(self):
        """One exit trade can close several FIFO lots; report it as lot-level, not green."""
        trades = _make_trades(
            [
                {
                    "Timestamp": "2024-01-02",
                    "Instrument": "X",
                    "Side": "buy",
                    "Quantity": 50,
                    "Price": 100.0,
                },
                {
                    "Timestamp": "2024-01-03",
                    "Instrument": "X",
                    "Side": "buy",
                    "Quantity": 50,
                    "Price": 101.0,
                },
                {
                    "Timestamp": "2024-01-15",
                    "Instrument": "X",
                    "Side": "sell",
                    "Quantity": 100,
                    "Price": 105.0,
                },
            ]
        )
        ret = _make_returns()
        analyzer = RoundTripAnalyzer(trades, ret)
        summary = analyzer.summary()

        assert summary["total_trades"] == 3
        assert summary["total_round_trips"] == 2
        assert summary["trade_to_rt_ratio"] == pytest.approx(0.75)
        assert summary["trade_rt_consistent"] is False
        assert summary["round_trip_granularity"] == "fifo_lot_level"


# ── Edge Cases ────────────────────────────────────────────────────────


class TestEdgeCases:
    def test_empty_blotter(self):
        ret = _make_returns()
        analyzer = RoundTripAnalyzer(None, ret)
        summary = analyzer.summary()

        assert summary["total_trades"] == 0
        assert summary["total_round_trips"] == 0
        assert summary["avg_holding_days"] == 0

    def test_open_position_no_round_trip(self):
        """Buy without sell → no round-trip."""
        trades = _make_trades(
            [
                {
                    "Timestamp": "2024-01-02",
                    "Instrument": "AAPL",
                    "Side": "buy",
                    "Quantity": 100,
                    "Price": 150.0,
                },
            ]
        )
        ret = _make_returns()
        analyzer = RoundTripAnalyzer(trades, ret)

        assert len(analyzer.round_trips) == 0
        assert analyzer.summary()["total_trades"] == 1
        assert analyzer.summary()["total_round_trips"] == 0


# ── Trade Excursions and Fill Timing ─────────────────────────────────


def _bars(rows: dict[str, dict[str, float]], instrument: str = "AAPL") -> pd.DataFrame:
    """MultiIndex (instrument, field) bars, one row per session, UTC like the engine."""
    frame = pd.DataFrame.from_dict(rows, orient="index")
    frame.index = pd.to_datetime(frame.index, utc=True)
    frame.columns = pd.MultiIndex.from_product([[instrument], frame.columns])
    return frame


def _round_trip(
    entry: str, entry_price: float, exit: str, exit_price: float, side: str = "buy"
) -> pd.DataFrame:
    other = "sell" if side == "buy" else "buy"
    trades = _make_trades(
        [
            {
                "Timestamp": entry,
                "Instrument": "AAPL",
                "Side": side,
                "Quantity": 304,
                "Price": entry_price,
            },
            {
                "Timestamp": exit,
                "Instrument": "AAPL",
                "Side": other,
                "Quantity": 304,
                "Price": exit_price,
            },
        ]
    )
    trades["Timestamp"] = pd.to_datetime(trades["Timestamp"], utc=True)
    return trades


# Daily AAPL bars around a real close fill on 2020-01-31 (adjusted prices).
_AAPL_BARS = {
    "2020-01-30": {"open": 77.129754, "high": 77.983968, "low": 76.699034, "close": 77.931030},
    "2020-01-31": {"open": 77.223605, "high": 77.644697, "low": 74.182115, "close": 74.475677},
    "2020-02-03": {"open": 73.222000, "high": 75.433338, "low": 72.721504, "close": 74.271126},
    "2020-02-04": {"open": 75.871279, "high": 76.913186, "low": 75.467031, "close": 76.723091},
}


class TestExcursions:
    def test_close_fill_leaves_out_the_entry_bar_extremes(self):
        """A buy at the 2020-01-31 close cannot see that day's high of 77.64.

        The highest price after the fill was the 2020-02-03 high of 75.43: an MFE of
        1.29%, not 4.26%.
        """
        trades = _round_trip("2020-01-31", 74.475677, "2020-02-03", 74.271126)
        analyzer = RoundTripAnalyzer(
            trades, _make_returns(), prices=_bars(_AAPL_BARS), fill_at="close"
        )
        row = analyzer.round_trips.iloc[0]

        assert row["mfe_pct"] == pytest.approx(75.433338 / 74.475677 - 1)
        assert row["mfe_pct"] == pytest.approx(0.012859, abs=5e-7)
        assert row["mae_pct"] == pytest.approx(72.721504 / 74.475677 - 1)
        assert row["mfe_pct"] < 0.02  # the entry bar's high would give 0.0426

    def test_close_fill_short_uses_bars_after_the_entry(self):
        trades = _round_trip("2020-01-31", 74.475677, "2020-02-03", 74.271126, side="sell")
        analyzer = RoundTripAnalyzer(
            trades, _make_returns(), prices=_bars(_AAPL_BARS), fill_at="close"
        )
        row = analyzer.round_trips.iloc[0]

        assert row["direction"] == "short"
        assert row["mfe_pct"] == pytest.approx(1 - 72.721504 / 74.475677)
        assert row["mae_pct"] == pytest.approx(1 - 75.433338 / 74.475677)

    def test_open_fill_keeps_the_entry_bar_and_leaves_out_the_exit_bar(self):
        """An open fill comes before its bar's high and low."""
        bars = _bars(
            {
                "2024-01-02": {"open": 101.0, "high": 120.0, "low": 80.0, "close": 100.0},
                "2024-01-03": {"open": 100.0, "high": 108.0, "low": 97.0, "close": 104.0},
                "2024-01-04": {"open": 104.0, "high": 106.0, "low": 101.0, "close": 103.0},
                "2024-01-05": {"open": 103.0, "high": 115.0, "low": 90.0, "close": 95.0},
            }
        )
        trades = _round_trip("2024-01-03", 100.0, "2024-01-05", 103.0)
        analyzer = RoundTripAnalyzer(trades, _make_returns(), prices=bars, fill_at="open")
        row = analyzer.round_trips.iloc[0]

        assert row["mfe_pct"] == pytest.approx(0.08)  # entry-bar high 108, not 115 after exit
        assert row["mae_pct"] == pytest.approx(-0.03)  # entry-bar low 97, not 90 after exit

    def test_excursions_bracket_the_fill_prices(self):
        """Fills outside their bar's range (slippage) still bound MFE and MAE."""
        bars = _bars(
            {
                "2024-01-02": {"open": 99.8, "high": 100.2, "low": 99.5, "close": 100.0},
                "2024-01-03": {"open": 99.9, "high": 100.1, "low": 99.0, "close": 99.1},
            }
        )
        trades = _round_trip("2024-01-02", 100.3, "2024-01-03", 98.8)
        analyzer = RoundTripAnalyzer(trades, _make_returns(), prices=bars, fill_at="close")
        row = analyzer.round_trips.iloc[0]
        gross_return = row["pnl_gross"] / (row["quantity"] * row["entry_price"])

        assert row["mfe_pct"] == pytest.approx(0.0)
        assert row["mae_pct"] == pytest.approx(98.8 / 100.3 - 1)
        assert row["mae_pct"] <= gross_return + 1e-12 <= row["mfe_pct"] + 1e-12

    def test_prices_require_an_explicit_fill_timing(self):
        trades = _round_trip("2020-01-31", 74.475677, "2020-02-03", 74.271126)
        with pytest.raises(ValueError, match="fill_at is required"):
            RoundTripAnalyzer(trades, _make_returns(), prices=_bars(_AAPL_BARS))
        with pytest.raises(ValueError, match="'open' or 'close'"):
            RoundTripAnalyzer(trades, _make_returns(), prices=_bars(_AAPL_BARS), fill_at="vwap")
        upper = RoundTripAnalyzer(
            trades, _make_returns(), prices=_bars(_AAPL_BARS), fill_at=" Close "
        )
        assert upper.round_trips.iloc[0]["mfe_pct"] == pytest.approx(0.012859, abs=5e-7)

    def test_without_prices_only_the_fill_prices_form_the_path(self):
        trades = _round_trip("2020-01-31", 74.475677, "2020-02-03", 74.271126)
        row = RoundTripAnalyzer(trades, _make_returns()).round_trips.iloc[0]

        assert row["mfe_pct"] == pytest.approx(0.0)
        assert row["mae_pct"] == pytest.approx(74.271126 / 74.475677 - 1)

    def test_excursion_summary(self):
        trades = _round_trip("2020-01-31", 74.475677, "2020-02-03", 74.271126)
        summary = RoundTripAnalyzer(
            trades, _make_returns(), prices=_bars(_AAPL_BARS), fill_at="close"
        ).summary()

        assert summary["avg_mfe_pct"] == pytest.approx(0.012859, abs=5e-7)
        assert summary["worst_mae_pct"] == pytest.approx(72.721504 / 74.475677 - 1)


# ── The Order Engine's Blotter as Input ──────────────────────────────


def test_order_engine_blotter_feeds_the_analyzer():
    """Weights sent as orders, filled at the close: the blotter is a valid input."""
    import asyncio

    from backtester import Backtester

    class Trend(Backtester):
        def _compute_signals(self) -> pd.DataFrame:
            close = self.instruments_data.get_feature("close")
            return close.gt(close.rolling(20, min_periods=20).mean()).astype(float)

        def _compute_weights(self) -> pd.DataFrame:
            return self.signals * 0.25

    strategy = Trend(
        source="sample",
        instruments=["AAPL", "ABBV"],
        backtest_period={"start": "2020-01-02", "end": "2020-12-31"},
        initial_capital=100_000,
        weight_execution="orders",
        fill_at="close",
        skip_analysis=True,
        show_text_reports=False,
    )
    asyncio.run(strategy.run_strategy())
    trades = strategy.blotter.get_trades_dataframe()
    nav = strategy.portfolio_data.net_asset_value
    returns = nav / nav.shift(1, fill_value=strategy.initial_capital) - 1.0
    analyzer = RoundTripAnalyzer(
        trades,
        returns,
        strategy.initial_capital,
        prices=strategy.instruments_data.prices,
        fill_at=strategy.fill_engine.fill_at,
    )
    rt = analyzer.round_trips

    assert set(trades["Side"]) <= {"buy", "sell"} and (trades["Quantity"] > 0).all()
    assert (
        analyzer.summary()["total_trades"] == len(trades) == len(strategy.fill_engine.fill_history)
    )
    assert len(rt) > 0
    signed = trades["Quantity"].where(trades["Side"] == "buy", -trades["Quantity"])
    held = signed.groupby(trades["Instrument"]).sum()
    open_qty = analyzer.open_lots.groupby("instrument")["quantity"].sum()
    for instrument, quantity in held.items():
        assert open_qty.get(instrument, 0.0) == pytest.approx(quantity, abs=1e-9)
    gross_return = rt["pnl_gross"] / (rt["quantity"] * rt["entry_price"])
    assert (rt["mae_pct"] <= 0).all() and (rt["mfe_pct"] >= 0).all()
    assert (rt["mae_pct"] <= gross_return + 1e-12).all()
    assert (gross_return <= rt["mfe_pct"] + 1e-12).all()


def test_fills_with_the_same_timestamp_keep_their_input_order() -> None:
    # Unsorted input forces a sort; ties must keep their order, or FIFO pairs a
    # sell before its buy and books a short.
    records = []
    for day in ("2024-01-03", "2024-01-02"):
        for side in ("buy", "sell") * 20:
            records.append(
                {
                    "Timestamp": day,
                    "Instrument": "AAPL",
                    "Side": side,
                    "Quantity": 1,
                    "Price": 100.0,
                }
            )
    rt = RoundTripAnalyzer(_make_trades(records), _make_returns()).round_trips
    assert len(rt) == 40
    assert (rt["direction"] == "long").all()


def test_commission_pct_without_trade_value_uses_quantity_times_price() -> None:
    trades = pd.DataFrame(
        {
            "Timestamp": ["2024-01-02", "2024-02-01"],
            "Instrument": ["AAPL", "AAPL"],
            "Side": ["buy", "sell"],
            "Quantity": [100, 100],
            "Price": [150.0, 160.0],
            "TransactionCost": [5.0, 5.0],
        }
    )
    summary = RoundTripAnalyzer(trades, _make_returns()).summary()
    assert summary["commission_pct"] == pytest.approx(10.0 / 31_000.0 * 100)
