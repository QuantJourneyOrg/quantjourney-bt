# QuantJourney Backtester
# Copyright (c) 2026 QuantJourney.
# Licensed under the Apache License 2.0.

"""Replay complete fiscal-quarter versions before each decision, in one reporting currency."""

from __future__ import annotations

import hashlib
from decimal import Decimal
from typing import Any

import pandas as pd

from backtester import Backtester
from backtester.observations import ObservationData, _data_day, _received, _validate_decision_date
from backtester.research.cross_sectional import membership_mask

_FLOWS = ("revenue", "operating_income", "net_income", "operating_cash_flow", "free_cash_flow")
_STOCKS = ("total_assets", "total_debt", "equity")
DEFAULT_FIELDS = (*_FLOWS, *_STOCKS)
FLOW_FIELDS = tuple(
    [
        "revenue",
        "operating_income",
        "net_income",
        "gross_profit",
        "cost_of_revenue",
        "ebit",
        "ebitda",
        "research_and_development",
        "interest_expense",
        "income_before_tax",
        "income_tax_expense",
        "operating_cash_flow",
        "free_cash_flow",
        "capital_expenditure",
        "dividends_paid",
    ]
)
BALANCE_FIELDS = tuple(
    [
        "total_assets",
        "total_debt",
        "equity",
        "current_assets",
        "current_liabilities",
        "inventory",
        "short_term_debt",
        "long_term_debt",
        "cash_and_equivalents",
    ]
)
_FIELDS = FLOW_FIELDS + BALANCE_FIELDS
RATIOS = {
    "operating_margin": ("operating_income", "revenue"),
    "cash_return_on_assets": ("operating_cash_flow", "total_assets"),
    "debt_to_assets": ("total_debt", "total_assets"),
    "accruals_ratio": ("net_income", "operating_cash_flow", "total_assets"),
    "revenue_growth": ("revenue",),
    "margin_change": ("operating_income", "revenue"),
    "earnings_growth": ("net_income",),
    "gross_margin": ("gross_profit", "revenue"),
    "net_margin": ("net_income", "revenue"),
    "current_ratio": ("current_assets", "current_liabilities"),
    "debt_to_equity": ("total_debt", "equity"),
    "earnings_yield": ("net_income", "market_cap"),
    "fcf_yield": ("free_cash_flow", "market_cap"),
    "book_to_market": ("equity", "market_cap"),
}
_KEYS = ("symbol", "data_date", "observed_at", "fiscal_year", "quarter", "currency")
_METRICS = (
    "operating_margin",
    "cash_return_on_assets",
    "debt_to_assets",
    "accruals_ratio",
    "earnings",
    "_fcf_ttm",
    "book_value",
    "gross_margin",
    "net_margin",
    "current_ratio",
    "debt_to_equity",
    "revenue_growth",
    "margin_change",
    "earnings_growth",
    *_FIELDS,
)
Row = dict[str, Any]


def _amount(value: Any) -> Decimal | None:
    if pd.isna(value):
        return None
    try:
        number = Decimal(str(value))
    except ArithmeticError:
        raise ValueError("Invalid financial amount") from None
    if not number.is_finite():
        raise ValueError("Nonfinite financial amount")
    return number


def _ratio(number: Decimal | None, base: Decimal | None) -> Decimal | None:
    return number / base if number is not None and base is not None and base > 0 else None


def _delta(new: Decimal | None, old: Decimal | None) -> Decimal | None:
    return new - old if new is not None and old is not None else None


def _snapshot(known: dict[int, Row], timestamp: pd.Timestamp) -> Row:
    latest = max(known)
    end = known[latest]

    def trailing(field: str, offset: int = 0) -> Decimal | None:
        total = Decimal(0)
        for i in range(offset, offset + 4):
            value = known.get(latest - i, {}).get(field)
            if value is None:
                return None
            total += value
        return total

    revenue, income, earnings, cash, fcf = (trailing(field) for field in _FLOWS)
    assets = end["total_assets"]
    opening = known.get(latest - 4, {}).get("total_assets")
    average = (assets + opening) / 2 if assets and opening and assets > 0 and opening > 0 else None
    margin = _ratio(income, revenue)
    prior_sales, prior_income = trailing("revenue", 4), trailing("operating_income", 4)
    prior_earnings = trailing("net_income", 4)
    return {
        "observed_at": timestamp,
        "data_date": end["data_date"],
        "operating_margin": margin,
        "cash_return_on_assets": _ratio(cash, average),
        "debt_to_assets": _ratio(end["total_debt"], assets),
        "accruals_ratio": _ratio(_delta(earnings, cash), average),
        "earnings": earnings,
        "_fcf_ttm": fcf,
        "gross_margin": _ratio(trailing("gross_profit"), revenue),
        "net_margin": _ratio(earnings, revenue),
        "current_ratio": _ratio(end["current_assets"], end["current_liabilities"]),
        "debt_to_equity": _ratio(end["total_debt"], end["equity"]),
        **{field: end[field] for field in _FIELDS},
        "book_value": end["equity"],
        "revenue_growth": _ratio(_delta(revenue, prior_sales), prior_sales),
        "margin_change": _delta(margin, _ratio(prior_income, prior_sales)),
        "earnings_growth": _ratio(_delta(earnings, prior_earnings), prior_earnings),
    }


def _history(rows: pd.DataFrame, symbol: str, source: str, synthetic: bool) -> ObservationData:
    known: dict[int, Row] = {}
    snapshots: list[Row] = []
    for timestamp, batch in rows.groupby("observed_at", sort=True):
        for row in batch.to_dict("records"):
            period = row["period"]
            if period in known and known[period]["data_date"] != row["data_date"]:
                raise ValueError("A revision cannot change its fiscal period end")
            known[period] = {str(k): v for k, v in row.items()}
        periods = sorted(known)
        for a, b in zip(periods, periods[1:], strict=False):
            days = (known[b]["data_date"] - known[a]["data_date"]).days
            if days <= 0 or (b - a == 1 and not 65 <= days <= 115):
                raise ValueError("Inconsistent fiscal quarters")
        # A late amendment may affect a trailing value without moving the latest period.
        snapshots.append(_snapshot(known, pd.Timestamp(str(timestamp))))
    return ObservationData(
        pd.DataFrame(snapshots, columns=["observed_at", "data_date", *_METRICS]),
        instrument=symbol,
        source=source,
        synthetic=synthetic,
    )


class FundamentalData:
    """One full row per company, quarter and availability timestamp. No partial patches."""

    def __init__(
        self,
        histories: dict[str, ObservationData],
        source: str,
        synthetic: bool,
        digest: str,
        market_cap: pd.DataFrame | None,
    ) -> None:
        self._histories = histories
        self.source = source
        self.synthetic = synthetic
        self.digest = digest
        self._market_cap = market_cap
        self.observation_date: list[dict[str, Any]] = []
        self.fields: set[str] = set()

    @classmethod
    def from_dataframe(
        cls,
        observations: pd.DataFrame,
        *,
        source: str,
        synthetic: bool = False,
        market_cap: pd.DataFrame | None = None,
    ) -> FundamentalData:
        if not source.strip() or type(synthetic) is not bool:
            raise ValueError("Declare source and synthetic status")
        frame = observations.copy(deep=True)
        provided = set(_FIELDS).intersection(frame.columns)
        missing = set(_KEYS).difference(frame.columns)
        if not provided and not synthetic:
            raise ValueError("No supported financial statement fields in archive")
        for field in sorted(set(_FIELDS) - provided):
            frame[field] = None
        if missing or not frame.columns.is_unique or (frame.empty and not synthetic):
            raise ValueError(
                f"Expected quarterly observations with unique columns. Missing {sorted(missing)}"
            )
        if frame[list(_KEYS)].isna().any().any() or not frame["currency"].eq("USD").all():
            raise ValueError("Require complete observation keys and USD statements")
        frame["symbol"] = frame["symbol"].astype(str).str.strip().str.upper()
        if not frame["symbol"].str.fullmatch(r"[A-Z0-9][A-Z0-9.\-]{0,31}").all():
            raise ValueError("Invalid equity symbol")
        frame["observed_at"] = pd.to_datetime(
            [_received(t) for t in frame["observed_at"]], utc=True
        )
        frame["data_date"] = pd.to_datetime([_data_day(t) for t in frame["data_date"]], utc=True)
        if (frame["observed_at"] < frame["data_date"]).any():
            raise ValueError("Observation precedes period end")
        years = frame["fiscal_year"].astype(str)
        quarters = frame["quarter"].astype(str)
        if not years.str.fullmatch(r"[0-9]{4}").all() or not quarters.str.fullmatch("[1-4]").all():
            raise ValueError("Use a four-digit fiscal year and quarter 1 to 4")
        frame["period"] = 4 * years.astype(int) + quarters.astype(int)
        if frame.duplicated(["symbol", "period", "observed_at"]).any():
            raise ValueError("Duplicate fiscal version")
        for field in _FIELDS:
            frame[field] = frame[field].map(_amount)
        digest = hashlib.sha256(frame.to_csv(index=False).encode())
        cap = None
        if market_cap is not None:
            cap = market_cap.copy(deep=True)
            cap.index = pd.DatetimeIndex([_data_day(t) for t in cap.index], tz="UTC")
            if cap.index.hasnans or cap.index.has_duplicates or cap.columns.has_duplicates:
                raise ValueError("Require a unique date by symbol market cap matrix")
            for column in cap:
                cap[column] = cap[column].map(_amount)
            digest.update(cap.to_csv().encode())
        histories = {
            str(symbol): _history(rows, str(symbol), source, synthetic)
            for symbol, rows in frame.groupby("symbol")
        }
        archive = cls(histories, source, synthetic, digest.hexdigest(), cap)
        archive.fields = provided
        if cap is not None:
            archive.fields.add("market_cap")
        return archive

    def require(self, fields: tuple[str, ...]) -> None:
        """Reject unavailable inputs before allocating a portfolio."""
        if self.source == "empty":
            return
        for field in fields:
            if field not in RATIOS and field not in (*_FIELDS, "market_cap"):
                raise ValueError(f"Unknown strategy field {field!r}. Check available_fields().")
            missing = set(RATIOS.get(field, (field,))) - self.fields
            if missing:
                raise ValueError(
                    f"{self.source}: {field} requires {sorted(missing)} in the archive. "
                    "Check the selected fields, coverage and historical market_cap.csv."
                )

    @classmethod
    def empty_sample(cls) -> FundamentalData:
        return cls.from_dataframe(
            pd.DataFrame(columns=[*_KEYS, *_FIELDS]), source="empty", synthetic=True
        )

    def align(
        self,
        decision_times: pd.DatetimeIndex,
        instruments: list[str],
        *,
        max_data_age_days: int = 180,
    ) -> dict[str, pd.DataFrame]:
        """Daily UTC session labels use the start of the day as the filing cutoff."""
        if not instruments or len(set(instruments)) != len(instruments):
            raise ValueError("Require distinct instruments")
        utc = pd.to_datetime(decision_times, utc=True)
        if not utc.equals(utc.normalize()):
            raise ValueError("Use UTC midnight session labels")
        rows = {}
        for symbol in instruments:
            history = self._histories.get(symbol)
            if history is None:
                if self._histories:
                    raise ValueError(f"No observations for {symbol}")
                history = _history(pd.DataFrame(columns=["observed_at"]), symbol, self.source, True)
            rows[symbol] = history.align(decision_times, max_data_age_days=max_data_age_days)
        panel = {
            field: pd.DataFrame({symbol: aligned[field] for symbol, aligned in rows.items()})
            for field in (*_METRICS, "observed_at", "data_date", "usable")
        }
        panel["eligible"] = panel.pop("usable")
        for field, cap_field in (
            ("earnings", "earnings_yield"),
            ("_fcf_ttm", "fcf_yield"),
            ("book_value", "book_to_market"),
        ):
            values = panel.pop(field)
            ratios = pd.DataFrame(index=decision_times, columns=instruments, dtype=float)
            if self._market_cap is not None:
                cap = self._market_cap.reindex(
                    index=pd.to_datetime(decision_times, utc=True), columns=instruments
                )
                for symbol in instruments:
                    ratios[symbol] = pd.Series(
                        [
                            _ratio(_amount(v), _amount(c))
                            for v, c in zip(values[symbol], cap[symbol], strict=True)
                        ],
                        index=decision_times,
                        dtype=float,
                    )
            panel[cap_field] = ratios
        if self._market_cap is not None:
            cap_panel = self._market_cap.reindex(index=utc, columns=instruments)
            cap_panel.index = decision_times
            panel["market_cap"] = cap_panel
        for field in panel.keys() - {"observed_at", "data_date", "eligible"}:
            panel[field] = panel[field].astype(float).where(panel["eligible"])
        return panel


class FundamentalBacktester(Backtester):
    """Provide one aligned multi-company panel and record the selected versions."""

    strategy_type: str
    required_fields: tuple[str, ...] = ()
    reference = False
    scores: pd.DataFrame
    selection: pd.DataFrame

    def __init__(
        self,
        *,
        fundamental_data: FundamentalData,
        max_data_age_days: int = 180,
        membership: pd.DataFrame | None = None,
        **kwargs: Any,
    ) -> None:
        if (
            kwargs.get("execution_mode", "weights") != "weights"
            or kwargs.get("granularity", "1d") != "1d"
        ):
            raise ValueError("Use daily weights for fundamental replay")
        kwargs.update(strict_data_fetch=True, strict_reporting=True)
        super().__init__(**kwargs)
        self._strict_reporting = self._strict_data_fetch = True
        fundamental_data.require(self.required_fields)
        self._fundamental_data = fundamental_data
        self._membership = membership.copy(deep=True) if membership is not None else None
        self._age = max_data_age_days
        self._panel: dict[str, pd.DataFrame] = {}

    async def _process_market_data(self) -> None:
        await super()._process_market_data()
        if self._source == "sample" and not self._fundamental_data.synthetic:
            raise ValueError("Sample prices require synthetic observations")
        if self._fundamental_data.synthetic and "SYNTHETIC" not in self.strategy_type:
            self.strategy_type = "SYNTHETIC / " + self.strategy_type
        self._panel = self._fundamental_data.align(
            self.data.get_dates(), self.data.get_instruments(), max_data_age_days=self._age
        )
        if self._membership is not None:
            current = self._panel["eligible"]
            members = membership_mask(
                self._membership, pd.DatetimeIndex(current.index), list(current.columns)
            )
            self._panel["eligible"] = current & members
            for key in self._panel.keys() - {"observed_at", "data_date", "eligible"}:
                self._panel[key] = self._panel[key].where(members)
        features = {k: v for k, v in self._panel.items() if k not in ("observed_at", "data_date")}
        frame = pd.concat(features, axis=1).swaplevel(axis=1).sort_index(axis=1)
        self.data.update_fundamental_data(frame, conflict_policy="raise")

    def fundamentals_at(
        self, dates: pd.DatetimeIndex, *, decision_date: Any = None
    ) -> dict[str, pd.DataFrame]:
        _validate_decision_date(dates, decision_date)
        return {key: values.loc[dates].copy() for key, values in self._panel.items()}

    def _compute_strategy_performance(self) -> None:
        super()._compute_strategy_performance()
        if hasattr(self, "selection"):
            cash = self.portfolio_data.cash
            if cash is None or cash.isna().any() or (cash < -1e-8).any():
                raise ValueError("Expected a fully funded cash ledger")

    def _build_run_metadata(self) -> dict[str, Any]:
        meta: dict[str, Any] = super()._build_run_metadata()
        data = self._fundamental_data
        meta["data_source"] = self._source
        versions = []
        for symbol, times in self._panel["observed_at"].items():
            changes = times.notna() & times.ne(times.shift())
            for day, stamp in times[changes].items():
                versions.append(
                    {
                        "symbol": symbol,
                        "first_session": str(day),
                        "observed_at": str(stamp),
                        "data_date": str(self._panel["data_date"].at[day, symbol]),
                    }
                )
        meta["fundamentals"] = {
            "source": data.source,
            "synthetic": data.synthetic,
            "sha256": data.digest,
            "max_data_age_days": self._age,
            "selection": "observed_at < session midnight UTC",
            "versions": versions,
            "observation_date": data.observation_date,
        }
        if hasattr(self, "selection"):
            if self._membership is not None:
                meta["membership"] = {
                    "sha256": hashlib.sha256(
                        self._membership.to_csv(index=False).encode()
                    ).hexdigest(),
                    "selection": (
                        "effective_from <= session < effective_to, "
                        "knowledge_from < session <= knowledge_to"
                    ),
                    "intervals": len(self._membership),
                }
            meta["study"] = {
                "execution": self._rebalance_stats,
                "factors": self.required_fields,
                "reference": self.reference,
                "slots": None if self.reference else getattr(self, "slots", None),
                "score_method": getattr(self, "score_method", "rank"),
                "reserve": self.portfolio_data.cash_buffer,
                "commission_bps": getattr(self.fill_engine.commission, "bps", None)
                if self.fill_engine
                else None,
                "slippage_bps": getattr(self.fill_engine.slippage, "bps", None)
                if self.fill_engine
                else None,
                "tail": getattr(self, "tail", 0.01),
                "weight_execution": self.weight_execution,
                "fill_at": getattr(self.fill_engine, "fill_at", None),
                "decisions": [
                    {
                        "date": str(day),
                        "eligible": int(self.scores.iloc[position].count()),
                        "selected": list(row.index[row]),
                        **(
                            {"shortlisted": list(row.index[self.shortlist.loc[day]])}
                            if hasattr(self, "shortlist")
                            else {}
                        ),
                    }
                    for position, (day, row) in enumerate(self.selection.iterrows())
                ],
            }
        return meta
