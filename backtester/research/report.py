# QuantJourney Backtester
# Copyright (c) 2026 QuantJourney.
# Licensed under the Apache License 2.0.
"""Reproducible research on a completed daily account. No network or plotting."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass, field, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
import pandas as pd

from backtester.portfolio.accounting.ledger import build_weight_ledger, valuation_summary
from backtester.portfolio.calc.risk import sample_sharpe, sharpe_ratio
from backtester.portfolio.crisis_analysis import compute_crisis_analysis
from backtester.portfolio.rebalance import RebalanceEngine, RebalancePolicy
from backtester.portfolio.weight_cost import FixedBpsWeightCostModel
from backtester.research.analysis import clean
from backtester.research.capacity import history as liquidity_history
from backtester.research.validation import selection, windows
from backtester.validation.mcpt import MCPTConfig, MCPTRunner
from backtester.version import __version__


@dataclass(frozen=True)
class ResearchReport:
    data: dict[str, Any]
    _reveal: Callable[[dict[str, Any]], ResearchReport] | None = field(
        default=None, repr=False, compare=False
    )

    def reveal_holdout(self) -> ResearchReport:
        """Return the separate test report once, if training evidence is unchanged."""
        if self._reveal is None:
            raise ValueError("A separate run_holdout study is required")
        return self._reveal(self.data)

    def export_json(self, path: str | Path) -> None:
        payload = json.dumps(self.data, allow_nan=False, sort_keys=True, indent=2)
        Path(path).write_text(payload + "\n", encoding="utf-8")


def _stats(r: pd.Series, rate: float, base: pd.Timestamp | None = None) -> dict[str, Any]:
    if len(r) < 2 or not np.isfinite(r).all() or (r <= -1).any():
        raise ValueError("Expected complete daily returns above -100%")
    curve = (1 + r).cumprod()
    start = r.index[0] if base is None else base
    days = (r.index[-1] - start).total_seconds() / 86400
    enough = pd.DatetimeIndex(r.index).normalize().nunique() >= 20 and days > 0
    vol = r.std()
    sr = sample_sharpe(r.to_numpy(), rate / 252, 252)
    return dict(
        observations=len(r),
        total_return=curve.iloc[-1] - 1,
        cagr=curve.iloc[-1] ** (365.25 / days) - 1 if enough else None,
        annualization_reason=None if enough else "Fewer than 20 sessions or missing elapsed time",
        volatility=vol * np.sqrt(252),
        sharpe=sr if np.isfinite(sr) else None,
        max_drawdown=(curve / curve.cummax().clip(lower=1) - 1).min(),
    )


def _episodes(nav: pd.Series) -> list[dict[str, Any]]:
    rows = []
    peak = nav.index[0]
    trough = peak
    for date, value in nav.items():
        if value >= nav.loc[peak]:
            if trough != peak:
                rows.append(
                    dict(
                        peak=str(peak),
                        trough=str(trough),
                        recovery=str(date),
                        depth=nav.loc[trough] / nav.loc[peak] - 1,
                    )
                )
            peak = trough = date
        elif value < nav.loc[trough]:
            trough = date
    if trough != peak:
        rows.append(
            dict(
                peak=str(peak),
                trough=str(trough),
                recovery=None,
                depth=nav.loc[trough] / nav.loc[peak] - 1,
            )
        )
    return sorted(rows, key=lambda x: x["depth"])


class _Schedule(RebalanceEngine):
    """Use the original decisions, even for drift-triggered trades."""

    def __init__(self, flags: pd.Series):
        super().__init__(RebalancePolicy(frequency="D"))
        self.flags = flags

    def _calendar_flags(self, dates: pd.DatetimeIndex) -> pd.Series:
        return self.flags.loc[dates].copy()


def _replay(
    model: Any,
    close: pd.DataFrame,
    weights: pd.DataFrame,
    flags: pd.Series,
    delay: int = 0,
    multiple: int = 1,
) -> pd.Series:
    engine = _Schedule(flags.shift(delay, fill_value=False))
    positions, executed = engine.run(
        weights.shift(delay, fill_value=0.0), close.pct_change(fill_method=None)
    )
    cost = model.weight_cost_model
    result, _, _ = build_weight_ledger(
        actual_weights=positions,
        portfolio_returns=engine.portfolio_returns,
        prices=close,
        initial_capital=model.initial_capital,
        rebalance_flags=executed,
        cost_model=replace(cost, total_bps=cost.total_bps * multiple),
        contract_spec_resolver=model._contract_spec,
        settlement_currency=model.base_currency,
    )
    return result.nav


def _contributions(
    close: pd.DataFrame, w: pd.DataFrame, flags: pd.Series, lookback: int
) -> list[dict[str, Any]]:
    returns = close.pct_change(fill_method=None)
    rows = []
    for i in np.flatnonzero(flags):
        if i <= lookback:
            continue
        cov = returns.iloc[i - lookback : i].cov().to_numpy()
        weights = w.iloc[i].to_numpy()
        risk = weights * (cov @ weights)
        if risk.sum() > 0:
            rows.append(
                dict(
                    date=str(close.index[int(i)]),
                    capital=w.iloc[i].to_dict(),
                    risk=dict(zip(close.columns, risk / risk.sum(), strict=True)),
                )
            )
    return rows


def _digest(obj: Any) -> str:
    return hashlib.sha256(obj.to_csv().encode()).hexdigest()


class RunResult:
    """Bind research to this run. Reject reuse after another execution."""

    def __init__(self, model: Any):
        self._model = model
        self._account = model.portfolio_data
        self._started = model._run_started_at
        self._manifest = deepcopy(
            getattr(model, "_run_manifest", None) or model._build_run_metadata()["manifest"]
        )

    def _nav(self, *, before: pd.Timestamp | None = None) -> pd.Series:
        if (
            self._model.portfolio_data is not self._account
            or self._started != self._model._run_started_at
        ):
            raise ValueError("This result belongs to an earlier run")
        nav = self._account.net_asset_value
        if (
            not isinstance(nav, pd.Series)
            or not isinstance(nav.index, pd.DatetimeIndex)
            or not nav.index.is_monotonic_increasing
            or not nav.index.normalize().is_unique
        ):
            raise ValueError("Research requires a positive daily account with unique ordered dates")
        if before is not None:
            nav = nav.loc[nav.index < before]
        terminal = bool(len(nav) and nav.iloc[-1] <= 0)
        if (
            (len(nav) < 3 and not terminal)
            or not np.isfinite(nav).all()
            or (nav.iloc[:-1] <= 0).any()
        ):
            raise ValueError("Research requires a positive daily account with unique ordered dates")
        return nav

    def _valuation(self, nav: pd.Series) -> dict[str, Any]:
        return valuation_summary(
            getattr(self._account, "stale_mark_exposure", {}).get("marks", []),
            self._model.max_stale_exposure,
            nav,
        )

    def _insolvency(self, nav: pd.Series) -> ResearchReport:
        diagnostics = dict(
            status="unverified",
            liquidation=dict(
                reason="insolvency", date=nav.index[-1].isoformat(), nav=float(nav.iloc[-1])
            ),
        )
        return ResearchReport(
            clean(
                dict(
                    performance=None,
                    diagnostics=diagnostics,
                    metadata=dict(max_stale_exposure=self._model.max_stale_exposure),
                    stale_mark_exposure=self._valuation(nav),
                    audit=dict(nav_sha256=_digest(nav)),
                )
            )
        )

    def reveal_holdout(self) -> ResearchReport:
        """Read the reserved data once on this completed account."""
        frozen = getattr(self._account, "_holdout", None)
        if not frozen or frozen["revealed"]:
            raise ValueError("A fixed research report is required for a single holdout reveal")
        full = self._nav()
        if _digest(full) != frozen["digest"]:
            raise ValueError("The completed account changed after freeze")
        reserved = full.loc[frozen["base"] :]
        if reserved.iloc[-1] <= 0:
            failure = self._insolvency(reserved)
            frozen["revealed"] = True
            return failure
        valuation = self._valuation(reserved)
        metrics = _stats(
            reserved.pct_change(fill_method=None).iloc[1:], frozen["rate"], reserved.index[0]
        )
        result = ResearchReport(
            clean(
                dict(
                    stale_mark_exposure=valuation,
                    diagnostics=dict(status="unverified", performance=metrics)
                    if valuation["blocked"]
                    else None,
                    performance=None if valuation["blocked"] else metrics,
                    start=str(frozen["cut"]),
                    independence="Not verified",
                    audit=frozen["audit"],
                )
            )
        )
        frozen["revealed"] = True
        return result

    async def research(
        self, profile: str = "full", config: dict[str, Any] | None = None
    ) -> ResearchReport:
        cfg = dict(config or {})
        frozen = getattr(self._account, "_holdout", None)
        if frozen and (frozen["revealed"] or "holdout_start" not in cfg):
            raise ValueError("This account already has a fixed holdout")
        if profile != "full" or cfg.keys() - {
            "seed",
            "permutations",
            "lookback",
            "holdout_start",
            "variants",
            "thresholds",
            "benchmark_returns",
            "next_open",
        }:
            raise ValueError("Unknown research profile or option")
        model = self._model
        full_nav = self._account.net_asset_value
        cut = None
        unavailable: dict[str, str] = {}
        if "holdout_start" in cfg:
            cut = pd.Timestamp(cfg["holdout_start"])
            if cut.tzinfo is None and pd.DatetimeIndex(full_nav.index).tz is not None:
                cut = cut.tz_localize(pd.DatetimeIndex(full_nav.index).tz)
        nav = self._nav(before=cut)
        if nav.iloc[-1] <= 0:
            return self._insolvency(nav)
        if cut is not None and len(full_nav) - len(nav) < 2:
            raise ValueError("Insufficient training history or holdout history")
        train = nav
        if getattr(self._account, "periods_per_year", 252) != 252:
            raise ValueError("Full research requires 252 sessions per year")
        lookback = cfg.get("lookback", 63)
        if type(lookback) is not int or lookback < 2:
            raise ValueError("Invalid lookback")
        rate = model._risk_free_rate
        r = nav.pct_change(fill_method=None).iloc[1:]
        performance = _stats(r, rate, nav.index[0])
        valuation = self._valuation(nav)
        benchmark = cfg.get("benchmark_returns", getattr(self._account, "benchmark_returns", None))
        comparisons: dict[str, Any] = {}
        if benchmark is not None:
            if not isinstance(benchmark, pd.Series) or not benchmark.index.is_unique:
                raise ValueError("Expected dated benchmark returns")
            benchmark = benchmark.reindex(r.index)
            if not np.isfinite(benchmark).all() or (benchmark <= -1).any():
                unavailable["benchmark"] = "Incomplete benchmark on research sessions"
                benchmark = None
        if benchmark is not None:
            comparisons["benchmark"] = _stats(benchmark, rate, nav.index[0])
            # Both volatility estimates use only observations available before each session.
            ratio = (
                (r.rolling(lookback).std() / benchmark.rolling(lookback).std()).shift().clip(0, 1)
            )
            if len(r) > lookback + 1 and np.isfinite(ratio.iloc[lookback:]).all():
                exposure = ratio.iloc[lookback:]
                comparisons["risk_target"] = dict(
                    start=str(exposure.index[0]),
                    policy="Trailing vol ratio capped at one, cash earns zero, gross of fees",
                    strategy=_stats(r.loc[exposure.index], rate),
                    benchmark=_stats(benchmark.loc[exposure.index] * exposure, rate),
                )
        evidence: dict[str, Any] = dict(
            metadata=dict(
                manifest=deepcopy(self._manifest) if cut is None else None,
                risk_diagnostics=getattr(model, "_risk_diagnostics", {}) if cut is None else {},
                limit_violations={
                    k: v
                    for k, v in getattr(model, "_rebalance_stats", {}).items()
                    if cut is None and k.endswith("_limit_violation")
                },
                annualization={"basis": "calendar", "minimum_sessions": 20},
                strategy=model.strategy_name,
                price_basis=model.price_basis,
                membership="dated"
                if getattr(model, "_membership", None) is not None
                else "unverified_fixed_universe",
                cost_profile=model.cost_profile,
                allow_leverage=model.allow_leverage,
                allow_unlimited_margin=model.allow_unlimited_margin,
                cash_buffer=model._json_safe(model._cash_reserve(nav.index))
                if model.execution_mode == "weights"
                else None,
                engine=__version__,
                max_stale_exposure=model.max_stale_exposure,
                units="raw" if model.price_basis == "raw" else "adjusted",
                initial_cash_sessions=int(
                    (~self._account.positions.loc[nav.index].ne(0).any(axis=1).cummax()).sum()
                ),
                start=str(nav.index[0]),
                end=str(nav.index[-1]),
                risk_free_rate=rate,
                lookback=lookback,
            ),
            performance=performance,
            benchmark_comparison=comparisons,
            drawdown_episodes=_episodes(nav),
            crisis_analysis=compute_crisis_analysis(r, benchmark, risk_free_rate=rate),
            audit=dict(nav_sha256=_digest(nav)),
            annual_returns=((1 + r).groupby(pd.DatetimeIndex(r.index).year).prod() - 1).to_dict(),
        )
        if cut is not None:
            evidence["holdout"] = dict(start=str(cut), independence="Not verified")
        else:
            unavailable["holdout"] = "No predeclared date supplied"

        evidence["stale_mark_exposure"] = valuation
        evidence["missing_execution_prices"] = [
            row
            for row in getattr(self._account, "missing_execution_prices", ())
            if pd.to_datetime(row["date"], utc=True) in pd.to_datetime(nav.index, utc=True)
        ]

        def comparable(candidate: RunResult) -> bool:
            if candidate._valuation(nav)["blocked"]:
                return False
            if candidate._model.price_basis != model.price_basis:
                raise ValueError("Different price basis in candidate account")
            return (
                candidate._nav(before=cut).loc[: nav.index[-1]].index.equals(nav.index)
                and model.initial_capital == candidate._model.initial_capital
                and model.base_currency == candidate._model.base_currency
                and model.instruments_data.get_feature("adj_close")
                .loc[nav.index]
                .equals(candidate._model.instruments_data.get_feature("adj_close").loc[nav.index])
            )

        variants = cfg.get("variants", {})
        if variants and not valuation["blocked"]:
            paths = {"control": train}
            for label, variant in variants.items():
                if (
                    not isinstance(label, str)
                    or not label
                    or label == "control"
                    or not comparable(variant)
                ):
                    raise ValueError("Expected distinct trial labels and identical sessions")
                paths[label] = variant._nav(before=cut).loc[train.index]
            panel = pd.DataFrame(paths)
            with TemporaryDirectory() as tmp:
                evidence["statistical_validation"] = selection(
                    panel, "control", Path(tmp), risk_free_rate=rate
                )
            folds = []
            returns = panel.pct_change(fill_method=None)
            for history, test in windows(train.index, 5, 5):
                sample = returns.loc[history[1:]]
                scores = sharpe_ratio(sample, risk_free_rate=rate)
                if scores.isna().all():
                    continue
                winner = scores.idxmax()
                folds.append(
                    dict(
                        training_end=str(history[-1]),
                        start=str(test[1]),
                        end=str(test[-1]),
                        winner=winner,
                        total_return=panel[winner].loc[test[-1]] / panel[winner].loc[test[0]] - 1,
                        control=train.loc[test[-1]] / train.loc[test[0]] - 1,
                    )
                )
            evidence["walk_forward"] = folds
        else:
            unavailable["walk_forward"] = (
                "Supply completed parameter variants for selection and walk-forward tests"
            )
        if (
            model.execution_mode == "weights"
            and model.weight_execution == "fast"
            and not model.cash_yield_annual
            and isinstance(model.weight_cost_model, FixedBpsWeightCostModel)
            and not valuation["marks"]
            and np.isfinite(model.instruments_data.get_feature("adj_close").loc[nav.index])
            .all()
            .all()
        ):
            close = model.instruments_data.get_feature("adj_close").loc[nav.index]
            flags = self._account.rebalance_flags.loc[nav.index].astype(bool)
            weights = self._account.weights.loc[nav.index, close.columns]
            if not np.isfinite(close).all().all() or (close <= 0).any().any():
                raise ValueError("Replay requires complete positive prices")
            evidence["audit"]["prices_sha256"] = _digest(close)
            evidence["risk_contributions"] = _contributions(close, weights, flags, lookback)

            def replay(w: pd.DataFrame, delay: int = 0, multiple: int = 1) -> pd.Series:
                return _replay(model, close, w, flags, delay, multiple)

            base = replay(weights)
            if not np.allclose(nav, base, rtol=1e-9, atol=1e-7):
                raise ValueError("Zero-stress replay does not reproduce the original account")
            stress = {
                f"delay_{d}": _stats(
                    replay(weights, d).pct_change(fill_method=None).iloc[1:], rate, nav.index[0]
                )
                for d in (1, 2, 3)
            }
            for factor in (2, 3, 5):
                stress[f"cost_{factor}x"] = _stats(
                    replay(weights, multiple=factor).pct_change(fill_method=None).iloc[1:],
                    rate,
                    nav.index[0],
                )
            evidence["execution_stress"] = stress
            volume = model.instruments_data.get_feature("volume")
            if isinstance(volume, pd.DataFrame) and set(close).issubset(volume):
                adv, _ = liquidity_history({"close": close, "volume": volume.reindex_like(close)})
                trades = model._weight_cost_breakdown.quantity_deltas.abs().reindex_like(close)
                valid = (adv > 0) & np.isfinite(adv)
                participation = (trades / adv.where(valid)).where(trades > 0)
                peak = participation.max().max()
                evidence["capacity"] = dict(
                    method="Peak implied trade / prior 20-session average volume",
                    passed=not bool(((trades > 0) & ~valid).any().any()) and np.isfinite(peak),
                    peak_participation=peak,
                    half_volume_peak=2 * peak,
                    uncovered_trades=int(((trades > 0) & ~valid).sum().sum()),
                    measured_trades=int(participation.count().sum()),
                )
            else:
                unavailable["capacity"] = "No matching volume history"
            equal = pd.DataFrame(1 / len(close.columns), index=close.index, columns=close.columns)
            eligible = weights.abs().sum(axis=1).gt(0).cummax()
            equal.loc[~eligible] = 0.0
            inv = 1 / close.pct_change(fill_method=None).rolling(lookback).std().shift()
            inv = inv.div(inv.sum(axis=1), axis=0)
            inv.iloc[: lookback + 1] = 0.0
            inv.loc[~eligible] = 0.0
            if not np.isfinite(inv).all().all():
                raise ValueError("Undefined inverse volatility")
            evidence["alternative_portfolios"] = {
                name: _stats(replay(w).pct_change(fill_method=None).iloc[1:], rate, nav.index[0])
                for name, w in [("equal_weight", equal), ("inverse_volatility", inv)]
            }
            if "seed" in cfg:
                if isinstance(cfg["seed"], bool) or not isinstance(cfg["seed"], (int, np.integer)):
                    raise TypeError("seed must be an integer")
                rng = np.random.default_rng(cfg["seed"])
                assignments = []
                for _ in range(cfg.get("permutations", 100)):
                    shuffled = weights.copy()
                    shuffled.iloc[:] = weights.to_numpy()[:, rng.permutation(len(close.columns))]
                    assignments.append(
                        _stats(
                            replay(shuffled).pct_change(fill_method=None).iloc[1:],
                            rate,
                            nav.index[0],
                        )
                    )
                evidence["alternative_portfolios"]["random_assignment"] = dict(
                    seed=cfg["seed"], trials=assignments
                )
                config_mc = MCPTConfig(
                    seed=int(cfg["seed"]),
                    n_permutations=cfg.get("permutations", 100),
                    store_null_paths=0,
                    risk_free_rate=rate,
                )
                evidence["permutation_tests"] = (
                    MCPTRunner(config_mc)
                    .run(
                        weights.loc[train.index],
                        close.pct_change(fill_method=None).loc[train.index],
                    )
                    .to_dict()
                )
                evidence["permutation_tests"]["scope"] = (
                    "Gross timing diagnostic without ledger costs"
                )
            else:
                unavailable["random_assignment"] = "Supply an explicit seed"
                unavailable["permutation_tests"] = "Supply an explicit seed"
        else:
            unavailable["weight_replay"] = (
                "Requires complete prices, fast weights, fixed bps costs and zero cash yield"
            )
        if "next_open" in cfg:
            other = cfg["next_open"]

            def execution_inputs(account: RunResult) -> tuple[Any, ...]:
                bt = account._model
                events = bt.equity_events
                buffer = bt._cash_reserve(nav.index)
                reserve = (
                    buffer if isinstance(buffer, pd.Series) else pd.Series(buffer, index=nav.index)
                )
                return (
                    _digest(reserve),
                    _digest(bt.instruments_data.get_feature("close").loc[nav.index]),
                    bt.financing,
                    bt.cash_yield_annual,
                    None
                    if events is None
                    else tuple(
                        action for action in events.actions if action.session <= nav.index[-1]
                    ),
                    None
                    if events is None or events.membership is None
                    else _digest(events.membership),
                )

            if (
                other._model.execution_mode != "weights"
                or other._model.weight_execution != "orders"
                or other._model.fill_engine.fill_at != "open"
                or model.strategy_name != other._model.strategy_name
                or not comparable(other)
                or execution_inputs(self) != execution_inputs(other)
                or not model.instruments_data.get_feature(
                    "strategies", model.strategy_name, "weights"
                )
                .loc[nav.index]
                .equals(
                    other._model.instruments_data.get_feature(
                        "strategies", model.strategy_name, "weights"
                    ).loc[nav.index]
                )
                or not model.instruments_data.get_feature("open")
                .loc[nav.index]
                .equals(other._model.instruments_data.get_feature("open").loc[nav.index])
            ):
                raise ValueError("Expected a matching next-open order account")
            evidence.setdefault("execution_stress", {})["next_open"] = _stats(
                other._nav(before=cut).loc[nav.index].pct_change(fill_method=None).iloc[1:],
                rate,
                nav.index[0],
            )
        else:
            unavailable["next_open"] = "Supply an independently executed next-open account"
        thresholds = cfg.get("thresholds", {})
        checks = {}
        for name, value in thresholds.items():
            if (
                name not in ("sharpe", "cagr", "max_drawdown_floor")
                or not np.isfinite(value)
                or (name == "max_drawdown_floor" and not -1 <= value <= 0)
            ):
                raise ValueError("Expected finite minimum thresholds")
            observed = performance["max_drawdown" if name == "max_drawdown_floor" else name]
            checks[name] = dict(
                minimum=value,
                observed=observed,
                passed=observed >= value if observed is not None else None,
            )
        if valuation["blocked"]:
            unavailable["performance"] = valuation["reason"]
            evidence["diagnostics"] = dict(status="unverified", performance=performance)
            evidence["performance"] = None
            for check in checks.values():
                check["passed"] = None
        evidence["validation_checks"] = checks
        evidence["unavailable"] = unavailable
        data = clean(evidence)
        if cut is not None:
            audit = hashlib.sha256(
                json.dumps(data, sort_keys=True, allow_nan=False).encode()
            ).hexdigest()
            if frozen and audit != frozen["audit"]:
                raise ValueError("The research report has already been fixed")
            if not frozen:
                self._account._holdout = dict(
                    cut=cut,
                    rate=rate,
                    base=nav.index[-1],
                    digest=_digest(full_nav),
                    audit=audit,
                    revealed=False,
                )
        return ResearchReport(data)


async def run_holdout(
    strategy: type[Any],
    train_data: pd.DataFrame,
    test_data: pd.DataFrame,
    *,
    config: dict[str, Any] | None = None,
    **settings: Any,
) -> ResearchReport:
    """Freeze a local daily study before running a fresh account on later sessions."""
    from backtester.core import Backtester
    from backtester.local_data import PRICE_FIELDS, load_local_data
    from backtester.research.audit import fingerprint

    if not isinstance(strategy, type) or not issubclass(strategy, Backtester):
        raise TypeError("run_holdout requires a Backtester class")
    # Precomputed trials, signals and external histories can cross the split.
    cfg = deepcopy(config or {})
    if cfg.keys() - {"seed", "lookback", "permutations", "thresholds"}:
        raise ValueError("Use only research settings without external histories")
    allowed = {
        "strategy_name",
        "strategy_type",
        "initial_capital",
        "instruments",
        "target_volatility",
        "max_position_size",
        "indicators_config",
        "execution_mode",
        "weight_execution",
        "contract_specs",
        "equity_symbols",
        "fill_at",
        "max_volume_participation",
        "volume_lookback",
        "expected_open_volume_fraction",
        "rebalance_policy",
        "risk_model",
        "funding_policy",
        "min_trade_value",
        "cash_yield_annual",
        "risk_free_rate",
        "strategy_parameters",
        "seed",
        "price_basis",
        "cash_buffer",
        "cost_profile",
        "allow_leverage",
        "max_stale_exposure",
    }
    if unknown := settings.keys() - allowed:
        raise ValueError(f"Unsupported holdout settings: {sorted(unknown)}")
    if isinstance(settings.get("cash_buffer"), pd.Series):
        raise ValueError("Use one fixed cash_buffer for both accounts")
    options = deepcopy(settings)
    columns = ["date", "symbol", *PRICE_FIELDS]

    def snapshot(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DatetimeIndex]:
        if (
            not isinstance(frame, pd.DataFrame)
            or not frame.columns.is_unique
            or set(columns) != set(frame)
        ):
            raise ValueError("Supply only date, symbol and daily price columns")
        bars = frame[columns].copy(deep=True).reset_index(drop=True)
        bars.attrs.clear()
        bars["date"] = pd.to_datetime(bars["date"], utc=True)
        bars["symbol"] = bars["symbol"].astype(str).str.strip().str.upper()
        dates = pd.DatetimeIndex(bars["date"].unique()).sort_values()
        if (
            len(dates) < 3
            or dates.hasnans
            or not dates.equals(dates.normalize())
            or any(
                not g.is_monotonic_increasing or not g.is_unique
                for _, g in bars.groupby("symbol")["date"]
            )
        ):
            raise ValueError("Use unique increasing daily UTC dates per instrument")
        return bars, dates

    train, first = snapshot(train_data)
    test, last = snapshot(test_data)
    if first[-1] >= last[0]:
        raise ValueError("Holdout dates must strictly follow training dates")
    symbols = list(train["symbol"].unique())
    options.setdefault("instruments", symbols)
    if set(symbols) != set(test["symbol"]) or set(symbols) != set(options["instruments"]):
        raise ValueError("Use the same explicit instruments in both accounts")

    def check_options(model: Any) -> None:
        from backtester.mixins.reporting import _evidence

        attributes = {
            "risk_free_rate": "_risk_free_rate",
            "risk_model": "_risk_model",
            "rebalance_policy": "_rebalance_policy",
            "max_position_size": "_target_cap",
        }
        for key, requested in options.items():
            if requested is None:
                continue
            if key == "equity_symbols":
                if model._equity_symbols != {s.strip().upper() for s in requested}:
                    raise ValueError("The strategy changed equity_symbols")
                continue
            if key == "contract_specs":
                if any(
                    model.contract_specs.get(str(s).upper()) != spec
                    for s, spec in requested.items()
                ):
                    raise ValueError("The strategy changed contract_specs")
                continue
            owner = (
                model.fill_engine
                if key
                in {
                    "fill_at",
                    "max_volume_participation",
                    "volume_lookback",
                    "expected_open_volume_fraction",
                }
                else model
            )
            actual = getattr(owner, attributes.get(key, key), None)
            if _evidence(actual) != _evidence(requested):
                raise ValueError(f"The strategy changed the supplied {key}")

    async def execute(bars: pd.DataFrame, dates: pd.DatetimeIndex) -> RunResult:
        expected = load_local_data(
            bars,
            instruments=options["instruments"],
            price_basis=options.get("price_basis") or "total_return",
        )["local_data"]["sha256"]
        model = strategy(
            **deepcopy(options),
            source="local",
            local_data=bars,
            csv_config=False,
            backtest_period={"start": str(dates[0].date()), "end": str(dates[-1].date())},
            skip_analysis=True,
            show_text_reports=False,
            save_text_reports=False,
            save_portfolio_plots=False,
            show_portfolio_plots=False,
        )
        if getattr(model, "_run_started_at", None) is not None:
            raise ValueError("Expected a fresh holdout account")
        name = model.strategy_name
        if not name or Path(name).name != name or name in (".", ".."):
            raise ValueError("Use a single strategy name for a holdout")
        check_options(model)
        # Ordinary runs archive before returning. Isolate that output even with QJ_OUTPUT_DIR.
        with TemporaryDirectory() as folder:
            model._reports_directory = folder
            model._plots_directory = folder
            result = await model.run_strategy()
        check_options(model)
        if model.execution_mode == "weights":
            effective = getattr(model.portfolio_data, "cash_buffer", None)
            if (
                effective is None
                or isinstance(effective, pd.Series)
                or effective != model.cash_buffer
            ):
                raise ValueError("The effective cash_buffer changed during the holdout run")
        if (
            not isinstance(result, RunResult)
            or result._model is not model
            or result._manifest.get("dataset_sha256") != expected
        ):
            raise ValueError("The account did not use the frozen local dataset")
        nav = result._nav()
        index = pd.to_datetime(nav.index, utc=True)
        if not index.equals(dates[: len(index)] if nav.iloc[-1] <= 0 else dates):
            raise ValueError("The account dates do not match the supplied sessions")
        return result

    def contract(result: RunResult) -> str:
        manifest = deepcopy(result._manifest)
        manifest.pop("dataset_sha256")
        manifest.pop("configuration_sha256")
        manifest["configuration"].pop("backtest_period")
        return fingerprint(manifest)

    training = await execute(train, first)
    baseline = contract(training)
    data = deepcopy((await training.research(config=deepcopy(cfg))).data)
    if "liquidation" in (data.get("diagnostics") or {}):
        data["unavailable"] = {"holdout": "Training account ended in insolvency"}
        return ResearchReport(data)
    data["unavailable"].pop("holdout", None)
    data["holdout"] = {
        "start": str(last[0]),
        "independence": "Separate local accounts",
        "scope": "Fresh capital and warm-up. External data and selection remain unverified.",
    }
    digest = fingerprint(data)
    testing = await execute(test, last)
    if (
        testing._model is training._model
        or testing._account is training._account
        or contract(testing) != baseline
    ):
        raise ValueError("The holdout account or strategy settings changed")
    result = await testing.research(config=deepcopy(cfg))
    result.data["holdout"] = {**data["holdout"], "audit": digest}
    result.data.get("unavailable", {}).pop("holdout", None)
    pending = [result]

    def reveal(current: dict[str, Any]) -> ResearchReport:
        if fingerprint(current) != digest:
            raise ValueError("The frozen training report changed")
        if not pending:
            raise ValueError("Only a single holdout reveal is permitted")
        return pending.pop()

    return ResearchReport(data, reveal)
