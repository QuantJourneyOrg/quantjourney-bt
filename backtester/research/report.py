# QuantJourney Backtester
# Copyright (c) 2026 QuantJourney.
# Licensed under the Apache License 2.0.
"""Reproducible research on a completed daily account. No network or plotting."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
import pandas as pd

from backtester.portfolio.accounting.ledger import build_weight_ledger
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

    def _nav(self) -> pd.Series:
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
            or not np.isfinite(nav).all()
            or (nav <= 0).any()
            or len(nav) < 3
        ):
            raise ValueError("Research requires a positive daily account with unique ordered dates")
        return nav

    async def research(
        self, profile: str = "full", config: dict[str, Any] | None = None
    ) -> ResearchReport:
        cfg = dict(config or {})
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
        nav = self._nav()
        if getattr(self._account, "periods_per_year", 252) != 252:
            raise ValueError("Full research requires 252 sessions per year")
        lookback = cfg.get("lookback", 63)
        if type(lookback) is not int or lookback < 2:
            raise ValueError("Invalid lookback")
        rate = model._risk_free_rate
        r = nav.pct_change(fill_method=None).iloc[1:]
        performance = _stats(r, rate, nav.index[0])
        benchmark = cfg.get("benchmark_returns", getattr(self._account, "benchmark_returns", None))
        comparisons: dict[str, Any] = {}
        if benchmark is not None:
            if not isinstance(benchmark, pd.Series) or not benchmark.index.is_unique:
                raise ValueError("Expected dated benchmark returns")
            benchmark = benchmark.reindex(r.index)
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
                risk_diagnostics=getattr(model, "_risk_diagnostics", {}),
                limit_violations={
                    k: v
                    for k, v in getattr(model, "_rebalance_stats", {}).items()
                    if k.endswith("_limit_violation")
                },
                annualization={"basis": "calendar", "minimum_sessions": 20},
                strategy=model.strategy_name,
                engine=__version__,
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
        unavailable: dict[str, str] = {}
        train = nav
        if "holdout_start" in cfg:
            cut = pd.Timestamp(cfg["holdout_start"])
            if cut.tzinfo is None and pd.DatetimeIndex(nav.index).tz is not None:
                cut = cut.tz_localize(pd.DatetimeIndex(nav.index).tz)
            train = nav[nav.index < cut]
            if len(train) < 3:
                raise ValueError("Insufficient training history")
            evidence["holdout"] = dict(
                start=str(cut),
                independence="Not verified",
                performance=_stats(r[r.index >= cut], rate),
            )
        else:
            unavailable["holdout"] = "No predeclared date supplied"

        def comparable(candidate: RunResult) -> bool:
            return (
                candidate._nav().index.equals(nav.index)
                and model.initial_capital == candidate._model.initial_capital
                and model.base_currency == candidate._model.base_currency
                and model.instruments_data.get_feature("adj_close")
                .loc[nav.index]
                .equals(candidate._model.instruments_data.get_feature("adj_close").loc[nav.index])
            )

        variants = cfg.get("variants", {})
        if variants:
            paths = {"control": train}
            for label, variant in variants.items():
                if (
                    not isinstance(label, str)
                    or not label
                    or label == "control"
                    or not comparable(variant)
                ):
                    raise ValueError("Expected distinct trial labels and identical sessions")
                paths[label] = variant._nav().loc[train.index]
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
                f"delay_{d}": _stats(replay(weights, d).pct_change(fill_method=None).iloc[1:], rate)
                for d in (1, 2, 3)
            }
            for factor in (2, 3, 5):
                stress[f"cost_{factor}x"] = _stats(
                    replay(weights, multiple=factor).pct_change(fill_method=None).iloc[1:], rate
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
                name: _stats(replay(w).pct_change(fill_method=None).iloc[1:], rate)
                for name, w in [("equal_weight", equal), ("inverse_volatility", inv)]
            }
            rng = np.random.default_rng(cfg.get("seed", 0))
            shuffled = weights.copy()
            shuffled.iloc[:] = weights.to_numpy()[:, rng.permutation(len(close.columns))]
            evidence["alternative_portfolios"]["random_assignment"] = _stats(
                replay(shuffled).pct_change(fill_method=None).iloc[1:], rate
            )
            config_mc = MCPTConfig(
                seed=cfg.get("seed", 0),
                n_permutations=cfg.get("permutations", 100),
                store_null_paths=0,
                risk_free_rate=rate,
            )
            evidence["permutation_tests"] = (
                MCPTRunner(config_mc)
                .run(weights.loc[train.index], close.pct_change(fill_method=None).loc[train.index])
                .to_dict()
            )
            evidence["permutation_tests"]["scope"] = "Gross timing diagnostic without ledger costs"
        else:
            unavailable["weight_replay"] = (
                "Requires fast weights with fixed basis-point costs and zero cash yield"
            )
        if "next_open" in cfg:
            other = cfg["next_open"]
            if (
                other._model.execution_mode != "weights"
                or other._model.weight_execution != "orders"
                or other._model.fill_engine.fill_at != "open"
                or model.strategy_name != other._model.strategy_name
                or not comparable(other)
                or not model.instruments_data.get_feature(
                    "strategies", model.strategy_name, "weights"
                ).equals(
                    other._model.instruments_data.get_feature(
                        "strategies", model.strategy_name, "weights"
                    )
                )
                or not model.instruments_data.get_feature("open").equals(
                    other._model.instruments_data.get_feature("open")
                )
            ):
                raise ValueError("Expected a matching next-open order account")
            evidence.setdefault("execution_stress", {})["next_open"] = _stats(
                other._nav().pct_change(fill_method=None).iloc[1:], rate
            )
        else:
            unavailable["next_open"] = "Supply an independently executed next-open account"
        thresholds = cfg.get("thresholds", {})
        checks = {}
        for name, value in thresholds.items():
            if name not in ("sharpe", "cagr", "max_drawdown") or not np.isfinite(value):
                raise ValueError("Expected finite minimum thresholds")
            observed = performance[name]
            checks[name] = dict(
                minimum=value,
                observed=observed,
                passed=observed >= value if observed is not None else None,
            )
        evidence["validation_checks"] = checks
        evidence["unavailable"] = unavailable
        return ResearchReport(clean(evidence))
