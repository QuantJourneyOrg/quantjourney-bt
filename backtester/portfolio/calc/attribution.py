# QuantJourney Backtester
# Copyright (c) 2026 QuantJourney.
# Licensed under the Apache License 2.0.

"""
Factor attribution: OLS factor exposures, alpha and factor contributions.

The functions fit a linear factor model to each return column,

    r_t = alpha + beta_1 f_1t + ... + beta_K f_Kt + e_t,

by ordinary least squares over the whole sample, and split returns into
factor contributions. They return point estimates only: no standard
errors, no t-statistics, no R-squared and no HAC (autocorrelation-robust)
correction. ``alpha`` is in the units of the input, per period: a daily
input gives a daily alpha.

Inputs must be finite. Align the returns and the factors to one calendar
and drop warm-up rows first: a NaN in a return column makes all of that
column's coefficients NaN, and a NaN in a factor makes the SVD fail.

Usage::

    from backtester.portfolio.calc.attribution import compute_factor_exposures_ols

    coefs = compute_factor_exposures_ols(strategy_returns, factor_returns)
    alpha_per_day, betas = coefs["alpha"], coefs.drop(columns="alpha")
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_factor_exposures_ols(
    returns: pd.DataFrame,
    factor_returns: pd.DataFrame,
    *,
    add_intercept: bool = True,
) -> pd.DataFrame:
    """
    Full-sample OLS coefficients of each return column on the factors.

    Args:
        returns: T x N frame, one column per instrument or strategy.
        factor_returns: T x K frame, one column per factor.
        add_intercept: add a constant regressor; its coefficient is
            returned as ``alpha``.

    Returns:
        N x (K + 1) frame (N x K without the intercept), indexed by the
        return columns. Columns are ``alpha`` (per period) followed by the
        factor names. Only the dates in both inputs are used (inner join).
        Raises ``ValueError`` when there are no more shared dates than
        regressors.
        The solution is ``pinv(X'X) X'y``: with collinear factors the
        pseudo-inverse silently returns the minimum-norm split of the
        betas instead of raising.
    """
    ret_al, fac_al = returns.align(factor_returns, join="inner", axis=0)
    X = fac_al.copy()
    if add_intercept:
        X = pd.concat([pd.Series(1.0, index=X.index, name="const"), X], axis=1)
    if len(X) <= X.shape[1]:
        # With no shared dates the pseudo-inverse returns zeros, not an error.
        raise ValueError(
            f"need more shared dates than regressors: {len(X)} shared dates, "
            f"{X.shape[1]} regressors; check that both indexes use the same dates "
            "and time zone"
        )
    XtX = X.T.dot(X)
    XtX_inv = np.linalg.pinv(XtX.values)
    Xt = X.T.values
    coefs: dict[object, np.ndarray] = {}
    for inst in ret_al.columns:
        y = ret_al[inst].to_numpy()
        beta = XtX_inv.dot(Xt.dot(y))
        coefs[inst] = beta
    coef_df = pd.DataFrame(coefs, index=X.columns).T
    if add_intercept:
        coef_df = coef_df.rename(columns={"const": "alpha"})
    return coef_df


def compute_factor_alpha(
    returns: pd.DataFrame,
    factor_returns: pd.DataFrame,
    *,
    add_intercept: bool = True,
) -> pd.Series:
    """
    Per-period OLS intercept of each return column.

    Returns the ``alpha`` column of :func:`compute_factor_exposures_ols`.
    With ``add_intercept=False`` the model has no intercept and the
    function returns 0.0 for every column.
    """
    coefs = compute_factor_exposures_ols(
        returns=returns, factor_returns=factor_returns, add_intercept=add_intercept
    )
    if "alpha" in coefs.columns:
        return coefs["alpha"]
    return pd.Series(0.0, index=coefs.index)


def compute_factor_attribution(
    factor_returns: pd.DataFrame, factor_exposures: pd.DataFrame
) -> pd.DataFrame:
    """
    Factor-explained return of each exposure row on each date.

    Args:
        factor_returns: T x K frame of factor returns.
        factor_exposures: M x K' frame of betas, one row per instrument
            (for example the output of :func:`compute_factor_exposures_ols`).

    Returns:
        T x M frame: for each date and exposure row, the sum over the
        shared factor names of beta times factor return. Columns that are
        not factor names (such as ``alpha``) are ignored, so the result
        holds no intercept and no residual. For one line per factor, call
        the function with one factor column at a time.

    Raises:
        ValueError: when no factor name appears in both frames.
    """
    common = factor_returns.columns.intersection(factor_exposures.columns)
    if common.empty:
        raise ValueError("No overlapping factor names between returns and exposures.")
    fr = factor_returns[common]
    fe_T = factor_exposures[common].T
    fe_T = fe_T.loc[common]
    return fr.dot(fe_T)


def compute_performance_attribution(excess_returns: pd.DataFrame) -> pd.DataFrame:
    """
    Append a ``Total`` column: the row sum of the contribution columns.

    The sum is a plain per-period sum that skips NaN cells. It does not
    compound and does not check that the parts add up to a portfolio
    return.
    """
    total = excess_returns.sum(axis=1)
    return pd.concat([excess_returns, total.rename("Total")], axis=1)
