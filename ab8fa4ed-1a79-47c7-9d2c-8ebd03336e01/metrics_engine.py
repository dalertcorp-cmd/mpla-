"""Pure analytics primitives for performance, risk, rolling, and factor models."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.regression.rolling import RollingOLS

from config import FACTOR_COLUMNS, FF3_COLUMNS, RegressionOptions, TRADING_DAYS_PER_YEAR

MetricPlugin = Callable[[pd.Series, pd.Series, int], float]
METRIC_PLUGINS: dict[str, MetricPlugin] = {}
FACTOR_MODEL_REGISTRY: dict[str, tuple[str, ...]] = {
    "ff5": FACTOR_COLUMNS,
    "ff3": FF3_COLUMNS,
}


def register_metric(name: str, calculator: MetricPlugin) -> None:
    """Register an additional scalar metric without modifying core calculations.

    A plugin receives raw returns, excess returns, and trading days per year.
    For example, a risk module can register historical VaR or CVaR calculations.
    """
    if not name or name in {
        "cagr",
        "volatility",
        "sharpe",
        "sortino",
        "max_drawdown",
        "observations",
    }:
        raise ValueError(f"Metric name is empty or reserved: {name!r}.")
    METRIC_PLUGINS[name] = calculator


def register_factor_model(name: str, columns: Sequence[str]) -> None:
    """Register factor columns for another OLS model (e.g. custom CSV/regime factors)."""
    normalized = tuple(columns)
    if not name or not normalized or len(set(normalized)) != len(normalized):
        raise ValueError("A factor model needs a name and unique factor columns.")
    FACTOR_MODEL_REGISTRY[name] = normalized


def _aligned_series(
    returns: pd.Series, risk_free: pd.Series | float = 0.0
) -> tuple[pd.Series, pd.Series]:
    r = pd.to_numeric(returns, errors="coerce").astype(float)
    rf = (
        pd.Series(float(risk_free), index=r.index)
        if np.isscalar(risk_free)
        else pd.to_numeric(risk_free, errors="coerce").reindex(r.index).astype(float)
    )
    frame = pd.concat([r.rename("return"), rf.rename("rf")], axis=1).dropna()
    return frame["return"], frame["rf"]


def performance_metrics(
    returns: pd.Series,
    risk_free: pd.Series | float = 0.0,
    trading_days: int = TRADING_DAYS_PER_YEAR,
) -> dict[str, float]:
    """Calculate CAGR, annualized volatility, Sharpe, Sortino, and max drawdown."""
    r, rf = _aligned_series(returns, risk_free)
    if r.empty:
        raise ValueError("At least one valid daily return is required.")
    growth = 1.0 + r
    if (growth < 0).any():
        cagr = float("nan")
    elif (growth == 0).any():
        cagr = -1.0
    else:
        cagr = float(np.expm1(np.log(growth).sum() * trading_days / len(r)))
    volatility = float(r.std(ddof=1) * np.sqrt(trading_days)) if len(r) > 1 else float("nan")
    excess = r - rf
    excess_std = float(excess.std(ddof=1))
    sharpe = (
        float(excess.mean() / excess_std * np.sqrt(trading_days))
        if len(excess) > 1 and excess_std > 0
        else float("nan")
    )
    downside_deviation = float(np.sqrt(np.square(np.minimum(excess, 0.0)).mean()))
    sortino = (
        float(excess.mean() / downside_deviation * np.sqrt(trading_days))
        if downside_deviation > 0
        else float("nan")
    )
    wealth = growth.cumprod()
    drawdown = wealth.div(wealth.cummax().clip(lower=1.0)).sub(1.0)
    metrics = {
        "cagr": cagr,
        "volatility": volatility,
        "sharpe": sharpe,
        "sortino": sortino,
        "max_drawdown": float(drawdown.min()),
        "observations": float(len(r)),
    }
    for name, calculator in METRIC_PLUGINS.items():
        metrics[name] = float(calculator(r, excess, trading_days))
    return metrics


def fit_ols(
    dependent: pd.Series,
    factors: pd.DataFrame,
    options: RegressionOptions = RegressionOptions(),
) -> dict:
    """Fit OLS with optional Newey-West HAC errors and return model plus tidy rows."""
    frame = pd.concat(
        [dependent.rename("dependent"), factors],
        axis=1,
        join="inner",
    ).replace([np.inf, -np.inf], np.nan).dropna()
    if frame.empty or len(frame) <= factors.shape[1] + 1:
        raise ValueError(
            f"Need more than {factors.shape[1] + 1} aligned observations for this regression."
        )
    x = sm.add_constant(frame[factors.columns], has_constant="add")
    model = sm.OLS(frame["dependent"], x, missing="raise")
    if options.use_hac:
        maxlags = min(max(0, int(options.hac_maxlags)), len(frame) - 1)
        result = model.fit(
            cov_type="HAC",
            cov_kwds={"maxlags": maxlags},
        )
    else:
        result = model.fit()
    rows = []
    for name in result.params.index:
        coefficient = float(result.params[name])
        is_alpha = name == "const"
        rows.append(
            {
                "factor": "Alpha" if is_alpha else name,
                "coefficient": coefficient,
                "annualized": (
                    float(np.expm1(np.log1p(coefficient) * TRADING_DAYS_PER_YEAR))
                    if is_alpha and coefficient > -1
                    else float("nan")
                ),
                "annualized_linear": coefficient * TRADING_DAYS_PER_YEAR if is_alpha else np.nan,
                "t_stat": float(result.tvalues[name]),
                "p_value": float(result.pvalues[name]),
            }
        )
    return {
        "result": result,
        "r_squared": float(result.rsquared),
        "observations": int(result.nobs),
        "rows": rows,
    }


def factor_regressions(
    portfolio_returns: pd.Series,
    factors: pd.DataFrame,
    risk_free: pd.Series | float,
    benchmark_returns: pd.Series,
    options: RegressionOptions = RegressionOptions(),
) -> dict[str, dict]:
    """Fit FF5, FF3, and CAPM models on exact common dates."""
    rf = (
        pd.Series(float(risk_free), index=portfolio_returns.index)
        if np.isscalar(risk_free)
        else risk_free.reindex(portfolio_returns.index)
    )
    excess = portfolio_returns - rf
    results: dict[str, dict] = {}
    for name, columns in FACTOR_MODEL_REGISTRY.items():
        if set(columns).issubset(factors.columns):
            regression_data = pd.concat(
                [excess.rename("dependent"), factors.loc[:, list(columns)]], axis=1
            ).replace([np.inf, -np.inf], np.nan).dropna()
            if len(regression_data) > len(columns) + 1:
                results[name] = fit_ols(excess, factors.loc[:, list(columns)], options)
    benchmark_excess = benchmark_returns - rf.reindex(benchmark_returns.index)
    capm_frame = pd.concat(
        [excess.rename("portfolio_excess"), benchmark_excess.rename("benchmark_excess")],
        axis=1,
    ).dropna()
    if len(capm_frame) > 2:
        capm = fit_ols(
            capm_frame["portfolio_excess"],
            capm_frame[["benchmark_excess"]].rename(columns={"benchmark_excess": "Beta"}),
            options,
        )
        capm["rows"][1]["factor"] = "Beta"
        results["capm"] = capm
    return results


def rolling_sharpe(
    returns: pd.Series,
    risk_free: pd.Series | float,
    window: int,
    trading_days: int = TRADING_DAYS_PER_YEAR,
) -> pd.Series:
    """Annualized rolling Sharpe computed from excess-return observations."""
    r, rf = _aligned_series(returns, risk_free)
    excess = r - rf
    rolling_mean = excess.rolling(window, min_periods=window).mean()
    rolling_std = excess.rolling(window, min_periods=window).std(ddof=1)
    result = rolling_mean.div(rolling_std).mul(np.sqrt(trading_days))
    result.name = "Rolling Sharpe"
    return result


def rolling_factor_betas(
    portfolio_returns: pd.Series,
    factors: pd.DataFrame,
    risk_free: pd.Series | float,
    window: int,
    columns: Sequence[str] = FACTOR_COLUMNS,
) -> pd.DataFrame:
    """Estimate rolling OLS factor exposures; can be replaced by a model plugin."""
    selected = list(columns)
    if not set(selected).issubset(factors.columns):
        return pd.DataFrame(index=portfolio_returns.index, columns=selected, dtype=float)
    rf = (
        pd.Series(float(risk_free), index=portfolio_returns.index)
        if np.isscalar(risk_free)
        else risk_free.reindex(portfolio_returns.index)
    )
    y = portfolio_returns - rf
    x = factors.reindex(portfolio_returns.index)[selected]
    frame = pd.concat([y.rename("y"), x], axis=1).dropna()
    if len(frame) < window:
        return pd.DataFrame(index=portfolio_returns.index, columns=selected, dtype=float)
    fitted = RollingOLS(
        frame["y"],
        sm.add_constant(frame[selected], has_constant="add"),
        window=window,
        min_nobs=window,
    ).fit(params_only=True)
    return fitted.params.drop(columns="const").reindex(portfolio_returns.index)


def drawdown_series(returns: pd.Series) -> pd.Series:
    """Return drawdown from running peak, based on growth of one unit of capital."""
    r = pd.to_numeric(returns, errors="coerce").dropna()
    wealth = (1.0 + r).cumprod()
    result = wealth.div(wealth.cummax().clip(lower=1.0)).sub(1.0)
    result.name = "Drawdown"
    return result
