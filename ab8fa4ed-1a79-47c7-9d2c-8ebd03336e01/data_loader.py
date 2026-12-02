"""Data providers and normalization for portfolio, benchmark, and factor inputs.

Add a new provider by implementing the same normalized-return/factor DataFrame
contract as the functions below. Custom factor CSV ingestion can be registered
alongside ``load_fama_french_factors`` without changing the analytics engine.
"""

from __future__ import annotations

from collections.abc import Mapping
from io import BytesIO

import numpy as np
import pandas as pd
import streamlit as st

from config import (
    CACHE_TTL_SECONDS,
    DEFAULT_ANNUAL_RISK_FREE_RATE,
    FACTOR_COLUMNS,
    TRADING_DAYS_PER_YEAR,
)


class DataLoadError(ValueError):
    """Raised when an input source cannot be normalized into daily observations."""


def _as_datetime_index(frame: pd.DataFrame, date_column: str = "Date") -> pd.DataFrame:
    result = frame.copy()
    if date_column in result.columns:
        result[date_column] = pd.to_datetime(result[date_column], errors="coerce")
        result = result.dropna(subset=[date_column]).set_index(date_column)
    if not isinstance(result.index, pd.DatetimeIndex):
        raise DataLoadError(f"Expected a '{date_column}' column or a DatetimeIndex.")
    result.index = pd.to_datetime(result.index).tz_localize(None)
    result.index.name = "Date"
    return result.sort_index()


def parse_ticker_weights(text: str) -> dict[str, float]:
    """Parse comma/newline separated ``TICKER:WEIGHT`` pairs from the sidebar."""
    weights: dict[str, float] = {}
    for item in text.replace("\n", ",").split(","):
        item = item.strip()
        if not item:
            continue
        try:
            ticker, weight = item.split(":", maxsplit=1)
            ticker = ticker.strip().upper()
            value = float(weight.strip())
        except (ValueError, TypeError) as exc:
            raise DataLoadError(
                f"Invalid holding '{item}'. Use entries such as AAPL:0.6, MSFT:0.4."
            ) from exc
        if not ticker or not np.isfinite(value):
            raise DataLoadError(f"Ticker and finite weight are required for '{item}'.")
        weights[ticker] = weights.get(ticker, 0.0) + value
    if not weights:
        raise DataLoadError("Enter at least one ticker and weight.")
    if all(weight == 0 for weight in weights.values()):
        raise DataLoadError("At least one portfolio weight must be non-zero.")
    return weights


def parse_holdings_table(holdings: pd.DataFrame) -> dict[str, float]:
    """Validate editable Ticker/Weight rows and combine repeated symbols."""
    required = {"Ticker", "Weight"}
    if not required.issubset(holdings.columns):
        raise DataLoadError("Portfolio holdings table needs Ticker and Weight columns.")
    weights: dict[str, float] = {}
    for row_number, row in enumerate(holdings.loc[:, ["Ticker", "Weight"]].itertuples(index=False), 1):
        raw_ticker, raw_weight = row
        ticker_is_blank = pd.isna(raw_ticker) or not str(raw_ticker).strip()
        weight_is_blank = pd.isna(raw_weight) or str(raw_weight).strip() == ""
        if ticker_is_blank and weight_is_blank:
            continue
        if ticker_is_blank or weight_is_blank:
            raise DataLoadError(
                f"Holdings row {row_number} needs both a ticker and a weight."
            )
        ticker = str(raw_ticker).strip().upper()
        try:
            weight = float(raw_weight)
        except (TypeError, ValueError) as exc:
            raise DataLoadError(f"Weight for {ticker} must be a number.") from exc
        if not np.isfinite(weight):
            raise DataLoadError(f"Weight for {ticker} must be finite.")
        weights[ticker] = weights.get(ticker, 0.0) + weight
    if weights and all(weight == 0 for weight in weights.values()):
        raise DataLoadError("At least one portfolio weight must be non-zero.")
    return weights


def _read_uploaded_file(uploaded_file) -> pd.DataFrame:
    name = uploaded_file.name.lower()
    payload = uploaded_file.getvalue()
    if name.endswith(".csv"):
        return pd.read_csv(BytesIO(payload))
    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(BytesIO(payload))
    raise DataLoadError("Upload a CSV or Excel file.")


def _returns_from_prices(prices: pd.DataFrame, weights: Mapping[str, float]) -> pd.Series:
    missing = sorted(set(weights).difference(prices.columns))
    if missing:
        raise DataLoadError(f"Price data is missing requested ticker(s): {', '.join(missing)}.")
    asset_returns = prices[list(weights)].pct_change(fill_method=None)
    weight_series = pd.Series(weights, dtype=float)
    portfolio_returns = asset_returns.mul(weight_series, axis="columns").sum(
        axis="columns", min_count=len(weight_series)
    )
    portfolio_returns.name = "Portfolio_Return"
    return portfolio_returns.dropna()


@st.cache_data(ttl=CACHE_TTL_SECONDS, show_spinner=False)
def _download_adjusted_close(tickers: tuple[str, ...], start: str, end: str) -> pd.DataFrame:
    """Download adjusted prices; cached locally by Streamlit between reruns."""
    try:
        import yfinance as yf
    except ImportError as exc:
        raise DataLoadError("Install yfinance to load ticker-based portfolios.") from exc
    downloaded = yf.download(
        list(tickers),
        start=start,
        end=end,
        auto_adjust=True,
        progress=False,
        threads=True,
    )
    if downloaded.empty:
        raise DataLoadError(f"No price data returned for: {', '.join(tickers)}.")
    if isinstance(downloaded.columns, pd.MultiIndex):
        level_values = downloaded.columns.get_level_values(0)
        if "Close" not in level_values:
            raise DataLoadError("Yahoo Finance response did not contain adjusted close prices.")
        close = downloaded.xs("Close", axis=1, level=0)
    elif "Close" in downloaded.columns:
        close = downloaded[["Close"]].rename(columns={"Close": tickers[0]})
    else:
        raise DataLoadError("Yahoo Finance response did not contain adjusted close prices.")
    if isinstance(close, pd.Series):
        close = close.to_frame(name=tickers[0])
    close.columns = [str(column).upper() for column in close.columns]
    close.index = pd.to_datetime(close.index).tz_localize(None)
    return close.sort_index().dropna(how="all")


def load_ticker_portfolio(
    weights: Mapping[str, float], start: str, end: str
) -> pd.Series:
    """Calculate daily weighted asset returns using the supplied, unscaled weights."""
    symbols = tuple(sorted({symbol.upper() for symbol in weights}))
    prices = _download_adjusted_close(symbols, start, end)
    normalized_weights = {symbol.upper(): float(weight) for symbol, weight in weights.items()}
    return _returns_from_prices(prices, normalized_weights)


@st.cache_data(ttl=CACHE_TTL_SECONDS, show_spinner=False)
def load_benchmark_returns(
    ticker: str, start: str, end: str
) -> pd.Series:
    """Load adjusted benchmark prices and convert them to daily simple returns."""
    prices = _download_adjusted_close((ticker.upper(),), start, end)
    returns = prices[ticker.upper()].pct_change(fill_method=None).dropna()
    returns.name = "Benchmark_Return"
    return returns


def portfolio_from_upload(uploaded_file, start: str, end: str) -> pd.Series:
    """Normalize Date/Portfolio_Return, Date/Portfolio_Value, or Ticker/Weight input."""
    frame = _read_uploaded_file(uploaded_file)
    frame.columns = [str(column).strip() for column in frame.columns]
    columns = set(frame.columns)
    if {"Ticker", "Weight"}.issubset(columns):
        weights_frame = frame[["Ticker", "Weight"]].dropna()
        weights_frame["Ticker"] = weights_frame["Ticker"].astype(str).str.strip().str.upper()
        weights_frame["Weight"] = pd.to_numeric(weights_frame["Weight"], errors="coerce")
        weights_frame = weights_frame.dropna(subset=["Weight"])
        if weights_frame.empty:
            raise DataLoadError("The Ticker/Weight upload contains no valid holdings.")
        weights = weights_frame.groupby("Ticker")["Weight"].sum().to_dict()
        if all(weight == 0 for weight in weights.values()):
            raise DataLoadError("At least one uploaded portfolio weight must be non-zero.")
        return load_ticker_portfolio(weights, start, end)
    if "Date" not in columns:
        raise DataLoadError("Return/value uploads must include a Date column.")
    dated = _as_datetime_index(frame)
    if "Portfolio_Return" in dated.columns:
        values = pd.to_numeric(dated["Portfolio_Return"], errors="coerce")
        returns = values.dropna().astype(float)
    elif "Portfolio_Value" in dated.columns:
        values = pd.to_numeric(dated["Portfolio_Value"], errors="coerce").dropna()
        returns = values.pct_change(fill_method=None).dropna()
    else:
        raise DataLoadError(
            "Upload Date with Portfolio_Return or Portfolio_Value, or Ticker with Weight."
        )
    returns.name = "Portfolio_Return"
    if returns.empty:
        raise DataLoadError("The portfolio input contains no valid daily return observations.")
    if returns.index.has_duplicates:
        raise DataLoadError("Portfolio input must contain no more than one observation per date.")
    return returns


@st.cache_data(persist="disk", show_spinner=False)
def load_fama_french_factors() -> pd.DataFrame:
    """Fetch daily FF5 factors and RF from Ken French; Streamlit caches the result on disk.

    For custom factor data, provide a provider that returns these same columns as
    decimal daily returns and a DatetimeIndex, then pass it to the analytics layer.
    """
    try:
        from pandas_datareader import data as web
    except ImportError as exc:
        raise DataLoadError("Install pandas_datareader to load Ken French factor data.") from exc
    try:
        raw5 = web.DataReader("F-F_Research_Data_5_Factors_2x3_daily", "famafrench")[0]
        raw3 = web.DataReader("F-F_Research_Data_Factors_daily", "famafrench")[0]
    except Exception as exc:
        raise DataLoadError(f"Could not retrieve daily Fama-French factor data: {exc}") from exc
    raw5 = raw5.copy()
    raw5.index = pd.to_datetime(raw5.index)
    raw5.columns = [str(column).strip() for column in raw5.columns]
    raw3 = raw3.copy()
    raw3.index = pd.to_datetime(raw3.index)
    raw3.columns = [str(column).strip() for column in raw3.columns]
    required = (*FACTOR_COLUMNS, "RF")
    missing5 = sorted(set(required).difference(raw5.columns))
    missing3 = sorted(set(("Mkt-RF", "SMB", "HML", "RF")).difference(raw3.columns))
    if missing5 or missing3:
        missing = sorted(set(missing5 + missing3))
        raise DataLoadError(f"Fama-French data is missing columns: {', '.join(missing)}.")
    factors = raw5.loc[:, list(required)].apply(pd.to_numeric, errors="coerce")
    ff3_columns = ("Mkt-RF", "SMB", "HML", "RF")
    factors.loc[:, list(ff3_columns)] = raw3.loc[:, list(ff3_columns)].apply(
        pd.to_numeric, errors="coerce"
    )
    factors = factors / 100.0
    factors.index.name = "Date"
    return factors.dropna(subset=list(required)).sort_index()


def make_mock_market_data(
    observations: int = 1260, seed: int = 17
) -> tuple[pd.Series, pd.Series, pd.DataFrame]:
    """Create reproducible synthetic portfolio, benchmark, and daily factor series."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=observations)
    factors = pd.DataFrame(
        rng.normal(0.00015, [0.0105, 0.0040, 0.0042, 0.0032, 0.0030], (observations, 5)),
        index=dates,
        columns=FACTOR_COLUMNS,
    )
    factors["RF"] = (1 + DEFAULT_ANNUAL_RISK_FREE_RATE) ** (
        1 / TRADING_DAYS_PER_YEAR
    ) - 1
    benchmark = factors["Mkt-RF"] + factors["RF"]
    portfolio = (
        0.00020
        + 0.85 * factors["Mkt-RF"]
        + 0.18 * factors["SMB"]
        - 0.08 * factors["HML"]
        + 0.12 * factors["RMW"]
        + 0.04 * factors["CMA"]
        + factors["RF"]
        + rng.normal(0, 0.003, observations)
    )
    portfolio.name = "Portfolio_Return"
    benchmark.name = "Benchmark_Return"
    return portfolio, benchmark, factors


def daily_risk_free_rate(index: pd.Index) -> pd.Series:
    """Return a constant daily RF series using an effective annual-rate convention."""
    daily_rate = (1 + DEFAULT_ANNUAL_RISK_FREE_RATE) ** (
        1 / TRADING_DAYS_PER_YEAR
    ) - 1
    return pd.Series(daily_rate, index=index, name="RF")
