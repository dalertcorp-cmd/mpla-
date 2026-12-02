"""Discover supported listings and retrieve recent Yahoo Finance prices.

Yahoo Finance is used as an access layer through yfinance, not a guaranteed
real-time feed. Universe lists come from exchange/public directory sources;
the complete European universe is supplied by the user as a ticker CSV because
there is no single stable, free, licensed directory for every European exchange.
"""

from __future__ import annotations

from io import StringIO

import pandas as pd
import requests
import streamlit as st

from config import CACHE_TTL_SECONDS

NASDAQ_DIRECTORY_URL = "https://www.nasdaqtrader.com/dynamic/SymDir/nasdaqlisted.txt"
SP500_DIRECTORY_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
MAX_QUOTE_TICKERS = 50

EUROPE_SAMPLE = pd.DataFrame(
    [
        ("ASML.AS", "ASML Holding", "Amsterdam"),
        ("SAP.DE", "SAP SE", "Xetra"),
        ("MC.PA", "LVMH", "Paris"),
        ("SHEL.L", "Shell plc", "London"),
        ("NESN.SW", "Nestle", "SIX Swiss Exchange"),
        ("ENI.MI", "Eni S.p.A.", "Milan"),
        ("IBE.MC", "Iberdrola", "Madrid"),
        ("VOLV-B.ST", "AB Volvo", "Stockholm"),
        ("NOVO-B.CO", "Novo Nordisk", "Copenhagen"),
        ("EQNR.OL", "Equinor", "Oslo"),
        ("NOKIA.HE", "Nokia", "Helsinki"),
        ("ABI.BR", "Anheuser-Busch InBev", "Brussels"),
        ("OMV.VI", "OMV AG", "Vienna"),
    ],
    columns=("Ticker", "Company", "Exchange"),
)


class UniverseLoadError(ValueError):
    """Raised when a market listing directory cannot be loaded or normalized."""


def _http_get(url: str) -> str:
    try:
        response = requests.get(
            url,
            timeout=25,
            headers={"User-Agent": "PortfolioTearsheet/1.0 (market-universe lookup)"},
        )
        response.raise_for_status()
    except requests.RequestException as exc:
        raise UniverseLoadError(f"Could not retrieve listing data from {url}: {exc}") from exc
    return response.text


@st.cache_data(ttl=CACHE_TTL_SECONDS, show_spinner=False)
def load_sp500_universe() -> pd.DataFrame:
    """Load current S&P 500 constituents from the public Wikipedia constituent table."""
    html = _http_get(SP500_DIRECTORY_URL)
    try:
        tables = pd.read_html(StringIO(html), match="Symbol")
        constituents = next(
            table for table in tables if {"Symbol", "Security"}.issubset(table.columns)
        )
    except (ValueError, StopIteration) as exc:
        raise UniverseLoadError("The S&P 500 constituent table format was not recognized.") from exc
    result = constituents.loc[:, ["Symbol", "Security"]].rename(
        columns={"Symbol": "Ticker", "Security": "Company"}
    )
    result["Ticker"] = result["Ticker"].astype(str).str.replace(".", "-", regex=False)
    result["Exchange"] = "S&P 500"
    return result.drop_duplicates("Ticker").sort_values("Ticker").reset_index(drop=True)


@st.cache_data(ttl=CACHE_TTL_SECONDS, show_spinner=False)
def load_nasdaq_universe() -> pd.DataFrame:
    """Load the exchange's Nasdaq-listed symbol directory; remove test issues and ETFs."""
    text = _http_get(NASDAQ_DIRECTORY_URL)
    try:
        directory = pd.read_csv(StringIO(text), sep="|", dtype=str)
    except (ValueError, pd.errors.ParserError) as exc:
        raise UniverseLoadError("The Nasdaq Trader symbol directory could not be parsed.") from exc
    required = {"Symbol", "Security Name", "Test Issue", "ETF"}
    if not required.issubset(directory.columns):
        raise UniverseLoadError("Nasdaq Trader's symbol-directory columns have changed.")
    directory = directory.loc[
        (directory["Test Issue"] == "N")
        & (directory["ETF"] == "N")
        & directory["Symbol"].notna()
        & ~directory["Symbol"].str.startswith("File Creation Time", na=False)
    ]
    result = directory.loc[:, ["Symbol", "Security Name"]].rename(
        columns={"Symbol": "Ticker", "Security Name": "Company"}
    )
    result["Exchange"] = "NASDAQ"
    return result.drop_duplicates("Ticker").sort_values("Ticker").reset_index(drop=True)


def load_europe_universe(uploaded_file) -> pd.DataFrame:
    """Normalize user-provided European Yahoo tickers (Ticker/Symbol + optional name)."""
    try:
        if uploaded_file.name.lower().endswith(".csv"):
            listing = pd.read_csv(uploaded_file)
        else:
            listing = pd.read_excel(uploaded_file)
    except (ValueError, OSError, pd.errors.ParserError) as exc:
        raise UniverseLoadError(f"Could not read the European listings file: {exc}") from exc
    listing.columns = [str(column).strip() for column in listing.columns]
    ticker_column = next(
        (column for column in ("Ticker", "Symbol", "Yahoo Ticker") if column in listing.columns),
        None,
    )
    if ticker_column is None:
        raise UniverseLoadError("European listings need a Ticker or Symbol column.")
    result = pd.DataFrame()
    result["Ticker"] = listing[ticker_column].astype("string").str.strip().str.upper()
    result["Company"] = (
        listing["Company"].astype("string").str.strip()
        if "Company" in listing.columns
        else result["Ticker"]
    )
    result["Exchange"] = (
        listing["Exchange"].astype("string").str.strip()
        if "Exchange" in listing.columns
        else "Europe"
    )
    result = result.dropna(subset=["Ticker"])
    result = result.loc[result["Ticker"].ne("")]
    if result.empty:
        raise UniverseLoadError("No tickers were found in the European listings file.")
    return result.drop_duplicates("Ticker").sort_values("Ticker").reset_index(drop=True)


def _close_prices(downloaded: pd.DataFrame, tickers: tuple[str, ...]) -> pd.DataFrame:
    """Extract adjusted-close/close columns across yfinance column layouts."""
    if downloaded.empty:
        return pd.DataFrame()
    if isinstance(downloaded.columns, pd.MultiIndex):
        close_level = next(
            (
                level
                for level in range(downloaded.columns.nlevels)
                if "Close" in downloaded.columns.get_level_values(level)
            ),
            None,
        )
        if close_level is None:
            return pd.DataFrame()
        prices = downloaded.xs("Close", axis=1, level=close_level)
    elif "Close" in downloaded.columns:
        prices = downloaded.loc[:, ["Close"]].rename(columns={"Close": tickers[0]})
    elif "Adj Close" in downloaded.columns:
        prices = downloaded.loc[:, ["Adj Close"]].rename(columns={"Adj Close": tickers[0]})
    else:
        return pd.DataFrame()
    if isinstance(prices, pd.Series):
        prices = prices.to_frame()
    return prices


@st.cache_data(ttl=60, show_spinner=False)
def load_latest_quotes(tickers: tuple[str, ...]) -> pd.DataFrame:
    """Return each ticker's latest daily close, prior close, and daily change.

    Requests are chunked and capped so a single rerun cannot trigger thousands
    of simultaneous Yahoo requests. This is the latest available daily bar,
    which may be delayed; it is not an exchange real-time quote service.
    """
    symbols = tuple(dict.fromkeys(symbol.strip().upper() for symbol in tickers if symbol.strip()))
    if not symbols:
        raise UniverseLoadError("Select one or more tickers first.")
    if len(symbols) > MAX_QUOTE_TICKERS:
        raise UniverseLoadError(
            f"Select at most {MAX_QUOTE_TICKERS} tickers per request to reduce Yahoo rate limits."
        )
    try:
        import yfinance as yf
    except ImportError as exc:
        raise UniverseLoadError("Install yfinance to retrieve Yahoo Finance prices.") from exc

    quote_frames = []
    for offset in range(0, len(symbols), 25):
        batch = symbols[offset : offset + 25]
        try:
            daily = yf.download(
                list(batch),
                period="5d",
                interval="1d",
                auto_adjust=False,
                progress=False,
                threads=False,
                group_by="column",
            )
        except Exception as exc:
            raise UniverseLoadError(f"Yahoo Finance price download failed: {exc}") from exc
        prices = _close_prices(daily, batch)
        if prices.empty:
            continue
        prices.columns = [str(column).upper() for column in prices.columns]
        prices = prices.sort_index()
        for symbol in batch:
            if symbol not in prices.columns:
                continue
            valid = prices[symbol].dropna()
            if valid.empty:
                continue
            latest = float(valid.iloc[-1])
            previous = float(valid.iloc[-2]) if len(valid) > 1 else float("nan")
            change = latest - previous if pd.notna(previous) else float("nan")
            change_percent = change / previous if pd.notna(previous) and previous else float("nan")
            quote_frames.append(
                {
                    "Ticker": symbol,
                    "Latest Close": latest,
                    "Previous Close": previous,
                    "Change": change,
                    "Change %": change_percent,
                    "Quote Date": pd.Timestamp(valid.index[-1]).date(),
                }
            )
    if not quote_frames:
        raise UniverseLoadError(
            "Yahoo Finance returned no prices. Check the tickers or try again later."
        )
    return pd.DataFrame(quote_frames).set_index("Ticker").sort_index()
