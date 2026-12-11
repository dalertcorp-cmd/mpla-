"""Discover supported listings and retrieve recent Yahoo Finance prices.

Yahoo Finance is used as an access layer through yfinance, not a guaranteed
real-time feed. Universe lists come from exchange/public directory sources;
the complete European universe is supplied by the user as a ticker CSV because
there is no single stable, free, licensed directory for every European exchange.
"""

from __future__ import annotations

import json
from io import StringIO

import pandas as pd
import requests
import streamlit as st

from config import (
    CACHE_TTL_SECONDS,
    LATEST_QUOTE_CACHE_TTL_SECONDS,
    TRADING212_POSITIONS_CACHE_TTL_SECONDS,
)

NASDAQ_DIRECTORY_URL = "https://www.nasdaqtrader.com/dynamic/SymDir/nasdaqlisted.txt"
SP500_DIRECTORY_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
TRADING212_INSTRUMENTS_URL = (
    "https://live.trading212.com/api/v0/equity/metadata/instruments"
)
TRADING212_POSITIONS_URL = "https://live.trading212.com/api/v0/equity/positions"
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


@st.cache_data(ttl=600, show_spinner=False)
def load_trading212_instruments(api_key: str, api_secret: str) -> pd.DataFrame:
    """Fetch all instruments available to the authenticated Trading 212 account.

    The official endpoint requires metadata scope and is rate-limited to one
    request every 50 seconds. Cache results for ten minutes as recommended by
    the provider's data refresh interval.
    """
    try:
        response = requests.get(
            TRADING212_INSTRUMENTS_URL,
            auth=(api_key, api_secret),
            timeout=25,
        )
    except requests.RequestException as exc:
        raise UniverseLoadError(f"Trading 212 instrument request failed: {exc}") from exc
    if response.status_code == 401:
        raise UniverseLoadError("Trading 212 rejected the API credentials (HTTP 401).")
    if response.status_code == 403:
        raise UniverseLoadError(
            "Trading 212 denied access. Enable the metadata scope for this API key."
        )
    if response.status_code == 429:
        raise UniverseLoadError(
            "Trading 212 rate limit reached. The instruments endpoint allows one request per 50 seconds."
        )
    try:
        response.raise_for_status()
        payload = response.json()
    except (requests.RequestException, ValueError) as exc:
        raise UniverseLoadError(f"Could not read Trading 212 instruments: {exc}") from exc
    if not isinstance(payload, list):
        raise UniverseLoadError("Trading 212 returned an unexpected instruments response.")
    instruments = pd.DataFrame(payload)
    required = {"ticker", "name", "type"}
    if not required.issubset(instruments.columns):
        raise UniverseLoadError("Trading 212 instrument response is missing expected fields.")
    available = instruments.loc[instruments["ticker"].notna()].copy()
    if available.empty:
        raise UniverseLoadError("The Trading 212 account returned no accessible instruments.")
    for column in ("shortName", "isin", "currencyCode"):
        if column not in available:
            available[column] = ""
    result = available.loc[
        :, ["ticker", "name", "shortName", "isin", "currencyCode", "type"]
    ].rename(
        columns={
            "ticker": "Trading 212 ticker",
            "name": "Name",
            "shortName": "Short name",
            "isin": "ISIN",
            "currencyCode": "Currency",
            "type": "Type",
        }
    )
    return (
        result.drop_duplicates("Trading 212 ticker")
        .sort_values(["Type", "Name"])
        .reset_index(drop=True)
    )


@st.cache_data(ttl=TRADING212_POSITIONS_CACHE_TTL_SECONDS, show_spinner=False)
def load_trading212_positions(api_key: str, api_secret: str) -> pd.DataFrame:
    """Fetch current prices only for positions held in the authenticated account.

    The API positions endpoint requires portfolio permission. Instruments not
    held in the account are priced by Yahoo Finance instead.
    """
    try:
        response = requests.get(
            TRADING212_POSITIONS_URL,
            auth=(api_key, api_secret),
            timeout=15,
        )
    except requests.RequestException as exc:
        raise UniverseLoadError(f"Trading 212 positions request failed: {exc}") from exc
    if response.status_code == 401:
        raise UniverseLoadError("Trading 212 rejected the API credentials (HTTP 401).")
    if response.status_code == 403:
        raise UniverseLoadError(
            "Trading 212 denied access. Enable the portfolio scope to read live position prices."
        )
    if response.status_code == 429:
        raise UniverseLoadError(
            "Trading 212 position rate limit reached. Try again in a few seconds."
        )
    try:
        response.raise_for_status()
        payload = response.json()
    except (requests.RequestException, ValueError) as exc:
        raise UniverseLoadError(f"Could not read Trading 212 positions: {exc}") from exc
    if not isinstance(payload, list):
        raise UniverseLoadError("Trading 212 returned an unexpected positions response.")
    if not payload:
        return pd.DataFrame(
            columns=(
                "Trading 212 ticker",
                "Name",
                "Currency",
                "Current Price",
                "Quantity",
            )
        )

    positions = pd.DataFrame(payload)
    if "instrument" not in positions.columns:
        raise UniverseLoadError("Trading 212 positions are missing instrument details.")
    required_fields = {"currentPrice", "quantity"}
    missing_fields = sorted(required_fields.difference(positions.columns))
    if missing_fields:
        raise UniverseLoadError(
            "Trading 212 positions are missing expected fields: "
            + ", ".join(missing_fields)
            + "."
        )
    instruments = positions["instrument"].apply(
        lambda value: value if isinstance(value, dict) else {}
    )
    result = pd.DataFrame(
        {
            "Trading 212 ticker": instruments.apply(
                lambda instrument: str(instrument.get("ticker", "")).strip().upper()
            ),
            "Name": instruments.apply(lambda instrument: instrument.get("name", "")),
            "Currency": instruments.apply(
                lambda instrument: instrument.get("currency", "")
            ),
            "Current Price": pd.to_numeric(
                positions.get("currentPrice"), errors="coerce"
            ),
            "Quantity": pd.to_numeric(positions.get("quantity"), errors="coerce"),
        }
    )
    result = result.loc[
        result["Trading 212 ticker"].ne("") & result["Current Price"].notna()
    ]
    return result.drop_duplicates("Trading 212 ticker").reset_index(drop=True)


def trading212_to_yahoo_symbol(ticker: str) -> str:
    """Guess a Yahoo symbol from a Trading 212 code; always allow user override."""
    parts = ticker.strip().upper().split("_")
    if len(parts) < 3:
        return ticker.strip().upper()
    base = "_".join(parts[:-2])
    region = parts[-2]
    yahoo_suffixes = {
        "GB": ".L",
        "DE": ".DE",
        "FR": ".PA",
        "NL": ".AS",
        "CH": ".SW",
        "IT": ".MI",
        "ES": ".MC",
        "SE": ".ST",
        "DK": ".CO",
        "NO": ".OL",
        "FI": ".HE",
        "BE": ".BR",
        "AT": ".VI",
    }
    yahoo_base = base.replace(".", "-") if region == "US" else base
    return f"{yahoo_base}{yahoo_suffixes.get(region, '')}"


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


def load_ftse_all_world_universe(uploaded_file) -> pd.DataFrame:
    """Normalize an uploaded FTSE All-World holdings file to Yahoo ticker rows.

    The holdings directory must contain Yahoo-compatible symbols in a Ticker,
    Symbol, or Yahoo Ticker column. Vanguard holdings files that contain only
    ISIN/SEDOL identifiers need a symbol-mapping step before they can be used
    for historical price downloads.
    """
    filename = str(getattr(uploaded_file, "name", "")).lower()
    try:
        if filename.endswith(".json"):
            payload = json.loads(uploaded_file.getvalue().decode("utf-8-sig"))
            if isinstance(payload, dict):
                payload = payload.get("holdings", payload.get("data", payload))
            if isinstance(payload, list) and payload and all(
                isinstance(item, str) for item in payload
            ):
                listing = pd.DataFrame({"Ticker": payload})
            else:
                listing = pd.DataFrame(payload)
        elif filename.endswith(".csv"):
            listing = pd.read_csv(uploaded_file)
        else:
            listing = pd.read_excel(uploaded_file)
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError, OSError, pd.errors.ParserError) as exc:
        raise UniverseLoadError(f"Could not read the FTSE All-World holdings file: {exc}") from exc

    if listing.empty:
        raise UniverseLoadError("The FTSE All-World holdings file contains no holdings.")
    listing.columns = [str(column).strip() for column in listing.columns]
    normalized_columns = {str(column).strip().casefold(): column for column in listing.columns}
    ticker_column = next(
        (
            normalized_columns[name]
            for name in ("ticker", "symbol", "yahoo ticker", "yahoo symbol")
            if name in normalized_columns
        ),
        None,
    )
    if ticker_column is None:
        raise UniverseLoadError(
            "FTSE holdings need Yahoo-compatible symbols in a Ticker, Symbol, "
            "Yahoo Ticker, or Yahoo Symbol column."
        )
    company_column = next(
        (
            normalized_columns[name]
            for name in ("company", "name", "security", "company name")
            if name in normalized_columns
        ),
        None,
    )
    result = pd.DataFrame()
    result["Ticker"] = listing[ticker_column].astype("string").str.strip().str.upper()
    result["Company"] = (
        listing[company_column].astype("string").str.strip()
        if company_column is not None
        else result["Ticker"]
    )
    result["Exchange"] = "FTSE All-World"
    result = result.dropna(subset=["Ticker"])
    result = result.loc[result["Ticker"].ne("")]
    result = result.drop_duplicates("Ticker").sort_values("Ticker").reset_index(drop=True)
    if result.empty:
        raise UniverseLoadError("No valid ticker symbols were found in the FTSE holdings file.")
    return result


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


@st.cache_data(ttl=LATEST_QUOTE_CACHE_TTL_SECONDS, show_spinner=False)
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
