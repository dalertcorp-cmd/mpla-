"""Institutional portfolio tearsheet. Run with ``streamlit run app.py``."""

from __future__ import annotations

from datetime import date, timedelta
from typing import TypedDict

import numpy as np
import pandas as pd
import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError

from components.charts import (
    empty_chart_message,
    equity_curve,
    factor_loading_chart,
    rolling_factor_chart,
    rolling_sharpe_chart,
    underwater_plot,
)
from components.kpi_cards import render_kpi
from components.regression_tables import benchmark_summary, regression_table
from config import (
    COLORS,
    DEFAULT_BENCHMARK,
    DEFAULT_ROLLING_WINDOW,
    FACTOR_COLUMNS,
    ROLLING_WINDOWS,
    RegressionOptions,
)
from data_loader import (
    DataLoadError,
    clear_price_series_cache,
    daily_risk_free_rate,
    load_benchmark_returns,
    load_fama_french_factors,
    make_mock_market_data,
    portfolio_from_upload,
    load_ticker_portfolio,
    parse_ticker_weights,
)
from metrics_engine import (
    drawdown_series,
    factor_regressions,
    performance_metrics,
    rolling_factor_betas,
    rolling_sharpe,
)
from market_universe import (
    EUROPE_SAMPLE,
    MAX_QUOTE_TICKERS,
    UniverseLoadError,
    load_europe_universe,
    load_latest_quotes,
    load_nasdaq_universe,
    load_sp500_universe,
    load_ftse_all_world_universe,
    load_trading212_positions,
    load_trading212_instruments,
    trading212_to_yahoo_symbol,
)


st.set_page_config(
    page_title="Portfolio Tearsheet",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="collapsed",
)


class _MarketAssetRecord(TypedDict):
    ticker: str
    company: str
    universes: list[str]
    types: list[str]
    trading212_tickers: list[str]


if "pending_manual_portfolio_holdings" in st.session_state:
    st.session_state["manual_portfolio_holdings"] = st.session_state.pop(
        "pending_manual_portfolio_holdings"
    )
    st.session_state["portfolio_source"] = "Manual Yahoo tickers"

st.markdown(
    f"""
    <style>
      .stApp {{ background: {COLORS['background']}; color: {COLORS['text']}; }}
      [data-testid="stHeader"] {{ background: rgba(11,15,25,0.85); }}
      [data-testid="stSidebar"] {{ background: #0E1420; border-right: 1px solid #1F2937; }}
      h1, h2, h3 {{ color: {COLORS['text']}; letter-spacing: -0.02em; }}
      div[data-testid="stVerticalBlock"] > div:has(> div[data-testid="stHorizontalBlock"]) {{
        gap: 1rem;
      }}
      .block-container {{ padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1500px; }}
      div[data-testid="stDataFrame"] {{ border: 1px solid #263244; border-radius: 8px; }}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def _default_mock_data():
    return make_mock_market_data()


def _format_r2(value: float) -> str:
    return f"{value:.3f}" if pd.notna(value) else "N/A"


def _trading212_credentials() -> tuple[str, str] | None:
    try:
        settings = st.secrets.get("trading212", {})
    except StreamlitSecretNotFoundError:
        return None
    api_key = str(settings.get("api_key", "")).strip()
    api_secret = str(settings.get("api_secret", "")).strip()
    return (api_key, api_secret) if api_key and api_secret else None


def _mark_portfolio_source_explicit() -> None:
    st.session_state["portfolio_source_explicit"] = True


def _available_market_assets() -> pd.DataFrame:
    """Combine loaded public directories and Trading 212 instruments by Yahoo symbol."""
    assets: dict[str, _MarketAssetRecord] = {}

    def add_asset(
        ticker: str,
        company: str,
        universe: str,
        asset_type: str,
        trading212_ticker: str = "",
    ) -> None:
        symbol = ticker.strip().upper()
        if not symbol:
            return
        asset = assets.setdefault(
            symbol,
            {
                "ticker": symbol,
                "company": company.strip() or symbol,
                "universes": [],
                "types": [],
                "trading212_tickers": [],
            },
        )
        if universe not in asset["universes"]:
            asset["universes"].append(universe)
        if asset_type and asset_type not in asset["types"]:
            asset["types"].append(asset_type)
        if trading212_ticker and trading212_ticker not in asset["trading212_tickers"]:
            asset["trading212_tickers"].append(trading212_ticker)

    public_universes = st.session_state.get("public_equity_universes", {})
    for universe, frame in public_universes.items():
        if not {"Ticker", "Company"}.issubset(frame.columns):
            continue
        for row in frame.loc[:, ["Ticker", "Company"]].itertuples(index=False):
            ticker = "" if pd.isna(row.Ticker) else str(row.Ticker).strip().upper()
            company = "" if pd.isna(row.Company) else str(row.Company).strip()
            add_asset(ticker, company, universe, "Equity")

    instruments = st.session_state.get("trading212_instruments")
    if instruments is not None:
        required = ("Trading 212 ticker", "Name", "Type")
        if set(required).issubset(instruments.columns):
            for row in instruments.loc[:, list(required)].itertuples(index=False, name=None):
                code, name, instrument_type = row
                code = "" if pd.isna(code) else str(code).strip().upper()
                if not code:
                    continue
                yahoo_symbol = st.session_state.get(
                    f"portfolio_t212_yahoo_{code}",
                    trading212_to_yahoo_symbol(code),
                )
                asset_type = str(instrument_type).strip().upper()
                add_asset(
                    str(yahoo_symbol),
                    "" if pd.isna(name) else str(name).strip(),
                    "Trading 212",
                    asset_type,
                    code,
                )

    records = []
    for asset in assets.values():
        records.append(
            {
                "Ticker": asset["ticker"],
                "Company": asset["company"],
                "Universe": " · ".join(asset["universes"]),
                "Type": " · ".join(asset["types"]),
                "Trading 212 tickers": tuple(asset["trading212_tickers"]),
            }
        )
    return pd.DataFrame(
        records,
        columns=("Ticker", "Company", "Universe", "Type", "Trading 212 tickers"),
    ).sort_values(["Universe", "Ticker"], ignore_index=True)


def _migrate_legacy_market_holdings() -> None:
    """Carry prior T212/public selections and target weights into the unified picker."""
    if "portfolio_market_tickers" in st.session_state:
        return
    old_source = st.session_state.get("portfolio_source")
    weights: dict[str, float] = {}
    t212_codes_by_ticker: dict[str, list[str]] = {}

    if old_source == "Public equity basket":
        for ticker in st.session_state.get("portfolio_public_tickers", []):
            yahoo_symbol = str(
                st.session_state.get(f"portfolio_public_yahoo_{ticker}", ticker)
            ).strip().upper()
            if yahoo_symbol:
                weights[yahoo_symbol] = weights.get(yahoo_symbol, 0.0) + float(
                    st.session_state.get(f"portfolio_public_weight_{ticker}", 0.0)
                )
    elif old_source in {"Trading 212 holdings", "Trading 212 basket"}:
        for code in st.session_state.get("portfolio_t212_codes", []):
            yahoo_symbol = str(
                st.session_state.get(
                    f"portfolio_t212_yahoo_{code}",
                    trading212_to_yahoo_symbol(code),
                )
            ).strip().upper()
            if yahoo_symbol:
                weights[yahoo_symbol] = weights.get(yahoo_symbol, 0.0) + float(
                    st.session_state.get(f"portfolio_t212_weight_{code}", 0.0)
                )
                t212_codes_by_ticker.setdefault(yahoo_symbol, []).append(code)

    selected = list(weights)
    st.session_state["portfolio_market_tickers"] = selected
    st.session_state["portfolio_market_t212_codes"] = t212_codes_by_ticker
    for ticker, weight in weights.items():
        st.session_state[f"portfolio_market_weight_{ticker}"] = weight
        st.session_state[f"portfolio_market_yahoo_{ticker}"] = ticker


def _render_selected_asset_prices(
    tickers: list[str],
    t212_codes_by_ticker: dict[str, list[str]],
    credentials: tuple[str, str] | None,
) -> None:
    """Render a lazy, selected-only quote panel with optional fragment refresh."""
    unique_tickers = tuple(dict.fromkeys(ticker.strip().upper() for ticker in tickers if ticker.strip()))
    if not unique_tickers:
        return

    with st.expander("Selected asset prices", expanded=False):
        refresh_interval = st.selectbox(
            "Auto-refresh latest quotes",
            (0, 60, 300, 900),
            format_func=lambda seconds: (
                "Off" if seconds == 0 else f"Every {seconds // 60} minute(s)"
            ),
            key="selected_asset_quote_interval",
        )

        @st.fragment(run_every=refresh_interval or None)
        def render_quotes() -> None:
            refresh_clicked = st.button(
                "Refresh prices now",
                key="refresh_selected_asset_prices",
            )
            signature = unique_tickers
            if refresh_clicked:
                clear_price_series_cache()
                load_latest_quotes.clear()
                load_trading212_positions.clear()
                st.session_state["force_selected_quote_refresh"] = signature
                st.rerun()

            force_refresh = (
                st.session_state.get("force_selected_quote_refresh") == signature
            )
            auto_refresh = refresh_interval > 0
            if force_refresh or auto_refresh:
                yahoo_tickers = unique_tickers[:MAX_QUOTE_TICKERS]
                yahoo_quotes = pd.DataFrame()
                yahoo_error = ""
                try:
                    yahoo_quotes = load_latest_quotes(yahoo_tickers)
                except UniverseLoadError as exc:
                    yahoo_error = str(exc)

                t212_positions = pd.DataFrame()
                t212_error = ""
                if credentials and any(
                    t212_codes_by_ticker.get(ticker) for ticker in unique_tickers
                ):
                    try:
                        t212_positions = load_trading212_positions(*credentials)
                    except UniverseLoadError as exc:
                        t212_error = str(exc)

                position_by_code = (
                    t212_positions.set_index("Trading 212 ticker")
                    if not t212_positions.empty
                    else pd.DataFrame()
                )
                quote_rows = []
                yahoo_index = yahoo_quotes.index if not yahoo_quotes.empty else ()
                for ticker in unique_tickers[:MAX_QUOTE_TICKERS]:
                    yahoo_row = (
                        yahoo_quotes.loc[ticker]
                        if ticker in yahoo_index
                        else None
                    )
                    price = (
                        float(yahoo_row["Latest Close"])
                        if yahoo_row is not None
                        else float("nan")
                    )
                    source = "Yahoo Finance · latest daily close"
                    quote_date = (
                        str(yahoo_row["Quote Date"])
                        if yahoo_row is not None
                        else "Unavailable"
                    )
                    for code in t212_codes_by_ticker.get(ticker, []):
                        if code in position_by_code.index:
                            position = position_by_code.loc[code]
                            price = float(position["Current Price"])
                            currency = str(position["Currency"]).strip()
                            source = (
                                f"Trading 212 · current position"
                                + (f" ({currency})" if currency else "")
                            )
                            quote_date = "Live"
                            break
                    if pd.notna(price):
                        quote_rows.append(
                            {
                                "Ticker": ticker,
                                "Latest price": price,
                                "Source": source,
                                "Quote date": quote_date,
                            }
                        )
                st.session_state["selected_asset_quotes"] = pd.DataFrame(quote_rows)
                priced_tickers = {row["Ticker"] for row in quote_rows}
                st.session_state["selected_asset_quotes_missing"] = [
                    ticker
                    for ticker in unique_tickers[:MAX_QUOTE_TICKERS]
                    if ticker not in priced_tickers
                ]
                st.session_state["selected_asset_quotes_signature"] = signature
                st.session_state["selected_asset_quotes_yahoo_error"] = yahoo_error
                st.session_state["selected_asset_quotes_t212_error"] = t212_error
                st.session_state["selected_asset_quotes_updated_at"] = pd.Timestamp.now()
                if force_refresh:
                    st.session_state["force_selected_quote_refresh"] = None

            stored_signature = st.session_state.get(
                "selected_asset_quotes_signature"
            )
            if stored_signature != unique_tickers:
                st.info(
                    "Prices are fetched only after you click **Refresh prices now** "
                    "or enable auto-refresh."
                )
                return

            quotes = st.session_state.get("selected_asset_quotes", pd.DataFrame())
            yahoo_error = st.session_state.get(
                "selected_asset_quotes_yahoo_error", ""
            )
            t212_error = st.session_state.get(
                "selected_asset_quotes_t212_error", ""
            )
            missing_tickers = st.session_state.get(
                "selected_asset_quotes_missing", []
            )
            if not quotes.empty:
                st.dataframe(
                    quotes.style.format({"Latest price": "{:,.4f}"}),
                    use_container_width=True,
                    hide_index=True,
                )
                updated_at = st.session_state.get(
                    "selected_asset_quotes_updated_at"
                )
                if updated_at is not None:
                    st.caption(f"Last refreshed: {updated_at:%Y-%m-%d %H:%M:%S}")
            else:
                st.warning("No selected asset prices were returned by either provider.")
            if missing_tickers:
                st.warning(
                    "No price was found for: " + ", ".join(missing_tickers[:10])
                    + ("…" if len(missing_tickers) > 10 else "")
                )
            if yahoo_error:
                st.warning(f"Yahoo Finance fallback unavailable: {yahoo_error}")
            if t212_error:
                st.warning(
                    f"Trading 212 live prices unavailable; Yahoo results are used where available: {t212_error}"
                )
            if len(unique_tickers) > MAX_QUOTE_TICKERS:
                st.caption(
                    f"Showing at most {MAX_QUOTE_TICKERS} selected tickers per refresh. "
                    "Historical portfolio prices are downloaded in batches."
                )
            if credentials:
                st.caption(
                    "Trading 212 current prices are available only for positions held "
                    "in the account and require the API portfolio scope."
                )
            else:
                st.caption(
                    "Yahoo Finance supplies the latest available daily bars; these are "
                    "not guaranteed real-time quotes."
                )

        render_quotes()


def _load_inputs_sidebar_legacy(window: int):
    today = date.today()
    start_default = today - timedelta(days=365 * 5)

    pending_remove = st.session_state.pop("pending_t212_remove", None)
    if pending_remove:
        selected_codes = st.session_state.get("portfolio_t212_codes", [])
        if pending_remove in selected_codes:
            selected_codes.remove(pending_remove)
            st.session_state["portfolio_t212_codes"] = selected_codes
            weight_key = f"portfolio_t212_weight_{pending_remove}"
            old_weight = st.session_state.pop(weight_key, 0.0)
            remaining_weights = [
                float(st.session_state.get(f"portfolio_t212_weight_{code}", 0.0))
                for code in selected_codes
            ]
            total_remaining = sum(remaining_weights)
            if total_remaining and old_weight:
                for code in selected_codes:
                    key = f"portfolio_t212_weight_{code}"
                    st.session_state[key] = (
                        float(st.session_state.get(key, 0.0)) / total_remaining
                    )

    with st.sidebar:
        st.markdown("## Data & Model")
        portfolio_source = st.radio(
            "Portfolio source",
            (
                "Demo data",
                "Trading 212 basket",
                "Manual Yahoo tickers",
                "Uploaded returns",
            ),
            key="portfolio_source",
        )

        with st.expander("Trading 212 stocks & ETFs"):
            credentials = _trading212_credentials()
            if credentials is None:
                st.info(
                    "Add API credentials with metadata permission in Streamlit secrets "
                    "to load instruments available to your Trading 212 account."
                )
            elif st.button("Load Trading 212 stocks & ETFs", key="load_t212_instruments"):
                try:
                    with st.spinner("Loading Trading 212 instruments..."):
                        st.session_state["trading212_instruments"] = (
                            load_trading212_instruments(*credentials)
                        )
                except UniverseLoadError as exc:
                    st.error(str(exc))
            st.caption(
                "Select account-accessible instruments below. Historical portfolio "
                "returns are downloaded from Yahoo Finance; verify ticker mappings."
            )

        t212_instruments = st.session_state.get("trading212_instruments")
        benchmark_source = st.selectbox(
            "Benchmark source",
            ("Any Yahoo Finance ticker", "Trading 212 ETF"),
            key="benchmark_source",
        )
        benchmark = DEFAULT_BENCHMARK
        if benchmark_source == "Trading 212 ETF":
            if t212_instruments is None:
                st.warning("Load Trading 212 instruments above to choose an ETF benchmark.")
            else:
                etfs = t212_instruments.loc[
                    t212_instruments["Type"].astype(str).str.upper().eq("ETF")
                ]
                if etfs.empty:
                    st.warning("No ETFs were returned in the Trading 212 catalog.")
                else:
                    benchmark_options = {
                        f"{row['Name']} · {row['Currency']} · {row['Trading 212 ticker']}":
                        row["Trading 212 ticker"]
                        for _, row in etfs.iterrows()
                    }
                    selected_etf_label = st.selectbox(
                        "Select benchmark ETF",
                        options=list(benchmark_options),
                        key="t212_benchmark_etf",
                    )
                    selected_etf_code = benchmark_options[selected_etf_label]
                    benchmark_t212_codes = [selected_etf_code]
                    benchmark = st.text_input(
                        "Yahoo symbol for selected benchmark",
                        value=trading212_to_yahoo_symbol(selected_etf_code),
                        key=f"t212_benchmark_yahoo_{selected_etf_code}",
                        help="Trading 212 and Yahoo symbols can differ. Check the symbol before use.",
                    ).strip().upper()
        else:
            benchmark = st.text_input(
                "Benchmark ticker",
                DEFAULT_BENCHMARK,
                key="custom_benchmark_ticker",
                help="Enter any Yahoo Finance ticker, including an ETF ticker.",
            ).strip().upper()

        portfolio_weights: dict[str, float] = {}
        upload = None
        if portfolio_source == "Trading 212 basket":
            if t212_instruments is None:
                st.warning("Load the Trading 212 instrument catalog above first.")
            else:
                available = t212_instruments.loc[
                    t212_instruments["Type"].astype(str).str.upper().isin({"STOCK", "ETF"})
                ]
                search = st.text_input(
                    "Find Trading 212 stock or ETF",
                    key="t212_basket_search",
                ).strip()
                searchable = available.assign(
                    _search=available["Trading 212 ticker"].astype(str)
                    + " "
                    + available["Name"].astype(str)
                )
                if search:
                    searchable = searchable.loc[
                        searchable["_search"].str.contains(
                            search, case=False, na=False, regex=False
                        )
                    ]
                choices = searchable.head(300)
                instrument_options = {
                    f"{row['Name']} · {row['Type']} · {row['Trading 212 ticker']}":
                    row["Trading 212 ticker"]
                    for _, row in choices.iterrows()
                }
                if instrument_options:
                    selected_instrument_label = st.selectbox(
                        "Instrument to add",
                        options=list(instrument_options),
                        key="t212_instrument_to_add",
                    )
                    if st.button("Add instrument", key="add_t212_instrument"):
                        selected_codes = st.session_state.get("portfolio_t212_codes", [])
                        new_code = instrument_options[selected_instrument_label]
                        if new_code not in selected_codes:
                            selected_codes.append(new_code)
                            st.session_state["portfolio_t212_codes"] = selected_codes
                            equal_weight = 1.0 / len(selected_codes)
                            for code in selected_codes:
                                st.session_state[f"portfolio_t212_weight_{code}"] = equal_weight
                                symbol_key = f"portfolio_t212_yahoo_{code}"
                                if symbol_key not in st.session_state:
                                    st.session_state[symbol_key] = trading212_to_yahoo_symbol(code)
                            st.rerun()
                else:
                    st.info("No instruments match this search.")

                selected_codes = st.session_state.get("portfolio_t212_codes", [])
                if not selected_codes:
                    st.info("Add at least one instrument to create your portfolio.")
                else:
                    st.markdown("**Portfolio holdings and weights**")
                for code in selected_codes:
                    instrument = t212_instruments.loc[
                        t212_instruments["Trading 212 ticker"].eq(code)
                    ]
                    name = instrument.iloc[0]["Name"] if not instrument.empty else code
                    st.caption(f"{name} · {code}")
                    symbol_key = f"portfolio_t212_yahoo_{code}"
                    weight_key = f"portfolio_t212_weight_{code}"
                    st.session_state.setdefault(
                        symbol_key, trading212_to_yahoo_symbol(code)
                    )
                    st.session_state.setdefault(weight_key, 1.0 / len(selected_codes))
                    ticker_symbol = st.text_input(
                        f"Yahoo ticker for {name}",
                        key=symbol_key,
                        help="Verify this mapping; this symbol is used for historical market data.",
                    ).strip().upper()
                    weight = st.number_input(
                        f"Weight for {name}",
                        min_value=-2.0,
                        max_value=2.0,
                        step=0.01,
                        format="%.4f",
                        key=weight_key,
                    )
                    if ticker_symbol:
                        portfolio_weights[ticker_symbol] = (
                            portfolio_weights.get(ticker_symbol, 0.0) + float(weight)
                        )
                    if st.button(f"Remove {name}", key=f"remove_t212_{code}"):
                        st.session_state["pending_t212_remove"] = code
                        st.rerun()
                if portfolio_weights:
                    st.caption(f"Total portfolio weight: {sum(portfolio_weights.values()):.2%}")
        elif portfolio_source == "Manual Yahoo tickers":
            holdings_text = st.text_area(
                "Ticker and weight (one TICKER:weight per line)",
                key="manual_portfolio_holdings",
                placeholder="AAPL:0.50\nMSFT:0.50",
            )
            try:
                portfolio_weights = (
                    parse_ticker_weights(holdings_text) if holdings_text.strip() else {}
                )
            except DataLoadError as exc:
                st.error(str(exc))
        elif portfolio_source == "Uploaded returns":
            upload = st.file_uploader(
                "Portfolio CSV / Excel",
                type=["csv", "xlsx", "xls"],
                key="portfolio_returns_upload",
            )
            if upload is None:
                st.info("Upload a portfolio return or value file to continue.")

        use_hac = st.checkbox("Newey-West HAC standard errors", value=False)
        hac_lags = st.number_input("HAC max lags", min_value=0, max_value=60, value=5, disabled=not use_hac)
        st.caption("Return uploads should contain decimal daily returns (e.g. 0.01 = 1%).")

    if portfolio_source == "Demo data":
        portfolio, benchmark_returns, factors = _default_mock_data()
        return portfolio, benchmark_returns, factors, benchmark, window, RegressionOptions(
            use_hac=use_hac, hac_maxlags=int(hac_lags)
        ), True, True
    if portfolio_source == "Uploaded returns" and upload is None:
        st.stop()
    if portfolio_source == "Trading 212 basket" and not portfolio_weights:
        st.sidebar.error("Add at least one Trading 212 stock or ETF to your portfolio.")
        st.stop()
    if portfolio_source == "Manual Yahoo tickers" and not portfolio_weights:
        st.sidebar.error("Enter at least one ticker and weight.")
        st.stop()
    if portfolio_weights and not any(weight != 0 for weight in portfolio_weights.values()):
        st.sidebar.error("At least one portfolio weight must be non-zero.")
        st.stop()

    try:
        if portfolio_weights:
            portfolio = load_ticker_portfolio(
                portfolio_weights,
                start_default.isoformat(),
                (today + timedelta(days=1)).isoformat(),
            )
        elif upload is not None:
            portfolio = portfolio_from_upload(upload, start_default.isoformat(), (today + timedelta(days=1)).isoformat())
        portfolio = pd.to_numeric(portfolio, errors="coerce").dropna().sort_index()
        if portfolio.empty:
            raise DataLoadError("No valid daily portfolio returns were found.")
        benchmark_returns = load_benchmark_returns(
            benchmark or DEFAULT_BENCHMARK,
            portfolio.index.min().date().isoformat(),
            (portfolio.index.max().date() + timedelta(days=1)).isoformat(),
        )
    except DataLoadError as exc:
        st.error(str(exc))
        st.stop()
    except Exception as exc:
        st.error(f"Could not load portfolio/benchmark data: {exc}")
        st.stop()

    try:
        factors = load_fama_french_factors()
        factors = factors.loc[
            (factors.index >= portfolio.index.min())
            & (factors.index <= portfolio.index.max())
        ]
        factor_source_is_real = not factors.empty
        if not factor_source_is_real:
            st.warning("Ken French factor data returned no observations for the portfolio date range.")
    except DataLoadError as exc:
        st.warning(f"Factor regressions unavailable: {exc}")
        factors = pd.DataFrame(index=portfolio.index, columns=(*FACTOR_COLUMNS, "RF"), dtype=float)
        factor_source_is_real = False

    if not factor_source_is_real:
        factors.attrs["source"] = "unavailable"
    return (
        portfolio,
        benchmark_returns,
        factors,
        benchmark or DEFAULT_BENCHMARK,
        window,
        RegressionOptions(use_hac=use_hac, hac_maxlags=int(hac_lags)),
        False,
        factor_source_is_real,
    )


def _load_inputs(window: int):
    """Render the two primary input cards and prepare aligned data for the tearsheet."""
    today = date.today()
    start_default = today - timedelta(days=365 * 5)

    pending_remove = st.session_state.pop("pending_t212_remove", None)
    if pending_remove:
        selected_codes = st.session_state.get("portfolio_t212_codes", [])
        if pending_remove in selected_codes:
            selected_codes.remove(pending_remove)
            st.session_state["portfolio_t212_codes"] = selected_codes
            st.session_state.pop(f"portfolio_t212_weight_{pending_remove}", None)
            total = sum(
                float(st.session_state.get(f"portfolio_t212_weight_{code}", 0.0))
                for code in selected_codes
            )
            if total:
                for code in selected_codes:
                    weight_key = f"portfolio_t212_weight_{code}"
                    st.session_state[weight_key] = (
                        float(st.session_state.get(weight_key, 0.0)) / total
                    )
    pending_market_remove = st.session_state.pop("pending_market_remove", None)
    if pending_market_remove:
        selected_tickers = st.session_state.get("portfolio_market_tickers", [])
        if pending_market_remove in selected_tickers:
            selected_tickers.remove(pending_market_remove)
            st.session_state["portfolio_market_tickers"] = selected_tickers
            st.session_state.pop(
                f"portfolio_market_weight_{pending_market_remove}", None
            )
            st.session_state.pop(
                f"portfolio_market_yahoo_{pending_market_remove}", None
            )
            t212_codes = st.session_state.get("portfolio_market_t212_codes", {})
            t212_codes.pop(pending_market_remove, None)
            st.session_state["portfolio_market_t212_codes"] = t212_codes

    credentials = _trading212_credentials()
    t212_instruments = st.session_state.get("trading212_instruments")
    public_universes = st.session_state.get("public_equity_universes", {})

    with st.expander("Load asset universes", expanded=True):
        st.caption(
            "Load S&P 500 and Nasdaq listings, or upload FTSE All-World holdings "
            "with Yahoo-compatible ticker symbols. Loaded sources are combined "
            "automatically in the portfolio asset selector."
        )
        if st.button("Load S&P 500 and Nasdaq listings", key="load_public_equity_lists"):
            try:
                with st.spinner("Loading public equity directories..."):
                    public_universes["S&P 500"] = load_sp500_universe()
                    public_universes["Nasdaq-listed equities"] = load_nasdaq_universe()
                    st.session_state["public_equity_universes"] = public_universes
                    if (
                        not st.session_state.get("portfolio_source_explicit", False)
                        and st.session_state.get("portfolio_source")
                        in (None, "Demo data", "All available market assets")
                    ):
                        st.session_state["portfolio_source"] = (
                            "All available market assets"
                        )
                st.rerun()
            except UniverseLoadError as exc:
                st.error(str(exc))

        if credentials is None:
            st.caption(
                "Trading 212 instruments require API credentials with metadata permission."
            )
        elif st.button(
            "Load / refresh Trading 212 instruments",
            key="load_t212_instruments",
        ):
            try:
                with st.spinner("Loading your Trading 212 instrument catalog..."):
                    st.session_state["trading212_instruments"] = (
                        load_trading212_instruments(*credentials)
                    )
                    if (
                        not st.session_state.get("portfolio_source_explicit", False)
                        and st.session_state.get("portfolio_source")
                        in (None, "Demo data", "All available market assets")
                    ):
                        st.session_state["portfolio_source"] = (
                            "All available market assets"
                        )
                st.rerun()
            except UniverseLoadError as exc:
                st.error(str(exc))

        ftse_upload = st.file_uploader(
            "FTSE All-World holdings (CSV, Excel, or JSON)",
            type=["csv", "xlsx", "xls", "json"],
            key="ftse_all_world_upload",
            help=(
                "Include a Ticker, Symbol, Yahoo Ticker, or Yahoo Symbol column. "
                "JSON can be a list of symbol strings or a list of holding objects."
            ),
        )
        if ftse_upload is not None:
            try:
                public_universes["FTSE All-World ETF holdings"] = (
                    load_ftse_all_world_universe(ftse_upload)
                )
                st.session_state["public_equity_universes"] = public_universes
                if (
                    not st.session_state.get("portfolio_source_explicit", False)
                    and st.session_state.get("portfolio_source")
                    in (None, "Demo data", "All available market assets")
                ):
                    st.session_state["portfolio_source"] = (
                        "All available market assets"
                    )
            except UniverseLoadError as exc:
                public_universes.pop("FTSE All-World ETF holdings", None)
                st.session_state["public_equity_universes"] = public_universes
                st.error(str(exc))
        else:
            public_universes.pop("FTSE All-World ETF holdings", None)
            st.session_state["public_equity_universes"] = public_universes

        public_universes = st.session_state.get("public_equity_universes", {})
        if public_universes:
            st.caption(
                "Loaded: "
                + " · ".join(
                    f"{name}: {len(frame):,}"
                    for name, frame in public_universes.items()
                )
            )
        else:
            st.info("No public equity lists are loaded yet.")

    benchmark = DEFAULT_BENCHMARK
    benchmark_t212_codes: list[str] = []
    portfolio_source = "Demo data"
    portfolio_weights: dict[str, float] = {}
    upload = None
    use_hac = False
    hac_lags = 5

    benchmark_card, portfolio_card = st.columns(2, gap="large")
    with benchmark_card:
        with st.container(border=True):
            st.markdown("### Benchmark")
            st.caption("Choose independently. The benchmark can also be a portfolio holding.")
            benchmark_source = st.radio(
                "Benchmark source",
                (
                    "Any Yahoo Finance ticker",
                    "Any loaded market asset",
                    "ETF from Trading 212",
                ),
                horizontal=True,
                key="benchmark_source",
            )
            if benchmark_source == "Any loaded market asset":
                market_assets = _available_market_assets()
                if market_assets.empty:
                    st.info(
                        "Load public listings or Trading 212 instruments above to select a benchmark."
                    )
                else:
                    market_labels = {
                        row.Ticker: (
                            f"{row.Universe} · {row.Type} · {row.Ticker} — {row.Company}"
                        )
                        for row in market_assets.itertuples(index=False)
                    }
                    market_tickers = market_assets["Ticker"].astype(str).tolist()
                    default_index = (
                        market_tickers.index(DEFAULT_BENCHMARK)
                        if DEFAULT_BENCHMARK in market_tickers
                        else 0
                    )
                    benchmark = st.selectbox(
                        "Select benchmark asset",
                        market_tickers,
                        index=default_index,
                        format_func=lambda ticker: market_labels.get(ticker, ticker),
                        key="benchmark_market_ticker",
                    )
                    selected_benchmark = market_assets.loc[
                        market_assets["Ticker"].eq(benchmark)
                    ]
                    if not selected_benchmark.empty:
                        benchmark_t212_codes = list(
                            selected_benchmark.iloc[0]["Trading 212 tickers"]
                        )
            elif benchmark_source == "ETF from Trading 212" and t212_instruments is not None:
                etfs = t212_instruments.loc[
                    t212_instruments["Type"].astype(str).str.upper().eq("ETF")
                ]
                if etfs.empty:
                    st.warning("No ETFs were returned in the Trading 212 instrument catalog.")
                else:
                    etf_options = {
                        f"{row['Name']} · {row['Currency']} · {row['Trading 212 ticker']}":
                        row["Trading 212 ticker"]
                        for _, row in etfs.iterrows()
                    }
                    etf_label = st.selectbox(
                        "Select benchmark ETF",
                        list(etf_options),
                        key="benchmark_t212_etf",
                    )
                    etf_code = etf_options[etf_label]
                    benchmark_t212_codes = [etf_code]
                    benchmark = st.text_input(
                        "Yahoo Finance symbol (verify)",
                        value=trading212_to_yahoo_symbol(etf_code),
                        key=f"benchmark_yahoo_{etf_code}",
                    ).strip().upper()
            elif benchmark_source == "ETF from Trading 212":
                st.info("Load the Trading 212 instrument list in the Portfolio card first.")
                benchmark = st.text_input(
                    "Benchmark ticker",
                    DEFAULT_BENCHMARK,
                    key="benchmark_ticker",
                ).strip().upper()
            else:
                benchmark = st.text_input(
                    "Yahoo Finance ticker",
                    DEFAULT_BENCHMARK,
                    key="benchmark_ticker",
                    help="Enter an ETF or other Yahoo Finance ticker.",
                ).strip().upper()

    with portfolio_card:
        with st.container(border=True):
            st.markdown("### Portfolio")
            st.caption(
                "Choose from every loaded public list and Trading 212 catalog; "
                "assets show all universes where they appear."
            )
            _migrate_legacy_market_holdings()
            portfolio_sources = (
                "All available market assets",
                "Demo data",
                "Manual Yahoo tickers",
                "Uploaded returns",
            )
            previous_source = st.session_state.get("portfolio_source")
            if previous_source in {
                "Trading 212 holdings",
                "Trading 212 basket",
                "Public equity basket",
            }:
                st.session_state["portfolio_source"] = "All available market assets"
            elif previous_source not in portfolio_sources:
                st.session_state["portfolio_source"] = (
                    "All available market assets"
                    if not _available_market_assets().empty
                    else "Demo data"
                )
            elif (
                previous_source == "Demo data"
                and not st.session_state.get("portfolio_source_explicit", False)
                and not _available_market_assets().empty
            ):
                st.session_state["portfolio_source"] = (
                    "All available market assets"
                )
            portfolio_source = st.selectbox(
                "Portfolio",
                portfolio_sources,
                index=portfolio_sources.index(
                    st.session_state["portfolio_source"]
                ),
                key="portfolio_source",
                on_change=_mark_portfolio_source_explicit,
            )
            if portfolio_source == "Demo data":
                st.caption(
                    "Demo mode uses a synthetic benchmark. The selected live benchmark "
                        "is used for live-asset, manual-ticker, and uploaded-return portfolios."
                )

            if portfolio_source == "All available market assets":
                market_assets = _available_market_assets()
                if market_assets.empty:
                        st.info(
                            "Load public listings above or Trading 212 instruments to populate the asset selector."
                        )
                else:
                        st.caption(
                            f"{len(market_assets):,} unique assets from all loaded universes. "
                            "Search by ticker, company, or universe."
                        )
                        search = st.text_input(
                            "Search all loaded market assets",
                            key="market_asset_search",
                        ).strip()
                        searchable = market_assets.copy()
                        if search:
                            searchable["_search"] = (
                                searchable["Ticker"].astype(str)
                                + " "
                                + searchable["Company"].astype(str)
                                + " "
                                + searchable["Universe"].astype(str)
                                + " "
                                + searchable["Type"].astype(str)
                        )
                            searchable = searchable.loc[
                                searchable["_search"].str.contains(
                                    search, case=False, na=False, regex=False
                                )
                            ]
                        market_labels = {
                            row.Ticker: (
                                f"{row.Universe} · {row.Type} · {row.Ticker} — {row.Company}"
                        )
                            for row in searchable.itertuples(index=False)
                        }
                        available_tickers = searchable["Ticker"].astype(str).tolist()
                        selected_to_add = st.multiselect(
                            "Choose portfolio assets",
                            available_tickers,
                            format_func=lambda ticker: market_labels.get(ticker, ticker),
                            key="market_asset_add_selection",
                        )
                        if st.button(
                            "Add selected assets",
                            disabled=not selected_to_add,
                            key="add_market_assets",
                        ):
                            selected_tickers = st.session_state.get(
                                "portfolio_market_tickers", []
                            )
                            new_tickers = [
                                ticker
                                for ticker in selected_to_add
                                if ticker not in selected_tickers
                            ]
                            if new_tickers:
                                initial_weight = (
                                    1.0 / len(new_tickers)
                                    if not selected_tickers
                                    else 0.0
                                )
                                t212_codes = st.session_state.get(
                                    "portfolio_market_t212_codes", {}
                                )
                                for ticker in new_tickers:
                                    selected_tickers.append(ticker)
                                    st.session_state.setdefault(
                                        f"portfolio_market_weight_{ticker}",
                                        initial_weight,
                                    )
                                    st.session_state.setdefault(
                                        f"portfolio_market_yahoo_{ticker}",
                                        ticker,
                                    )
                                    asset_row = market_assets.loc[
                                        market_assets["Ticker"].eq(ticker)
                                    ]
                                    if not asset_row.empty:
                                        codes = list(
                                            asset_row.iloc[0]["Trading 212 tickers"]
                                        )
                                        if codes:
                                            t212_codes[ticker] = codes
                                st.session_state["portfolio_market_tickers"] = (
                                    selected_tickers
                                )
                                st.session_state["portfolio_market_t212_codes"] = (
                                    t212_codes
                                )
                                st.rerun()

                        selected_tickers = st.session_state.get(
                            "portfolio_market_tickers", []
                        )
                        if not selected_tickers:
                            st.info("Add one or more assets to build a live portfolio.")
                        for ticker in selected_tickers:
                            asset_row = market_assets.loc[
                                market_assets["Ticker"].eq(ticker)
                            ]
                            if asset_row.empty:
                                company = ticker
                                universe = "Previously selected asset"
                                asset_type = "Equity"
                            else:
                                selected_asset = asset_row.iloc[0]
                                company = selected_asset["Company"]
                                universe = selected_asset["Universe"]
                                asset_type = selected_asset["Type"]
                            st.markdown(
                                f"**{company}** · `{ticker}` · {universe} · {asset_type}"
                        )
                            symbol_key = f"portfolio_market_yahoo_{ticker}"
                            weight_key = f"portfolio_market_weight_{ticker}"
                            st.session_state.setdefault(symbol_key, ticker)
                            st.session_state.setdefault(weight_key, 0.0)
                            symbol_col, weight_col, remove_col = st.columns([2, 1, 0.7])
                            with symbol_col:
                                symbol = st.text_input(
                                    "Yahoo Finance symbol",
                                    key=symbol_key,
                                    help="Verify mappings for non-US instruments.",
                                ).strip().upper()
                            with weight_col:
                                weight = st.number_input(
                                    "Target weight",
                                    min_value=-2.0,
                                    max_value=2.0,
                                    step=0.01,
                                    format="%.4f",
                                    key=weight_key,
                                )
                            with remove_col:
                                if st.button("Remove", key=f"remove_market_{ticker}"):
                                    st.session_state["pending_market_remove"] = ticker
                                    st.rerun()
                            if symbol:
                                portfolio_weights[symbol] = (
                                    portfolio_weights.get(symbol, 0.0) + float(weight)
                                )
                        if portfolio_weights:
                            st.caption(
                                f"Target weights total {sum(portfolio_weights.values()):.2%}. "
                                "Adding assets preserves existing weights; new assets start at 0%."
                        )
            elif portfolio_source == "Manual Yahoo tickers":
                manual_text = st.text_area(
                    "One TICKER:weight per line",
                    key="manual_portfolio_holdings",
                    placeholder="AAPL:0.50\nMSFT:0.50",
                )
                try:
                    portfolio_weights = parse_ticker_weights(manual_text) if manual_text.strip() else {}
                except DataLoadError as exc:
                    st.error(str(exc))
            elif portfolio_source == "Uploaded returns":
                upload = st.file_uploader(
                    "Portfolio CSV / Excel",
                    type=["csv", "xlsx", "xls"],
                    key="portfolio_returns_upload",
                )
                if upload is None:
                    st.info("Upload a portfolio return/value file.")
            with st.expander("Regression options"):
                use_hac = st.checkbox("Newey-West HAC standard errors", value=False)
                hac_lags = st.number_input(
                    "HAC max lags",
                    min_value=0,
                    max_value=60,
                    value=5,
                    disabled=not use_hac,
                )

    if portfolio_source == "Demo data":
        portfolio, benchmark_returns, factors = _default_mock_data()
        return (
            portfolio,
            benchmark_returns,
            factors,
            "Synthetic Benchmark",
            window,
            RegressionOptions(use_hac=use_hac, hac_maxlags=int(hac_lags)),
            True,
            True,
        )
    if portfolio_source == "All available market assets" and not portfolio_weights:
        st.info("Add at least one market asset to see live portfolio analytics.")
        st.stop()
    if portfolio_source == "Manual Yahoo tickers" and not portfolio_weights:
        st.info("Enter at least one ticker and weight.")
        st.stop()
    if portfolio_source == "Uploaded returns" and upload is None:
        st.stop()
    if portfolio_weights and not any(weight != 0 for weight in portfolio_weights.values()):
        st.error("At least one portfolio weight must be non-zero.")
        st.stop()

    if portfolio_source != "Demo data":
        t212_codes_by_symbol = {}
        for ticker in st.session_state.get("portfolio_market_tickers", []):
            symbol = str(
                st.session_state.get(f"portfolio_market_yahoo_{ticker}", ticker)
            ).strip().upper()
            codes = st.session_state.get(
                "portfolio_market_t212_codes", {}
            ).get(ticker, [])
            if symbol and codes:
                t212_codes_by_symbol[symbol] = list(codes)
        if benchmark and benchmark_t212_codes:
            t212_codes_by_symbol[benchmark] = benchmark_t212_codes
        selected_price_tickers = [benchmark, *portfolio_weights]
        _render_selected_asset_prices(
            selected_price_tickers,
            t212_codes_by_symbol,
            credentials,
        )

    try:
        if portfolio_weights:
            portfolio = load_ticker_portfolio(
                portfolio_weights,
                start_default.isoformat(),
                (today + timedelta(days=1)).isoformat(),
            )
        else:
            portfolio = portfolio_from_upload(
                upload,
                start_default.isoformat(),
                (today + timedelta(days=1)).isoformat(),
            )
        portfolio = pd.to_numeric(portfolio, errors="coerce").dropna().sort_index()
        if portfolio.empty:
            raise DataLoadError("No valid daily portfolio returns were found.")
        benchmark_returns = load_benchmark_returns(
            benchmark or DEFAULT_BENCHMARK,
            portfolio.index.min().date().isoformat(),
            (portfolio.index.max().date() + timedelta(days=1)).isoformat(),
        )
    except DataLoadError as exc:
        st.error(str(exc))
        st.stop()
    except Exception as exc:
        st.error(f"Could not load portfolio/benchmark data: {exc}")
        st.stop()

    try:
        factors = load_fama_french_factors()
        factors = factors.loc[
            (factors.index >= portfolio.index.min())
            & (factors.index <= portfolio.index.max())
        ]
        factor_source_is_real = not factors.empty
        if not factor_source_is_real:
            st.warning("Ken French factor data returned no observations for the portfolio date range.")
    except DataLoadError as exc:
        st.warning(f"Factor regressions unavailable: {exc}")
        factors = pd.DataFrame(index=portfolio.index, columns=(*FACTOR_COLUMNS, "RF"), dtype=float)
        factor_source_is_real = False

    return (
        portfolio,
        benchmark_returns,
        factors,
        benchmark or DEFAULT_BENCHMARK,
        window,
        RegressionOptions(use_hac=use_hac, hac_maxlags=int(hac_lags)),
        False,
        factor_source_is_real,
    )


header_title, header_window = st.columns([8, 1.2])
with header_title:
    st.markdown("# Portfolio Tearsheet")
with header_window:
    window = st.selectbox(
        "WINDOW",
        ROLLING_WINDOWS,
        index=ROLLING_WINDOWS.index(DEFAULT_ROLLING_WINDOW),
        format_func=lambda value: f"{value}d",
    )

(
    portfolio,
    benchmark_returns,
    factors,
    benchmark_name,
    window,
    regression_options,
    is_mock,
    factor_source_is_real,
) = _load_inputs(window)

# All headline comparisons use identical observations and an identical date range.
aligned = pd.concat(
    [
        portfolio.rename("Portfolio"),
        benchmark_returns.rename("Benchmark"),
    ],
    axis=1,
    join="inner",
).replace([np.inf, -np.inf], np.nan).dropna()
if len(aligned) < 2:
    st.error("Portfolio and benchmark need at least two overlapping daily return observations.")
    st.stop()
portfolio = aligned["Portfolio"]
benchmark_returns = aligned["Benchmark"]
if np.allclose(portfolio.to_numpy(), benchmark_returns.to_numpy(), rtol=1e-10, atol=1e-12):
    st.info(
        "Portfolio and benchmark have identical daily returns. Their growth curves, "
        "CAGR, volatility, Sharpe, and drawdowns therefore match; CAPM beta is 1 "
        "and alpha is approximately 0."
    )

default_rf = daily_risk_free_rate(portfolio.index)
if "RF" in factors.columns:
    risk_free = pd.to_numeric(factors["RF"], errors="coerce").reindex(portfolio.index)
    risk_free = risk_free.fillna(default_rf)
else:
    risk_free = default_rf
factor_columns_available = (
    set(FACTOR_COLUMNS).issubset(factors.columns)
    and factors.loc[:, list(FACTOR_COLUMNS)].notna().any().any()
)
if factor_columns_available:
    factors = factors.reindex(portfolio.index)

portfolio_stats = performance_metrics(portfolio, risk_free)
benchmark_stats = performance_metrics(benchmark_returns, risk_free)
regressions = factor_regressions(
    portfolio, factors, risk_free, benchmark_returns, regression_options
)
capm = regressions.get("capm")
capm_alpha = (
    next((row["annualized"] for row in capm["rows"] if row["factor"] == "Alpha"), float("nan"))
    if capm
    else float("nan")
)
capm_beta = (
    next((row["coefficient"] for row in capm["rows"] if row["factor"] == "Beta"), float("nan"))
    if capm
    else float("nan")
)
capm_r2 = capm["r_squared"] if capm else float("nan")

factor_badge = (
    "Synthetic demo data"
    if is_mock
    else (
        "pandas_datareader · Ken French library"
        if factor_source_is_real
        else "Factor data unavailable"
    )
)
demo_notice = (
    "<span style='font-size:11px;color:#FBBF24;margin-left:8px'>"
    "Demo only — not investment advice</span>"
    if is_mock
    else ""
)
st.markdown(
    f"<div style='color:{COLORS['muted']};font-size:13px;margin-top:-12px'>"
    f"{len(aligned):,} observations · {aligned.index.min():%b %d, %Y} — "
    f"{aligned.index.max():%b %d, %Y}</div>"
    f"<div style='margin:10px 0 18px'>"
    f"<span style='font-size:11px;color:{COLORS['green']};border:1px solid #176449;"
    f"border-radius:20px;padding:5px 10px'>{factor_badge}</span>"
    f"{demo_notice}"
    f"</div>",
    unsafe_allow_html=True,
)


kpis = [
    ("ANNUALIZED ALPHA", capm_alpha, "CAPM intercept vs " + benchmark_name, COLORS["green"], "percent"),
    ("BETA", capm_beta, "Market exposure vs " + benchmark_name, COLORS["text"], "number"),
    ("SHARPE", portfolio_stats["sharpe"], "Risk-adjusted return", COLORS["green"], "number"),
    ("SORTINO", portfolio_stats["sortino"], "Downside risk-adjusted", COLORS["green"], "number"),
    ("CAGR", portfolio_stats["cagr"], "Annualized growth", COLORS["green"], "percent"),
    ("VOLATILITY", portfolio_stats["volatility"], "Annualized std dev", COLORS["text"], "percent"),
    ("MAX DRAWDOWN", portfolio_stats["max_drawdown"], "Worst peak-to-trough", COLORS["red"], "percent"),
    ("R² (CAPM)", capm_r2, "Variance explained by market", COLORS["text"], "number"),
]
for row_start in (0, 4):
    columns = st.columns(4, gap="medium")
    for column, metric in zip(columns, kpis[row_start : row_start + 4]):
        with column:
            render_kpi(*metric)
    if row_start == 0:
        st.write("")

st.markdown("### Equity Curve — Growth of $1")
st.plotly_chart(
    equity_curve(portfolio, benchmark_returns, benchmark_name),
    use_container_width=True,
    config={"displaylogo": False},
)

left, right = st.columns(2, gap="large")
with left:
    st.markdown("### Underwater Plot — Drawdown from Peak")
    st.plotly_chart(
        underwater_plot(drawdown_series(portfolio)),
        use_container_width=True,
        config={"displaylogo": False},
    )
with right:
    st.markdown(f"### Rolling Sharpe Ratio ({window}-day window)")
    rolling = rolling_sharpe(portfolio, risk_free, window)
    st.plotly_chart(
        rolling_sharpe_chart(rolling) if rolling.notna().any() else empty_chart_message(),
        use_container_width=True,
        config={"displaylogo": False},
    )

st.markdown(f"### Rolling Fama-French Factor Betas ({window}-day window)")
if factor_columns_available:
    rolling_betas = rolling_factor_betas(portfolio, factors, risk_free, window)
    chart = rolling_factor_chart(rolling_betas) if rolling_betas.notna().any().any() else empty_chart_message()
else:
    chart = empty_chart_message()
st.plotly_chart(chart, use_container_width=True, config={"displaylogo": False})

left, right = st.columns(2, gap="large")
with left:
    st.markdown("### Fama-French 5-Factor Loadings (β)")
    ff5 = regressions.get("ff5")
    if ff5:
        loading_rows = [row for row in ff5["rows"] if row["factor"] in FACTOR_COLUMNS]
        loadings = pd.Series(
            {row["factor"]: row["coefficient"] for row in loading_rows}
        ).reindex(FACTOR_COLUMNS)
        st.plotly_chart(factor_loading_chart(loadings), use_container_width=True, config={"displaylogo": False})
    else:
        st.plotly_chart(empty_chart_message(), use_container_width=True, config={"displaylogo": False})
with right:
    st.markdown(f"### {benchmark_name} Benchmark")
    st.markdown(
        f"<div style='background:{COLORS['card']};border:1px solid #1F2937;border-radius:10px;padding:7px 16px'>",
        unsafe_allow_html=True,
    )
    benchmark_summary(benchmark_stats)
    st.markdown("</div>", unsafe_allow_html=True)
    st.caption("Computed over the same overlapping dates as the portfolio.")

left, right = st.columns(2, gap="large")
with left:
    ff5_r2 = ff5["r_squared"] if ff5 else float("nan")
    st.markdown(
        f"### Fama-French 5-Factor Regression · R² {_format_r2(ff5_r2)}"
    )
    regression_table(ff5)
with right:
    ff3 = regressions.get("ff3")
    ff3_r2 = ff3["r_squared"] if ff3 else float("nan")
    st.markdown(f"### Fama-French 3-Factor & CAPM · FF3 R² {_format_r2(ff3_r2)}")
    regression_table(ff3)
    st.markdown("#### CAPM (vs " + benchmark_name + ")")
    regression_table(capm, include_beta=True)

st.caption(
    "Analytics are historical estimates, not investment advice. "
    "Extend the metrics/plugin boundary for VaR/CVaR, Monte Carlo simulation, "
    "regime detection, or additional factor models."
)

st.divider()
st.markdown("## Live Market Explorer")
st.caption(
    "Browse S&P 500, Nasdaq-listed companies, or a European ticker directory, then "
    f"request the latest available Yahoo Finance daily prices for up to {MAX_QUOTE_TICKERS} selected tickers. "
    "Yahoo data can be delayed, rate-limited, or unavailable; this is not a guaranteed real-time feed."
)

universe_choice = st.selectbox(
    "Listing universe",
    (
        "S&P 500",
        "Nasdaq-listed companies",
        "S&P 500 + Nasdaq-listed companies",
        "FTSE All-World ETF holdings",
        "All loaded public equity lists",
        "European listings (upload CSV/Excel)",
    ),
)
europe_file = None
if universe_choice == "European listings (upload CSV/Excel)":
    europe_file = st.file_uploader(
        "European ticker directory",
        type=["csv", "xlsx", "xls"],
        key="europe_universe_upload",
        help="Required column: Ticker (or Symbol). Optional: Company and Exchange.",
    )
    sample_col, load_col = st.columns([1, 1])
    with sample_col:
        st.download_button(
            "Download European ticker examples",
            EUROPE_SAMPLE.to_csv(index=False).encode("utf-8"),
            file_name="european_ticker_examples.csv",
            mime="text/csv",
        )
    with load_col:
        load_universe_clicked = st.button("Load European directory", type="primary")
else:
    load_universe_clicked = st.button("Load selected universe", type="primary")

universe_key = universe_choice
if load_universe_clicked:
    try:
        with st.spinner("Loading current company listing directory..."):
            if universe_choice == "S&P 500":
                listing_data = load_sp500_universe()
            elif universe_choice == "Nasdaq-listed companies":
                listing_data = load_nasdaq_universe()
            elif universe_choice == "S&P 500 + Nasdaq-listed companies":
                listing_data = pd.concat(
                    [load_sp500_universe(), load_nasdaq_universe()],
                    ignore_index=True,
                ).drop_duplicates("Ticker", keep="first").sort_values("Ticker")
            elif universe_choice == "FTSE All-World ETF holdings":
                listing_data = st.session_state.get(
                    "public_equity_universes", {}
                ).get(universe_choice)
                if listing_data is None:
                    raise UniverseLoadError(
                        "Upload the FTSE All-World holdings file in the Public equity lists section above."
                    )
            elif universe_choice == "All loaded public equity lists":
                loaded_universes = st.session_state.get("public_equity_universes", {})
                if not loaded_universes:
                    raise UniverseLoadError(
                        "Load the S&P 500/Nasdaq directories or upload FTSE holdings above first."
                    )
                listing_data = (
                    pd.concat(loaded_universes.values(), ignore_index=True)
                    .drop_duplicates("Ticker", keep="first")
                    .sort_values("Ticker")
                )
            elif europe_file is None:
                raise UniverseLoadError("Upload a European listing CSV/Excel file first.")
            else:
                listing_data = load_europe_universe(europe_file)
        st.session_state["market_universe_key"] = universe_key
        st.session_state["market_listing_data"] = listing_data
        st.session_state.pop("market_quotes", None)
    except UniverseLoadError as exc:
        st.error(str(exc))

listing_data = st.session_state.get("market_listing_data")
if st.session_state.get("market_universe_key") != universe_key:
    listing_data = None

if listing_data is not None:
    st.success(f"Loaded {len(listing_data):,} symbols in this directory.")
    search_text = st.text_input("Filter by ticker or company name")
    searchable = listing_data.assign(
        _search=listing_data["Ticker"].astype(str)
        + " "
        + listing_data["Company"].astype(str)
        + " "
        + listing_data["Exchange"].astype(str)
    )
    if search_text.strip():
        matched = searchable.loc[
            searchable["_search"].str.contains(
                search_text.strip(), case=False, na=False, regex=False
            )
        ]
    else:
        matched = searchable
    visible = matched.head(200)
    st.caption(f"Showing {len(visible):,} of {len(matched):,} matches. Search to narrow the list.")
    options = {
        f"{row.Ticker} · {row.Company}": row.Ticker
        for row in visible.itertuples(index=False)
    }
    selected_labels = st.multiselect(
        "Choose companies to fetch",
        options=list(options),
        max_selections=MAX_QUOTE_TICKERS,
        key=f"market_selection_{universe_choice}",
    )
    selected_tickers = tuple(options[label] for label in selected_labels)
    portfolio_col, quote_col, info_col = st.columns([1.5, 1, 3])
    with portfolio_col:
        add_to_portfolio = st.button(
            "Add to portfolio",
            disabled=not selected_tickers,
            help="Adds selected symbols to the Manual Yahoo tickers portfolio at the top of the page.",
        )
    if add_to_portfolio:
        try:
            current_weights = (
                parse_ticker_weights(st.session_state.get("manual_portfolio_holdings", ""))
                if st.session_state.get("manual_portfolio_holdings", "").strip()
                else {}
            )
        except DataLoadError as exc:
            st.sidebar.error(str(exc))
            st.stop()
        combined_symbols = list(dict.fromkeys(list(current_weights) + list(selected_tickers)))
        equal_weight = 1.0 / len(combined_symbols)
        st.session_state["pending_manual_portfolio_holdings"] = "\n".join(
            f"{ticker}:{equal_weight:.8f}" for ticker in combined_symbols
        )
        st.rerun()
    with quote_col:
        fetch_quotes_clicked = st.button(
            "Fetch latest prices",
            type="primary",
            disabled=not selected_tickers,
        )
    with info_col:
        st.caption("Use search to filter, select up to 50 symbols, then fetch prices.")

    if fetch_quotes_clicked:
        try:
            with st.spinner("Fetching latest available prices from Yahoo Finance..."):
                st.session_state["market_quotes"] = load_latest_quotes(selected_tickers)
                st.session_state["market_quote_tickers"] = selected_tickers
        except UniverseLoadError as exc:
            st.error(str(exc))

    quotes = st.session_state.get("market_quotes")
    if quotes is not None:
        prior_selection = st.session_state.get("market_quote_tickers", ())
        if prior_selection != selected_tickers:
            st.caption(
                "Showing the previous query results. Select **Fetch latest prices** "
                "to refresh for the current selection."
            )
        missing_quotes = sorted(set(prior_selection).difference(quotes.index))
        if missing_quotes:
            st.warning(
                "Yahoo Finance returned no price for: " + ", ".join(missing_quotes)
            )
        st.dataframe(
            quotes.style.format(
                {
                    "Latest Close": "{:,.3f}",
                    "Previous Close": "{:,.3f}",
                    "Change": "{:+,.3f}",
                    "Change %": "{:+.2%}",
                },
                na_rep="—",
            ),
            use_container_width=True,
        )
        st.download_button(
            "Download prices as CSV",
            quotes.to_csv().encode("utf-8"),
            file_name="latest_yahoo_prices.csv",
            mime="text/csv",
        )
elif universe_choice == "European listings (upload CSV/Excel)":
    st.info(
        "Yahoo Finance does not provide a single stable, free, licensed directory "
        "covering all European exchanges. Upload a ticker directory with Yahoo symbols "
        "(for example ASML.AS, SAP.DE, SHEL.L, NESN.SW). The downloadable file is a "
        "format example only, not a complete European listing."
    )
else:
    st.info("Select **Load selected universe** to retrieve the latest public listing directory.")
