"""Institutional portfolio tearsheet. Run with ``streamlit run app.py``."""

from __future__ import annotations

from datetime import date, timedelta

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
    daily_risk_free_rate,
    load_benchmark_returns,
    load_fama_french_factors,
    make_mock_market_data,
    parse_holdings_table,
    portfolio_from_upload,
    load_ticker_portfolio,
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
    load_trading212_instruments,
    trading212_to_yahoo_symbol,
)


st.set_page_config(
    page_title="Portfolio Tearsheet",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

if "pending_portfolio_holdings_text" in st.session_state:
    st.session_state["portfolio_holdings_text"] = st.session_state.pop(
        "pending_portfolio_holdings_text"
    )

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


def _load_inputs(window: int):
    today = date.today()
    start_default = today - timedelta(days=365 * 5)
    with st.sidebar:
        st.markdown("## Data & Model")
        upload = st.file_uploader("Portfolio CSV / Excel", type=["csv", "xlsx", "xls"])
        holdings_text = st.text_area(
            "Portfolio holdings (one TICKER:weight per line)",
            key="portfolio_holdings_text",
            placeholder="AAPL:0.25\nMSFT:0.25\nASML.AS:0.50",
            help="Weights are decimal values, applied as entered and not automatically normalized.",
        )
        st.caption(
            "Edit this text to add, remove, or rebalance positions. A non-empty "
            "holdings list takes precedence over an uploaded portfolio."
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
                "The Trading 212 catalog provides account-accessible instrument IDs. "
                "Yahoo Finance supplies historical prices for portfolio analysis."
            )

            t212_instruments = st.session_state.get("trading212_instruments")
            if t212_instruments is not None:
                portfolio_instruments = t212_instruments.loc[
                    t212_instruments["Type"].astype(str).str.upper().isin(
                        {"STOCK", "ETF"}
                    )
                ]
                etfs = t212_instruments.loc[
                    t212_instruments["Type"].astype(str).str.upper().eq("ETF")
                ]
                if etfs.empty:
                    st.warning("No ETFs were returned in the available instrument catalog.")
                else:
                    benchmark_options = {
                        f"{row['Name']} · {row['Currency']} · {row['Trading 212 ticker']}":
                        row["Trading 212 ticker"]
                        for _, row in etfs.iterrows()
                    }
                    selected_etf_label = st.selectbox(
                        "ETF benchmark",
                        options=list(benchmark_options),
                        key="t212_benchmark_etf",
                    )
                    selected_etf_code = benchmark_options[selected_etf_label]
                    suggested_symbol = trading212_to_yahoo_symbol(selected_etf_code)
                    benchmark = st.text_input(
                        "Yahoo symbol for benchmark (verify)",
                        value=suggested_symbol,
                        key=f"t212_yahoo_symbol_{selected_etf_code}",
                    ).strip().upper()
                    st.session_state["selected_t212_benchmark"] = benchmark or DEFAULT_BENCHMARK

                search = st.text_input(
                    "Filter instruments by name or ticker",
                    key="t212_portfolio_search",
                ).strip()
                searchable = portfolio_instruments.assign(
                    _search=portfolio_instruments["Trading 212 ticker"].astype(str)
                    + " "
                    + portfolio_instruments["Name"].astype(str)
                    + " "
                    + portfolio_instruments["Type"].astype(str)
                )
                if search:
                    searchable = searchable.loc[
                        searchable["_search"].str.contains(
                            search, case=False, na=False, regex=False
                        )
                    ]
                visible_instruments = searchable.head(300)
                st.caption(
                    f"Showing {len(visible_instruments):,} of {len(searchable):,} matches."
                )
                t212_options = {
                    f"{row['Name']} · {row['Type']} · {row['Trading 212 ticker']}":
                    row["Trading 212 ticker"]
                    for _, row in visible_instruments.iterrows()
                }
                selected_t212_labels = st.multiselect(
                    "Select stocks and ETFs for portfolio",
                    options=list(t212_options),
                    key="selected_t212_portfolio_instruments",
                    max_selections=MAX_QUOTE_TICKERS,
                )
                if st.button(
                    "Add selected instruments to portfolio",
                    disabled=not selected_t212_labels,
                    key="add_t212_to_portfolio",
                ):
                    try:
                        existing_weights = (
                            parse_ticker_weights(
                                st.session_state.get("portfolio_holdings_text", "")
                            )
                            if st.session_state.get("portfolio_holdings_text", "").strip()
                            else {}
                        )
                    except DataLoadError as exc:
                        st.error(str(exc))
                        st.stop()
                    yahoo_symbols = [
                        trading212_to_yahoo_symbol(t212_options[label])
                        for label in selected_t212_labels
                    ]
                    combined_symbols = list(
                        dict.fromkeys(list(existing_weights) + yahoo_symbols)
                    )
                    equal_weight = 1.0 / len(combined_symbols)
                    st.session_state["pending_portfolio_holdings_text"] = "\n".join(
                        f"{symbol}:{equal_weight:.8f}" for symbol in combined_symbols
                    )
                    st.rerun()

        benchmark_source = st.selectbox(
            "Benchmark source",
            ("Custom Yahoo Finance ticker", "Trading 212 ETF"),
        )
        if benchmark_source == "Trading 212 ETF":
            benchmark = st.session_state.get("selected_t212_benchmark", DEFAULT_BENCHMARK)
            st.caption("Select an ETF above; the app uses its editable Yahoo symbol for history.")
        else:
            benchmark = st.text_input(
                "Benchmark ticker (Yahoo Finance)",
                DEFAULT_BENCHMARK,
                key="custom_benchmark_ticker",
            ).strip().upper()

        use_hac = st.checkbox("Newey-West HAC standard errors", value=False)
        hac_lags = st.number_input("HAC max lags", min_value=0, max_value=60, value=5, disabled=not use_hac)
        st.caption("Return uploads should contain decimal daily returns (e.g. 0.01 = 1%).")

    try:
        holdings_weights = (
            parse_ticker_weights(holdings_text) if holdings_text.strip() else {}
        )
    except DataLoadError as exc:
        st.sidebar.error(str(exc))
        st.stop()

    source_is_mock = upload is None and not holdings_weights
    if source_is_mock:
        portfolio, benchmark_returns, factors = _default_mock_data()
        return portfolio, benchmark_returns, factors, benchmark, window, RegressionOptions(
            use_hac=use_hac, hac_maxlags=int(hac_lags)
        ), True, True

    try:
        if holdings_weights:
            portfolio = load_ticker_portfolio(
                holdings_weights,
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
            help="Adds selected symbols and resets all current holdings to equal weights. Edit weights in the sidebar.",
        )
    if add_to_portfolio:
        try:
            current_weights = (
                parse_ticker_weights(st.session_state.get("portfolio_holdings_text", ""))
                if st.session_state.get("portfolio_holdings_text", "").strip()
                else {}
            )
        except DataLoadError as exc:
            st.sidebar.error(str(exc))
            st.stop()
        combined_symbols = list(dict.fromkeys(list(current_weights) + list(selected_tickers)))
        equal_weight = 1.0 / len(combined_symbols)
        st.session_state["pending_portfolio_holdings_text"] = "\n".join(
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
