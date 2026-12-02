"""Institutional portfolio tearsheet. Run with ``streamlit run app.py``."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
import streamlit as st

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
    parse_ticker_weights,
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


st.set_page_config(
    page_title="Portfolio Tearsheet",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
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


def _load_inputs(window: int):
    today = date.today()
    start_default = today - timedelta(days=365 * 5)
    with st.sidebar:
        st.markdown("## Data & Model")
        upload = st.file_uploader("Portfolio CSV / Excel", type=["csv", "xlsx", "xls"])
        holdings_text = st.text_area(
            "Or enter ticker weights",
            placeholder="AAPL:0.60, MSFT:0.40",
            help="Weights are applied as entered and are not automatically normalized.",
        )
        benchmark = st.text_input("Benchmark ticker", DEFAULT_BENCHMARK).strip().upper()
        use_hac = st.checkbox("Newey-West HAC standard errors", value=False)
        hac_lags = st.number_input("HAC max lags", min_value=0, max_value=60, value=5, disabled=not use_hac)
        st.caption("Return uploads should contain decimal daily returns (e.g. 0.01 = 1%).")

    source_is_mock = upload is None and not holdings_text.strip()
    if source_is_mock:
        portfolio, benchmark_returns, factors = _default_mock_data()
        return portfolio, benchmark_returns, factors, benchmark, window, RegressionOptions(
            use_hac=use_hac, hac_maxlags=int(hac_lags)
        ), True, True

    try:
        if upload is not None:
            portfolio = portfolio_from_upload(upload, start_default.isoformat(), (today + timedelta(days=1)).isoformat())
        else:
            weights = parse_ticker_weights(holdings_text)
            portfolio = load_ticker_portfolio(
                weights, start_default.isoformat(), (today + timedelta(days=1)).isoformat()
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
