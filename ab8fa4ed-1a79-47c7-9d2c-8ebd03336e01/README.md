# Portfolio Tearsheet

Modular Streamlit dashboard for portfolio performance, market exposure, rolling
analytics, and Fama-French regressions.

## Run

Requires Python 3.10 or newer.

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

The default view uses reproducible synthetic data and does not require network
access. For live analysis, upload a CSV/Excel file or enter ticker weights in the
sidebar. Supported portfolio file schemas:

- `Date` + `Portfolio_Return` (daily simple returns as decimals)
- `Date` + `Portfolio_Value` (daily values; returns are derived)
- `Ticker` + `Weight` (weights are used as supplied, not normalized)

The benchmark defaults to SPY. Live ticker prices come from yfinance, and factor
data comes from the daily Ken French 3- and 5-factor libraries via
pandas_datareader. Factor data is cached locally by Streamlit. Factor loadings
are calculated only when factor data is available; core portfolio and CAPM
analytics remain separate.

## Extension points

- `data_loader.py`: add custom price, factor CSV, or institutional data providers.
- `metrics_engine.py`: add pure performance, risk, rolling, or regression functions.
- `components/`: register new charts, metric cards, and statistical views.
- `app.py`: compose new modules into the tearsheet layout.

`register_metric(name, calculator)` adds a performance metric plugin, and
`register_factor_model(name, columns)` adds a factor regression model. Metric
plugins receive daily returns, excess returns, and the annual trading-day count.
The rolling factor exposure view and table rendering can then be added as
independent components.

The analytics module is intentionally UI-independent. New modules such as
VaR/CVaR, Monte Carlo simulation, and regime detection can be added there and
rendered by independent components without changing existing formulas.
