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

Choose the **Portfolio source** in the sidebar. For a Trading 212 portfolio,
load its instrument catalog, choose **Trading 212 basket**, search for stock or
ETF names, and add instruments one at a time. Each holding has an editable Yahoo
Finance symbol and weight; new additions start with equal weights. This basket
is the variable-weight portfolio input to the analytics. Alternatively use
**Manual Yahoo tickers** (one `TICKER:weight` per line) or upload a return/value
file. The selected source determines which input is used.

## Trading 212 instrument picker

The official Trading 212 instrument endpoint requires API credentials and
metadata scope, and is only available for Invest/Stocks ISA accounts. The
dashboard uses it to list stocks and ETFs available to the authenticated
account. Search and add one or more instruments in the sidebar's Trading 212
basket builder. Each instrument has its own editable weight and Yahoo ticker
mapping. Trading 212 instrument IDs do not always map directly to Yahoo symbols,
so verify the suggested symbols.
Yahoo Finance supplies historical prices for portfolio analytics. The documented
Trading 212 public API does not expose a general historical-price/candle
endpoint; current prices are available in its positions response for positions
already held in the account, not for arbitrary hypothetical selections.

In Streamlit Community Cloud, add credentials under **App settings → Secrets**.
For local use, create `.streamlit/secrets.toml` (ignored by Git) with:

```toml
[trading212]
api_key = "YOUR_API_KEY"
api_secret = "YOUR_API_SECRET"
```

Never commit API credentials. Trading 212 documents the instruments endpoint
and its metadata permission/rate limit at
https://docs.trading212.com/api/instruments/instruments.md.

## Live market explorer

The app also loads the public S&P 500 constituent table and Nasdaq Trader's
Nasdaq-listed symbol directory. Search the loaded directory, select up to 50
tickers, and request their latest available daily Yahoo Finance prices. Yahoo's
free data may be delayed or rate-limited; it is not an exchange-grade real-time
feed.

There is no single stable, free, licensed directory for every European exchange.
For European listings, upload a CSV or Excel file with a `Ticker` (or `Symbol`)
column and optional `Company` and `Exchange` columns. Tickers must use Yahoo
Finance suffixes, such as `ASML.AS`, `SAP.DE`, or `SHEL.L`. The in-app sample
download only illustrates the format; it is not a complete exchange directory.
The broad Nasdaq universe is fetched as a directory, but prices are intentionally
requested for selected symbols in small batches to reduce provider throttling.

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
