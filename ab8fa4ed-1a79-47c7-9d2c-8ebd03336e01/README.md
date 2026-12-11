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
access. For live analysis, use the Benchmark and Portfolio cards at the top of
the dashboard, or upload a CSV/Excel file. Supported portfolio file schemas:

- `Date` + `Portfolio_Return` (daily simple returns as decimals)
- `Date` + `Portfolio_Value` (daily values; returns are derived)
- `Ticker` + `Weight` (weights are used as supplied, not normalized)

The benchmark defaults to SPY. Live ticker prices come from yfinance, and factor
data comes from the daily Ken French 3- and 5-factor libraries via
pandas_datareader. Factor data is cached locally by Streamlit. Factor loadings
are calculated only when factor data is available; core portfolio and CAPM
analytics remain separate.

The dashboard inputs are two cards at the top: **Benchmark** and **Portfolio**.
Choose any Yahoo ticker, an asset from any loaded universe, or a Trading 212 ETF
as the benchmark. The Portfolio card's single searchable asset selector combines
all loaded public listings and the Trading 212 catalog; labels show an asset's
universe(s), type, ticker, and company. Load the S&P 500/Nasdaq directories or
upload FTSE All-World holdings in **Load asset universes**. FTSE files must include
Yahoo-compatible symbols in a `Ticker`, `Symbol`, `Yahoo Ticker`, or `Yahoo
Symbol` column; JSON may be a list of symbols or holding objects. The app
deduplicates symbols across universes. Add holdings and edit Yahoo symbol
mappings and target weights in the Portfolio card. Adding new holdings preserves
existing weights and initializes new positions at zero. A benchmark security can
also be held in the portfolio; if its portfolio weight is 100%, the return series,
growth curve, and standalone performance/risk metrics match the benchmark, while
CAPM reports beta near 1 and alpha near 0.

## Trading 212 instrument picker

The official Trading 212 instrument endpoint requires API credentials and
metadata scope, and is only available for Invest/Stocks ISA accounts. Use
**Load / refresh Trading 212 instruments** to add its catalog to the unified asset
selector. Trading 212 and Yahoo symbols do not always map directly, so verify
editable Yahoo Finance symbols for selected assets.

Yahoo Finance supplies historical prices and latest available daily bars.
**Selected asset prices** requests quotes only for the selected portfolio assets
and benchmark; use **Refresh prices now** or optionally enable 1-, 5-, or 15-minute
refresh. Cached history is retained for 15 minutes. Yahoo data may be delayed or
rate-limited and is not guaranteed real-time. Trading 212 current prices are
available only for positions actually held in the account and require portfolio
API scope; they overlay Yahoo's latest daily close when available. Unheld assets
use Yahoo fallback. Errors and assets without a returned quote are surfaced in
the panel.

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

The app loads the public S&P 500 constituent table and Nasdaq Trader's
Nasdaq-listed symbol directory. FTSE All-World holdings can be uploaded as a
CSV, Excel, or JSON file and are then available in both the Benchmark and
Portfolio selectors and the Live Market Explorer. The app uses the unique ticker
count in the loaded file; holdings counts change over time and the uploaded list
must provide Yahoo-compatible symbols.

Search a loaded directory, select up to 50 tickers, and request their latest
available daily Yahoo Finance prices. Yahoo's free data may be delayed or
rate-limited; it is not an exchange-grade real-time feed.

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
