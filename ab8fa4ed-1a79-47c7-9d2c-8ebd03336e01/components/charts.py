"""Plotly chart components for the single-page tearsheet."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

from config import COLORS


def _layout(figure: go.Figure, height: int = 310) -> go.Figure:
    figure.update_layout(
        height=height,
        paper_bgcolor=COLORS["card"],
        plot_bgcolor=COLORS["card"],
        font={"color": COLORS["text"], "family": "Inter, Segoe UI, sans-serif", "size": 12},
        margin={"l": 48, "r": 18, "t": 18, "b": 40},
        legend={"orientation": "h", "y": 1.12, "x": 0, "bgcolor": "rgba(0,0,0,0)"},
        hovermode="x unified",
        xaxis={"gridcolor": COLORS["grid"], "zerolinecolor": COLORS["grid"]},
        yaxis={"gridcolor": COLORS["grid"], "zerolinecolor": COLORS["grid"]},
    )
    return figure


def equity_curve(portfolio: pd.Series, benchmark: pd.Series, benchmark_name: str) -> go.Figure:
    portfolio_wealth = (1 + portfolio).cumprod()
    benchmark_wealth = (1 + benchmark).cumprod()
    initial_date = min(portfolio_wealth.index.min(), benchmark_wealth.index.min()) - pd.offsets.BDay(1)
    portfolio_wealth = pd.concat(
        [pd.Series([1.0], index=[initial_date]), portfolio_wealth]
    )
    benchmark_wealth = pd.concat(
        [pd.Series([1.0], index=[initial_date]), benchmark_wealth]
    )
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=portfolio_wealth.index,
            y=portfolio_wealth,
            name="Portfolio",
            mode="lines",
            line={"color": COLORS["green"], "width": 2.5},
            fill="tozeroy",
            fillcolor="rgba(16,185,129,0.08)",
        )
    )
    figure.add_trace(
        go.Scatter(
            x=benchmark_wealth.index,
            y=benchmark_wealth,
            name=benchmark_name,
            mode="lines",
            line={"color": COLORS["blue"], "width": 1.8, "dash": "dot"},
        )
    )
    figure.update_yaxes(title_text="Growth of $1", tickformat=".2f")
    return _layout(figure, 350)


def underwater_plot(drawdown: pd.Series) -> go.Figure:
    figure = go.Figure(
        go.Scatter(
            x=drawdown.index,
            y=drawdown,
            name="Drawdown",
            mode="lines",
            line={"color": COLORS["red"], "width": 1.8},
            fill="tozeroy",
            fillcolor="rgba(239,68,68,0.15)",
        )
    )
    figure.update_yaxes(title_text="Drawdown", tickformat=".0%")
    return _layout(figure)


def rolling_sharpe_chart(values: pd.Series) -> go.Figure:
    figure = go.Figure(
        go.Scatter(
            x=values.index,
            y=values,
            name="Rolling Sharpe",
            mode="lines",
            line={"color": COLORS["amber"], "width": 2},
        )
    )
    figure.add_hline(y=0, line_color=COLORS["muted"], line_dash="dot", line_width=1)
    figure.add_hline(y=1, line_color=COLORS["blue"], line_dash="dash", line_width=1)
    figure.update_yaxes(title_text="Annualized Sharpe")
    return _layout(figure)


def rolling_factor_chart(betas: pd.DataFrame) -> go.Figure:
    figure = go.Figure()
    palette = [COLORS["blue"], COLORS["amber"], "#A78BFA", COLORS["green"], "#F472B6"]
    for (column, color) in zip(betas.columns, palette):
        figure.add_trace(
            go.Scatter(
                x=betas.index,
                y=betas[column],
                name=column,
                mode="lines",
                line={"color": color, "width": 1.8},
            )
        )
    figure.update_yaxes(title_text="Factor beta")
    return _layout(figure, 330)


def factor_loading_chart(loadings: pd.Series) -> go.Figure:
    values = loadings.astype(float)
    colors = [COLORS["green"] if value >= 0 else COLORS["red"] for value in values]
    figure = go.Figure(
        go.Bar(
            x=values.index,
            y=values.values,
            marker_color=colors,
            text=[f"{value:.3f}" for value in values.values],
            textposition="outside",
            cliponaxis=False,
        )
    )
    figure.add_hline(y=0, line_color=COLORS["muted"], line_width=1)
    figure.update_yaxes(title_text="Coefficient")
    return _layout(figure, 310)


def empty_chart_message() -> go.Figure:
    figure = go.Figure()
    figure.add_annotation(
        text="Not enough aligned observations to estimate this series.",
        x=0.5,
        y=0.5,
        xref="paper",
        yref="paper",
        showarrow=False,
        font={"color": COLORS["muted"]},
    )
    figure.update_xaxes(visible=False)
    figure.update_yaxes(visible=False)
    return _layout(figure)
