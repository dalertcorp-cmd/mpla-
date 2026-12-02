"""Tidy regression table rendering."""

from __future__ import annotations

import math

import pandas as pd
import streamlit as st

from config import COLORS


def _number(value: float, percent: bool = False) -> str:
    if value is None or not math.isfinite(float(value)):
        return "—"
    return f"{value:.2%}" if percent else f"{value:.4f}"


def regression_table(model: dict | None, include_beta: bool = False) -> None:
    """Display coefficients and inference; alpha annualization includes its linear form."""
    if model is None:
        st.info("Regression unavailable: load factor data and provide sufficient observations.")
        return
    records = []
    for row in model["rows"]:
        is_alpha = row["factor"] == "Alpha"
        records.append(
            {
                "FACTOR": row["factor"],
                "β / COEF": _number(row["coefficient"]),
                "ANNUALIZED": _number(row["annualized"], percent=True)
                if is_alpha
                else "—",
                "T-STAT": _number(row["t_stat"]),
                "P-VALUE": _number(row["p_value"]),
            }
        )
    if include_beta and not any(row["factor"] == "Beta" for row in model["rows"]):
        records.append(
            {"FACTOR": "Beta", "β / COEF": "—", "ANNUALIZED": "—", "T-STAT": "—", "P-VALUE": "—"}
        )
    table = pd.DataFrame.from_records(records)
    st.dataframe(
        table,
        hide_index=True,
        use_container_width=True,
        height=min(44 + 35 * len(table), 320),
    )
    alpha = next((row for row in model["rows"] if row["factor"] == "Alpha"), None)
    if alpha:
        st.caption(
            f"Annualized alpha compounds daily alpha. Linear alpha: "
            f"{alpha['annualized_linear']:.2%} p.a. · n={model['observations']}"
        )


def benchmark_summary(metrics: dict[str, float]) -> None:
    """Show comparable benchmark statistics over the portfolio's common date range."""
    items = [
        ("CAGR", metrics["cagr"], True),
        ("Volatility", metrics["volatility"], True),
        ("Sharpe", metrics["sharpe"], False),
        ("Max Drawdown", metrics["max_drawdown"], True),
    ]
    for label, value, percent in items:
        display = _number(value, percent=percent)
        st.markdown(
            f"<div style='display:flex;justify-content:space-between;padding:11px 2px;"
            f"border-bottom:1px solid #263244;color:{COLORS['text']}'>"
            f"<span style='color:{COLORS['muted']}'>{label}</span>"
            f"<b>{display}</b></div>",
            unsafe_allow_html=True,
        )
