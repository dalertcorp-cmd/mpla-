"""KPI card rendering helpers."""

from __future__ import annotations

import math
from html import escape

import streamlit as st

from config import COLORS


def _format_value(value: float | None, kind: str) -> str:
    if value is None or not math.isfinite(float(value)):
        return "N/A"
    if kind == "percent":
        return f"{value:.2%}"
    if kind == "number":
        return f"{value:.2f}"
    return f"{value:.3f}"


def render_kpi(label: str, value: float, subtitle: str, accent: str, kind: str = "number") -> None:
    """Render one institutional-style metric card."""
    formatted = _format_value(value, kind)
    safe_label = escape(label)
    safe_subtitle = escape(subtitle)
    st.markdown(
        f"""
        <div style="
            background:{COLORS['card']}; border:1px solid #1F2937; border-top:2px solid {accent};
            border-radius:10px; padding:16px 17px 15px; min-height:112px;">
          <div style="font-size:11px; letter-spacing:1.15px; color:{COLORS['muted']}; font-weight:700;">
            {safe_label}
          </div>
          <div style="font-size:27px; line-height:1.35; color:{accent}; font-weight:700; margin-top:5px;">
            {formatted}
          </div>
          <div style="font-size:12px; color:{COLORS['muted']};">{safe_subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
