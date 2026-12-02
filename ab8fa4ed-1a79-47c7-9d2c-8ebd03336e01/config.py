"""Shared configuration for the portfolio tearsheet."""

from dataclasses import dataclass


TRADING_DAYS_PER_YEAR = 252
DEFAULT_ROLLING_WINDOW = 63
ROLLING_WINDOWS = (21, 63, 126, 252)
DEFAULT_BENCHMARK = "SPY"
DEFAULT_ANNUAL_RISK_FREE_RATE = 0.02
CACHE_TTL_SECONDS = 60 * 60 * 12

COLORS = {
    "background": "#0B0F19",
    "card": "#111827",
    "text": "#E5E7EB",
    "muted": "#9CA3AF",
    "green": "#10B981",
    "red": "#EF4444",
    "blue": "#60A5FA",
    "amber": "#FBBF24",
    "grid": "#263244",
}

FACTOR_COLUMNS = ("Mkt-RF", "SMB", "HML", "RMW", "CMA")
FF3_COLUMNS = ("Mkt-RF", "SMB", "HML")


@dataclass(frozen=True)
class RegressionOptions:
    """Options shared by regression plugins; HAC can be disabled for classic OLS."""

    use_hac: bool = False
    hac_maxlags: int = 5
