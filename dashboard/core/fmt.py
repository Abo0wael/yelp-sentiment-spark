"""Small formatting helpers shared by every page."""

from __future__ import annotations

import html


def esc(value) -> str:
    return html.escape(str(value), quote=True)


def num(value, decimals: int = 0) -> str:
    return f"{float(value):,.{decimals}f}"


def pct(share, decimals: int = 1) -> str:
    return f"{float(share) * 100:.{decimals}f}%"


def compact(value) -> str:
    value = float(value)
    for limit, suffix in ((1e6, "M"), (1e3, "K")):
        if abs(value) >= limit:
            return f"{value / limit:.1f}".rstrip("0").rstrip(".") + suffix
    return f"{value:,.0f}"
