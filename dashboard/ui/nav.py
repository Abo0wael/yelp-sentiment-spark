"""Page registry, so views can link to each other without circular imports."""

from __future__ import annotations

import streamlit as st

_PAGES: dict[str, st.Page] = {}


def register(pages: dict[str, st.Page]) -> None:
    _PAGES.clear()
    _PAGES.update(pages)


def page(slug: str) -> st.Page:
    return _PAGES[slug]


def all_pages() -> dict[str, st.Page]:
    return dict(_PAGES)
