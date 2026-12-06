"""Page-level PDF parser implementations for Tiers 0, 1, and 2."""

from __future__ import annotations

from pdf_router.parsers.base import BasePageParser, PageParseOutput
from pdf_router.parsers.tier0_native import Tier0NativeParser
from pdf_router.parsers.tier1_layout import Tier1LayoutParser
from pdf_router.parsers.tier2_heavy import Tier2HeavyParser

__all__ = [
    "BasePageParser",
    "PageParseOutput",
    "Tier0NativeParser",
    "Tier1LayoutParser",
    "Tier2HeavyParser",
]
