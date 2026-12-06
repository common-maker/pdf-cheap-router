"""Base parser interface and shared parsing helpers for pdf-cheap-router."""

from __future__ import annotations

import re
import unicodedata
from abc import ABC, abstractmethod
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pymupdf
from pydantic import BaseModel, Field

from pdf_router.config import RouterConfig
from pdf_router.schemas import PageFeatures, Tier

_HTML_TABLE_RE = re.compile(r"<table\b[^>]*>.*?</table>", flags=re.IGNORECASE | re.DOTALL)


class PageParseOutput(BaseModel):
    """Raw per-page output produced by a tier parser before document reassembly."""

    markdown: str
    tables_html: list[str] = Field(default_factory=list)


def normalize_nfc(text: str) -> str:
    """Normalize text to Unicode NFC form for consistent Vietnamese diacritics."""
    return unicodedata.normalize("NFC", text)


def extract_html_tables(markdown: str) -> list[str]:
    """Extract all HTML <table>...</table> blocks from a Markdown string."""
    if "<table" not in markdown.lower():
        return []
    return [normalize_nfc(match.strip()) for match in _HTML_TABLE_RE.findall(markdown)]


def open_pymupdf_document(
    pdf_path: Path,
    password: str | None = None,
) -> pymupdf.Document:
    """Open a PDF with PyMuPDF and authenticate if encrypted."""
    doc = pymupdf.open(pdf_path)
    if doc.needs_pass and (not password or not doc.authenticate(password)):
        doc.close()
        raise PermissionError(
            f"PDF is password-protected and authentication failed: {pdf_path}"
        )
    return doc


@contextmanager
def open_pymupdf_page(
    pdf_path: Path,
    page_num: int,
    doc: pymupdf.Document | None = None,
    password: str | None = None,
) -> Iterator[tuple[pymupdf.Document, pymupdf.Page]]:
    """Yield ``(document, page)`` for a 1-indexed ``page_num`` without leaking handles."""
    if page_num < 1:
        raise ValueError(f"page_num must be >= 1 (got {page_num})")

    owns_doc = doc is None
    active_doc = (
        doc if doc is not None else open_pymupdf_document(pdf_path, password=password)
    )
    try:
        if page_num > active_doc.page_count:
            raise IndexError(
                f"page_num {page_num} out of range for document with {active_doc.page_count} pages"
            )
        yield active_doc, active_doc[page_num - 1]
    finally:
        if owns_doc:
            active_doc.close()


class BasePageParser(ABC):
    """Abstract base class for page-level PDF parsers across tiers."""

    tier: Tier

    def __init__(self, config: RouterConfig | None = None) -> None:
        self.config = config or RouterConfig()

    @contextmanager
    def document_session(self, pdf_path: Path) -> Iterator[None]:
        """Optional per-document resource session (e.g. shared pdfplumber handle)."""
        yield

    @abstractmethod
    def parse_page(
        self,
        pdf_path: Path,
        page_num: int,
        features: PageFeatures | None = None,
        doc: pymupdf.Document | None = None,
    ) -> PageParseOutput:
        """Parse a single 1-indexed page and return Markdown plus extracted HTML tables."""
