"""Tier 0 fast native PDF parser using PyMuPDF dict extraction (with optional pymupdf4llm)."""

from __future__ import annotations

import contextlib
import io
import re
from pathlib import Path
from typing import Any

import pymupdf

from pdf_router.config import RouterConfig
from pdf_router.parsers.base import (
    BasePageParser,
    PageParseOutput,
    extract_html_tables,
    normalize_nfc,
    open_pymupdf_page,
)
from pdf_router.schemas import PageFeatures, Tier

_LIST_ITEM_RE = re.compile(r"^(?:[-*•–—]|\d+[.)])\s+")


def _weighted_median_font_size(size_weights: list[tuple[float, int]]) -> float:
    """Compute character-weighted median font size to identify body text size."""
    if not size_weights:
        return 0.0
    sorted_sw = sorted(size_weights, key=lambda item: item[0])
    total_weight = sum(weight for _, weight in sorted_sw)
    if total_weight <= 0:
        return sorted_sw[len(sorted_sw) // 2][0]
    midpoint = total_weight / 2.0
    cumulative = 0.0
    for size, weight in sorted_sw:
        cumulative += weight
        if cumulative >= midpoint:
            return size
    return sorted_sw[-1][0]


def _extract_line_text_and_size(line: dict[str, Any]) -> tuple[str, float, int]:
    """Return ``(normalized_line_text, char_weighted_font_size, non_ws_chars)`` for a dict line."""
    spans = line.get("spans", [])
    raw_parts: list[str] = []
    weighted_size_sum = 0.0
    non_ws_chars = 0

    for span in spans:
        text = span.get("text", "")
        if not text:
            continue
        raw_parts.append(text)
        stripped_len = len("".join(text.split()))
        if stripped_len > 0:
            size = float(span.get("size", 12.0))
            weighted_size_sum += size * stripped_len
            non_ws_chars += stripped_len

    line_text = " ".join("".join(raw_parts).split())
    avg_size = (weighted_size_sum / non_ws_chars) if non_ws_chars > 0 else 0.0
    return line_text, avg_size, non_ws_chars


def lines_to_markdown_blocks(
    blocks_lines: list[list[tuple[str, float, int]]],
    median_size: float,
) -> str:
    """Format extracted block lines into Markdown paragraphs with heading promotion."""
    paragraphs: list[str] = []

    for block_lines in blocks_lines:
        body_segments: list[str] = []
        current_prose_lines: list[str] = []

        for line_text, line_size, _ in block_lines:
            if not line_text:
                continue
            if median_size > 0 and len(line_text) <= 120:
                if line_size >= median_size * 1.65:
                    if current_prose_lines:
                        body_segments.append(" ".join(current_prose_lines))
                        current_prose_lines.clear()
                    if body_segments:
                        paragraphs.append("\n".join(body_segments))
                        body_segments.clear()
                    paragraphs.append(f"# {line_text}")
                    continue
                if line_size >= median_size * 1.35:
                    if current_prose_lines:
                        body_segments.append(" ".join(current_prose_lines))
                        current_prose_lines.clear()
                    if body_segments:
                        paragraphs.append("\n".join(body_segments))
                        body_segments.clear()
                    paragraphs.append(f"## {line_text}")
                    continue

            if _LIST_ITEM_RE.match(line_text):
                if current_prose_lines:
                    body_segments.append(" ".join(current_prose_lines))
                    current_prose_lines.clear()
                body_segments.append(line_text)
            else:
                current_prose_lines.append(line_text)

        if current_prose_lines:
            body_segments.append(" ".join(current_prose_lines))
        if body_segments:
            paragraphs.append("\n".join(body_segments))

    return normalize_nfc("\n\n".join(paragraphs).strip())


class Tier0NativeParser(BasePageParser):
    """Fast native text extractor for clean single-column digital PDF pages."""

    tier = Tier.TIER0_NATIVE

    def __init__(self, config: RouterConfig | None = None) -> None:
        super().__init__(config)

    def parse_page(
        self,
        pdf_path: Path,
        page_num: int,
        features: PageFeatures | None = None,
        doc: pymupdf.Document | None = None,
    ) -> PageParseOutput:
        with open_pymupdf_page(pdf_path, page_num, doc=doc) as (active_doc, page):
            if self.config.tier0_use_pymupdf4llm:
                from pymupdf4llm.helpers.pymupdf_rag import to_markdown

                with contextlib.redirect_stdout(io.StringIO()):
                    md = to_markdown(active_doc, pages=[page_num - 1], show_progress=False)
                normalized = normalize_nfc(md).strip()
                return PageParseOutput(
                    markdown=normalized,
                    tables_html=extract_html_tables(normalized),
                )

            page_dict = page.get_text("dict")
            text_blocks = [
                block
                for block in page_dict.get("blocks", [])
                if block.get("type") == 0 and block.get("lines")
            ]
            text_blocks.sort(key=lambda b: (round(float(b["bbox"][1]), 1), float(b["bbox"][0])))

            parsed_blocks: list[list[tuple[str, float, int]]] = []
            size_weights: list[tuple[float, int]] = []

            for block in text_blocks:
                block_lines: list[tuple[str, float, int]] = []
                for line in block.get("lines", []):
                    line_text, line_size, non_ws = _extract_line_text_and_size(line)
                    if not line_text:
                        continue
                    block_lines.append((line_text, line_size, non_ws))
                    if non_ws > 0 and line_size > 0:
                        size_weights.append((line_size, non_ws))
                if block_lines:
                    parsed_blocks.append(block_lines)

            if not parsed_blocks:
                return PageParseOutput(markdown="", tables_html=[])

            median_size = _weighted_median_font_size(size_weights)
            markdown = lines_to_markdown_blocks(parsed_blocks, median_size)
            return PageParseOutput(markdown=markdown, tables_html=[])
