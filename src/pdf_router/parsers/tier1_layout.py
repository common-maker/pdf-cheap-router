"""Tier 1 layout-aware parser: pdfplumber tables + line-level bbox masking + multi-column sort."""

from __future__ import annotations

import html
import tempfile
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pdfplumber
import pymupdf

from pdf_router.config import RouterConfig
from pdf_router.inspector import detect_all_borderless_table_grids
from pdf_router.parsers.base import (
    BasePageParser,
    PageParseOutput,
    extract_html_tables,
    normalize_nfc,
    open_pymupdf_page,
)
from pdf_router.parsers.tier0_native import (
    _extract_line_text_and_size,
    _weighted_median_font_size,
    lines_to_markdown_blocks,
)
from pdf_router.schemas import PageFeatures, Tier

_TABLE_MASK_TOLERANCE_PT = 2.0


@dataclass(slots=True)
class _LayoutItem:
    bbox: tuple[float, float, float, float]
    content: str
    is_table: bool = False

    @property
    def x0(self) -> float:
        return self.bbox[0]

    @property
    def y0(self) -> float:
        return self.bbox[1]

    @property
    def x1(self) -> float:
        return self.bbox[2]

    @property
    def y1(self) -> float:
        return self.bbox[3]

    @property
    def width(self) -> float:
        return self.x1 - self.x0

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) / 2.0


def _clean_table_grid(raw_rows: list[list[str | None]]) -> list[list[str]]:
    """Normalize table cells to NFC and drop completely empty rows."""
    cleaned: list[list[str]] = []
    for row in raw_rows:
        norm_row = [
            normalize_nfc(" ".join(str(cell).split())) if cell is not None else ""
            for cell in row
        ]
        if any(cell for cell in norm_row):
            cleaned.append(norm_row)
    return cleaned


def _render_html_table(grid: list[list[str]]) -> str:
    """Render a 2D cell matrix as escaped HTML (<table><thead>...</thead><tbody>...</tbody>)."""
    if not grid:
        return ""
    max_cols = max(len(row) for row in grid)
    if max_cols == 0:
        return ""

    padded = [row + [""] * (max_cols - len(row)) for row in grid]
    header_cells = "".join(f"<th>{html.escape(cell, quote=True)}</th>" for cell in padded[0])
    thead = f"<thead><tr>{header_cells}</tr></thead>"

    body_rows: list[str] = []
    for row in padded[1:]:
        cells = "".join(f"<td>{html.escape(cell, quote=True)}</td>" for cell in row)
        body_rows.append(f"<tr>{cells}</tr>")
    tbody = f"<tbody>{''.join(body_rows)}</tbody>"

    return normalize_nfc(f"<table>{thead}{tbody}</table>")


def _point_in_any_table(
    cx: float,
    cy: float,
    table_bboxes: list[tuple[float, float, float, float]],
    tolerance: float = _TABLE_MASK_TOLERANCE_PT,
) -> bool:
    """Return True if line center ``(cx, cy)`` falls inside any expanded table bbox."""
    for tx0, ty0, tx1, ty1 in table_bboxes:
        if (tx0 - tolerance <= cx <= tx1 + tolerance) and (
            ty0 - tolerance <= cy <= ty1 + tolerance
        ):
            return True
    return False


def _order_band_items(
    items: list[_LayoutItem],
    page_width: float,
    x_tolerance: float,
) -> list[_LayoutItem]:
    """Order layout items inside a vertical band, handling multi-column reading order."""
    if len(items) <= 1:
        return items

    # Group into horizontal column clusters using x0 proximity or x-interval overlap.
    sorted_by_x = sorted(items, key=lambda it: (it.x0, it.y0))
    clusters: list[dict[str, object]] = []

    for item in sorted_by_x:
        best_idx: int | None = None
        for idx, cluster in enumerate(clusters):
            cx0 = float(cluster["x0"])  # type: ignore[arg-type]
            cx1 = float(cluster["x1"])  # type: ignore[arg-type]
            overlap = min(cx1, item.x1) - max(cx0, item.x0)
            if abs(item.x0 - cx0) <= x_tolerance or overlap > 0.0:
                best_idx = idx
                break
        if best_idx is None:
            clusters.append(
                {
                    "x0": item.x0,
                    "x1": item.x1,
                    "y0": item.y0,
                    "y1": item.y1,
                    "items": [item],
                }
            )
        else:
            cluster = clusters[best_idx]
            cluster["x0"] = min(float(cluster["x0"]), item.x0)  # type: ignore[arg-type]
            cluster["x1"] = max(float(cluster["x1"]), item.x1)  # type: ignore[arg-type]
            cluster["y0"] = min(float(cluster["y0"]), item.y0)  # type: ignore[arg-type]
            cluster["y1"] = max(float(cluster["y1"]), item.y1)  # type: ignore[arg-type]
            cluster_items = cluster["items"]
            assert isinstance(cluster_items, list)
            cluster_items.append(item)

    if len(clusters) >= 2:
        # Confirm at least two horizontally separated clusters overlap vertically.
        has_side_by_side = False
        min_sep = 0.15 * page_width
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                c1, c2 = clusters[i], clusters[j]
                x_sep = float(c2["x0"]) - float(c1["x0"])  # type: ignore[arg-type]
                y_overlap = min(float(c1["y1"]), float(c2["y1"])) - max(  # type: ignore[arg-type]
                    float(c1["y0"]), float(c2["y0"])  # type: ignore[arg-type]
                )
                if x_sep >= min_sep and y_overlap > 0.0:
                    has_side_by_side = True
                    break
            if has_side_by_side:
                break

        if has_side_by_side:
            clusters.sort(key=lambda c: float(c["x0"]))  # type: ignore[arg-type]
            ordered: list[_LayoutItem] = []
            for cluster in clusters:
                cluster_items = cluster["items"]
                assert isinstance(cluster_items, list)
                cluster_items.sort(key=lambda it: (it.y0, it.x0))
                ordered.extend(cluster_items)
            return ordered

    return sorted(items, key=lambda it: (it.y0, it.x0))


def _split_and_order_band(
    items: list[_LayoutItem],
    page_width: float,
    x_tolerance: float,
    vertical_gap_split: float = 36.0,
) -> list[_LayoutItem]:
    """Split a band at clear empty vertical gaps and order each sub-band by columns."""
    if len(items) <= 1:
        return items

    sorted_y = sorted(items, key=lambda it: (it.y0, it.x0))
    sub_bands: list[list[_LayoutItem]] = [[sorted_y[0]]]
    max_y1 = sorted_y[0].y1

    for item in sorted_y[1:]:
        if item.y0 - max_y1 > vertical_gap_split:
            sub_bands.append([item])
            max_y1 = item.y1
        else:
            sub_bands[-1].append(item)
            max_y1 = max(max_y1, item.y1)

    ordered: list[_LayoutItem] = []
    for sub_band in sub_bands:
        ordered.extend(_order_band_items(sub_band, page_width, x_tolerance))
    return ordered


def _sort_layout_items(
    items: list[_LayoutItem],
    page_width: float,
    x_tolerance: float,
) -> list[_LayoutItem]:
    """Partition full-width separators vs side-by-side column bands and interleave by y0."""
    if not items:
        return []

    safe_width = page_width if page_width > 0 else 612.0

    def _has_vertical_sibling(target: _LayoutItem) -> bool:
        for other in items:
            if other is target:
                continue
            if min(target.y1, other.y1) > max(target.y0, other.y0):
                return True
        return False

    separators: list[_LayoutItem] = []
    band_items: list[_LayoutItem] = []

    for item in items:
        is_wide = item.width >= 0.60 * safe_width
        is_centered_span = (
            item.x0 < 0.45 * safe_width
            and item.x1 > 0.55 * safe_width
            and not _has_vertical_sibling(item)
        )
        if is_wide or is_centered_span:
            separators.append(item)
        else:
            band_items.append(item)

    separators.sort(key=lambda it: (it.y0, it.x0))

    if not separators:
        return _split_and_order_band(band_items, safe_width, x_tolerance)

    ordered: list[_LayoutItem] = []
    remaining = list(band_items)

    for sep in separators:
        above = [it for it in remaining if it.cy < sep.y0]
        remaining = [it for it in remaining if it.cy >= sep.y0]
        if above:
            ordered.extend(_split_and_order_band(above, safe_width, x_tolerance))
        ordered.append(sep)

    if remaining:
        ordered.extend(_split_and_order_band(remaining, safe_width, x_tolerance))

    return ordered


class Tier1LayoutParser(BasePageParser):
    """Layout-aware parser supporting pdfplumber table masking and optional Docling."""

    tier = Tier.TIER1_LAYOUT

    def __init__(self, config: RouterConfig | None = None) -> None:
        super().__init__(config)
        self._client_lock = threading.Lock()
        self._docling_converter: Any | None = None
        self._session_pdf_path: Path | None = None
        self._session_plumb_pdf: Any | None = None

    @contextmanager
    def document_session(self, pdf_path: Path) -> Iterator[None]:
        """Keep a lazily opened pdfplumber handle alive across all Tier 1 pages in a document."""
        prev_path = self._session_pdf_path
        prev_plumb = self._session_plumb_pdf
        self._session_pdf_path = Path(pdf_path).resolve()
        self._session_plumb_pdf = None
        try:
            yield
        finally:
            if self._session_plumb_pdf is not None:
                self._session_plumb_pdf.close()
            self._session_pdf_path = prev_path
            self._session_plumb_pdf = prev_plumb

    def _get_docling_converter(self) -> Any:
        with self._client_lock:
            if self._docling_converter is None:
                try:
                    from docling.document_converter import DocumentConverter
                except ImportError as exc:
                    raise ImportError(
                        "Docling backend requires optional extra: "
                        "pip install 'pdf-cheap-router[docling]'"
                    ) from exc
                self._docling_converter = DocumentConverter()
            return self._docling_converter

    @contextmanager
    def _borrow_pdfplumber(self, pdf_path: Path) -> Iterator[Any]:
        resolved = Path(pdf_path).resolve()
        if self._session_pdf_path == resolved:
            if self._session_plumb_pdf is None:
                self._session_plumb_pdf = pdfplumber.open(
                    pdf_path, password=self.config.pdf_password or ""
                )
            yield self._session_plumb_pdf
            return

        with pdfplumber.open(pdf_path, password=self.config.pdf_password or "") as plumb_pdf:
            yield plumb_pdf

    def parse_page(
        self,
        pdf_path: Path,
        page_num: int,
        features: PageFeatures | None = None,
        doc: pymupdf.Document | None = None,
    ) -> PageParseOutput:
        if self.config.tier1_backend == "docling":
            return self._parse_with_docling(pdf_path, page_num, doc=doc)
        return self._parse_with_pdfplumber(pdf_path, page_num, features=features, doc=doc)

    def _parse_with_docling(
        self,
        pdf_path: Path,
        page_num: int,
        doc: pymupdf.Document | None = None,
    ) -> PageParseOutput:
        converter = self._get_docling_converter()

        with open_pymupdf_page(
            pdf_path, page_num, doc=doc, password=self.config.pdf_password
        ) as (active_doc, _):
            single_doc = pymupdf.open()
            try:
                single_doc.insert_pdf(active_doc, from_page=page_num - 1, to_page=page_num - 1)
                pdf_bytes = single_doc.tobytes()
            finally:
                single_doc.close()

        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            tmp.write(pdf_bytes)
            tmp_path = Path(tmp.name)

        try:
            result = converter.convert(str(tmp_path))
            markdown = normalize_nfc(result.document.export_to_markdown()).strip()
        finally:
            tmp_path.unlink(missing_ok=True)

        return PageParseOutput(
            markdown=markdown,
            tables_html=extract_html_tables(markdown),
        )

    def _parse_with_pdfplumber(
        self,
        pdf_path: Path,
        page_num: int,
        features: PageFeatures | None = None,
        doc: pymupdf.Document | None = None,
    ) -> PageParseOutput:
        detected_tables: list[tuple[tuple[float, float, float, float], list[list[str]]]] = []

        with open_pymupdf_page(
            pdf_path, page_num, doc=doc, password=self.config.pdf_password
        ) as (_, pymupdf_page):
            with self._borrow_pdfplumber(pdf_path) as plumb_pdf:
                plumb_page = plumb_pdf.pages[page_num - 1]
                for table in plumb_page.find_tables():
                    cleaned_grid = _clean_table_grid(table.extract())
                    if not cleaned_grid:
                        continue
                    max_cols = max(len(row) for row in cleaned_grid)
                    if len(cleaned_grid) < 2 and max_cols < 2:
                        continue
                    bbox = tuple(float(v) for v in table.bbox)
                    detected_tables.append(
                        ((bbox[0], bbox[1], bbox[2], bbox[3]), cleaned_grid)
                    )

            if not detected_tables and (
                features is None
                or features.borderless_table_hint
                or self.config.enable_borderless_table_heuristic
            ):
                borderless_tables = detect_all_borderless_table_grids(
                    pymupdf_page.get_text("words"),
                    self.config,
                )
                for borderless_bbox, borderless_grid in borderless_tables:
                    cleaned_grid = _clean_table_grid(borderless_grid)
                    if cleaned_grid:
                        detected_tables.append((borderless_bbox, cleaned_grid))

            detected_tables.sort(key=lambda item: (item[0][1], item[0][0]))
            table_bboxes = [bbox for bbox, _ in detected_tables]

            # Line-level table bounding-box masking over PyMuPDF text dict blocks.
            page_dict = pymupdf_page.get_text("dict")
            surviving_blocks: list[
                tuple[tuple[float, float, float, float], list[tuple[str, float, int]]]
            ] = []
            size_weights: list[tuple[float, int]] = []

            for block in page_dict.get("blocks", []):
                if block.get("type") != 0:
                    continue

                current_lines: list[tuple[str, float, int]] = []
                current_bboxes: list[tuple[float, float, float, float]] = []

                for line in block.get("lines", []):
                    line_text, line_size, non_ws = _extract_line_text_and_size(line)
                    if not line_text:
                        continue

                    lbbox = line.get("bbox")
                    if lbbox is None:
                        continue
                    lx0, ly0, lx1, ly1 = (
                        float(lbbox[0]),
                        float(lbbox[1]),
                        float(lbbox[2]),
                        float(lbbox[3]),
                    )
                    cx = (lx0 + lx1) / 2.0
                    cy = (ly0 + ly1) / 2.0

                    if table_bboxes and _point_in_any_table(cx, cy, table_bboxes):
                        if current_lines:
                            surviving_blocks.append(
                                (
                                    (
                                        min(b[0] for b in current_bboxes),
                                        min(b[1] for b in current_bboxes),
                                        max(b[2] for b in current_bboxes),
                                        max(b[3] for b in current_bboxes),
                                    ),
                                    list(current_lines),
                                )
                            )
                            current_lines.clear()
                            current_bboxes.clear()
                        continue

                    current_lines.append((line_text, line_size, non_ws))
                    current_bboxes.append((lx0, ly0, lx1, ly1))
                    if non_ws > 0 and line_size > 0:
                        size_weights.append((line_size, non_ws))

                if current_lines:
                    surviving_blocks.append(
                        (
                            (
                                min(b[0] for b in current_bboxes),
                                min(b[1] for b in current_bboxes),
                                max(b[2] for b in current_bboxes),
                                max(b[3] for b in current_bboxes),
                            ),
                            list(current_lines),
                        )
                    )

            median_size = _weighted_median_font_size(size_weights)
            layout_items: list[_LayoutItem] = []

            for bbox, block_lines in surviving_blocks:
                prose_md = lines_to_markdown_blocks([block_lines], median_size)
                if prose_md:
                    layout_items.append(_LayoutItem(bbox=bbox, content=prose_md, is_table=False))

            for bbox, grid in detected_tables:
                table_html = _render_html_table(grid)
                if table_html:
                    layout_items.append(_LayoutItem(bbox=bbox, content=table_html, is_table=True))

            ordered_items = _sort_layout_items(
                layout_items,
                page_width=float(pymupdf_page.rect.width),
                x_tolerance=self.config.column_x_tolerance,
            )

        markdown = normalize_nfc("\n\n".join(item.content for item in ordered_items).strip())
        tables_html = [item.content for item in ordered_items if item.is_table]
        return PageParseOutput(markdown=markdown, tables_html=tables_html)
