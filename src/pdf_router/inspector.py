"""Fast per-page PDF feature inspector powered by PyMuPDF."""

from __future__ import annotations

import re
import time
import unicodedata
from pathlib import Path

import pymupdf

from pdf_router.config import RouterConfig
from pdf_router.schemas import PageFeatures

_BASE_BAD_RE = re.compile(r"[\ufffd\x00-\x08\x0b\x0c\x0e-\x1f\x7f]|cid:\d+")
_EXTENDED_BAD_RE = re.compile(
    r"[\ue000-\uf8ff]"
    r"|(?:Ã|Â|Ä|Æ)[\x80-\xbf\u20ac\u201a\u0192\u201e\u2026\u2020\u2021\u02c6\u2030\u0160\u2039\u0152\u017d\u2018\u2019\u201c\u201d\u02dc\u2122\u0161\u203a\u0153\u017e\u0178]"
    r"|á[\xba\xbb][\x80-\xbf\u20ac\u201a\u0192\u201e\u2026\u2020\u2021\u02c6\u2030\u0160\u2039\u0152\u017d\u2018\u2019\u201c\u201d\u02dc\u2122\u0161\u203a\u0153\u017e\u0178]"
    r"|á[\xba\xbb]"
)
_STANDARD_PUNCT = frozenset(".,;:!?()-'\"/–—[]{}%+")


def compute_garbled_ratio(text: str, extended: bool = True) -> float:
    """Compute the ratio of garbled/broken-encoding characters in extracted text.

    Never flags lone 'Ã' or 'Â' or valid Vietnamese NFC/NFD characters
    (\\u00c0-\\u1ef9, \\u0300-\\u036f).
    """
    if not text or not text.strip(" \t\n\r"):
        return 0.0

    stripped = text.strip(" \t\n\r")
    total_chars = len(stripped)
    if total_chars == 0:
        return 0.0

    bad_chars = sum(m.end() - m.start() for m in _BASE_BAD_RE.finditer(text))
    if extended:
        bad_chars += sum(m.end() - m.start() for m in _EXTENDED_BAD_RE.finditer(text))

    return min(1.0, bad_chars / total_chars)


def _compute_rects_union_area(rects: list[pymupdf.Rect]) -> float:
    """Compute exact union area of axis-aligned rectangles via 1D sweep-line."""
    if not rects:
        return 0.0
    if len(rects) == 1:
        return float(rects[0].get_area())

    xs = sorted({r.x0 for r in rects} | {r.x1 for r in rects})
    total_area = 0.0
    for i in range(len(xs) - 1):
        x_left = xs[i]
        x_right = xs[i + 1]
        width = x_right - x_left
        if width <= 0:
            continue
        intervals = sorted(
            (r.y0, r.y1) for r in rects if r.x0 <= x_left and r.x1 >= x_right and r.y1 > r.y0
        )
        if not intervals:
            continue
        merged_y = 0.0
        cur_start, cur_end = intervals[0]
        for y0, y1 in intervals[1:]:
            if y0 <= cur_end:
                if y1 > cur_end:
                    cur_end = y1
            else:
                merged_y += cur_end - cur_start
                cur_start, cur_end = y0, y1
        merged_y += cur_end - cur_start
        total_area += width * merged_y
    return total_area


def _detect_column_clusters(
    text_blocks: list[tuple],
    page_width: float,
    page_height: float,
    config: RouterConfig,
    char_count: int,
) -> int:
    """Detect side-by-side column clusters from PyMuPDF text blocks."""
    if char_count == 0 or page_width <= 0 or page_height <= 0:
        return 0

    candidates: list[tuple[float, float, float, float]] = []
    min_y = 0.08 * page_height
    max_y = 0.92 * page_height
    max_span_w = 0.65 * page_width

    for b in text_blocks:
        x0, y0, x1, y1, text = float(b[0]), float(b[1]), float(b[2]), float(b[3]), str(b[4])
        if len(text.strip()) < 15:
            continue
        if y0 < min_y or y1 > max_y:
            continue
        if (x1 - x0) >= max_span_w:
            continue
        candidates.append((x0, y0, x1, y1))

    if not candidates:
        return 1

    # Cluster candidate blocks by x0 within config.column_x_tolerance
    candidates.sort(key=lambda item: item[0])
    clusters: list[list[tuple[float, float, float, float]]] = []
    cluster_means: list[float] = []

    for blk in candidates:
        bx0 = blk[0]
        best_idx = -1
        best_dist = config.column_x_tolerance + 1.0
        for idx, mean_x in enumerate(cluster_means):
            dist = abs(bx0 - mean_x)
            if dist <= config.column_x_tolerance and dist < best_dist:
                best_dist = dist
                best_idx = idx
        if best_idx >= 0:
            clusters[best_idx].append(blk)
            cluster_means[best_idx] = sum(item[0] for item in clusters[best_idx]) / len(
                clusters[best_idx]
            )
        else:
            clusters.append([blk])
            cluster_means.append(bx0)

    kept: list[tuple[float, float, float]] = []
    for cl, mean_x in zip(clusters, cluster_means, strict=True):
        if len(cl) >= config.column_min_blocks_per_cluster:
            y_min = min(item[1] for item in cl)
            y_max = max(item[3] for item in cl)
            kept.append((mean_x, y_min, y_max))

    if len(kept) < 2:
        return 1

    kept.sort(key=lambda item: item[0])
    min_sep = 0.20 * page_width

    # Select side-by-side clusters separated by >= 0.20 * page_width with vertical overlap
    selected: list[tuple[float, float, float]] = [kept[0]]
    for cand in kept[1:]:
        if cand[0] - selected[-1][0] >= min_sep:
            overlaps = any(
                min(cand[2], prev[2]) > max(cand[1], prev[1]) for prev in selected
            )
            if overlaps:
                selected.append(cand)

    return len(selected) if len(selected) >= 2 else 1


def _detect_hidden_or_noisy_ocr(
    page: pymupdf.Page,
    raw_text: str,
    char_count: int,
    config: RouterConfig,
) -> bool:
    """Inspect dict spans and text characteristics on high-image pages for hidden/noisy OCR."""
    dict_data = page.get_text(
        "dict",
        flags=pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES,
    )
    total_span_chars = 0
    invisible_or_tiny_chars = 0
    white_chars = 0

    for block in dict_data.get("blocks", []):
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            for span in line.get("spans", []):
                span_text = span.get("text", "").strip()
                if not span_text:
                    continue
                n_chars = len(span_text)
                total_span_chars += n_chars
                alpha = span.get("alpha", 255)
                color = span.get("color", 0)
                size = span.get("size", 12.0)
                if alpha == 0 or size < 3.0:
                    invisible_or_tiny_chars += n_chars
                elif alpha > 0 and color == 0xFFFFFF:
                    white_chars += n_chars

    if invisible_or_tiny_chars > 0:
        return True
    if total_span_chars > 0 and (white_chars / total_span_chars) >= 0.50:
        return True

    if char_count < config.scanned_max_chars * 2:
        non_ws = [c for c in raw_text if not c.isspace()]
        if non_ws:
            symbol_count = sum(
                1
                for c in non_ws
                if not (
                    c.isalnum()
                    or c in _STANDARD_PUNCT
                    or unicodedata.category(c).startswith("M")
                )
            )
            if (symbol_count / len(non_ws)) > 0.35:
                return True

        tokens = raw_text.split()
        if len(tokens) >= 3:
            single_chars = sum(1 for tok in tokens if len(tok) == 1)
            if (single_chars / len(tokens)) > 0.50:
                return True

    return False


def detect_all_borderless_table_grids(
    words: list[tuple], config: RouterConfig | None = None
) -> list[tuple[tuple[float, float, float, float], list[list[str]]]]:
    """Detect all borderless table grids from PyMuPDF word tuples.

    Returns a list of ``(bbox, rows_2d)`` tuples in top-to-bottom order.
    """
    cfg = config or RouterConfig()
    if not words:
        return []

    sorted_words = sorted(words, key=lambda w: (float(w[1]), float(w[0])))

    # Group words into horizontal rows by y0 within borderless_y_tolerance
    raw_rows: list[list[tuple]] = []
    row_y0s: list[float] = []
    for w in sorted_words:
        wy0 = float(w[1])
        if raw_rows and abs(wy0 - row_y0s[-1]) <= cfg.borderless_y_tolerance:
            raw_rows[-1].append(w)
        else:
            raw_rows.append([w])
            row_y0s.append(wy0)

    # Merge horizontally adjacent words (< 10.0 pt gap) into logical cells per row
    parsed_rows: list[tuple[int, float, float, list[tuple[float, float, float, float, str]]]] = []
    for idx, r_words in enumerate(raw_rows):
        r_words.sort(key=lambda w: float(w[0]))
        cells: list[list[object]] = []
        for w in r_words:
            wx0, wy0, wx1, wy1 = float(w[0]), float(w[1]), float(w[2]), float(w[3])
            wtext = unicodedata.normalize("NFC", str(w[4]))
            if not cells:
                cells.append([wx0, wy0, wx1, wy1, wtext])
            else:
                prev = cells[-1]
                gap = wx0 - float(prev[2])  # type: ignore[arg-type]
                if gap < 10.0:
                    prev[1] = min(float(prev[1]), wy0)  # type: ignore[arg-type]
                    prev[2] = max(float(prev[2]), wx1)  # type: ignore[arg-type]
                    prev[3] = max(float(prev[3]), wy1)  # type: ignore[arg-type]
                    prev[4] = f"{prev[4]} {wtext}"
                else:
                    cells.append([wx0, wy0, wx1, wy1, wtext])
        typed_cells = [
            (float(c[0]), float(c[1]), float(c[2]), float(c[3]), str(c[4]))  # type: ignore[arg-type]
            for c in cells
        ]
        ry0 = min(c[1] for c in typed_cells)
        ry1 = max(c[3] for c in typed_cells)
        parsed_rows.append((idx, ry0, ry1, typed_cells))

    candidate_rows = [r for r in parsed_rows if len(r[3]) >= cfg.borderless_min_cols]
    if len(candidate_rows) < cfg.borderless_min_rows:
        return []

    bands: list[list[tuple[int, float, float, list[tuple[float, float, float, float, str]]]]] = [
        [candidate_rows[0]]
    ]
    for prev_row, cur_row in zip(candidate_rows, candidate_rows[1:], strict=False):
        intervening_prose = (cur_row[0] - prev_row[0]) > 1
        y_gap = cur_row[1] - prev_row[2]
        if intervening_prose or y_gap > 40.0:
            bands.append([cur_row])
        else:
            bands[-1].append(cur_row)

    results: list[tuple[tuple[float, float, float, float], list[list[str]]]] = []
    for band in bands:
        if len(band) < cfg.borderless_min_rows:
            continue

        all_x0s = sorted(c[0] for r in band for c in r[3])
        clusters: list[list[float]] = []
        anchors: list[float] = []
        for x0 in all_x0s:
            best_idx = -1
            best_dist = cfg.borderless_x_tolerance + 1.0
            for i, anchor in enumerate(anchors):
                dist = abs(x0 - anchor)
                if dist <= cfg.borderless_x_tolerance and dist < best_dist:
                    best_dist = dist
                    best_idx = i
            if best_idx >= 0:
                clusters[best_idx].append(x0)
                anchors[best_idx] = sum(clusters[best_idx]) / len(clusters[best_idx])
            else:
                clusters.append([x0])
                anchors.append(x0)

        anchor_row_hits = [0] * len(anchors)
        for r in band:
            hit_set: set[int] = set()
            for c in r[3]:
                nearest = min(range(len(anchors)), key=lambda i: abs(c[0] - anchors[i]))
                if abs(c[0] - anchors[nearest]) <= cfg.borderless_x_tolerance:
                    hit_set.add(nearest)
            for idx in hit_set:
                anchor_row_hits[idx] += 1

        kept_anchors = sorted(
            anchors[i] for i, hits in enumerate(anchor_row_hits) if hits >= 2
        )
        if len(kept_anchors) < cfg.borderless_min_cols:
            continue

        aligned_rows = []
        for r in band:
            matched_cols: set[int] = set()
            for c in r[3]:
                nearest = min(range(len(kept_anchors)), key=lambda i: abs(c[0] - kept_anchors[i]))
                if abs(c[0] - kept_anchors[nearest]) <= cfg.borderless_x_tolerance:
                    matched_cols.add(nearest)
            if len(matched_cols) >= 2:
                aligned_rows.append(r)

        if len(aligned_rows) < cfg.borderless_min_rows:
            continue

        min_x0 = min(c[0] for r in aligned_rows for c in r[3])
        min_y0 = min(c[1] for r in aligned_rows for c in r[3])
        max_x1 = max(c[2] for r in aligned_rows for c in r[3])
        max_y1 = max(c[3] for r in aligned_rows for c in r[3])

        grid: list[list[str]] = []
        n_cols = len(kept_anchors)
        for r in aligned_rows:
            row_cells = [""] * n_cols
            for c in r[3]:
                col_idx = min(range(n_cols), key=lambda i: abs(c[0] - kept_anchors[i]))
                text = unicodedata.normalize("NFC", c[4].strip())
                if row_cells[col_idx]:
                    row_cells[col_idx] = f"{row_cells[col_idx]} {text}"
                else:
                    row_cells[col_idx] = text
            grid.append(row_cells)

        results.append(((min_x0, min_y0, max_x1, max_y1), grid))

    return results


def detect_borderless_table_grid(
    words: list[tuple], config: RouterConfig | None = None
) -> tuple[bool, tuple[float, float, float, float] | None, list[list[str]]]:
    """Detect the first borderless table grid from PyMuPDF word tuples."""
    all_tables = detect_all_borderless_table_grids(words, config)
    if not all_tables:
        return False, None, []
    bbox, grid = all_tables[0]
    return True, bbox, grid


def _count_axis_aligned_lines(drawings: list[dict]) -> int:
    """Count axis-aligned horizontal/vertical line segments and table cell boxes.

    Ignores Bezier curves, circles, diagonal chart segments, and tiny decorative
    vector icons so logos/charts do not falsely trigger bordered-table routing.
    """
    count = 0
    for drawing in drawings:
        for item in drawing.get("items", []):
            if not item:
                continue
            op = item[0]
            if op == "l" and len(item) >= 3:
                p1, p2 = item[1], item[2]
                dx = abs(float(p2.x) - float(p1.x))
                dy = abs(float(p2.y) - float(p1.y))
                if (dy <= 1.5 and dx >= 10.0) or (dx <= 1.5 and dy >= 10.0):
                    count += 1
            elif op == "re" and len(item) >= 2:
                rect = item[1]
                w = abs(float(rect.width))
                h = abs(float(rect.height))
                if w >= 10.0 and h >= 8.0:
                    count += 4
                elif (w >= 10.0 and h <= 3.0) or (h >= 10.0 and w <= 3.0):
                    count += 1
    return count


def inspect_page(
    page: pymupdf.Page, page_num: int, config: RouterConfig | None = None
) -> PageFeatures:
    """Extract fast inspection features for a single 1-indexed PDF page."""
    t0 = time.perf_counter()
    cfg = config or RouterConfig()

    page_rect = page.rect
    page_width = float(page_rect.width)
    page_height = float(page_rect.height)
    page_area = float(page_rect.get_area())

    blocks = page.get_text("blocks")
    text_blocks = [b for b in blocks if len(b) >= 7 and b[6] == 0]
    raw_text = unicodedata.normalize(
        "NFC", "\n".join(str(b[4]).strip() for b in text_blocks if str(b[4]).strip())
    )
    char_count = len(raw_text.strip())

    images = page.get_image_info(xrefs=False)
    image_count = len(images)
    if page_area > 0 and images:
        clipped_rects: list[pymupdf.Rect] = []
        for img in images:
            bbox = img.get("bbox")
            if bbox is None:
                continue
            clipped = pymupdf.Rect(bbox) & page_rect
            if not clipped.is_empty and clipped.get_area() > 0:
                clipped_rects.append(clipped)
        union_area = _compute_rects_union_area(clipped_rects)
        image_coverage = min(1.0, max(0.0, union_area / page_area))
    else:
        image_coverage = 0.0

    drawings = page.get_drawings()
    line_drawing_count = _count_axis_aligned_lines(drawings)

    garbled_ratio = compute_garbled_ratio(
        raw_text, extended=cfg.enable_extended_encoding_check
    )
    hidden_ocr_layer_suspected = False
    if cfg.enable_extended_encoding_check and image_coverage >= 0.50 and char_count > 0:
        hidden_ocr_layer_suspected = _detect_hidden_or_noisy_ocr(
            page, raw_text, char_count, cfg
        )
        if hidden_ocr_layer_suspected:
            garbled_ratio = max(garbled_ratio, cfg.garbled_ratio_threshold)

    column_clusters = _detect_column_clusters(
        text_blocks, page_width, page_height, cfg, char_count
    )

    borderless_table_hint = False
    if (
        line_drawing_count < cfg.bordered_table_min_drawings
        and cfg.enable_borderless_table_heuristic
        and char_count > 0
    ):
        words = page.get_text("words")
        borderless_table_hint, _, _ = detect_borderless_table_grid(words, cfg)

    has_tables_hint = (
        line_drawing_count >= cfg.bordered_table_min_drawings
    ) or borderless_table_hint

    inspect_ms = (time.perf_counter() - t0) * 1000.0

    return PageFeatures(
        page_num=page_num,
        char_count=char_count,
        image_count=image_count,
        image_coverage=round(image_coverage, 6),
        garbled_ratio=round(garbled_ratio, 6),
        line_drawing_count=line_drawing_count,
        column_clusters=column_clusters,
        has_tables_hint=has_tables_hint,
        borderless_table_hint=borderless_table_hint,
        hidden_ocr_layer_suspected=hidden_ocr_layer_suspected,
        inspect_ms=round(inspect_ms, 4),
        page_width=round(page_width, 2),
        page_height=round(page_height, 2),
    )


def inspect_document(
    pdf_path: Path, config: RouterConfig | None = None
) -> list[PageFeatures]:
    """Inspect all pages of a PDF file and return 1-indexed PageFeatures."""
    cfg = config or RouterConfig()
    features: list[PageFeatures] = []
    with pymupdf.open(pdf_path) as doc:
        if doc.needs_pass and (not cfg.pdf_password or not doc.authenticate(cfg.pdf_password)):
            raise PermissionError(
                f"PDF is password-protected and authentication failed: {pdf_path}"
            )
        for idx, page in enumerate(doc):
            features.append(inspect_page(page, idx + 1, cfg))
    return features
