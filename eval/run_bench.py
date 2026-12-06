"""Deterministic offline benchmark harness for pdf-cheap-router."""

from __future__ import annotations

import argparse
import html
import importlib.resources
import json
import re
import tempfile
import time
import unicodedata
from collections.abc import Sequence
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

import pymupdf
from rich.console import Console
from rich.table import Table

from pdf_router import PDFRouterPipeline, RouterConfig, Tier
from pdf_router.parsers.base import extract_html_tables
from pdf_router.parsers.tier0_native import Tier0NativeParser
from pdf_router.parsers.tier1_layout import Tier1LayoutParser, _render_html_table
from pdf_router.parsers.tier2_heavy import Tier2HeavyParser

_TIER_RANK: dict[str, int] = {
    Tier.TIER0_NATIVE.value: 0,
    Tier.TIER1_LAYOUT.value: 1,
    Tier.TIER2_HEAVY.value: 2,
}

_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", flags=re.DOTALL)
_BLOCK_END_TAG_RE = re.compile(
    r"</(?:t[dh]|tr|table|p|div|li|h[1-6])>|<br\s*/?>",
    flags=re.IGNORECASE,
)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_MD_HEADING_RE = re.compile(r"^\s*#{1,6}\s+", flags=re.MULTILINE)


class _HTMLTableParser(HTMLParser):
    """Extract 2D string grids from HTML <table> fragments."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.tables: list[list[list[str]]] = []
        self._in_table = False
        self._in_row = False
        self._in_cell = False
        self._current_table: list[list[str]] = []
        self._current_row: list[str] = []
        self._current_cell_parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag_l = tag.lower()
        if tag_l == "table":
            self._in_table = True
            self._current_table = []
        elif self._in_table and tag_l == "tr":
            self._in_row = True
            self._current_row = []
        elif self._in_row and tag_l in {"td", "th"}:
            self._in_cell = True
            self._current_cell_parts = []

    def handle_endtag(self, tag: str) -> None:
        tag_l = tag.lower()
        if tag_l in {"td", "th"} and self._in_cell:
            cell_text = _normalize_for_compare("".join(self._current_cell_parts))
            self._current_row.append(cell_text)
            self._in_cell = False
            self._current_cell_parts = []
        elif tag_l == "tr" and self._in_row:
            if self._current_row:
                self._current_table.append(self._current_row)
            self._in_row = False
            self._current_row = []
        elif tag_l == "table" and self._in_table:
            if self._current_table:
                self.tables.append(self._current_table)
            self._in_table = False
            self._current_table = []

    def handle_data(self, data: str) -> None:
        if self._in_cell:
            self._current_cell_parts.append(data)


def _normalize_for_compare(text: str) -> str:
    """Normalize Unicode (NFKC) and collapse whitespace for deterministic comparison."""
    return " ".join(unicodedata.normalize("NFKC", text).split())


def _markdown_to_plain_text(markdown: str) -> str:
    """Convert extracted page Markdown + HTML tables into normalized plain text."""
    text = _HTML_COMMENT_RE.sub(" ", markdown)
    text = _BLOCK_END_TAG_RE.sub(" ", text)
    text = _HTML_TAG_RE.sub(" ", text)
    text = _MD_HEADING_RE.sub("", text)
    text = html.unescape(text)
    return _normalize_for_compare(text)


def _parse_html_tables(tables_html: Sequence[str], fallback_markdown: str) -> list[list[list[str]]]:
    """Parse HTML table strings into 2D grids of normalized cell strings."""
    fragments = list(tables_html) if tables_html else extract_html_tables(fallback_markdown)
    parsed: list[list[list[str]]] = []
    for frag in fragments:
        parser = _HTMLTableParser()
        parser.feed(frag)
        parser.close()
        parsed.extend(parser.tables)
    return parsed


def _levenshtein(seq_a: Sequence[str], seq_b: Sequence[str]) -> int:
    """Compute Levenshtein edit distance using O(min(m, n)) memory."""
    if len(seq_a) < len(seq_b):
        seq_a, seq_b = seq_b, seq_a
    if not seq_b:
        return len(seq_a)

    prev_row = list(range(len(seq_b) + 1))
    for i, item_a in enumerate(seq_a, start=1):
        curr_row = [i]
        for j, item_b in enumerate(seq_b, start=1):
            cost = 0 if item_a == item_b else 1
            curr_row.append(
                min(
                    curr_row[j - 1] + 1,
                    prev_row[j] + 1,
                    prev_row[j - 1] + cost,
                )
            )
        prev_row = curr_row
    return prev_row[-1]


def load_manifest() -> dict[str, Any]:
    """Load corpus_manifest.json via importlib.resources with local file fallback."""
    try:
        resource = importlib.resources.files("eval").joinpath("corpus_manifest.json")
        return json.loads(resource.read_text(encoding="utf-8"))
    except (FileNotFoundError, ModuleNotFoundError, OSError):
        fallback = Path(__file__).with_name("corpus_manifest.json")
        return json.loads(fallback.read_text(encoding="utf-8"))


def select_manifest_pages(manifest: dict[str, Any], quick: bool = False) -> list[dict[str, Any]]:
    """Return all corpus pages or 1 representative page per archetype when quick=True."""
    all_pages = list(manifest["pages"])
    if not quick:
        return all_pages

    seen_archetypes: set[str] = set()
    selected: list[dict[str, Any]] = []
    for page_spec in all_pages:
        archetype = str(page_spec["archetype"])
        if archetype not in seen_archetypes:
            seen_archetypes.add(archetype)
            selected.append(page_spec)
    return selected


def _insert_shared_header_footer(
    page: pymupdf.Page,
    page_spec: dict[str, Any],
    shared_header: str,
    shared_footer: str,
) -> None:
    if not page_spec.get("use_shared_header_footer", False):
        return
    if shared_header:
        page.insert_htmlbox(
            (50, 22, 562, 44),
            f'<p style="font-family:sans-serif;font-size:9pt;">{html.escape(shared_header)}</p>',
        )
    if shared_footer:
        page.insert_htmlbox(
            (50, 748, 562, 770),
            f'<p style="font-family:sans-serif;font-size:9pt;">{html.escape(shared_footer)}</p>',
        )


def _compute_col_edges(num_cols: int, x_start: float = 50.0, x_end: float = 560.0) -> list[float]:
    step = (x_end - x_start) / num_cols
    return [x_start + i * step for i in range(num_cols + 1)]


def _render_bordered_table_on_page(
    page: pymupdf.Page,
    cells: list[list[str]],
    top_y: float = 145.0,
    row_height: float = 30.0,
) -> float:
    """Draw a bordered table using draw_line and insert_htmlbox; returns bottom y."""
    num_rows = len(cells)
    num_cols = max(len(r) for r in cells)
    xs = _compute_col_edges(num_cols)
    ys = [top_y + i * row_height for i in range(num_rows + 1)]

    for y in ys:
        page.draw_line((xs[0], y), (xs[-1], y))
    for x in xs:
        page.draw_line((x, ys[0]), (x, ys[-1]))

    for r_idx, row in enumerate(cells):
        for c_idx, val in enumerate(row):
            page.insert_htmlbox(
                (xs[c_idx] + 6, ys[r_idx] + 6, xs[c_idx + 1] - 6, ys[r_idx + 1] - 4),
                f'<p style="font-family:sans-serif;font-size:10pt;">{html.escape(val)}</p>',
            )
    return ys[-1]


def generate_synthetic_pdf(
    manifest: dict[str, Any],
    pages: list[dict[str, Any]],
    out_pdf: Path,
) -> Path:
    """Generate a deterministic multi-page synthetic mixed PDF from manifest page specs."""
    shared_header = str(manifest.get("shared_header", ""))
    shared_footer = str(manifest.get("shared_footer", ""))

    doc = pymupdf.open()
    try:
        for page_spec in pages:
            page = doc.new_page(width=612, height=792)
            archetype = str(page_spec["archetype"])
            layout: dict[str, Any] = dict(page_spec.get("layout", {}))

            _insert_shared_header_footer(page, page_spec, shared_header, shared_footer)

            if archetype == "clean_vn_en_prose":
                heading = html.escape(str(layout["heading"]))
                paragraphs = [
                    f'<p style="font-family:sans-serif;font-size:11pt;line-height:1.4;">'
                    f"{html.escape(str(p))}</p>"
                    for p in layout.get("paragraphs", [])
                ]
                body_html = (
                    f'<h1 style="font-family:sans-serif;font-size:18pt;">{heading}</h1>'
                    + "".join(paragraphs)
                )
                page.insert_htmlbox((50, 75, 562, 680), body_html)

            elif archetype == "two_column_academic":
                left_blocks = list(layout.get("left_blocks", []))
                right_blocks = list(layout.get("right_blocks", []))
                for idx, txt in enumerate(left_blocks):
                    y0 = 75 + idx * 70
                    page.insert_htmlbox(
                        (50, y0, 285, y0 + 68),
                        f'<p style="font-family:sans-serif;font-size:10.5pt;line-height:1.3;">'
                        f"{html.escape(str(txt))}</p>",
                    )
                for idx, txt in enumerate(right_blocks):
                    y0 = 75 + idx * 70
                    page.insert_htmlbox(
                        (325, y0, 560, y0 + 68),
                        f'<p style="font-family:sans-serif;font-size:10.5pt;line-height:1.3;">'
                        f"{html.escape(str(txt))}</p>",
                    )

            elif archetype == "bordered_table":
                intro = html.escape(str(layout.get("intro", "")))
                outro = html.escape(str(layout.get("outro", "")))
                page.insert_htmlbox(
                    (50, 75, 562, 130),
                    f'<p style="font-family:sans-serif;font-size:11pt;">{intro}</p>',
                )
                table_spec = page_spec["expected_tables"][0]
                bottom_y = _render_bordered_table_on_page(page, table_spec["cells"], top_y=145.0)
                page.insert_htmlbox(
                    (50, bottom_y + 25, 562, bottom_y + 95),
                    f'<p style="font-family:sans-serif;font-size:11pt;">{outro}</p>',
                )

            elif archetype == "borderless_table":
                intro = html.escape(str(layout.get("intro", "")))
                outro = html.escape(str(layout.get("outro", "")))
                page.insert_htmlbox(
                    (50, 75, 562, 130),
                    f'<p style="font-family:sans-serif;font-size:11pt;">{intro}</p>',
                )
                table_spec = page_spec["expected_tables"][0]
                cells: list[list[str]] = table_spec["cells"]
                num_cols = max(len(r) for r in cells)
                xs = _compute_col_edges(num_cols, x_start=55.0, x_end=555.0)
                for r_idx, row in enumerate(cells):
                    ry = 155.0 + r_idx * 28.0
                    for c_idx, val in enumerate(row):
                        page.insert_htmlbox(
                            (xs[c_idx], ry, xs[c_idx + 1] - 18.0, ry + 22.0),
                            f'<p style="font-family:sans-serif;font-size:10pt;">'
                            f"{html.escape(val)}</p>",
                        )
                outro_y = 155.0 + len(cells) * 28.0 + 25.0
                page.insert_htmlbox(
                    (50, outro_y, 562, outro_y + 70),
                    f'<p style="font-family:sans-serif;font-size:11pt;">{outro}</p>',
                )

            elif archetype == "scanned_image":
                tmp_doc = pymupdf.open()
                try:
                    tmp_page = tmp_doc.new_page(width=612, height=792)
                    img_text = html.escape(str(layout.get("image_text", "")))
                    tmp_page.insert_htmlbox(
                        (60, 80, 552, 160),
                        f'<p style="font-family:sans-serif;font-size:12pt;">{img_text}</p>',
                    )
                    if "image_table" in layout:
                        _render_bordered_table_on_page(
                            tmp_page, layout["image_table"], top_y=180.0
                        )
                    pix = tmp_page.get_pixmap(dpi=120)
                finally:
                    tmp_doc.close()
                page.insert_image((20, 20, 592, 772), pixmap=pix)

            elif archetype == "garbled_font":
                garbled_text = html.escape(str(layout.get("garbled_text", "")))
                page.insert_htmlbox(
                    (50, 80, 562, 420),
                    f'<p style="font-family:sans-serif;font-size:11pt;">{garbled_text}</p>',
                )

            else:
                raise ValueError(f"Unknown corpus archetype: {archetype!r}")

        doc.save(out_pdf)
    finally:
        doc.close()

    return out_pdf


def _build_ground_truth_mock_ocr(
    pages: list[dict[str, Any]],
    pdf_path: Path,
    config: RouterConfig,
) -> Any:
    """Build deterministic mock_ocr_fn bound to manifest ground truth for scanned/garbled pages."""
    tier1_fallback = Tier1LayoutParser(config)

    def _mock_ocr(page: pymupdf.Page, page_num: int) -> str:
        spec = pages[page_num - 1]
        archetype = str(spec["archetype"])
        if archetype in {"scanned_image", "garbled_font"}:
            layout = spec.get("layout", {})
            expected_tables = spec.get("expected_tables", [])
            if expected_tables and "image_text" in layout:
                parts = [str(layout["image_text"]).strip()]
                for tbl in expected_tables:
                    table_html = _render_html_table(tbl["cells"])
                    if table_html:
                        parts.append(table_html)
                return unicodedata.normalize("NFC", "\n\n".join(parts))
            return unicodedata.normalize("NFC", str(spec["expected_text"]))

        return tier1_fallback.parse_page(pdf_path, page_num, doc=page.parent).markdown

    return _mock_ocr


def _check_page_tables(
    expected_tables: list[dict[str, Any]],
    extracted_tables: list[list[list[str]]],
) -> tuple[bool, int, int]:
    """Verify row/col counts and normalized cell contents for expected tables on a page."""
    if not expected_tables:
        return (len(extracted_tables) == 0), 0, 0

    preserved_count = 0
    remaining = list(extracted_tables)

    for exp in expected_tables:
        exp_rows = int(exp["rows"])
        exp_cols = int(exp["cols"])
        exp_cells = [
            [_normalize_for_compare(str(cell)) for cell in row]
            for row in exp["cells"]
        ]
        matched_idx: int | None = None
        for idx, ext_grid in enumerate(remaining):
            if (
                len(ext_grid) == exp_rows
                and all(len(r) == exp_cols for r in ext_grid)
                and ext_grid == exp_cells
            ):
                matched_idx = idx
                break
        if matched_idx is not None:
            preserved_count += 1
            remaining.pop(matched_idx)

    return (preserved_count == len(expected_tables)), preserved_count, len(expected_tables)


def run_benchmark(quick: bool = False, out_path: Path | None = None) -> dict[str, Any]:
    """Run the offline synthetic benchmark comparing PDFRouterPipeline vs All-Tier-2 baseline."""
    manifest = load_manifest()
    pages = select_manifest_pages(manifest, quick=quick)
    total_pages = len(pages)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_root = Path(tmpdir)
        pdf_path = tmp_root / "synthetic_corpus.pdf"
        generate_synthetic_pdf(manifest, pages, pdf_path)

        config = RouterConfig(
            tier2_backend="mock",
            cache_enabled=False,
            cache_dir=tmp_root / "disabled_cache",
        )
        mock_ocr_fn = _build_ground_truth_mock_ocr(pages, pdf_path, config)
        parsers = {
            Tier.TIER0_NATIVE: Tier0NativeParser(config),
            Tier.TIER1_LAYOUT: Tier1LayoutParser(config),
            Tier.TIER2_HEAVY: Tier2HeavyParser(config, mock_ocr_fn=mock_ocr_fn),
        }
        pipeline = PDFRouterPipeline(config=config, parsers=parsers)

        t0 = time.perf_counter()
        router_out = pipeline.parse_pdf(pdf_path)
        measured_router_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        baseline_out = pipeline.parse_pdf(pdf_path, force_tier=Tier.TIER2_HEAVY)
        measured_baseline_ms = (time.perf_counter() - t1) * 1000.0

    router_total_cost = round(float(router_out.stats.estimated_cost_usd), 6)
    baseline_total_cost = round(float(baseline_out.stats.estimated_cost_usd), 6)
    router_cost_per_100 = (
        round((router_total_cost / total_pages) * 100.0, 4) if total_pages > 0 else 0.0
    )
    baseline_cost_per_100 = (
        round((baseline_total_cost / total_pages) * 100.0, 4) if total_pages > 0 else 0.0
    )
    savings_pct = (
        round(((baseline_total_cost - router_total_cost) / baseline_total_cost) * 100.0, 2)
        if baseline_total_cost > 0
        else 0.0
    )

    total_ms = round(float(router_out.stats.total_elapsed_ms or measured_router_ms), 2)
    baseline_total_ms = round(
        float(baseline_out.stats.total_elapsed_ms or measured_baseline_ms), 2
    )
    pages_per_sec = round(total_pages / (total_ms / 1000.0), 2) if total_ms > 0 else 0.0
    inspect_ms_per_page = (
        round(float(router_out.stats.total_inspect_ms) / total_pages, 4)
        if total_pages > 0
        else 0.0
    )
    parse_ms_per_page = (
        round(float(router_out.stats.total_parse_ms) / total_pages, 4)
        if total_pages > 0
        else 0.0
    )

    tier0_count = int(router_out.stats.tier_counts.get(Tier.TIER0_NATIVE.value, 0))
    tier1_count = int(router_out.stats.tier_counts.get(Tier.TIER1_LAYOUT.value, 0))
    tier2_count = int(router_out.stats.tier_counts.get(Tier.TIER2_HEAVY.value, 0))
    escalated_pages = int(router_out.stats.escalated_pages)

    tier0_pct = round((tier0_count / total_pages) * 100.0, 2) if total_pages > 0 else 0.0
    tier1_pct = round((tier1_count / total_pages) * 100.0, 2) if total_pages > 0 else 0.0
    tier2_pct = round((tier2_count / total_pages) * 100.0, 2) if total_pages > 0 else 0.0
    escalation_pct = (
        round((escalated_pages / total_pages) * 100.0, 2) if total_pages > 0 else 0.0
    )

    false_cheap_count = 0
    total_char_edits = 0
    total_ref_chars = 0
    total_word_edits = 0
    total_ref_words = 0
    total_tables_preserved = 0
    total_expected_tables = 0
    page_entries: list[dict[str, Any]] = []

    for page_res, spec in zip(router_out.pages, pages, strict=True):
        expected_tier = str(spec["expected_min_tier"])
        final_tier = page_res.final_tier.value
        false_cheap = _TIER_RANK[final_tier] < _TIER_RANK[expected_tier]
        if false_cheap:
            false_cheap_count += 1

        ref_text = _normalize_for_compare(str(spec["expected_text"]))
        hyp_text = _markdown_to_plain_text(page_res.markdown)

        char_edits = _levenshtein(ref_text, hyp_text)
        ref_words = ref_text.split()
        hyp_words = hyp_text.split()
        word_edits = _levenshtein(ref_words, hyp_words)

        total_char_edits += char_edits
        total_ref_chars += len(ref_text)
        total_word_edits += word_edits
        total_ref_words += len(ref_words)

        page_cer = (
            round(char_edits / len(ref_text), 6)
            if ref_text
            else (0.0 if not hyp_text else 1.0)
        )
        page_wer = (
            round(word_edits / len(ref_words), 6)
            if ref_words
            else (0.0 if not hyp_words else 1.0)
        )

        extracted_tables = _parse_html_tables(page_res.tables_html, page_res.markdown)
        expected_tables = list(spec.get("expected_tables", []))
        table_ok, preserved_n, expected_n = _check_page_tables(
            expected_tables, extracted_tables
        )
        total_tables_preserved += preserved_n
        total_expected_tables += expected_n

        page_entries.append(
            {
                "page_num": page_res.page_num,
                "page_id": str(spec["page_id"]),
                "archetype": str(spec["archetype"]),
                "expected_min_tier": expected_tier,
                "final_tier": final_tier,
                "escalated": bool(page_res.escalated),
                "false_cheap": false_cheap,
                "cer": page_cer,
                "wer": page_wer,
                "table_preserved": table_ok,
            }
        )

    false_cheap_rate_pct = (
        round((false_cheap_count / total_pages) * 100.0, 2) if total_pages > 0 else 0.0
    )
    corpus_cer = round(total_char_edits / total_ref_chars, 6) if total_ref_chars > 0 else 0.0
    corpus_wer = round(total_word_edits / total_ref_words, 6) if total_ref_words > 0 else 0.0
    table_preservation_pct = (
        round((total_tables_preserved / total_expected_tables) * 100.0, 2)
        if total_expected_tables > 0
        else 100.0
    )

    results: dict[str, Any] = {
        "quick": bool(quick),
        "total_pages": total_pages,
        "cost": {
            "router_cost_per_100": router_cost_per_100,
            "baseline_cost_per_100": baseline_cost_per_100,
            "savings_pct": savings_pct,
            "router_total_cost_usd": router_total_cost,
            "baseline_total_cost_usd": baseline_total_cost,
        },
        "latency": {
            "pages_per_sec": pages_per_sec,
            "inspect_ms_per_page": inspect_ms_per_page,
            "parse_ms_per_page": parse_ms_per_page,
            "total_ms": total_ms,
            "baseline_total_ms": baseline_total_ms,
        },
        "tiers": {
            "tier0_count": tier0_count,
            "tier1_count": tier1_count,
            "tier2_count": tier2_count,
            "tier0_pct": tier0_pct,
            "tier1_pct": tier1_pct,
            "tier2_pct": tier2_pct,
            "escalated_pages": escalated_pages,
            "escalation_pct": escalation_pct,
        },
        "accuracy": {
            "false_cheap_count": false_cheap_count,
            "false_cheap_rate_pct": false_cheap_rate_pct,
        },
        "fidelity": {
            "cer": corpus_cer,
            "wer": corpus_wer,
            "table_row_col_preservation_pct": table_preservation_pct,
        },
        "pages": page_entries,
    }

    if out_path is not None:
        resolved_out = Path(out_path)
        resolved_out.parent.mkdir(parents=True, exist_ok=True)
        resolved_out.write_text(
            json.dumps(results, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    return results


def _print_summary(results: dict[str, Any]) -> None:
    console = Console()
    table = Table(title=f"pdf-cheap-router Benchmark ({results['total_pages']} pages)")
    table.add_column("Metric", style="bold cyan")
    table.add_column("Value", justify="right")

    cost = results["cost"]
    latency = results["latency"]
    tiers = results["tiers"]
    accuracy = results["accuracy"]
    fidelity = results["fidelity"]

    table.add_row("Router Cost / 100 pages", f"${cost['router_cost_per_100']:.4f}")
    table.add_row("All-Tier-2 Baseline / 100 pages", f"${cost['baseline_cost_per_100']:.4f}")
    table.add_row("Cost Savings %", f"{cost['savings_pct']:.2f}%")
    table.add_row("Throughput", f"{latency['pages_per_sec']:.2f} pages/s")
    table.add_row("Inspect Latency / page", f"{latency['inspect_ms_per_page']:.2f} ms")
    table.add_row("Parse Latency / page", f"{latency['parse_ms_per_page']:.2f} ms")
    table.add_row(
        "Tier Distribution (T0 / T1 / T2)",
        f"{tiers['tier0_count']} ({tiers['tier0_pct']:.1f}%) / "
        f"{tiers['tier1_count']} ({tiers['tier1_pct']:.1f}%) / "
        f"{tiers['tier2_count']} ({tiers['tier2_pct']:.1f}%)",
    )
    table.add_row(
        "Escalation Rate",
        f"{tiers['escalated_pages']} ({tiers['escalation_pct']:.2f}%)",
    )
    table.add_row(
        "False-Cheap Rate",
        f"{accuracy['false_cheap_count']} ({accuracy['false_cheap_rate_pct']:.2f}%)",
    )
    table.add_row("Corpus CER / WER", f"{fidelity['cer']:.4f} / {fidelity['wer']:.4f}")
    table.add_row(
        "Table Row/Col Preservation",
        f"{fidelity['table_row_col_preservation_pct']:.2f}%",
    )
    console.print(table)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m eval.run_bench",
        description="Run deterministic offline benchmark for pdf-cheap-router.",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run 6-page quick subset (1 page per archetype instead of 18).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional output path for JSON benchmark results.",
    )
    args = parser.parse_args(argv)
    results = run_benchmark(quick=args.quick, out_path=args.out)
    _print_summary(results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
