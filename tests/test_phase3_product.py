"""Tests for Phase 3 product features: multi-borderless, stitching, budget cap, RAG, HTML."""

from __future__ import annotations

from pathlib import Path

import pymupdf
from typer.testing import CliRunner

from pdf_router.chunker import chunk_document, load_chunks_jsonl, write_chunks_jsonl
from pdf_router.cli import app
from pdf_router.config import RouterConfig
from pdf_router.parsers.tier1_layout import Tier1LayoutParser
from pdf_router.pipeline import PDFRouterPipeline, stitch_cross_page_tables
from pdf_router.report_html import render_html_report
from pdf_router.schemas import DocumentOutput, DocumentStats, PageResult, Tier


def test_multiple_borderless_tables_on_same_page(tmp_path: Path) -> None:
    """Two borderless tables separated by prose on one page are both extracted cleanly."""
    pdf_path = tmp_path / "two_borderless.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)

    cols = [60, 220, 380]
    table1 = [
        ["Item", "Qty", "Price"],
        ["Alpha", "10", "100"],
        ["Beta", "20", "200"],
    ]
    for r_idx, row in enumerate(table1):
        y = 100 + r_idx * 20
        for x, val in zip(cols, row, strict=True):
            page.insert_text((x, y), val, fontsize=10)

    page.insert_text((60, 200), "INTERVENING PROSE PARAGRAPH BETWEEN TABLES.", fontsize=11)

    table2 = [
        ["Region", "Users", "Growth"],
        ["North", "500", "12%"],
        ["South", "800", "18%"],
    ]
    for r_idx, row in enumerate(table2):
        y = 260 + r_idx * 20
        for x, val in zip(cols, row, strict=True):
            page.insert_text((x, y), val, fontsize=10)

    doc.save(pdf_path)
    doc.close()

    parsed = Tier1LayoutParser().parse_page(pdf_path, 1)
    assert len(parsed.tables_html) == 2
    assert "Alpha" in parsed.tables_html[0]
    assert "North" in parsed.tables_html[1]
    assert "INTERVENING PROSE PARAGRAPH" in parsed.markdown
    # Ensure table cell text is not duplicated outside the HTML table
    assert parsed.markdown.count("Alpha") == 1
    assert parsed.markdown.count("North") == 1


def test_cross_page_table_stitching() -> None:
    """Tables split across consecutive pages with equal columns merge and dedupe headers."""
    p1 = PageResult(
        page_num=1,
        initial_tier=Tier.TIER1_LAYOUT,
        final_tier=Tier.TIER1_LAYOUT,
        routing_reason="TABLE_DETECTED",
        markdown=(
            "Intro paragraph.\n\n"
            "<table><thead><tr><th>Code</th><th>Name</th><th>Amount</th></tr></thead>"
            "<tbody><tr><td>A1</td><td>First</td><td>100</td></tr></tbody></table>"
        ),
    )
    p2 = PageResult(
        page_num=2,
        initial_tier=Tier.TIER1_LAYOUT,
        final_tier=Tier.TIER1_LAYOUT,
        routing_reason="TABLE_DETECTED",
        markdown=(
            "<table><thead><tr><th>Code</th><th>Name</th><th>Amount</th></tr></thead>"
            "<tbody><tr><td>A2</td><td>Second</td><td>200</td></tr></tbody></table>\n\n"
            "Closing notes."
        ),
    )

    stitched = stitch_cross_page_tables([p1, p2])
    assert stitched == 1
    assert "<td>A1</td>" in p1.markdown
    assert "<td>A2</td>" in p1.markdown
    assert p1.markdown.count("<th>Code</th>") == 1
    assert "<table" not in p2.markdown
    assert "Closing notes." in p2.markdown


def test_cost_budget_guardrail_caps_tier2_pages(tmp_path: Path) -> None:
    """max_cost_usd caps uncached Tier 2 jobs and downgrades excess pages cleanly."""
    pdf_path = tmp_path / "four_t2.pdf"
    doc = pymupdf.open()
    for i in range(4):
        page = doc.new_page(width=595, height=842)
        page.insert_text((72, 100), f"Fallback content for page {i + 1}.", fontsize=12)
    doc.save(pdf_path)
    doc.close()

    # 4 pages * $0.015 = $0.060; cap at $0.030 -> only 2 pages allowed on Tier 2
    cfg = RouterConfig(
        cache_enabled=False,
        max_cost_usd=0.030,
        cost_per_page_tier2=0.015,
    )
    out = PDFRouterPipeline(config=cfg).parse_pdf(pdf_path, force_tier=Tier.TIER2_HEAVY)
    t2_ok = [p for p in out.pages if p.final_tier == Tier.TIER2_HEAVY and p.status == "ok"]
    downgraded = [p for p in out.pages if p.status == "fallback"]

    assert len(t2_ok) == 2
    assert len(downgraded) == 2
    assert out.stats.budget_downgraded_pages == 2
    assert all("BUDGET_CAP_DOWNGRADED" in (p.error or "") for p in downgraded)


def test_rag_chunker_never_splits_tables_and_roundtrips_jsonl(tmp_path: Path) -> None:
    """RAG chunker preserves section headings, keeps large tables atomic, and writes JSONL."""
    big_rows = "".join(
        f"<tr><td>Row {i}</td><td>Value {i}</td><td>Description {i}</td></tr>"
        for i in range(12)
    )
    big_table = (
        f"<table><thead><tr><th>K</th><th>V</th><th>D</th></tr></thead>"
        f"<tbody>{big_rows}</tbody></table>"
    )
    doc_out = DocumentOutput(
        source_path="report.pdf",
        pdf_sha256="abc123",
        total_pages=2,
        markdown="",
        pages=[
            PageResult(
                page_num=1,
                initial_tier=Tier.TIER0_NATIVE,
                final_tier=Tier.TIER0_NATIVE,
                routing_reason="DEFAULT_FAST_NATIVE",
                markdown="# Section One\n\n" + ("Paragraph prose. " * 25),
            ),
            PageResult(
                page_num=2,
                initial_tier=Tier.TIER1_LAYOUT,
                final_tier=Tier.TIER1_LAYOUT,
                routing_reason="TABLE_DETECTED",
                markdown=f"## Financial Table\n\n{big_table}\n\nAfter table note.",
                tables_html=[big_table],
            ),
        ],
        stats=DocumentStats(
            total_pages=2,
            tier_counts={"tier0_native": 1, "tier1_layout": 1, "tier2_heavy": 0},
        ),
    )

    chunks = chunk_document(doc_out, max_chars=300, overlap_chars=40)
    assert len(chunks) >= 3
    table_chunks = [c for c in chunks if c.has_table]
    assert len(table_chunks) == 1
    assert big_table in table_chunks[0].text
    assert table_chunks[0].text.count("<table") == table_chunks[0].text.count("</table>")
    assert table_chunks[0].section_heading == "Financial Table"

    jsonl_path = write_chunks_jsonl(chunks, tmp_path / "chunks.jsonl")
    reloaded = load_chunks_jsonl(jsonl_path)
    assert len(reloaded) == len(chunks)
    assert reloaded[0].chunk_id == chunks[0].chunk_id


def test_html_visual_report_and_cli_integration(
    mixed_corpus_pdf: Path, tmp_path: Path
) -> None:
    """CLI --chunks, --html-report, --stitch-tables, and --max-cost-usd produce valid outputs."""
    out_md = tmp_path / "out.md"
    out_chunks = tmp_path / "out.jsonl"
    out_html = tmp_path / "debug.html"
    cache_dir = tmp_path / "cache"

    runner = CliRunner()
    res = runner.invoke(
        app,
        [
            "parse",
            str(mixed_corpus_pdf),
            "--out",
            str(out_md),
            "--chunks",
            str(out_chunks),
            "--html-report",
            str(out_html),
            "--max-cost-usd",
            "0.50",
            "--stitch-tables",
            "--cache-dir",
            str(cache_dir),
        ],
    )
    assert res.exit_code == 0, res.output
    assert out_md.is_file()
    assert out_chunks.is_file()
    assert out_html.is_file()

    loaded_chunks = load_chunks_jsonl(out_chunks)
    assert len(loaded_chunks) >= 1

    html_content = out_html.read_text(encoding="utf-8")
    assert "pdf-cheap-router Visual Debug Report" in html_content
    assert "data:image/png;base64," in html_content
    assert "Cost Savings" in html_content

    # Also test render_html_report without thumbnails
    pipeline = PDFRouterPipeline(config=RouterConfig(cache_enabled=False))
    doc_out = pipeline.parse_pdf(mixed_corpus_pdf)
    no_thumb_html = render_html_report(doc_out, include_thumbnails=False)
    assert "data:image/png;base64," not in no_thumb_html
    assert "Page 1" in no_thumb_html
