"""Tests for Phase 2: handle reuse, parallel Tier 2, fault tolerance, password, batch."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import pdfplumber
import pymupdf
import pytest
from typer.testing import CliRunner

from pdf_router.cli import app
from pdf_router.config import RouterConfig
from pdf_router.parsers.base import BasePageParser, PageParseOutput
from pdf_router.pipeline import PDFRouterPipeline
from pdf_router.schemas import PageFeatures, Tier


class _SlowTier2Parser(BasePageParser):
    tier = Tier.TIER2_HEAVY

    def __init__(self, delay_s: float = 0.15) -> None:
        super().__init__()
        self.delay_s = delay_s
        self._lock = threading.Lock()
        self.active = 0
        self.max_concurrent = 0

    def parse_page(
        self,
        pdf_path: Path,
        page_num: int,
        features: PageFeatures | None = None,
        doc: pymupdf.Document | None = None,
    ) -> PageParseOutput:
        with self._lock:
            self.active += 1
            self.max_concurrent = max(self.max_concurrent, self.active)
        try:
            time.sleep(self.delay_s)
            return PageParseOutput(markdown=f"parallel-t2-page-{page_num}", tables_html=[])
        finally:
            with self._lock:
                self.active -= 1


class _FailingPage2Tier2Parser(BasePageParser):
    tier = Tier.TIER2_HEAVY

    def parse_page(
        self,
        pdf_path: Path,
        page_num: int,
        features: PageFeatures | None = None,
        doc: pymupdf.Document | None = None,
    ) -> PageParseOutput:
        if page_num == 2:
            raise RuntimeError("Simulated Vision API 503 outage")
        return PageParseOutput(markdown=f"ok-t2-page-{page_num}", tables_html=[])


def _make_multi_bordered_table_pdf(pdf_path: Path, num_pages: int = 3) -> Path:
    doc = pymupdf.open()
    for p in range(num_pages):
        page = doc.new_page(width=595, height=842)
        shape = page.new_shape()
        x0, y0, col_w, row_h = 60.0, 100.0, 140.0, 28.0
        for r in range(4):
            y = y0 + r * row_h
            shape.draw_line(pymupdf.Point(x0, y), pymupdf.Point(x0 + 3 * col_w, y))
        for c in range(4):
            x = x0 + c * col_w
            shape.draw_line(pymupdf.Point(x, y0), pymupdf.Point(x, y0 + 3 * row_h))
        shape.finish(color=(0, 0, 0), width=1.0)
        shape.commit()
        for r in range(3):
            for c in range(3):
                page.insert_text(
                    (x0 + c * col_w + 8, y0 + r * row_h + 18),
                    f"P{p + 1}R{r}C{c}",
                    fontsize=10,
                )
    doc.save(pdf_path)
    doc.close()
    return pdf_path


def test_pdfplumber_handle_reused_once_per_document(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Multiple Tier 1 pages in one PDF should open pdfplumber only once per document."""
    pdf_path = _make_multi_bordered_table_pdf(tmp_path / "three_tables.pdf", num_pages=3)
    open_count = 0
    real_open = pdfplumber.open

    def counting_open(*args: object, **kwargs: object):  # type: ignore[no-untyped-def]
        nonlocal open_count
        open_count += 1
        return real_open(*args, **kwargs)

    monkeypatch.setattr(pdfplumber, "open", counting_open)

    cfg = RouterConfig(cache_enabled=False)
    out = PDFRouterPipeline(config=cfg).parse_pdf(pdf_path)
    assert out.total_pages == 3
    assert all(p.final_tier == Tier.TIER1_LAYOUT for p in out.pages)
    assert open_count == 1


def test_tier2_runs_in_parallel_and_preserves_page_order(tmp_path: Path) -> None:
    """Uncached Tier 2 pages execute concurrently while preserving 1..N page order."""
    pdf_path = tmp_path / "four_pages.pdf"
    doc = pymupdf.open()
    for i in range(4):
        page = doc.new_page(width=595, height=842)
        page.insert_text((72, 100), f"Page {i + 1} body content.", fontsize=12)
    doc.save(pdf_path)
    doc.close()

    slow_parser = _SlowTier2Parser(delay_s=0.15)
    cfg = RouterConfig(cache_enabled=False, tier2_max_workers=4)
    pipeline = PDFRouterPipeline(config=cfg, parsers={Tier.TIER2_HEAVY: slow_parser})

    out = pipeline.parse_pdf(pdf_path, force_tier=Tier.TIER2_HEAVY)
    assert slow_parser.max_concurrent >= 2
    assert [p.page_num for p in out.pages] == [1, 2, 3, 4]
    assert [p.markdown for p in out.pages] == [
        "parallel-t2-page-1",
        "parallel-t2-page-2",
        "parallel-t2-page-3",
        "parallel-t2-page-4",
    ]


def test_tier2_error_isolation_and_fail_fast(tmp_path: Path) -> None:
    """Per-page Tier 2 failure falls back cleanly unless fail_fast=True."""
    pdf_path = tmp_path / "two_pages.pdf"
    doc = pymupdf.open()
    for i in range(2):
        page = doc.new_page(width=595, height=842)
        page.insert_text((72, 100), f"Fallback native text page {i + 1}.", fontsize=12)
    doc.save(pdf_path)
    doc.close()

    # Default (fail_fast=False, fallback_on_tier2_error=True): page 2 degrades gracefully
    cfg_safe = RouterConfig(
        cache_enabled=False,
        tier2_max_workers=2,
        fail_fast=False,
        fallback_on_tier2_error=True,
    )
    out = PDFRouterPipeline(
        config=cfg_safe,
        parsers={Tier.TIER2_HEAVY: _FailingPage2Tier2Parser()},
    ).parse_pdf(pdf_path, force_tier=Tier.TIER2_HEAVY)

    assert out.pages[0].status == "ok"
    assert out.pages[0].markdown == "ok-t2-page-1"
    assert out.pages[1].status == "fallback"
    assert out.pages[1].final_tier == Tier.TIER0_NATIVE
    assert "RuntimeError" in (out.pages[1].error or "")
    assert "Fallback native text page 2" in out.pages[1].markdown
    assert out.stats.fallback_pages == 1
    assert out.stats.failed_pages == 0

    # fail_fast=True raises immediately
    cfg_fast = cfg_safe.model_copy(update={"fail_fast": True})
    with pytest.raises(RuntimeError, match="Simulated Vision API 503"):
        PDFRouterPipeline(
            config=cfg_fast,
            parsers={Tier.TIER2_HEAVY: _FailingPage2Tier2Parser()},
        ).parse_pdf(pdf_path, force_tier=Tier.TIER2_HEAVY)


def test_encrypted_pdf_with_password(tmp_path: Path) -> None:
    """Encrypted PDF raises PermissionError without password and succeeds with password."""
    pdf_path = tmp_path / "secret.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_htmlbox(
        (72, 80, 520, 200),
        "<p style='font-size:12pt'>Tài liệu bảo mật nội bộ đã mở khóa thành công.</p>",
    )
    doc.save(
        pdf_path,
        encryption=pymupdf.PDF_ENCRYPT_AES_256,
        user_pw="open-sesame",
        owner_pw="owner-secret",
    )
    doc.close()

    with pytest.raises(PermissionError):
        PDFRouterPipeline(config=RouterConfig(cache_enabled=False)).parse_pdf(pdf_path)

    cfg = RouterConfig(cache_enabled=False, pdf_password="open-sesame")
    pipeline = PDFRouterPipeline(config=cfg)
    decisions, stats = pipeline.inspect_pdf(pdf_path)
    assert stats.total_pages == 1
    assert decisions[0].tier == Tier.TIER0_NATIVE

    out = pipeline.parse_pdf(pdf_path)
    assert "Tài liệu bảo mật" in out.markdown


def test_cli_batch_directory_and_cache_commands(
    clean_vn_pdf: Path, scanned_pdf: Path, tmp_path: Path
) -> None:
    """CLI supports batch directory parsing plus `cache stats` and `cache clear`."""
    in_dir = tmp_path / "input_pdfs"
    in_dir.mkdir()
    (in_dir / "a_clean.pdf").write_bytes(clean_vn_pdf.read_bytes())
    (in_dir / "b_scanned.pdf").write_bytes(scanned_pdf.read_bytes())

    out_dir = tmp_path / "batch_out"
    cache_dir = tmp_path / "cli_cache"
    runner = CliRunner()

    res_parse = runner.invoke(
        app,
        [
            "parse",
            str(in_dir),
            "--out-dir",
            str(out_dir),
            "--cache-dir",
            str(cache_dir),
            "--max-workers",
            "2",
        ],
    )
    assert res_parse.exit_code == 0, res_parse.output
    assert (out_dir / "a_clean.md").is_file()
    assert (out_dir / "a_clean.report.json").is_file()
    assert (out_dir / "b_scanned.md").is_file()
    assert (out_dir / "b_scanned.report.json").is_file()

    res_stats = runner.invoke(
        app, ["cache", "stats", "--cache-dir", str(cache_dir), "--json"]
    )
    assert res_stats.exit_code == 0, res_stats.output
    stats_data = json.loads(res_stats.output)
    assert stats_data["documents"] == 2
    assert stats_data["entries"] >= 2
    assert stats_data["total_bytes"] > 0

    res_clear = runner.invoke(app, ["cache", "clear", "--cache-dir", str(cache_dir)])
    assert res_clear.exit_code == 0, res_clear.output

    res_stats_after = runner.invoke(
        app, ["cache", "stats", "--cache-dir", str(cache_dir), "--json"]
    )
    assert json.loads(res_stats_after.output)["entries"] == 0
