"""Unit and integration tests for Quick Wins (Phase 1 improvements)."""

from __future__ import annotations

from pathlib import Path

import pymupdf
from typer.testing import CliRunner

from pdf_router.cache import compute_tier_cache_variant
from pdf_router.cli import app
from pdf_router.config import RouterConfig
from pdf_router.inspector import inspect_document
from pdf_router.parsers.base import BasePageParser, PageParseOutput
from pdf_router.pipeline import PDFRouterPipeline, strip_repeated_headers_footers
from pdf_router.schemas import PageFeatures, Tier


class _TaggedTier2Parser(BasePageParser):
    tier = Tier.TIER2_HEAVY

    def __init__(self, tag: str) -> None:
        super().__init__()
        self.tag = tag
        self.calls = 0

    def parse_page(
        self,
        pdf_path: Path,
        page_num: int,
        features: PageFeatures | None = None,
        doc: pymupdf.Document | None = None,
    ) -> PageParseOutput:
        self.calls += 1
        return PageParseOutput(markdown=f"parsed-by-{self.tag}-p{page_num}", tables_html=[])


def test_cache_variant_isolates_backends_models_and_dpi(
    scanned_pdf: Path, tmp_path: Path
) -> None:
    """Switching Tier 2 backend/provider/model/dpi must not collide on disk cache."""
    cache_dir = tmp_path / "cache"

    cfg_mock = RouterConfig(tier2_backend="mock", cache_dir=cache_dir)
    cfg_gemini = RouterConfig(
        tier2_backend="vision_llm",
        tier2_provider="gemini",
        tier2_model="gemini-2.5-flash",
        tier2_dpi=150,
        cache_dir=cache_dir,
    )
    cfg_openai = RouterConfig(
        tier2_backend="vision_llm",
        tier2_provider="openai",
        tier2_model="gpt-4o-mini",
        tier2_dpi=150,
        cache_dir=cache_dir,
    )
    cfg_high_dpi = cfg_gemini.model_copy(update={"tier2_dpi": 200})

    variants = {
        compute_tier_cache_variant(Tier.TIER2_HEAVY, cfg_mock),
        compute_tier_cache_variant(Tier.TIER2_HEAVY, cfg_gemini),
        compute_tier_cache_variant(Tier.TIER2_HEAVY, cfg_openai),
        compute_tier_cache_variant(Tier.TIER2_HEAVY, cfg_high_dpi),
    }
    assert len(variants) == 4

    p_mock = _TaggedTier2Parser("mock")
    out1 = PDFRouterPipeline(config=cfg_mock, parsers={Tier.TIER2_HEAVY: p_mock}).parse_pdf(
        scanned_pdf
    )
    assert out1.pages[0].markdown == "parsed-by-mock-p1"
    assert p_mock.calls == 1

    # Different backend/provider must miss the mock cache entry and invoke its own parser
    p_gemini = _TaggedTier2Parser("gemini")
    out2 = PDFRouterPipeline(config=cfg_gemini, parsers={Tier.TIER2_HEAVY: p_gemini}).parse_pdf(
        scanned_pdf
    )
    assert out2.pages[0].markdown == "parsed-by-gemini-p1"
    assert out2.pages[0].cache_hit is False
    assert p_gemini.calls == 1

    # Re-running with the same gemini config hits cache without invoking parser again
    out3 = PDFRouterPipeline(config=cfg_gemini, parsers={Tier.TIER2_HEAVY: p_gemini}).parse_pdf(
        scanned_pdf
    )
    assert out3.pages[0].markdown == "parsed-by-gemini-p1"
    assert out3.pages[0].cache_hit is True
    assert p_gemini.calls == 1


def test_vector_curves_and_circles_do_not_trigger_table_hint(tmp_path: Path) -> None:
    """Charts, circles, and diagonal lines should not inflate line_drawing_count >= 8."""
    pdf_path = tmp_path / "vector_chart.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((72, 80), "Báo cáo tăng trưởng kèm biểu đồ vector minh họa.", fontsize=12)

    shape = page.new_shape()
    # Draw circles (Bezier curves) and diagonal lines — none are axis-aligned table lines
    for i in range(6):
        shape.draw_circle(pymupdf.Point(150 + i * 40, 250), 18)
        shape.draw_line(
            pymupdf.Point(100 + i * 30, 320),
            pymupdf.Point(140 + i * 30, 380),
        )
    shape.finish(color=(0.2, 0.4, 0.8), width=1.5)
    shape.commit()

    doc.save(pdf_path)
    doc.close()

    features = inspect_document(pdf_path)
    assert len(features) == 1
    assert features[0].line_drawing_count == 0
    assert features[0].has_tables_hint is False


def test_strip_dynamic_numbered_headers_and_footers() -> None:
    """Repeated headers/footers with dynamic page numbers are stripped; headings stay."""
    pages_md = [
        "Báo cáo Quý 1 - Page 1 of 4\nChương 1: Tổng quan.\nTrang 1 / 4",
        "Báo cáo Quý 1 - Page 2 of 4\nChương 2: Phương pháp.\nTrang 2 / 4",
        "Báo cáo Quý 1 - Page 3 of 4\nChương 3: Kết quả.\nTrang 3 / 4",
        "Báo cáo Quý 1 - Page 4 of 4\nChương 4: Kết luận.\nTrang 4 / 4",
    ]
    cleaned, h_count, f_count = strip_repeated_headers_footers(pages_md)
    assert h_count == 4
    assert f_count == 4
    for idx, md in enumerate(cleaned, start=1):
        assert f"Trang {idx} / 4" not in md
        assert f"Page {idx} of 4" not in md
        assert f"Chương {idx}:" in md


def test_config_from_toml_and_cli_flags(clean_vn_pdf: Path, tmp_path: Path) -> None:
    """RouterConfig.from_file loads TOML and CLI accepts --config, --cache-dir, --provider."""
    cfg_file = tmp_path / "router.toml"
    cfg_file.write_text(
        '[pdf_router]\ntier2_backend = "mock"\ntier2_provider = "openai"\ntier2_dpi = 200\n',
        encoding="utf-8",
    )
    loaded = RouterConfig.from_file(cfg_file, overrides={"tier2_model": "gpt-4o-mini"})
    assert loaded.tier2_provider == "openai"
    assert loaded.tier2_dpi == 200
    assert loaded.tier2_model == "gpt-4o-mini"

    runner = CliRunner()
    out_md = tmp_path / "out.md"
    cache_dir = tmp_path / "custom_cache"
    result = runner.invoke(
        app,
        [
            "parse",
            str(clean_vn_pdf),
            "--out",
            str(out_md),
            "--config",
            str(cfg_file),
            "--provider",
            "openai",
            "--model",
            "gpt-4o-mini",
            "--dpi",
            "180",
            "--cache-dir",
            str(cache_dir),
        ],
    )
    assert result.exit_code == 0, result.output
    assert out_md.is_file()
    assert cache_dir.exists()
