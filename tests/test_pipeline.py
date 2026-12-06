"""Offline end-to-end tests for PDFRouterPipeline, cache, Tier 2 retries, and Typer CLI."""

from __future__ import annotations

import json
import re
import sys
import types
from pathlib import Path
from typing import Any

import pymupdf
import pytest
from typer.testing import CliRunner

from pdf_router.cache import compute_file_sha256, compute_tier_cache_variant
from pdf_router.cli import app
from pdf_router.config import RouterConfig
from pdf_router.parsers.base import BasePageParser, PageParseOutput
from pdf_router.parsers.tier2_heavy import Tier2HeavyParser
from pdf_router.pipeline import PDFRouterPipeline, strip_repeated_headers_footers
from pdf_router.schemas import DocumentOutput, PageFeatures, RoutingReason, Tier


class _SpyParser(BasePageParser):
    """Counting wrapper parser for verifying escalation and disk cache hit behavior."""

    def __init__(
        self,
        tier: Tier,
        fn: Any,
        config: RouterConfig | None = None,
    ) -> None:
        super().__init__(config)
        self.tier = tier
        self._fn = fn
        self.calls: list[int] = []

    def parse_page(
        self,
        pdf_path: Path,
        page_num: int,
        features: PageFeatures | None = None,
        doc: pymupdf.Document | None = None,
    ) -> PageParseOutput:
        self.calls.append(page_num)
        return self._fn(pdf_path, page_num, features, doc)


def test_inspect_pdf_under_1s_and_cost_math(mixed_corpus_pdf: Path, tmp_path: Path) -> None:
    """Dry-run inspect_pdf routes all 6 archetypes in < 1s with exact cost savings math."""
    cfg = RouterConfig(cache_dir=tmp_path / "cache")
    pipeline = PDFRouterPipeline(config=cfg)

    decisions, stats = pipeline.inspect_pdf(mixed_corpus_pdf)

    assert stats.total_elapsed_ms < 1000.0
    assert stats.total_pages == 6
    assert [d.page_num for d in decisions] == [1, 2, 3, 4, 5, 6]

    assert [d.tier for d in decisions] == [
        Tier.TIER0_NATIVE,
        Tier.TIER1_LAYOUT,
        Tier.TIER1_LAYOUT,
        Tier.TIER1_LAYOUT,
        Tier.TIER2_HEAVY,
        Tier.TIER2_HEAVY,
    ]
    assert stats.tier_counts == {
        Tier.TIER0_NATIVE.value: 1,
        Tier.TIER1_LAYOUT.value: 3,
        Tier.TIER2_HEAVY.value: 2,
    }
    expected_cost = round(
        cfg.cost_per_page_tier0 + 3 * cfg.cost_per_page_tier1 + 2 * cfg.cost_per_page_tier2, 6
    )
    expected_baseline = round(6 * cfg.cost_per_page_tier2, 6)
    assert stats.estimated_cost_usd == expected_cost
    assert stats.all_tier2_baseline_cost_usd == expected_baseline
    assert stats.cost_savings_pct > 50.0


def test_parse_pdf_end_to_end_and_schema(mixed_corpus_pdf: Path, tmp_path: Path) -> None:
    """Full parse_pdf emits ordered provenance markers, valid tables, and DocumentOutput JSON."""
    cfg = RouterConfig(cache_dir=tmp_path / "cache")
    pipeline = PDFRouterPipeline(config=cfg)

    doc_out = pipeline.parse_pdf(mixed_corpus_pdf)

    # Validate round-trip Pydantic schema
    validated = DocumentOutput.model_validate_json(doc_out.model_dump_json())
    assert validated.total_pages == 6
    assert validated.pdf_sha256 == compute_file_sha256(mixed_corpus_pdf)
    assert len(validated.pages) == 6
    assert validated.stats.tier_counts == {
        Tier.TIER0_NATIVE.value: 1,
        Tier.TIER1_LAYOUT.value: 3,
        Tier.TIER2_HEAVY.value: 2,
    }

    # Verify strict ascending provenance markers
    markers = re.findall(
        r"<!-- page: (\d+) \| tier: (tier\d_\w+) \| reason: ([A-Z0-9_]+) -->",
        validated.markdown,
    )
    assert [int(m[0]) for m in markers] == [1, 2, 3, 4, 5, 6]
    assert markers[0][1] == Tier.TIER0_NATIVE.value
    assert markers[1][1] == Tier.TIER1_LAYOUT.value
    assert markers[4][1] == Tier.TIER2_HEAVY.value

    # Verify tables on pages 3 and 4, and mock OCR placeholders on pages 5 and 6
    assert len(validated.pages[2].tables_html) == 1
    assert len(validated.pages[3].tables_html) == 1
    assert "[MOCK_OCR page=5" in validated.pages[4].markdown
    assert "[MOCK_OCR page=6" in validated.pages[5].markdown


def test_force_tier_semantics(mixed_corpus_pdf: Path, tmp_path: Path) -> None:
    """force_tier runs inspector for features, sets FORCED_TIER, and bypasses Quality Gate."""
    cfg = RouterConfig(cache_dir=tmp_path / "cache")
    pipeline = PDFRouterPipeline(config=cfg)

    forced_t0 = pipeline.parse_pdf(mixed_corpus_pdf, force_tier=Tier.TIER0_NATIVE)
    assert forced_t0.total_pages == 6
    assert forced_t0.stats.escalated_pages == 0
    for page in forced_t0.pages:
        assert page.initial_tier == Tier.TIER0_NATIVE
        assert page.final_tier == Tier.TIER0_NATIVE
        assert page.routing_reason == RoutingReason.FORCED_TIER.value
        assert page.escalated is False
        assert page.escalation_reason is None
        assert page.quality is None
        assert page.features is not None
        assert page.inspect_ms >= 0.0

    forced_t2 = pipeline.parse_pdf(mixed_corpus_pdf, force_tier=Tier.TIER2_HEAVY)
    assert forced_t2.stats.tier_counts[Tier.TIER2_HEAVY.value] == 6
    assert forced_t2.stats.cost_savings_pct == 0.0


def test_quality_gate_escalation_to_tier2(
    bordered_table_pdf: Path, clean_vn_pdf: Path, tmp_path: Path
) -> None:
    """Failing Tier 0/1 parser outputs escalate to Tier 2 and charge both tiers."""
    # 1. Missing table when has_tables_hint=True -> TABLE_EXTRACTION_FAILED
    t1_bad = _SpyParser(
        Tier.TIER1_LAYOUT,
        lambda *_args: PageParseOutput(markdown="Văn bản thiếu bảng biểu.", tables_html=[]),
    )
    t2_good = _SpyParser(
        Tier.TIER2_HEAVY,
        lambda *_args: PageParseOutput(
            markdown="<table><thead><tr><th>A</th></tr></thead><tbody><tr><td>1</td></tr></tbody></table>",
            tables_html=[
                "<table><thead><tr><th>A</th></tr></thead><tbody><tr><td>1</td></tr></tbody></table>"
            ],
        ),
    )
    cfg = RouterConfig(cache_dir=tmp_path / "cache_tbl")
    pipe_tbl = PDFRouterPipeline(
        config=cfg,
        parsers={Tier.TIER1_LAYOUT: t1_bad, Tier.TIER2_HEAVY: t2_good},
    )
    res_tbl = pipe_tbl.parse_pdf(bordered_table_pdf)
    p_tbl = res_tbl.pages[0]
    assert p_tbl.initial_tier == Tier.TIER1_LAYOUT
    assert p_tbl.final_tier == Tier.TIER2_HEAVY
    assert p_tbl.escalated is True
    assert p_tbl.escalation_reason == RoutingReason.TABLE_EXTRACTION_FAILED.value
    assert t1_bad.calls == [1]
    assert t2_good.calls == [1]
    assert p_tbl.cost_usd == round(cfg.cost_per_page_tier1 + cfg.cost_per_page_tier2, 6)

    # 2. Garbled output from Tier 0 -> QUALITY_GARBLED_TEXT
    t0_bad = _SpyParser(
        Tier.TIER0_NATIVE,
        lambda *_args: PageParseOutput(markdown="Lỗi mã hóa cid:101 cid:202 \ufffd\ufffd"),
    )
    t2_clean = _SpyParser(
        Tier.TIER2_HEAVY,
        lambda *_args: PageParseOutput(markdown="Văn bản tiếng Việt sạch đã phục hồi."),
    )
    cfg2 = RouterConfig(cache_dir=tmp_path / "cache_garbled")
    pipe_garbled = PDFRouterPipeline(
        config=cfg2,
        parsers={Tier.TIER0_NATIVE: t0_bad, Tier.TIER2_HEAVY: t2_clean},
    )
    res_garbled = pipe_garbled.parse_pdf(clean_vn_pdf)
    p_garbled = res_garbled.pages[0]
    assert p_garbled.initial_tier == Tier.TIER0_NATIVE
    assert p_garbled.final_tier == Tier.TIER2_HEAVY
    assert p_garbled.escalated is True
    assert p_garbled.escalation_reason == RoutingReason.QUALITY_GARBLED_TEXT.value
    assert t0_bad.calls == [1]
    assert t2_clean.calls == [1]
    assert p_garbled.cost_usd == round(cfg2.cost_per_page_tier0 + cfg2.cost_per_page_tier2, 6)


def test_disk_cache_hit_avoids_reinvoking_tier2(scanned_pdf: Path, tmp_path: Path) -> None:
    """Disk cache keyed by (pdf_sha256, page_num, tier) avoids re-invoking Tier 2."""
    cache_dir = tmp_path / "disk_cache"
    cfg = RouterConfig(cache_dir=cache_dir, cache_enabled=True)
    spy_t2 = _SpyParser(
        Tier.TIER2_HEAVY,
        lambda *_args: PageParseOutput(markdown="[MOCK_OCR page=1 cached_payload]"),
        config=cfg,
    )
    pipeline = PDFRouterPipeline(config=cfg, parsers={Tier.TIER2_HEAVY: spy_t2})

    first = pipeline.parse_pdf(scanned_pdf)
    assert len(spy_t2.calls) == 1
    assert first.pages[0].cache_hit is False
    assert first.stats.cache_hits == 0
    assert first.pages[0].cost_usd == cfg.cost_per_page_tier2

    sha = compute_file_sha256(scanned_pdf)
    variant = compute_tier_cache_variant(Tier.TIER2_HEAVY, cfg)
    expected_cache_file = cache_dir / sha / f"page_0001_tier2_heavy_{variant}.json"
    assert expected_cache_file.is_file()

    # Second run must hit cache and not invoke Tier 2 parser again
    second = pipeline.parse_pdf(scanned_pdf)
    assert len(spy_t2.calls) == 1
    assert second.pages[0].cache_hit is True
    assert second.stats.cache_hits == 1
    assert second.pages[0].cost_usd == 0.0
    assert second.stats.estimated_cost_usd == 0.0
    assert second.stats.cost_savings_pct == 100.0
    assert "cached_payload" in second.pages[0].markdown

    # With cache_enabled=False, Tier 2 must be invoked again
    uncached_cfg = RouterConfig(cache_dir=cache_dir, cache_enabled=False)
    uncached_pipe = PDFRouterPipeline(
        config=uncached_cfg, parsers={Tier.TIER2_HEAVY: spy_t2}
    )
    third = uncached_pipe.parse_pdf(scanned_pdf)
    assert len(spy_t2.calls) == 2
    assert third.pages[0].cache_hit is False


def test_repeated_header_footer_stripping(
    repeated_header_footer_pdf: Path, tmp_path: Path
) -> None:
    """Headers/footers on >= 50% of pages are stripped; < 50% are kept; cached pages still strip."""
    cfg = RouterConfig(cache_dir=tmp_path / "hf_cache")
    pipeline = PDFRouterPipeline(config=cfg)

    first = pipeline.parse_pdf(repeated_header_footer_pdf)
    assert first.stats.headers_stripped_count == 3
    assert first.stats.footers_stripped_count == 3

    for idx in range(3):
        assert "BÁO CÁO KỸ THUẬT NỘI BỘ" not in first.pages[idx].markdown
        assert "Tài liệu lưu hành nội bộ" not in first.pages[idx].markdown
        assert f"trang số {idx + 1}" in first.pages[idx].markdown

    # Page 4 unique header/footer (25% < 50%) must be kept
    assert "PHỤ LỤC RIÊNG TRANG CUỐI" in first.pages[3].markdown
    assert "Ghi chú cuối tài liệu" in first.pages[3].markdown
    assert "BÁO CÁO KỸ THUẬT NỘI BỘ" not in first.markdown

    # Cached second run still performs post-cache cross-page header/footer stripping
    second = pipeline.parse_pdf(repeated_header_footer_pdf)
    assert second.stats.cache_hits == 4
    assert second.stats.headers_stripped_count == 3
    assert second.stats.footers_stripped_count == 3
    assert "BÁO CÁO KỸ THUẬT NỘI BỘ" not in second.markdown


def test_strip_repeated_headers_footers_single_line_edge_case() -> None:
    """Single-line pages must never be matched, stripped, or double-counted as footers."""
    cfg = RouterConfig()

    # Case 1: Single-line page matches repeated header -> stripped once as header, 0 as footer
    stripped, h_cnt, f_cnt = strip_repeated_headers_footers(
        [
            "SHARED_TOP",
            "SHARED_TOP\nNội dung trang 2",
            "SHARED_TOP\nNội dung trang 3",
        ],
        cfg,
    )
    assert h_cnt == 3
    assert f_cnt == 0
    assert stripped[0] == ""
    assert stripped[1] == "Nội dung trang 2"

    # Case 2: Single-line page matches repeated footer -> not counted or stripped as footer
    stripped2, h_cnt2, f_cnt2 = strip_repeated_headers_footers(
        [
            "SHARED_BOTTOM",
            "Đoạn 2\nSHARED_BOTTOM",
            "Đoạn 3\nSHARED_BOTTOM",
        ],
        cfg,
    )
    assert h_cnt2 == 0
    assert f_cnt2 == 2
    assert stripped2[0] == "SHARED_BOTTOM"
    assert stripped2[1] == "Đoạn 2"
    assert stripped2[2] == "Đoạn 3"


def test_table_bbox_masking_and_two_column_reading_order(
    bordered_table_pdf: Path,
    borderless_table_pdf: Path,
    two_col_pdf: Path,
    tmp_path: Path,
) -> None:
    """Table cells are not duplicated outside <table>; 2-col order is left-then-right."""
    pipeline = PDFRouterPipeline(config=RouterConfig(cache_dir=tmp_path / "layout_cache"))

    for pdf_path, before_tok, after_tok, cell_tok in (
        (bordered_table_pdf, "BORDERED_PROSE_BEFORE", "BORDERED_PROSE_AFTER", "SRV-901"),
        (borderless_table_pdf, "BORDERLESS_PROSE_BEFORE", "BORDERLESS_PROSE_AFTER", "84.5"),
    ):
        out = pipeline.parse_pdf(pdf_path)
        page_md = out.pages[0].markdown
        assert before_tok in page_md
        assert after_tok in page_md
        assert len(out.pages[0].tables_html) == 1
        assert cell_tok in out.pages[0].tables_html[0]

        # Remove <table>...</table> and confirm table cell text is never duplicated in prose
        prose_only = re.sub(r"<table\b[^>]*>.*?</table>", "", page_md, flags=re.DOTALL)
        assert cell_tok not in prose_only

    two_col_out = pipeline.parse_pdf(two_col_pdf)
    md = two_col_out.pages[0].markdown
    pos_l1 = md.index("LEFT_COL_P1")
    pos_l2 = md.index("LEFT_COL_P2")
    pos_r1 = md.index("RIGHT_COL_P1")
    pos_r2 = md.index("RIGHT_COL_P2")
    assert pos_l1 < pos_l2 < pos_r1 < pos_r2


def test_tier2_retry_on_429_and_no_retry_on_401(
    scanned_pdf: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Tier 2 retries transient 429 errors up to max_retries and never retries 401 auth errors."""

    class _FakeRateLimitError(Exception):
        def __init__(self, message: str = "429 Too Many Requests", status_code: int = 429) -> None:
            super().__init__(message)
            self.status_code = status_code

    class _FakeAuthError(Exception):
        def __init__(self, message: str = "401 Unauthorized", status_code: int = 401) -> None:
            super().__init__(message)
            self.status_code = status_code

    class _FakePart:
        @staticmethod
        def from_bytes(data: bytes, mime_type: str) -> dict[str, object]:
            return {"data": data, "mime_type": mime_type}

    attempts = {"count": 0}
    mode = {"fail_kind": "429"}

    class _FakeModels:
        def generate_content(self, model: str, contents: list[object]) -> object:
            attempts["count"] += 1
            if mode["fail_kind"] == "429" and attempts["count"] < 3:
                raise _FakeRateLimitError()
            if mode["fail_kind"] == "401":
                raise _FakeAuthError()
            return types.SimpleNamespace(text="# Kết quả OCR tiếng Việt sạch")

    class _FakeClient:
        def __init__(self) -> None:
            self.models = _FakeModels()

    fake_genai = types.ModuleType("google.genai")
    fake_genai.Client = _FakeClient  # type: ignore[attr-defined]
    fake_types = types.ModuleType("google.genai.types")
    fake_types.Part = _FakePart  # type: ignore[attr-defined]
    fake_genai.types = fake_types  # type: ignore[attr-defined]

    fake_google = types.ModuleType("google")
    fake_google.genai = fake_genai  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "google", fake_google)
    monkeypatch.setitem(sys.modules, "google.genai", fake_genai)
    monkeypatch.setitem(sys.modules, "google.genai.types", fake_types)

    cfg = RouterConfig(
        tier2_backend="vision_llm",
        tier2_provider="gemini",
        tier2_max_retries=3,
        tier2_retry_min_wait=0.001,
        tier2_retry_max_wait=0.01,
    )
    parser = Tier2HeavyParser(config=cfg)

    # Transient 429 fails twice, succeeds on 3rd attempt
    attempts["count"] = 0
    mode["fail_kind"] = "429"
    out = parser.parse_page(scanned_pdf, 1)
    assert attempts["count"] == 3
    assert "Kết quả OCR tiếng Việt sạch" in out.markdown

    # Auth 401 fails immediately without retrying
    attempts["count"] = 0
    mode["fail_kind"] = "401"
    with pytest.raises(_FakeAuthError):
        parser.parse_page(scanned_pdf, 1)
    assert attempts["count"] == 1


def test_cli_inspect_parse_and_bench_quick(mixed_corpus_pdf: Path, tmp_path: Path) -> None:
    """Typer CliRunner tests for inspect, parse, and bench --quick."""
    runner = CliRunner()

    # 1. pdf-router inspect (table) and --json
    res_inspect = runner.invoke(app, ["inspect", str(mixed_corpus_pdf)])
    assert res_inspect.exit_code == 0, res_inspect.output
    assert "Dry-Run Routing Plan" in res_inspect.output
    assert "Savings %" in res_inspect.output

    res_inspect_json = runner.invoke(app, ["inspect", str(mixed_corpus_pdf), "--json"])
    assert res_inspect_json.exit_code == 0, res_inspect_json.output
    inspect_payload = json.loads(res_inspect_json.output)
    assert len(inspect_payload["decisions"]) == 6
    assert inspect_payload["stats"]["total_pages"] == 6

    # 2. pdf-router parse
    out_md = tmp_path / "out.md"
    report_json = tmp_path / "report.json"
    res_parse = runner.invoke(
        app,
        [
            "parse",
            str(mixed_corpus_pdf),
            "--out",
            str(out_md),
            "--report",
            str(report_json),
            "--tier2",
            "mock",
            "--no-cache",
        ],
    )
    assert res_parse.exit_code == 0, res_parse.output
    assert out_md.is_file()
    assert report_json.is_file()
    md_text = out_md.read_text(encoding="utf-8")
    assert "<!-- page: 1 | tier: tier0_native" in md_text
    assert "<!-- page: 6 | tier: tier2_heavy" in md_text
    parsed_report = DocumentOutput.model_validate_json(report_json.read_text(encoding="utf-8"))
    assert parsed_report.total_pages == 6

    # 3. pdf-router bench --quick --out bench.json
    bench_json = tmp_path / "bench.json"
    res_bench = runner.invoke(app, ["bench", "--quick", "--out", str(bench_json)])
    assert res_bench.exit_code == 0, res_bench.output
    assert bench_json.is_file()
    bench_payload = json.loads(bench_json.read_text(encoding="utf-8"))
    assert bench_payload["quick"] is True
    assert bench_payload["total_pages"] == 6
    for key in ("cost", "latency", "tiers", "accuracy", "fidelity", "pages"):
        assert key in bench_payload
