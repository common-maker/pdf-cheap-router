"""Offline unit tests for the post-parse quality gate."""

from __future__ import annotations

from pdf_router.config import RouterConfig
from pdf_router.quality_gate import (
    compute_abnormal_word_ratio,
    evaluate_page_quality,
    has_valid_table_markup,
)
from pdf_router.schemas import PageFeatures, RoutingReason


def _make_features(has_tables_hint: bool = False) -> PageFeatures:
    return PageFeatures(
        page_num=1,
        char_count=300,
        image_count=0,
        image_coverage=0.0,
        garbled_ratio=0.0,
        line_drawing_count=10 if has_tables_hint else 0,
        column_clusters=1,
        has_tables_hint=has_tables_hint,
    )


def test_passing_clean_vietnamese_and_english_prose() -> None:
    """Clean Vietnamese/English prose with valid single-letter words passes Quality Gate."""
    markdown = (
        "# Báo cáo Hệ thống\n\n"
        "Tôi ở đây từ sáng và đã kiểm tra 5 mục quan trọng. "
        "I saw a clean report at https://example.com/very/long/url/path/that/exceeds/thirtytwo/chars."
    )
    res = evaluate_page_quality(markdown, _make_features(has_tables_hint=False), RouterConfig())
    assert res.passed is True
    assert res.reasons == []
    assert res.garbled_ratio == 0.0
    assert res.abnormal_word_ratio == 0.0


def test_garbled_text_escalation() -> None:
    """Post-parse garbled text (>= 0.02) fails with QUALITY_GARBLED_TEXT."""
    markdown = "Nội dung bị lỗi mã hóa font nghiêm trọng cid:101 cid:202 \ufffd\ufffd"
    res = evaluate_page_quality(markdown, _make_features(), RouterConfig())
    assert res.passed is False
    assert RoutingReason.QUALITY_GARBLED_TEXT.value in res.reasons
    assert res.garbled_ratio >= 0.02


def test_abnormal_merged_and_short_words_escalation() -> None:
    """Abnormally merged (>= 32 chars) or isolated single-char fragments fail Quality Gate."""
    cfg = RouterConfig()

    merged_md = (
        "ThisIsAnAbnormallyMergedLongTokenWithoutAnySpaces "
        "AnotherVeryLongMergedWordWithoutProperWhitespaceBreaks "
        "normal word here"
    )
    res_merged = evaluate_page_quality(merged_md, _make_features(), cfg)
    assert res_merged.passed is False
    assert RoutingReason.QUALITY_ABNORMAL_WORDS.value in res_merged.reasons
    assert res_merged.abnormal_word_ratio >= cfg.quality_abnormal_word_ratio_threshold

    fragmented_md = "x y z q w k m n normal text"
    res_frag = evaluate_page_quality(fragmented_md, _make_features(), cfg)
    assert res_frag.passed is False
    assert RoutingReason.QUALITY_ABNORMAL_WORDS.value in res_frag.reasons

    # Short snippet (< 5 tokens) should not falsely escalate on abnormal_word_ratio
    short_md = "x y z"
    res_short = evaluate_page_quality(short_md, _make_features(), cfg)
    assert res_short.passed is True
    assert RoutingReason.QUALITY_ABNORMAL_WORDS.value not in res_short.reasons


def test_url_and_path_not_flagged_as_merged_word() -> None:
    """Long URLs and paths should be excluded from merged-word penalties."""
    md = (
        "Tham khảo tài liệu tại https://docs.example.org/architecture/pdf-cheap-router/v1/spec "
        "hoặc đường dẫn /var/lib/pdf_router/cache/documents/example.json để biết chi tiết."
    )
    ratio = compute_abnormal_word_ratio(md, RouterConfig())
    assert ratio == 0.0


def test_table_hinted_missing_markup_escalates() -> None:
    """has_tables_hint=True without HTML or Markdown table fails with TABLE_EXTRACTION_FAILED."""
    markdown = "Chỉ có văn bản thuần túy không chứa cấu trúc bảng biểu nào."
    res = evaluate_page_quality(markdown, _make_features(has_tables_hint=True), RouterConfig())
    assert res.passed is False
    assert res.has_table_markup is False
    assert res.reasons == [RoutingReason.TABLE_EXTRACTION_FAILED.value]


def test_table_hinted_passing_html_and_markdown_tables() -> None:
    """Both HTML <table> and Markdown pipe tables satisfy has_tables_hint=True."""
    html_md = (
        "Đoạn văn giới thiệu.\n\n"
        "<table><thead><tr><th>Cột 1</th><th>Cột 2</th></tr></thead>"
        "<tbody><tr><td>A</td><td>B</td></tr></tbody></table>"
    )
    assert has_valid_table_markup(html_md) is True
    res_html = evaluate_page_quality(html_md, _make_features(has_tables_hint=True), RouterConfig())
    assert res_html.passed is True
    assert res_html.has_table_markup is True
    assert res_html.reasons == []

    pipe_md = (
        "Bảng kết quả:\n\n"
        "| Hạng mục | Giá trị |\n"
        "| --- | ---: |\n"
        "| Tốc độ | 2.8 ms |"
    )
    assert has_valid_table_markup(pipe_md) is True
    res_pipe = evaluate_page_quality(pipe_md, _make_features(has_tables_hint=True), RouterConfig())
    assert res_pipe.passed is True
    assert res_pipe.has_table_markup is True
    assert res_pipe.reasons == []


def test_table_requirement_toggle_off() -> None:
    """When quality_require_table_when_hinted=False, missing table markup does not fail."""
    cfg = RouterConfig(quality_require_table_when_hinted=False)
    res = evaluate_page_quality(
        "Văn bản không có thẻ bảng.",
        _make_features(has_tables_hint=True),
        cfg,
    )
    assert res.passed is True
    assert res.reasons == []
