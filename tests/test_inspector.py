"""Offline unit tests for the fast PyMuPDF page inspector."""

from __future__ import annotations

import statistics
import unicodedata
from pathlib import Path

import pymupdf

from pdf_router.config import RouterConfig
from pdf_router.inspector import (
    compute_garbled_ratio,
    detect_borderless_table_grid,
    inspect_document,
    inspect_page,
)


def test_warm_classification_under_5ms_per_page(tmp_path: Path) -> None:
    """Warm per-page classification must run under 5 ms/page on standard prose pages."""
    pdf_path = tmp_path / "warm_speed.pdf"
    doc = pymupdf.open()
    for idx in range(10):
        page = doc.new_page(width=595, height=842)
        page.insert_htmlbox(
            (50, 60, 545, 220),
            (
                f"<p style='font-size:11.5pt'>Trang {idx + 1}: "
                "Văn bản tiếng Việt sạch chuẩn NFC dùng để kiểm tra tốc độ phân loại dưới 5 ms.</p>"
            ),
        )
    doc.save(pdf_path)
    doc.close()

    cfg = RouterConfig()
    with pymupdf.open(pdf_path) as open_doc:
        # Warmup pass so embedded font tables are loaded in memory
        for idx, page in enumerate(open_doc):
            inspect_page(page, idx + 1, cfg)

        samples_ms: list[float] = []
        for _ in range(3):
            for idx, page in enumerate(open_doc):
                feat = inspect_page(page, idx + 1, cfg)
                samples_ms.append(feat.inspect_ms)

    median_ms = statistics.median(samples_ms)
    assert median_ms < 5.0, f"Expected warm median < 5.0 ms/page, got {median_ms:.3f} ms"


def test_archetype_features_clean_vn(clean_vn_pdf: Path) -> None:
    """Clean Vietnamese/English prose page yields expected feature values and NFC count."""
    features = inspect_document(clean_vn_pdf)
    assert len(features) == 1
    feat = features[0]

    assert feat.page_num == 1
    assert feat.char_count > 200
    assert feat.image_count == 0
    assert feat.image_coverage == 0.0
    assert feat.garbled_ratio == 0.0
    assert feat.line_drawing_count == 0
    assert feat.column_clusters == 1
    assert feat.has_tables_hint is False
    assert feat.borderless_table_hint is False
    assert feat.hidden_ocr_layer_suspected is False

    # Verify extracted text matches NFC character length expectations
    with pymupdf.open(clean_vn_pdf) as doc:
        raw_text = unicodedata.normalize("NFC", doc[0].get_text("text")).strip()
        for token in ("ă", "â", "đ", "ê", "ô", "ơ", "ư", "ĐÃ", "MÃ", "TÂM", "CÂU"):
            assert token in raw_text


def test_archetype_features_two_col(two_col_pdf: Path) -> None:
    """Two-column academic page detects >= 2 column clusters and no false table hint."""
    features = inspect_document(two_col_pdf)
    assert len(features) == 1
    feat = features[0]

    assert feat.page_num == 1
    assert feat.column_clusters == 2
    assert feat.has_tables_hint is False
    assert feat.borderless_table_hint is False
    assert feat.garbled_ratio == 0.0


def test_archetype_features_bordered_table(bordered_table_pdf: Path) -> None:
    """Bordered table page reports >= 8 line drawings and has_tables_hint=True."""
    features = inspect_document(bordered_table_pdf)
    assert len(features) == 1
    feat = features[0]

    assert feat.line_drawing_count >= 8
    assert feat.has_tables_hint is True
    assert feat.borderless_table_hint is False


def test_archetype_features_borderless_table(borderless_table_pdf: Path) -> None:
    """Borderless 4x3 table page triggers borderless_table_hint and has_tables_hint."""
    features = inspect_document(borderless_table_pdf)
    assert len(features) == 1
    feat = features[0]

    assert feat.line_drawing_count == 0
    assert feat.borderless_table_hint is True
    assert feat.has_tables_hint is True

    with pymupdf.open(borderless_table_pdf) as doc:
        words = doc[0].get_text("words")
        detected, bbox, grid = detect_borderless_table_grid(words, RouterConfig())
    assert detected is True
    assert bbox is not None
    assert len(grid) == 4
    assert all(len(row) == 3 for row in grid)
    flat_cells = " ".join(" ".join(row) for row in grid)
    assert "BORDERLESS_PROSE_BEFORE" not in flat_cells
    assert "BORDERLESS_PROSE_AFTER" not in flat_cells


def test_archetype_features_scanned_and_hidden_ocr(
    scanned_pdf: Path, scanned_hidden_ocr_pdf: Path
) -> None:
    """Scanned page and scanned-with-hidden-OCR page are both accurately flagged."""
    cfg = RouterConfig()

    scanned_feats = inspect_document(scanned_pdf, cfg)
    assert len(scanned_feats) == 1
    sf = scanned_feats[0]
    assert sf.image_count >= 1
    assert sf.image_coverage >= 0.90
    assert sf.char_count == 0
    assert sf.hidden_ocr_layer_suspected is False

    hidden_feats = inspect_document(scanned_hidden_ocr_pdf, cfg)
    assert len(hidden_feats) == 1
    hf = hidden_feats[0]
    assert hf.image_count >= 1
    assert hf.image_coverage >= 0.90
    assert hf.char_count > 0
    assert hf.hidden_ocr_layer_suspected is True
    assert hf.garbled_ratio >= cfg.garbled_ratio_threshold


def test_archetype_features_garbled(garbled_pdf: Path) -> None:
    """Garbled PDF triggers high garbled_ratio >= 0.02."""
    features = inspect_document(garbled_pdf)
    assert len(features) == 1
    feat = features[0]
    assert feat.garbled_ratio >= 0.02


def test_vietnamese_uppercase_no_false_positive_and_nfc_nfd() -> None:
    """Uppercase Vietnamese words with Ã/Â and NFC/NFD diacritics must never be flagged."""
    uppercase_vn = "ĐÃ MÃ XÃ BÃO TÂM CÂU ÂM ĂN Ở ĐÂU"
    assert compute_garbled_ratio(uppercase_vn, extended=True) == 0.0
    assert compute_garbled_ratio(uppercase_vn, extended=False) == 0.0

    nfc_text = unicodedata.normalize(
        "NFC", "Tiếng Việt chuẩn Unicode: ă â đ ê ô ơ ư á à ả ã ạ ấ ầ ẩ ẫ ậ"
    )
    nfd_text = unicodedata.normalize("NFD", nfc_text)
    assert compute_garbled_ratio(nfc_text, extended=True) == 0.0
    assert compute_garbled_ratio(nfd_text, extended=True) == 0.0


def test_extended_encoding_error_patterns() -> None:
    """Verify replacement char, cid:, control chars, PUA, and Latin-1/CP1252 mojibake."""
    # Base checks (always active regardless of extended flag)
    assert compute_garbled_ratio("Văn bản lỗi \ufffd ký tự", extended=False) > 0.02
    assert compute_garbled_ratio("Lỗi font cid:123 cid:456", extended=False) > 0.02
    assert compute_garbled_ratio("Control\x00char\x07here", extended=False) > 0.02

    # PUA (\uE000-\uF8FF) only flagged when extended=True
    pua_text = "Broken \ue001\ue002\uf8ff glyphs here"
    assert compute_garbled_ratio(pua_text, extended=False) == 0.0
    assert compute_garbled_ratio(pua_text, extended=True) > 0.02

    # Latin-1 / CP1252 mojibake of Vietnamese UTF-8 only flagged when extended=True
    mojibake = "Tiếng Việt lỗi font".encode().decode("latin-1")
    assert compute_garbled_ratio(mojibake, extended=False) == 0.0
    assert compute_garbled_ratio(mojibake, extended=True) > 0.02


def test_hidden_ocr_white_tiny_and_noisy_variants(tmp_path: Path) -> None:
    """Detect white-on-white, tiny-font (<3pt), and noisy-symbol OCR layers on scanned pages."""
    tmp_doc = pymupdf.open()
    tmp_pg = tmp_doc.new_page(width=595, height=842)
    tmp_pg.insert_htmlbox((60, 60, 500, 180), "<h2>Scanned Content</h2>")
    pix = tmp_pg.get_pixmap(dpi=72)
    tmp_doc.close()

    pdf_path = tmp_path / "hidden_variants.pdf"
    doc = pymupdf.open()

    # Page 1: white-on-white text over full-page image
    p1 = doc.new_page(width=595, height=842)
    p1.insert_image(p1.rect, pixmap=pix)
    p1.insert_text((60, 120), "white hidden ocr layer text", fontsize=12, color=(1, 1, 1))

    # Page 2: tiny (< 3pt) OCR text over full-page image
    p2 = doc.new_page(width=595, height=842)
    p2.insert_image(p2.rect, pixmap=pix)
    p2.insert_text((60, 120), "tiny hidden ocr layer text", fontsize=2.0)

    # Page 3: noisy gibberish symbols over full-page image
    p3 = doc.new_page(width=595, height=842)
    p3.insert_image(p3.rect, pixmap=pix)
    p3.insert_text((60, 120), "@#$%^&*~`|\\ @#$%^&*~`", fontsize=11)

    doc.save(pdf_path)
    doc.close()

    cfg = RouterConfig()
    feats = inspect_document(pdf_path, cfg)
    assert len(feats) == 3
    for feat in feats:
        assert feat.hidden_ocr_layer_suspected is True
        assert feat.garbled_ratio >= cfg.garbled_ratio_threshold

    # Disabling extended encoding check disables hidden OCR suspicion
    disabled_cfg = RouterConfig(enable_extended_encoding_check=False)
    feats_disabled = inspect_document(pdf_path, disabled_cfg)
    assert all(f.hidden_ocr_layer_suspected is False for f in feats_disabled)


def test_borderless_3x3_vs_2col_non_table_and_indented_single_col(tmp_path: Path) -> None:
    """2-column layout must not trigger borderless table; indented prose stays 1 column."""
    pdf_path = tmp_path / "two_col_vs_indent.pdf"
    doc = pymupdf.open()

    # Page 1: 2-column grid with only 2 columns (not >= 3x3 borderless table)
    p1 = doc.new_page(width=595, height=842)
    for row_idx in range(4):
        y = 120.0 + row_idx * 26.0
        p1.insert_htmlbox((50, y, 220, y + 20), f"<p style='font-size:10pt'>Key_{row_idx}</p>")
        p1.insert_htmlbox((300, y, 470, y + 20), f"<p style='font-size:10pt'>Value_{row_idx}</p>")

    # Page 2: single column with slight indent (< 0.20 * page_width)
    p2 = doc.new_page(width=595, height=842)
    p2.insert_htmlbox(
        (50, 100, 320, 160),
        "<p style='font-size:11pt'>Đoạn văn chính thứ nhất nằm sát lề trái của trang.</p>",
    )
    p2.insert_htmlbox(
        (50, 175, 320, 235),
        "<p style='font-size:11pt'>Đoạn văn chính thứ hai cũng nằm sát lề trái của trang.</p>",
    )
    p2.insert_htmlbox(
        (90, 250, 350, 310),
        "<p style='font-size:11pt'>Đoạn trích dẫn thụt lề nhẹ không phải hai cột song song.</p>",
    )
    p2.insert_htmlbox(
        (90, 325, 350, 385),
        "<p style='font-size:11pt'>Đoạn trích dẫn tiếp theo vẫn nằm trong cùng một luồng đọc.</p>",
    )

    doc.save(pdf_path)
    doc.close()

    feats = inspect_document(pdf_path)
    assert feats[0].borderless_table_hint is False
    assert feats[0].has_tables_hint is False
    assert feats[1].column_clusters == 1


def test_borderless_heuristic_toggle(borderless_table_pdf: Path) -> None:
    """Setting enable_borderless_table_heuristic=False disables borderless table detection."""
    cfg = RouterConfig(enable_borderless_table_heuristic=False)
    feats = inspect_document(borderless_table_pdf, cfg)
    assert feats[0].borderless_table_hint is False
    assert feats[0].has_tables_hint is False
