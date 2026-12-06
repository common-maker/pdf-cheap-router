"""Deterministic synthetic PDF fixtures for offline pdf-cheap-router tests."""

from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest

_A4_WIDTH = 595.0
_A4_HEIGHT = 842.0


def _add_clean_vn_page(doc: pymupdf.Document) -> None:
    """Append a clean single-column Vietnamese/English prose page."""
    page = doc.new_page(width=_A4_WIDTH, height=_A4_HEIGHT)
    page.insert_htmlbox(
        (50, 55, 545, 110),
        "<h1 style='font-size:18pt'>Báo cáo Hệ thống Định tuyến Tài liệu Đa tầng</h1>",
    )
    page.insert_htmlbox(
        (50, 120, 545, 290),
        (
            "<p style='font-size:11.5pt'>"
            "Đây là tài liệu thử nghiệm chuẩn tiếng Việt với đầy đủ dấu thanh và nguyên âm "
            "đặc biệt: ă, â, đ, ê, ô, ơ, ư cùng các từ viết hoa như ĐÃ, MÃ, XÃ, BÃO, TÂM, CÂU. "
            "Hệ thống xử lý văn bản số hóa sạch với tốc độ phân loại dưới năm mili giây mỗi trang."
            "</p>"
        ),
    )
    page.insert_htmlbox(
        (50, 305, 545, 440),
        (
            "<p style='font-size:11.5pt'>"
            "This bilingual paragraph verifies clean UTF-8 NFC preservation for RAG ingestion "
            "pipelines without triggering false positives on uppercase Vietnamese diacritics."
            "</p>"
        ),
    )


def _add_two_col_page(doc: pymupdf.Document) -> None:
    """Append a two-column academic page with wide header and two vertically aligned columns."""
    page = doc.new_page(width=_A4_WIDTH, height=_A4_HEIGHT)
    page.insert_htmlbox(
        (50, 45, 545, 95),
        "<h1 style='font-size:16pt'>Kiến trúc Định tuyến PDF Chi phí Thấp cho RAG</h1>",
    )
    # Left column blocks spaced with realistic paragraph spacing (~14 pt)
    page.insert_htmlbox(
        (50, 110, 275, 185),
        (
            "<p style='font-size:10.5pt'>"
            "LEFT_COL_P1: Phân tích cấu trúc hai cột trong tài liệu học thuật giúp bảo toàn "
            "thứ tự đọc tự nhiên từ trên xuống dưới ở cột bên trái trước khi chuyển sang phải."
            "</p>"
        ),
    )
    page.insert_htmlbox(
        (50, 185, 275, 265),
        (
            "<p style='font-size:10.5pt'>"
            "LEFT_COL_P2: Phương pháp phân cụm tọa độ x0 phát hiện chính xác bố cục hai cột "
            "nhờ khoảng cách ngang tối thiểu hai mươi phần trăm chiều rộng trang."
            "</p>"
        ),
    )
    # Right column blocks overlapping vertically with left column
    page.insert_htmlbox(
        (315, 110, 545, 185),
        (
            "<p style='font-size:10.5pt'>"
            "RIGHT_COL_P1: Sau khi hoàn tất cột trái, bộ phân tích tầng một tiếp tục trích xuất "
            "nội dung cột phải để tránh trộn lẫn dòng văn bản giữa hai cột song song."
            "</p>"
        ),
    )
    page.insert_htmlbox(
        (315, 185, 545, 265),
        (
            "<p style='font-size:10.5pt'>"
            "RIGHT_COL_P2: Kết quả đầu ra duy trì chuẩn Unicode NFC cho cả tiếng Việt và tiếng Anh "
            "mà không cần gọi mô hình thị giác đắt tiền."
            "</p>"
        ),
    )


def _add_bordered_table_page(doc: pymupdf.Document) -> None:
    """Append a page containing surrounding prose and a line-drawn bordered table."""
    page = doc.new_page(width=_A4_WIDTH, height=_A4_HEIGHT)
    page.insert_htmlbox(
        (50, 55, 545, 100),
        (
            "<p style='font-size:11.5pt'>"
            "BORDERED_PROSE_BEFORE: Bảng thống kê thiết bị hạ tầng mạng."
            "</p>"
        ),
    )

    xs = [50.0, 210.0, 360.0, 540.0]
    ys = [125.0, 160.0, 195.0, 230.0, 265.0]
    for y in ys:
        page.draw_line((xs[0], y), (xs[-1], y))
    for x in xs:
        page.draw_line((x, ys[0]), (x, ys[-1]))

    rows = [
        ["Thiết bị", "Mã hiệu", "Trạng thái"],
        ["Máy chủ Alpha", "SRV-901", "Hoạt động"],
        ["Bộ định tuyến Beta", "RTR-402", "Dự phòng"],
        ["Cảm biến Gamma", "SNS-773", "Ổn định"],
    ]
    for r_idx, row in enumerate(rows):
        for c_idx, cell in enumerate(row):
            page.insert_htmlbox(
                (xs[c_idx] + 6, ys[r_idx] + 6, xs[c_idx + 1] - 6, ys[r_idx + 1] - 4),
                f"<p style='font-size:10pt'>{cell}</p>",
            )

    page.insert_htmlbox(
        (50, 295, 545, 345),
        "<p style='font-size:11.5pt'>BORDERED_PROSE_AFTER: Toàn bộ số liệu đã được kiểm định.</p>",
    )


def _add_borderless_table_page(doc: pymupdf.Document) -> None:
    """Append a page containing surrounding prose and a 4x3 borderless grid table."""
    page = doc.new_page(width=_A4_WIDTH, height=_A4_HEIGHT)
    page.insert_htmlbox(
        (50, 55, 545, 100),
        "<p style='font-size:11.5pt'>BORDERLESS_PROSE_BEFORE: Danh mục chỉ tiêu hiệu năng.</p>",
    )

    col_xs = [50.0, 225.0, 395.0]
    rows = [
        ["Chỉ tiêu", "Giá trị", "Đơn vị"],
        ["Độ trễ phân loại", "2.8", "ms/trang"],
        ["Tỷ lệ tiết kiệm", "84.5", "phần trăm"],
        ["Độ chính xác bảng", "99.1", "phần trăm"],
    ]
    for r_idx, row in enumerate(rows):
        y = 135.0 + r_idx * 26.0
        for c_idx, cell in enumerate(row):
            page.insert_htmlbox(
                (col_xs[c_idx], y, col_xs[c_idx] + 145.0, y + 20.0),
                f"<p style='font-size:10pt'>{cell}</p>",
            )

    page.insert_htmlbox(
        (50, 275, 545, 325),
        "<p style='font-size:11.5pt'>BORDERLESS_PROSE_AFTER: Dữ liệu đo đạc ngoại tuyến.</p>",
    )


def _make_full_page_pixmap(label: str) -> pymupdf.Pixmap:
    """Rasterize a temporary page into a Pixmap so scanned fixtures are 100% deterministic."""
    tmp_doc = pymupdf.open()
    try:
        tmp_page = tmp_doc.new_page(width=_A4_WIDTH, height=_A4_HEIGHT)
        tmp_page.insert_htmlbox(
            (60, 120, 535, 300),
            f"<h2 style='font-size:16pt'>{label}</h2>",
        )
        return tmp_page.get_pixmap(dpi=72)
    finally:
        tmp_doc.close()


def _add_scanned_page(doc: pymupdf.Document, hidden_ocr: bool = False) -> None:
    """Append a full-page rasterized image page, optionally with an invisible OCR layer."""
    pix = _make_full_page_pixmap("Tài liệu quét hình ảnh — Scanned Document")
    page = doc.new_page(width=_A4_WIDTH, height=_A4_HEIGHT)
    page.insert_image(page.rect, pixmap=pix)
    if hidden_ocr:
        page.insert_text(
            (60, 160),
            "invisible hidden ocr layer noise text",
            fontsize=12,
            render_mode=3,
        )


def _add_garbled_page(doc: pymupdf.Document) -> None:
    """Append a page with broken CID tokens, control chars, and UTF-8-as-Latin-1 mojibake."""
    page = doc.new_page(width=_A4_WIDTH, height=_A4_HEIGHT)
    mojibake_sample = "Tiếng Việt bị lỗi font".encode().decode("latin-1")
    page.insert_htmlbox(
        (50, 60, 545, 250),
        (
            "<p style='font-size:11pt'>"
            f"cid:101 cid:202 cid:303 {mojibake_sample} "
            "Ã¡Ã\xa0 áº£ áº¥ Ã©Ã¨"
            "</p>"
        ),
    )


@pytest.fixture
def clean_vn_pdf(tmp_path: Path) -> Path:
    """Single-page clean Vietnamese/English NFC prose PDF."""
    pdf_path = tmp_path / "clean_vn.pdf"
    doc = pymupdf.open()
    _add_clean_vn_page(doc)
    doc.save(pdf_path)
    doc.close()
    return pdf_path


@pytest.fixture
def two_col_pdf(tmp_path: Path) -> Path:
    """Single-page two-column academic PDF."""
    pdf_path = tmp_path / "two_col.pdf"
    doc = pymupdf.open()
    _add_two_col_page(doc)
    doc.save(pdf_path)
    doc.close()
    return pdf_path


@pytest.fixture
def bordered_table_pdf(tmp_path: Path) -> Path:
    """Single-page PDF with prose and a bordered 4x3 table."""
    pdf_path = tmp_path / "bordered_table.pdf"
    doc = pymupdf.open()
    _add_bordered_table_page(doc)
    doc.save(pdf_path)
    doc.close()
    return pdf_path


@pytest.fixture
def borderless_table_pdf(tmp_path: Path) -> Path:
    """Single-page PDF with prose and a borderless 4x3 grid table."""
    pdf_path = tmp_path / "borderless_table.pdf"
    doc = pymupdf.open()
    _add_borderless_table_page(doc)
    doc.save(pdf_path)
    doc.close()
    return pdf_path


@pytest.fixture
def scanned_pdf(tmp_path: Path) -> Path:
    """Single-page rasterized scanned image PDF with zero embedded text."""
    pdf_path = tmp_path / "scanned.pdf"
    doc = pymupdf.open()
    _add_scanned_page(doc, hidden_ocr=False)
    doc.save(pdf_path)
    doc.close()
    return pdf_path


@pytest.fixture
def scanned_hidden_ocr_pdf(tmp_path: Path) -> Path:
    """Single-page scanned image PDF with an invisible render_mode=3 OCR text layer."""
    pdf_path = tmp_path / "scanned_hidden_ocr.pdf"
    doc = pymupdf.open()
    _add_scanned_page(doc, hidden_ocr=True)
    doc.save(pdf_path)
    doc.close()
    return pdf_path


@pytest.fixture
def garbled_pdf(tmp_path: Path) -> Path:
    """Single-page PDF containing unresolved cid: tokens and Latin-1 mojibake."""
    pdf_path = tmp_path / "garbled.pdf"
    doc = pymupdf.open()
    _add_garbled_page(doc)
    doc.save(pdf_path)
    doc.close()
    return pdf_path


@pytest.fixture
def repeated_header_footer_pdf(tmp_path: Path) -> Path:
    """4-page PDF with repeated headers/footers on 3/4 pages (75%) and unique ones on page 4."""
    pdf_path = tmp_path / "repeated_header_footer.pdf"
    doc = pymupdf.open()
    repeated_header = "BÁO CÁO KỸ THUẬT NỘI BỘ — 2026"
    repeated_footer = "Tài liệu lưu hành nội bộ — Trang bảo mật"

    for idx in range(4):
        page = doc.new_page(width=_A4_WIDTH, height=_A4_HEIGHT)
        if idx < 3:
            header_text = repeated_header
            footer_text = repeated_footer
        else:
            header_text = "PHỤ LỤC RIÊNG TRANG CUỐI"
            footer_text = "Ghi chú cuối tài liệu"

        page.insert_htmlbox((50, 28, 545, 58), f"<p style='font-size:9.5pt'>{header_text}</p>")
        page.insert_htmlbox(
            (50, 110, 545, 250),
            (
                f"<p style='font-size:11.5pt'>Nội dung chính của trang số {idx + 1}: "
                "Văn bản tiếng Việt sạch chuẩn NFC phục vụ kiểm thử tách tiêu đề "
                "đầu trang và chân trang.</p>"
            ),
        )
        page.insert_htmlbox((50, 785, 545, 815), f"<p style='font-size:9.5pt'>{footer_text}</p>")

    doc.save(pdf_path)
    doc.close()
    return pdf_path


@pytest.fixture
def mixed_corpus_pdf(tmp_path: Path) -> Path:
    """6-page mixed synthetic PDF covering all 6 routing archetypes."""
    pdf_path = tmp_path / "mixed_corpus.pdf"
    doc = pymupdf.open()
    _add_clean_vn_page(doc)
    _add_two_col_page(doc)
    _add_bordered_table_page(doc)
    _add_borderless_table_page(doc)
    _add_scanned_page(doc, hidden_ocr=False)
    _add_garbled_page(doc)
    doc.save(pdf_path)
    doc.close()
    return pdf_path
