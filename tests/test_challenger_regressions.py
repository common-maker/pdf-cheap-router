"""Orthogonal Gate 2 challenger boundary, concurrency, and invariant regression tests."""

from __future__ import annotations

import concurrent.futures
import html as py_html
import json
import re
import shutil
import subprocess
from pathlib import Path

import pymupdf

from pdf_router.cache import PageCache
from pdf_router.config import RouterConfig
from pdf_router.inspector import compute_garbled_ratio, inspect_document
from pdf_router.parsers.base import PageParseOutput
from pdf_router.parsers.tier1_layout import Tier1LayoutParser
from pdf_router.pipeline import PDFRouterPipeline
from pdf_router.policy import route_page
from pdf_router.schemas import Tier


def test_pagecache_concurrent_same_key_atomicity(tmp_path: Path) -> None:
    """4 threads reading/writing the same (sha256, page_num, tier) key must not fail or miss."""
    cache = PageCache(tmp_path / "concurrent_cache")
    sha = "a" * 64
    errors: list[str] = []

    def worker(tid: int) -> None:
        for it in range(50):
            payload = PageParseOutput(
                markdown=f"thread-{tid}-iter-{it} tiếng Việt",
                tables_html=[f"<table><tr><td>{tid}:{it}</td></tr></table>"],
            )
            try:
                cache.set(sha, 1, Tier.TIER2_HEAVY, payload)
                got = cache.get(sha, 1, Tier.TIER2_HEAVY)
                if got is None or not got.markdown.startswith("thread-"):
                    errors.append(f"tid={tid} iter={it}: unexpected got={got!r}")
            except Exception as exc:
                errors.append(f"tid={tid} iter={it}: {type(exc).__name__}: {exc}")

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(worker, tid) for tid in range(4)]
        for fut in futures:
            fut.result()

    assert errors == [], f"Concurrent PageCache errors: {errors[:5]}"
    final_entry = cache.get(sha, 1, Tier.TIER2_HEAVY)
    assert final_entry is not None
    assert final_entry.markdown.startswith("thread-")


def test_pagecache_multi_instance_same_dir_concurrency(tmp_path: Path) -> None:
    """Multiple PageCache(same_dir) instances across threads must share locking cleanly."""
    cache_dir = tmp_path / "shared_cache"
    sha = "b" * 64
    errors: list[str] = []

    def worker(tid: int) -> None:
        # Each thread creates its own PageCache instance pointing at the same directory
        # (including an un-normalized path variant for thread 0/2).
        target_dir = cache_dir if tid % 2 == 1 else tmp_path / "sub" / ".." / "shared_cache"
        local_cache = PageCache(target_dir)
        for it in range(50):
            payload = PageParseOutput(
                markdown=f"multi-{tid}-iter-{it} tiếng Việt",
                tables_html=[f"<table><tr><td>{tid}:{it}</td></tr></table>"],
            )
            try:
                local_cache.set(sha, 1, Tier.TIER1_LAYOUT, payload)
                got = local_cache.get(sha, 1, Tier.TIER1_LAYOUT)
                if got is None or not got.markdown.startswith("multi-"):
                    errors.append(f"tid={tid} iter={it}: unexpected got={got!r}")
            except Exception as exc:
                errors.append(f"tid={tid} iter={it}: {type(exc).__name__}: {exc}")

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(worker, tid) for tid in range(4)]
        for fut in futures:
            fut.result()

    assert errors == [], f"Multi-instance concurrent PageCache errors: {errors[:5]}"
    final_entry = PageCache(cache_dir).get(sha, 1, Tier.TIER1_LAYOUT)
    assert final_entry is not None
    assert final_entry.markdown.startswith("multi-")


def test_empty_zero_char_page_and_unusual_mediabox(tmp_path: Path) -> None:
    """Empty 0-char pages, tiny 1x1 pages, shifted mediabox, and rotated pages parse cleanly."""
    pdf_path = tmp_path / "boundary_boxes.pdf"
    doc = pymupdf.open()
    doc.new_page(width=595, height=842)  # Page 1: empty 0-char page
    p2 = doc.new_page(width=1, height=1)  # Page 2: tiny 1x1 page
    p2.insert_text((0.1, 0.8), "x", fontsize=0.5)
    p3 = doc.new_page(width=600, height=800)  # Page 3: shifted origin mediabox
    p3.set_mediabox(pymupdf.Rect(100, 100, 700, 900))
    p3.insert_htmlbox((150, 150, 650, 250), "<p>Shifted mediabox prose.</p>")
    p4 = doc.new_page(width=595, height=842)  # Page 4: rotated 90 deg
    p4.set_rotation(90)
    p4.insert_htmlbox((50, 50, 400, 100), "<p>Rotated page prose.</p>")
    doc.save(pdf_path)
    doc.close()

    pipe = PDFRouterPipeline(config=RouterConfig(cache_dir=tmp_path / "cache"))
    decisions, stats = pipe.inspect_pdf(pdf_path)
    assert stats.total_pages == 4
    assert decisions[0].features.char_count == 0
    assert decisions[0].tier == Tier.TIER0_NATIVE

    out = pipe.parse_pdf(pdf_path)
    assert out.total_pages == 4
    assert out.pages[0].markdown == ""
    assert "Shifted mediabox prose." in out.pages[2].markdown
    assert "Rotated page prose." in out.pages[3].markdown

    out_t1 = pipe.parse_pdf(pdf_path, force_tier=Tier.TIER1_LAYOUT)
    assert out_t1.total_pages == 4


def test_overlapping_images_exact_union_and_clamping(tmp_path: Path) -> None:
    """Overlapping images compute exact union coverage clamped to <= 1.0."""
    tmp_doc = pymupdf.open()
    tp = tmp_doc.new_page(width=200, height=200)
    tp.insert_htmlbox((10, 10, 190, 100), "<p>Img</p>")
    pix = tp.get_pixmap(dpi=72)
    tmp_doc.close()

    pdf_path = tmp_path / "overlap_images.pdf"
    doc = pymupdf.open()
    # Page 1: 3 full-page overlapping images (naive sum = 3.0, union clamped to 1.0)
    p1 = doc.new_page(width=595, height=842)
    for _ in range(3):
        p1.insert_image(p1.rect, pixmap=pix, keep_proportion=False)
    # Page 2: 2 identical overlapping 40% images + prose -> union 0.40 (< 0.60)
    p2 = doc.new_page(width=595, height=842)
    rect_40 = pymupdf.Rect(0, 0, 595, 842 * 0.40)
    p2.insert_image(rect_40, pixmap=pix, keep_proportion=False)
    p2.insert_image(rect_40, pixmap=pix, keep_proportion=False)
    p2.insert_htmlbox((50, 420, 545, 520), "<p>Clean prose below partial overlapping images.</p>")
    doc.save(pdf_path)
    doc.close()

    feats = inspect_document(pdf_path)
    assert feats[0].image_count == 3
    assert 0.99 <= feats[0].image_coverage <= 1.0
    assert route_page(feats[0]).tier == Tier.TIER2_HEAVY

    assert feats[1].image_count == 2
    assert abs(feats[1].image_coverage - 0.40) < 0.02
    assert route_page(feats[1]).tier == Tier.TIER0_NATIVE


def test_garbled_ratio_exact_0_02_boundary_cid_fffd_pua() -> None:
    """cid:0, \\ufffd, and PUA right around the 0.02 garbled threshold."""
    assert compute_garbled_ratio(("a" * 245) + "cid:0", extended=True) >= 0.02
    assert compute_garbled_ratio(("a" * 246) + "cid:0", extended=True) < 0.02

    assert compute_garbled_ratio(("a" * 49) + "\ufffd", extended=True) >= 0.02
    assert compute_garbled_ratio(("a" * 50) + "\ufffd", extended=True) < 0.02

    assert compute_garbled_ratio(("a" * 49) + "\ue000", extended=True) >= 0.02
    assert compute_garbled_ratio(("a" * 50) + "\ue000", extended=True) < 0.02


def test_one_line_page_real_pdf_header_footer_non_double_strip(tmp_path: Path) -> None:
    """Real multi-page PDF with 1-line pages must not double-strip or drop sole footer lines."""
    pdf_path = tmp_path / "one_line_hf.pdf"
    doc = pymupdf.open()
    p1 = doc.new_page(width=595, height=842)
    p1.insert_htmlbox((50, 30, 545, 60), "<p>SHARED_HEADER</p>")

    for idx in (2, 3):
        pg = doc.new_page(width=595, height=842)
        pg.insert_htmlbox((50, 30, 545, 60), "<p>SHARED_HEADER</p>")
        pg.insert_htmlbox((50, 120, 545, 200), f"<p>Body line page {idx} with clean text.</p>")
        pg.insert_htmlbox((50, 780, 545, 810), "<p>SHARED_FOOTER</p>")

    p4 = doc.new_page(width=595, height=842)
    p4.insert_htmlbox((50, 780, 545, 810), "<p>SHARED_FOOTER</p>")
    doc.save(pdf_path)
    doc.close()

    pipe = PDFRouterPipeline(config=RouterConfig(cache_dir=tmp_path / "cache"))
    out = pipe.parse_pdf(pdf_path)
    assert out.stats.headers_stripped_count == 3
    assert out.stats.footers_stripped_count == 2
    assert out.pages[0].markdown == ""
    assert out.pages[3].markdown == "SHARED_FOOTER"
    assert "SHARED_FOOTER" not in out.pages[1].markdown


def test_tier1_single_block_line_level_masking(tmp_path: Path) -> None:
    """A single PyMuPDF block with prose above, table inside, and prose below masks only table."""
    pdf_path = tmp_path / "single_block.pdf"
    doc = pymupdf.open()
    pg = doc.new_page(width=595, height=842)
    xs = [50.0, 200.0, 350.0, 500.0]
    ys = [115.0, 127.0, 139.0, 151.0]
    for y in ys:
        pg.draw_line((xs[0], y), (xs[-1], y))
    for x in xs:
        pg.draw_line((x, ys[0]), (x, ys[-1]))

    pg.insert_text((55, 111), "PROSE_ABOVE_SINGLE_BLOCK", fontsize=9)
    rows = [
        ["H_ONE", "H_TWO", "H_THREE"],
        ["R1_C1", "R1_C2", "R1_C3"],
        ["R2_C1", "R2_C2", "R2_C3"],
    ]
    for r_idx, row in enumerate(rows):
        by = 124 + r_idx * 12
        for c_idx, cell in enumerate(row):
            pg.insert_text((xs[c_idx] + 5, by), cell, fontsize=9)
    pg.insert_text((55, 161), "PROSE_BELOW_SINGLE_BLOCK", fontsize=9)
    doc.save(pdf_path)
    doc.close()

    with pymupdf.open(pdf_path) as check_doc:
        text_blocks = [b for b in check_doc[0].get_text("dict")["blocks"] if b["type"] == 0]
        assert len(text_blocks) == 1

    res = Tier1LayoutParser(RouterConfig()).parse_page(pdf_path, 1)
    assert len(res.tables_html) == 1
    assert "R1_C2" in res.tables_html[0]

    prose_only = re.sub(r"<table\b[^>]*>.*?</table>", "", res.markdown, flags=re.DOTALL)
    assert "PROSE_ABOVE_SINGLE_BLOCK" in prose_only
    assert "PROSE_BELOW_SINGLE_BLOCK" in prose_only
    for cell_tok in ("H_ONE", "R1_C1", "R2_C3"):
        assert cell_tok not in prose_only


def test_html_special_chars_in_table_cells_end_to_end(tmp_path: Path) -> None:
    """Multi-page PDF with <, >, & in table cells escapes HTML cleanly without false escalation."""
    pdf_path = tmp_path / "html_chars_tables.pdf"
    doc = pymupdf.open()
    for page_idx in range(2):
        pg = doc.new_page(width=595, height=842)
        pg.insert_htmlbox(
            (50, 50, 545, 90),
            f"<p>Page {page_idx + 1} intro: a &lt; b &amp; c &gt; d</p>",
        )
        xs = [50.0, 220.0, 390.0, 545.0]
        ys = [120.0, 155.0, 190.0, 225.0]
        for y in ys:
            pg.draw_line((xs[0], y), (xs[-1], y))
        for x in xs:
            pg.draw_line((x, ys[0]), (x, ys[-1]))
        cells = [
            ["Expr", "Check & Rule", "Result"],
            ["x < 10 & y > 0", "A & B", "<OK>"],
            ["z <= 5 && w >= 2", "C > D", "A&B <C>"],
        ]
        for r_idx, row in enumerate(cells):
            for c_idx, val in enumerate(row):
                pg.insert_htmlbox(
                    (xs[c_idx] + 6, ys[r_idx] + 6, xs[c_idx + 1] - 6, ys[r_idx + 1] - 4),
                    f"<p style='font-size:9.5pt'>{py_html.escape(val)}</p>",
                )
    doc.save(pdf_path)
    doc.close()

    pipe = PDFRouterPipeline(config=RouterConfig(cache_dir=tmp_path / "cache"))
    out = pipe.parse_pdf(pdf_path)
    assert out.total_pages == 2
    assert out.stats.escalated_pages == 0
    for page_res in out.pages:
        assert page_res.final_tier == Tier.TIER1_LAYOUT
        assert len(page_res.tables_html) == 1
        assert "&lt;OK&gt;" in page_res.tables_html[0]
        assert "A &amp; B" in page_res.tables_html[0]
        assert "<OK>" not in page_res.tables_html[0]


def test_cli_console_script_external_cwd(tmp_path: Path) -> None:
    """Installed pdf-router console script works from a CWD outside the repository."""
    exe = shutil.which("pdf-router")
    assert exe is not None, "pdf-router console script must be installed on PATH"

    ext_cwd = tmp_path / "external_cwd"
    ext_cwd.mkdir()
    sample_pdf = tmp_path / "sample.pdf"
    doc = pymupdf.open()
    pg = doc.new_page(width=595, height=842)
    pg.insert_htmlbox((50, 60, 545, 160), "<p>External CWD CLI probe.</p>")
    doc.save(sample_pdf)
    doc.close()

    res_inspect = subprocess.run(
        [exe, "inspect", str(sample_pdf), "--json"],
        cwd=str(ext_cwd),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert res_inspect.returncode == 0, res_inspect.stderr
    assert json.loads(res_inspect.stdout)["stats"]["total_pages"] == 1

    bench_out = ext_cwd / "bench_quick.json"
    res_bench = subprocess.run(
        [exe, "bench", "--quick", "--out", str(bench_out)],
        cwd=str(ext_cwd),
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert res_bench.returncode == 0, res_bench.stderr
    assert json.loads(bench_out.read_text(encoding="utf-8"))["total_pages"] == 6
