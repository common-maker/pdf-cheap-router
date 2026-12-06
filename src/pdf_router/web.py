"""FastAPI web backend for PDF Cheap Router Studio."""

import tempfile
from pathlib import Path
from typing import Any

from pdf_router.cache import PageCache
from pdf_router.chunker import chunk_document
from pdf_router.config import RouterConfig
from pdf_router.pipeline import PDFRouterPipeline
from pdf_router.report_html import _render_thumbnails, render_html_report

_STATIC_HTML = Path(__file__).parent / "static" / "studio.html"


def _build_demo_pdf(dest: Path) -> Path:
    """Generate a deterministic 6-page mixed Vietnamese/English PDF for 1-click demo."""
    try:
        from eval.run_bench import (
            generate_synthetic_pdf,
            load_manifest,
            select_manifest_pages,
        )

        manifest = load_manifest()
        pages = select_manifest_pages(manifest, quick=True)
        generate_synthetic_pdf(manifest, pages, dest)
        return dest
    except Exception:
        import pymupdf

        doc = pymupdf.open()
        p1 = doc.new_page(width=595, height=842)
        p1.insert_htmlbox(
            (60, 60, 535, 220),
            "<h2>Demo pdf-cheap-router</h2><p>Văn bản tiếng Việt sạch chuẩn NFC.</p>",
        )
        doc.save(dest)
        doc.close()
        return dest


def create_app(default_cache_dir: Path | None = None) -> Any:
    """Create and configure the FastAPI application for PDF Cheap Router Studio."""
    try:
        from fastapi import FastAPI, File, Form, HTTPException, UploadFile
        from fastapi.responses import HTMLResponse, JSONResponse
    except ImportError as exc:
        raise ImportError(
            "Web Studio requires optional extra: pip install 'pdf-cheap-router[web]'"
        ) from exc

    cache_root = Path(default_cache_dir or ".pdf_router_cache")
    app = FastAPI(
        title="pdf-cheap-router Studio",
        version="0.1.0",
        description="3-Tier Cheap-Path-First Page-Level PDF Router & RAG Control Plane",
    )

    def _run_parse_on_path(
        pdf_path: Path,
        display_name: str,
        *,
        tier1: str,
        tier2: str,
        provider: str,
        model: str | None,
        dpi: int,
        max_workers: int,
        max_cost_usd: float | None,
        stitch_tables: bool,
        use_cache: bool,
        chunk_max_chars: int,
        password: str | None,
    ) -> dict[str, Any]:
        if tier1 not in {"pdfplumber", "docling"}:
            raise HTTPException(status_code=400, detail=f"Invalid tier1 backend: {tier1}")
        if tier2 not in {"mock", "vision_llm", "llamaparse"}:
            raise HTTPException(status_code=400, detail=f"Invalid tier2 backend: {tier2}")
        if provider not in {"gemini", "openai"}:
            raise HTTPException(status_code=400, detail=f"Invalid provider: {provider}")

        config = RouterConfig(
            tier1_backend=tier1,  # type: ignore[arg-type]
            tier2_backend=tier2,  # type: ignore[arg-type]
            tier2_provider=provider,  # type: ignore[arg-type]
            tier2_model=model or None,
            tier2_dpi=dpi,
            tier2_max_workers=max_workers,
            max_cost_usd=max_cost_usd,
            enable_cross_page_table_stitching=stitch_tables,
            cache_enabled=use_cache,
            cache_dir=cache_root,
            pdf_password=password or None,
        )
        pipeline = PDFRouterPipeline(config=config)
        try:
            doc_out = pipeline.parse_pdf(pdf_path)
        except PermissionError as exc:
            raise HTTPException(status_code=401, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"Failed to parse PDF: {exc}") from exc

        doc_out.source_path = display_name
        chunks = chunk_document(doc_out, max_chars=max(100, chunk_max_chars))
        thumbs = _render_thumbnails(pdf_path, max_pages=40, dpi=54, password=password or None)
        html_report = render_html_report(
            doc_out,
            pdf_path=pdf_path,
            include_thumbnails=True,
            password=password or None,
        )
        return {
            "document": doc_out.model_dump(mode="json"),
            "chunks": [c.model_dump(mode="json") for c in chunks],
            "thumbnails": {str(k): v for k, v in thumbs.items()},
            "html_report": html_report,
            "cache_stats": PageCache(cache_root).stats(),
        }

    @app.get("/", response_class=HTMLResponse)
    async def index() -> HTMLResponse:
        if not _STATIC_HTML.is_file():
            raise HTTPException(status_code=500, detail="Studio UI HTML asset not found.")
        return HTMLResponse(_STATIC_HTML.read_text(encoding="utf-8"))

    @app.get("/api/health")
    async def health() -> dict[str, str]:
        return {"status": "ok", "version": "0.1.0"}

    @app.get("/api/cache/stats")
    async def cache_stats() -> dict[str, int | str]:
        return PageCache(cache_root).stats()

    @app.delete("/api/cache")
    async def cache_clear() -> dict[str, int | str]:
        removed = PageCache(cache_root).clear()
        return {"cleared": removed, **PageCache(cache_root).stats()}

    @app.post("/api/inspect")
    async def inspect_endpoint(
        file: UploadFile = File(...),  # noqa: B008
        password: str | None = Form(default=None),
    ) -> JSONResponse:
        raw = await file.read()
        if not raw:
            raise HTTPException(status_code=400, detail="Uploaded PDF file is empty.")
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_pdf = Path(tmpdir) / (file.filename or "upload.pdf")
            tmp_pdf.write_bytes(raw)
            cfg = RouterConfig(cache_dir=cache_root, pdf_password=password or None)
            pipeline = PDFRouterPipeline(config=cfg)
            try:
                decisions, stats = pipeline.inspect_pdf(tmp_pdf)
            except PermissionError as exc:
                raise HTTPException(status_code=401, detail=str(exc)) from exc
            except Exception as exc:
                raise HTTPException(
                    status_code=422, detail=f"Failed to inspect PDF: {exc}"
                ) from exc

        return JSONResponse(
            {
                "source_name": file.filename or "upload.pdf",
                "decisions": [d.model_dump(mode="json") for d in decisions],
                "stats": stats.model_dump(mode="json"),
            }
        )

    @app.post("/api/parse")
    async def parse_endpoint(
        file: UploadFile = File(...),  # noqa: B008
        tier1: str = Form(default="pdfplumber"),
        tier2: str = Form(default="mock"),
        provider: str = Form(default="gemini"),
        model: str | None = Form(default=None),
        dpi: int = Form(default=150),
        max_workers: int = Form(default=4),
        max_cost_usd: float | None = Form(default=None),
        stitch_tables: bool = Form(default=False),
        use_cache: bool = Form(default=True),
        chunk_max_chars: int = Form(default=1200),
        password: str | None = Form(default=None),
    ) -> JSONResponse:
        raw = await file.read()
        if not raw:
            raise HTTPException(status_code=400, detail="Uploaded PDF file is empty.")
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_pdf = Path(tmpdir) / (file.filename or "upload.pdf")
            tmp_pdf.write_bytes(raw)
            payload = _run_parse_on_path(
                tmp_pdf,
                file.filename or "upload.pdf",
                tier1=tier1,
                tier2=tier2,
                provider=provider,
                model=model,
                dpi=dpi,
                max_workers=max_workers,
                max_cost_usd=max_cost_usd,
                stitch_tables=stitch_tables,
                use_cache=use_cache,
                chunk_max_chars=chunk_max_chars,
                password=password,
            )
        return JSONResponse(payload)

    @app.post("/api/demo")
    async def demo_endpoint(
        tier1: str = Form(default="pdfplumber"),
        tier2: str = Form(default="mock"),
        provider: str = Form(default="gemini"),
        model: str | None = Form(default=None),
        dpi: int = Form(default=150),
        max_workers: int = Form(default=4),
        max_cost_usd: float | None = Form(default=None),
        stitch_tables: bool = Form(default=False),
        use_cache: bool = Form(default=True),
        chunk_max_chars: int = Form(default=1200),
    ) -> JSONResponse:
        with tempfile.TemporaryDirectory() as tmpdir:
            demo_pdf = _build_demo_pdf(Path(tmpdir) / "sample_mixed_demo.pdf")
            payload = _run_parse_on_path(
                demo_pdf,
                "sample_mixed_demo.pdf",
                tier1=tier1,
                tier2=tier2,
                provider=provider,
                model=model,
                dpi=dpi,
                max_workers=max_workers,
                max_cost_usd=max_cost_usd,
                stitch_tables=stitch_tables,
                use_cache=use_cache,
                chunk_max_chars=chunk_max_chars,
                password=None,
            )
        return JSONResponse(payload)

    return app
