"""Integration tests for the FastAPI Web Studio backend."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from pdf_router.web import create_app


def test_web_studio_health_and_index(tmp_path: Path) -> None:
    """GET / serves Studio HTML and GET /api/health returns ok."""
    client = TestClient(create_app(default_cache_dir=tmp_path / "cache"))

    res_health = client.get("/api/health")
    assert res_health.status_code == 200
    assert res_health.json()["status"] == "ok"

    res_index = client.get("/")
    assert res_index.status_code == 200
    assert "pdf-cheap-router Studio" in res_index.text


def test_web_studio_inspect_parse_and_cache_endpoints(
    mixed_corpus_pdf: Path, tmp_path: Path
) -> None:
    """Upload PDF to /api/inspect and /api/parse, then verify cache stats & clear."""
    client = TestClient(create_app(default_cache_dir=tmp_path / "cache"))
    pdf_bytes = mixed_corpus_pdf.read_bytes()

    # 1. Dry-run inspect
    res_inspect = client.post(
        "/api/inspect",
        files={"file": ("sample.pdf", pdf_bytes, "application/pdf")},
    )
    assert res_inspect.status_code == 200, res_inspect.text
    insp = res_inspect.json()
    assert insp["source_name"] == "sample.pdf"
    assert insp["stats"]["total_pages"] >= 4

    # 2. Live parse (cold run)
    res_parse = client.post(
        "/api/parse",
        files={"file": ("sample.pdf", pdf_bytes, "application/pdf")},
        data={"tier1": "pdfplumber", "tier2": "mock", "use_cache": "true"},
    )
    assert res_parse.status_code == 200, res_parse.text
    parsed = res_parse.json()
    assert parsed["document"]["total_pages"] >= 4
    assert len(parsed["chunks"]) >= 1
    assert len(parsed["thumbnails"]) >= 1
    assert "pdf-cheap-router Visual Debug Report" in parsed["html_report"]
    assert parsed["cache_stats"]["entries"] >= 4

    # 3. Live parse (warm cache hit)
    res_warm = client.post(
        "/api/parse",
        files={"file": ("sample.pdf", pdf_bytes, "application/pdf")},
        data={"tier1": "pdfplumber", "tier2": "mock", "use_cache": "true"},
    )
    assert res_warm.status_code == 200
    warm_stats = res_warm.json()["document"]["stats"]
    assert warm_stats["cache_hits"] == warm_stats["total_pages"]
    assert warm_stats["estimated_cost_usd"] == 0.0

    # 4. Cache clear
    res_clear = client.delete("/api/cache")
    assert res_clear.status_code == 200
    assert res_clear.json()["entries"] == 0


def test_web_studio_one_click_demo_endpoint(tmp_path: Path) -> None:
    """POST /api/demo generates and parses the 6-page mixed PDF live."""
    client = TestClient(create_app(default_cache_dir=tmp_path / "cache"))
    res = client.post("/api/demo", data={"tier2": "mock", "max_workers": "4"})
    assert res.status_code == 200, res.text
    payload = res.json()
    assert payload["document"]["total_pages"] == 6
    assert payload["document"]["stats"]["cost_savings_pct"] > 50.0
    assert len(payload["chunks"]) >= 1
