"""Tests for Enterprise & HITL upgrades: OpenCV, unpriced cost, non-inferiority, golden, RBAC."""

from __future__ import annotations

from pathlib import Path

import pymupdf
from eval.non_inferiority import run_non_inferiority_test
from eval.run_golden import run_golden_evaluation
from fastapi.testclient import TestClient

from pdf_router.adaptive import AdaptiveTemplateRegistry
from pdf_router.extractor import extract_structured_fields
from pdf_router.image_quality import evaluate_page_image_quality
from pdf_router.usage import (
    UNPRICED_LABEL,
    PricingRegistry,
    format_cost_usd,
    summarize_usage_ledger,
)
from pdf_router.web import create_app


def test_opencv_image_quality_metrics(scanned_pdf: Path) -> None:
    """OpenCV evaluates blur, contrast, and skew deterministically on scanned PDF pages."""
    with pymupdf.open(scanned_pdf) as doc:
        metrics = evaluate_page_image_quality(doc[0])
    assert metrics.backend == "opencv"
    assert metrics.blur_score >= 0.0
    assert metrics.contrast_score >= 0.0
    assert metrics.skew_angle_deg >= 0.0


def test_unpriced_calls_render_chua_dinh_gia_never_zero() -> None:
    """Unpriced model calls must have actual_cost_usd=None and display 'chưa định giá'."""
    registry = PricingRegistry()
    rec = registry.price_call(
        page_num=1,
        tier="tier2_heavy",
        model_id="unpriced-internal-vlm-v9",
        prompt_tokens=1500,
        completion_tokens=220,
    )
    assert rec.pricing_status == "unpriced"
    assert rec.actual_cost_usd is None
    assert rec.cost_display == UNPRICED_LABEL
    assert format_cost_usd(None) == "chưa định giá"

    summary = summarize_usage_ledger([rec], total_pages=1)
    assert summary.measured_cost_usd is None
    assert summary.unpriced_calls == 1
    assert summary.cost_display == "chưa định giá"
    assert "$0" not in summary.cost_display


def test_non_inferiority_statistical_gate() -> None:
    """Non-inferiority gate approves matching cheap path and rejects degraded cheap path."""
    approved = run_non_inferiority_test(
        group="clean_text",
        candidate_correct=178,
        reference_correct=180,
        n=180,
        margin_delta=0.03,
    )
    assert approved.passed is True
    assert approved.verdict == "APPROVED"
    assert approved.n == 180

    rejected = run_non_inferiority_test(
        group="scanned",
        candidate_correct=20,
        reference_correct=180,
        n=180,
        margin_delta=0.02,
    )
    assert rejected.passed is False
    assert rejected.verdict == "REJECTED"


def test_adaptive_template_registry_learns_from_correction(tmp_path: Path) -> None:
    """Learning from 1 business reviewer correction automates extraction for future docs."""
    reg = AdaptiveTemplateRegistry(tmp_path / "templates.json")
    raw_doc_1 = (
        "BIÊN BẢN BÀN GIAO NỘI BỘ\n"
        "Ký hiệu chứng từ: BB-2026-01\n"
        "Loại hồ sơ: Biên bản bàn giao\n"
        "Đối tác cung cấp: Công ty Alpha Tech\n"
        "Thời điểm ký: 2026-08-01\n"
        "Giá trị thanh toán: 15,000,000 VND\n"
        "MST đơn vị: 0109988776"
    )
    before = extract_structured_fields(raw_doc_1, adaptive_registry=reg)
    assert before.needs_human_review is True

    tpl = reg.learn_from_correction(
        raw_doc_1,
        {
            "doc_id": "BB-2026-01",
            "doc_type": "Biên bản bàn giao",
            "vendor_name": "Công ty Alpha Tech",
            "issue_date": "2026-08-01",
            "total_amount": "15,000,000 VND",
            "tax_code": "0109988776",
        },
    )
    assert tpl is not None

    raw_doc_2 = raw_doc_1.replace("BB-2026-01", "BB-2026-02").replace("15,000,000", "25,000,000")
    after = extract_structured_fields(raw_doc_2, adaptive_registry=reg)
    assert after.applied_template_id == tpl.template_id
    assert after.fields.doc_id == "BB-2026-02"
    assert after.fields.total_amount == "25,000,000 VND"
    assert after.needs_human_review is False


def test_golden_set_60_docs_non_inferiority_and_pareto(tmp_path: Path) -> None:
    """Single-command 60-doc golden set passes router non-inferiority and emits full metrics."""
    out_json = tmp_path / "golden_60.json"
    rep = run_golden_evaluation(num_docs=60, out_path=out_json)

    assert out_json.is_file()
    assert rep["golden_set_size"] == 60
    assert sum(rep["group_distribution"].values()) == 60

    ni_by_key = {(r["group"], r["candidate_name"]): r for r in rep["non_inferiority"]}
    # Router 3-tier is APPROVED overall and across all 3 doc groups
    assert ni_by_key[("overall", "router_3tier")]["verdict"] == "APPROVED"
    assert ni_by_key[("clean_text", "router_3tier")]["verdict"] == "APPROVED"
    assert ni_by_key[("broken_text_layer", "router_3tier")]["verdict"] == "APPROVED"
    assert ni_by_key[("scanned", "router_3tier")]["verdict"] == "APPROVED"
    # Naive cheap_only is REJECTED on broken_text_layer and scanned
    assert ni_by_key[("broken_text_layer", "cheap_only")]["verdict"] == "REJECTED"
    assert ni_by_key[("scanned", "cheap_only")]["verdict"] == "REJECTED"

    # Unpriced probe must explicitly display 'chưa định giá'
    assert rep["cost_ledgers"]["unpriced_probe"]["cost_display"] == "chưa định giá"
    assert len(rep["monthly_scenarios"]) == 9
    assert len(rep["cost_quality_curve"]) == 5
    assert rep["adaptive_template_impact"]["manual_intervention_reduction_pct"] > 0.0


def test_fastapi_rbac_and_hitl_workflow(tmp_path: Path) -> None:
    """FastAPI enforces 3-role RBAC and coordinates HITL review + adaptive template teaching."""
    client = TestClient(create_app(default_cache_dir=tmp_path / "cache"))

    # 1. Manager cannot clear cache or run golden set (403 Forbidden)
    assert client.delete("/api/cache", headers={"X-User-Role": "manager"}).status_code == 403
    assert (
        client.post("/api/golden/run", data={"num_docs": "60"}, headers={"X-User-Role": "manager"})
        .status_code
        == 403
    )

    # 2. Run 1-click demo -> enqueues low-confidence / Tier 2 pages into HITL queue
    res_demo = client.post("/api/demo", data={"tier2": "mock"})
    assert res_demo.status_code == 200
    payload = res_demo.json()
    assert len(payload["enqueued_review_ids"]) >= 1
    assert "chưa định giá" in payload["usage_ledger"]["cost_display"]

    task_id = payload["enqueued_review_ids"][0]

    # 3. Ops engineer cannot submit business review (403)
    res_ops_forbidden = client.post(
        f"/api/hitl/{task_id}/review",
        headers={"X-User-Role": "ops_engineer"},
        json={"reviewed_fields": {"doc_id": "INV-999"}},
    )
    assert res_ops_forbidden.status_code == 403

    # 4. Business reviewer can approve/correct task (200)
    res_rev = client.post(
        f"/api/hitl/{task_id}/review",
        headers={"X-User-Role": "business_reviewer"},
        json={"reviewed_fields": {"doc_id": "INV-999", "total_amount": "10,000,000 VND"}},
    )
    assert res_rev.status_code == 200
    assert res_rev.json()["task"]["status"] == "corrected"
