"""pdf-cheap-router: 3-tier cheap-path-first PDF routing and extraction engine."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from pdf_router.cache import PageCache, compute_file_sha256
from pdf_router.chunker import RAGChunk, chunk_document, load_chunks_jsonl, write_chunks_jsonl
from pdf_router.config import RouterConfig
from pdf_router.inspector import (
    compute_garbled_ratio,
    inspect_document,
    inspect_page,
)
from pdf_router.policy import route_document, route_page, tier_cost
from pdf_router.quality_gate import evaluate_page_quality
from pdf_router.report_html import render_html_report, write_html_report
from pdf_router.schemas import (
    TIER_LABELS,
    DocumentOutput,
    DocumentStats,
    PageFeatures,
    PageResult,
    QualityCheckResult,
    RoutingDecision,
    RoutingReason,
    Tier,
)

if TYPE_CHECKING:
    from pdf_router.pipeline import PDFRouterPipeline

__all__ = [
    "DocumentOutput",
    "DocumentStats",
    "PDFRouterPipeline",
    "PageCache",
    "PageFeatures",
    "PageResult",
    "QualityCheckResult",
    "RAGChunk",
    "RouterConfig",
    "RoutingDecision",
    "RoutingReason",
    "TIER_LABELS",
    "Tier",
    "chunk_document",
    "compute_file_sha256",
    "compute_garbled_ratio",
    "evaluate_page_quality",
    "inspect_document",
    "inspect_page",
    "load_chunks_jsonl",
    "render_html_report",
    "route_document",
    "route_page",
    "tier_cost",
    "write_chunks_jsonl",
    "write_html_report",
]


def __getattr__(name: str) -> Any:
    if name == "PDFRouterPipeline":
        from pdf_router.pipeline import PDFRouterPipeline

        return PDFRouterPipeline
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
