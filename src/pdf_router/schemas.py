"""Pydantic v2 data contracts for pdf-cheap-router."""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field


class Tier(StrEnum):
    """Parsing tiers in cheap-path-first order."""

    TIER0_NATIVE = "tier0_native"
    TIER1_LAYOUT = "tier1_layout"
    TIER2_HEAVY = "tier2_heavy"


TIER_LABELS: dict[Tier, str] = {
    Tier.TIER0_NATIVE: "FAST_NATIVE",
    Tier.TIER1_LAYOUT: "LAYOUT_EXTRACTOR",
    Tier.TIER2_HEAVY: "HEAVY_OCR_VLM",
}


class RoutingReason(StrEnum):
    """Deterministic routing and escalation reason codes."""

    SCANNED_PAGE = "SCANNED_PAGE"
    BROKEN_ENCODING = "BROKEN_ENCODING"
    IMAGE_ONLY_PAGE = "IMAGE_ONLY_PAGE"
    TABLE_DETECTED = "TABLE_DETECTED"
    MULTI_COLUMN_LAYOUT = "MULTI_COLUMN_LAYOUT"
    DEFAULT_FAST_NATIVE = "DEFAULT_FAST_NATIVE"
    TABLE_EXTRACTION_FAILED = "TABLE_EXTRACTION_FAILED"
    QUALITY_GARBLED_TEXT = "QUALITY_GARBLED_TEXT"
    QUALITY_ABNORMAL_WORDS = "QUALITY_ABNORMAL_WORDS"
    FORCED_TIER = "FORCED_TIER"
    BUDGET_CAP_DOWNGRADED = "BUDGET_CAP_DOWNGRADED"


class PageFeatures(BaseModel):
    """Fast per-page inspection features extracted via PyMuPDF."""

    page_num: int = Field(ge=1)
    char_count: int = Field(ge=0)
    image_count: int = Field(ge=0)
    image_coverage: float = Field(ge=0.0, le=1.0)
    garbled_ratio: float = Field(ge=0.0, le=1.0)
    line_drawing_count: int = Field(ge=0)
    column_clusters: int = Field(ge=0)
    has_tables_hint: bool
    borderless_table_hint: bool = False
    hidden_ocr_layer_suspected: bool = False
    inspect_ms: float = Field(default=0.0, ge=0.0)
    page_width: float = Field(default=0.0, ge=0.0)
    page_height: float = Field(default=0.0, ge=0.0)


class RoutingDecision(BaseModel):
    """Routing decision for a single page."""

    page_num: int = Field(ge=1)
    tier: Tier
    tier_label: str
    reason: str
    estimated_cost_usd: float = Field(ge=0.0)
    features: PageFeatures


class QualityCheckResult(BaseModel):
    """Outcome of the post-parse quality gate for a page."""

    passed: bool
    reasons: list[str] = Field(default_factory=list)
    garbled_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    abnormal_word_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    has_table_markup: bool = False


class PageResult(BaseModel):
    """Parsed output, routing provenance, and metrics for a single page."""

    page_num: int = Field(ge=1)
    initial_tier: Tier
    final_tier: Tier
    routing_reason: str
    escalated: bool = False
    escalation_reason: str | None = None
    status: Literal["ok", "fallback", "failed"] = "ok"
    error: str | None = None
    cache_hit: bool = False
    markdown: str
    tables_html: list[str] = Field(default_factory=list)
    inspect_ms: float = Field(default=0.0, ge=0.0)
    parse_ms: float = Field(default=0.0, ge=0.0)
    cost_usd: float = Field(default=0.0, ge=0.0)
    quality: QualityCheckResult | None = None
    features: PageFeatures | None = None


class DocumentStats(BaseModel):
    """Document-level routing, latency, and cost statistics."""

    total_pages: int = Field(ge=0)
    tier_counts: dict[str, int]
    escalated_pages: int = Field(default=0, ge=0)
    fallback_pages: int = Field(default=0, ge=0)
    failed_pages: int = Field(default=0, ge=0)
    budget_downgraded_pages: int = Field(default=0, ge=0)
    stitched_tables_count: int = Field(default=0, ge=0)
    cache_hits: int = Field(default=0, ge=0)
    total_inspect_ms: float = Field(default=0.0, ge=0.0)
    total_parse_ms: float = Field(default=0.0, ge=0.0)
    total_elapsed_ms: float = Field(default=0.0, ge=0.0)
    estimated_cost_usd: float = Field(default=0.0, ge=0.0)
    all_tier2_baseline_cost_usd: float = Field(default=0.0, ge=0.0)
    cost_savings_pct: float = Field(default=0.0)
    headers_stripped_count: int = Field(default=0, ge=0)
    footers_stripped_count: int = Field(default=0, ge=0)


class DocumentOutput(BaseModel):
    """Complete assembled document output and provenance report."""

    source_path: str
    pdf_sha256: str
    total_pages: int = Field(ge=0)
    markdown: str
    pages: list[PageResult]
    stats: DocumentStats
