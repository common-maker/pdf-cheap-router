"""Deterministic page-level routing policy."""

from __future__ import annotations

from pdf_router.config import RouterConfig
from pdf_router.schemas import (
    TIER_LABELS,
    PageFeatures,
    RoutingDecision,
    RoutingReason,
    Tier,
)


def tier_cost(tier: Tier, config: RouterConfig | None = None) -> float:
    """Return estimated per-page USD cost for a tier."""
    cfg = config or RouterConfig()
    if tier == Tier.TIER0_NATIVE:
        return cfg.cost_per_page_tier0
    if tier == Tier.TIER1_LAYOUT:
        return cfg.cost_per_page_tier1
    return cfg.cost_per_page_tier2


def route_page(
    features: PageFeatures, config: RouterConfig | None = None
) -> RoutingDecision:
    """Route a single page deterministically according to SPEC.md precedence."""
    cfg = config or RouterConfig()

    if (
        features.image_coverage >= cfg.scanned_image_coverage_threshold
        and features.char_count < cfg.scanned_max_chars
    ):
        tier = Tier.TIER2_HEAVY
        reason = RoutingReason.SCANNED_PAGE.value
    elif features.garbled_ratio >= cfg.garbled_ratio_threshold:
        tier = Tier.TIER2_HEAVY
        reason = RoutingReason.BROKEN_ENCODING.value
    elif (
        features.char_count < cfg.image_only_max_chars
        and features.image_count >= cfg.image_only_min_images
    ):
        tier = Tier.TIER2_HEAVY
        reason = RoutingReason.IMAGE_ONLY_PAGE.value
    elif features.has_tables_hint:
        tier = Tier.TIER1_LAYOUT
        reason = RoutingReason.TABLE_DETECTED.value
    elif features.column_clusters >= cfg.multi_column_min_clusters:
        tier = Tier.TIER1_LAYOUT
        reason = RoutingReason.MULTI_COLUMN_LAYOUT.value
    else:
        tier = Tier.TIER0_NATIVE
        reason = RoutingReason.DEFAULT_FAST_NATIVE.value

    return RoutingDecision(
        page_num=features.page_num,
        tier=tier,
        tier_label=TIER_LABELS[tier],
        reason=reason,
        estimated_cost_usd=tier_cost(tier, cfg),
        features=features,
    )


def route_document(
    features_list: list[PageFeatures], config: RouterConfig | None = None
) -> list[RoutingDecision]:
    """Route a sequence of inspected pages deterministically."""
    cfg = config or RouterConfig()
    return [route_page(features, cfg) for features in features_list]
