"""Offline unit tests for deterministic page routing policy and boundaries."""

from __future__ import annotations

import pytest

from pdf_router.config import RouterConfig
from pdf_router.policy import route_document, route_page, tier_cost
from pdf_router.schemas import TIER_LABELS, PageFeatures, RoutingReason, Tier


def _make_features(**overrides: object) -> PageFeatures:
    defaults: dict[str, object] = {
        "page_num": 1,
        "char_count": 500,
        "image_count": 0,
        "image_coverage": 0.0,
        "garbled_ratio": 0.0,
        "line_drawing_count": 0,
        "column_clusters": 1,
        "has_tables_hint": False,
    }
    defaults.update(overrides)
    return PageFeatures(**defaults)  # type: ignore[arg-type]


def test_all_six_routing_rules() -> None:
    """Verify each of the 6 routing rules maps to the expected tier, label, and cost."""
    cfg = RouterConfig()

    # 1. SCANNED_PAGE -> Tier 2
    scanned = route_page(_make_features(image_coverage=0.75, char_count=40, image_count=1), cfg)
    assert scanned.tier == Tier.TIER2_HEAVY
    assert scanned.tier_label == TIER_LABELS[Tier.TIER2_HEAVY]
    assert scanned.reason == RoutingReason.SCANNED_PAGE.value
    assert scanned.estimated_cost_usd == cfg.cost_per_page_tier2

    # 2. BROKEN_ENCODING -> Tier 2
    garbled = route_page(_make_features(garbled_ratio=0.05), cfg)
    assert garbled.tier == Tier.TIER2_HEAVY
    assert garbled.reason == RoutingReason.BROKEN_ENCODING.value
    assert garbled.estimated_cost_usd == cfg.cost_per_page_tier2

    # 3. IMAGE_ONLY_PAGE -> Tier 2
    img_only = route_page(_make_features(char_count=10, image_count=1, image_coverage=0.15), cfg)
    assert img_only.tier == Tier.TIER2_HEAVY
    assert img_only.reason == RoutingReason.IMAGE_ONLY_PAGE.value
    assert img_only.estimated_cost_usd == cfg.cost_per_page_tier2

    # 4. TABLE_DETECTED -> Tier 1
    table_pg = route_page(_make_features(has_tables_hint=True, line_drawing_count=10), cfg)
    assert table_pg.tier == Tier.TIER1_LAYOUT
    assert table_pg.tier_label == TIER_LABELS[Tier.TIER1_LAYOUT]
    assert table_pg.reason == RoutingReason.TABLE_DETECTED.value
    assert table_pg.estimated_cost_usd == cfg.cost_per_page_tier1

    # 5. MULTI_COLUMN_LAYOUT -> Tier 1
    multi_col = route_page(_make_features(column_clusters=2), cfg)
    assert multi_col.tier == Tier.TIER1_LAYOUT
    assert multi_col.reason == RoutingReason.MULTI_COLUMN_LAYOUT.value
    assert multi_col.estimated_cost_usd == cfg.cost_per_page_tier1

    # 6. DEFAULT_FAST_NATIVE -> Tier 0
    native = route_page(_make_features(), cfg)
    assert native.tier == Tier.TIER0_NATIVE
    assert native.tier_label == TIER_LABELS[Tier.TIER0_NATIVE]
    assert native.reason == RoutingReason.DEFAULT_FAST_NATIVE.value
    assert native.estimated_cost_usd == cfg.cost_per_page_tier0


@pytest.mark.parametrize(
    ("overrides", "expected_tier", "expected_reason"),
    [
        # scanned_image_coverage_threshold = 0.60, scanned_max_chars = 80
        (
            {"image_coverage": 0.60, "char_count": 79, "image_count": 1},
            Tier.TIER2_HEAVY,
            RoutingReason.SCANNED_PAGE,
        ),
        (
            {"image_coverage": 0.5999, "char_count": 79, "image_count": 1},
            Tier.TIER0_NATIVE,
            RoutingReason.DEFAULT_FAST_NATIVE,
        ),
        (
            {"image_coverage": 0.60, "char_count": 80, "image_count": 1},
            Tier.TIER0_NATIVE,
            RoutingReason.DEFAULT_FAST_NATIVE,
        ),
        # garbled_ratio_threshold = 0.02
        ({"garbled_ratio": 0.02}, Tier.TIER2_HEAVY, RoutingReason.BROKEN_ENCODING),
        ({"garbled_ratio": 0.0199}, Tier.TIER0_NATIVE, RoutingReason.DEFAULT_FAST_NATIVE),
        # image_only_max_chars = 20, image_only_min_images = 1
        (
            {"char_count": 19, "image_count": 1, "image_coverage": 0.10},
            Tier.TIER2_HEAVY,
            RoutingReason.IMAGE_ONLY_PAGE,
        ),
        (
            {"char_count": 20, "image_count": 1, "image_coverage": 0.10},
            Tier.TIER0_NATIVE,
            RoutingReason.DEFAULT_FAST_NATIVE,
        ),
        (
            {"char_count": 19, "image_count": 0, "image_coverage": 0.0},
            Tier.TIER0_NATIVE,
            RoutingReason.DEFAULT_FAST_NATIVE,
        ),
        # multi_column_min_clusters = 2
        ({"column_clusters": 2}, Tier.TIER1_LAYOUT, RoutingReason.MULTI_COLUMN_LAYOUT),
        ({"column_clusters": 1}, Tier.TIER0_NATIVE, RoutingReason.DEFAULT_FAST_NATIVE),
    ],
)
def test_exact_threshold_boundaries(
    overrides: dict[str, object],
    expected_tier: Tier,
    expected_reason: RoutingReason,
) -> None:
    """Verify exact inclusive/exclusive boundary behavior at 0.60, 80, 0.02, 20, 1, and 2."""
    decision = route_page(_make_features(**overrides), RouterConfig())
    assert decision.tier == expected_tier
    assert decision.reason == expected_reason.value


def test_rule_priority_order() -> None:
    """Verify deterministic rule precedence when multiple routing conditions hold."""
    cfg = RouterConfig()

    # Rule 1 (SCANNED_PAGE) outranks Rule 2 (BROKEN_ENCODING), Rule 3, Rule 4, Rule 5
    d1 = route_page(
        _make_features(
            image_coverage=0.80,
            char_count=10,
            image_count=1,
            garbled_ratio=0.50,
            has_tables_hint=True,
            column_clusters=3,
        ),
        cfg,
    )
    assert d1.reason == RoutingReason.SCANNED_PAGE.value

    # Rule 2 (BROKEN_ENCODING) outranks Rule 3 (IMAGE_ONLY_PAGE), Rule 4, Rule 5
    d2 = route_page(
        _make_features(
            image_coverage=0.20,
            char_count=10,
            image_count=2,
            garbled_ratio=0.05,
            has_tables_hint=True,
            column_clusters=2,
        ),
        cfg,
    )
    assert d2.reason == RoutingReason.BROKEN_ENCODING.value

    # Rule 3 (IMAGE_ONLY_PAGE) outranks Rule 4 (TABLE_DETECTED) and Rule 5
    d3 = route_page(
        _make_features(
            image_coverage=0.20,
            char_count=15,
            image_count=1,
            has_tables_hint=True,
            column_clusters=2,
        ),
        cfg,
    )
    assert d3.reason == RoutingReason.IMAGE_ONLY_PAGE.value

    # Rule 4 (TABLE_DETECTED) outranks Rule 5 (MULTI_COLUMN_LAYOUT)
    d4 = route_page(
        _make_features(
            has_tables_hint=True,
            column_clusters=2,
        ),
        cfg,
    )
    assert d4.reason == RoutingReason.TABLE_DETECTED.value


def test_route_document_and_tier_cost() -> None:
    """Verify route_document preserves page order and tier_cost respects custom config."""
    cfg = RouterConfig(
        cost_per_page_tier0=0.0002,
        cost_per_page_tier1=0.0020,
        cost_per_page_tier2=0.0200,
    )
    assert tier_cost(Tier.TIER0_NATIVE, cfg) == 0.0002
    assert tier_cost(Tier.TIER1_LAYOUT, cfg) == 0.0020
    assert tier_cost(Tier.TIER2_HEAVY, cfg) == 0.0200

    feats = [
        _make_features(page_num=1),
        _make_features(page_num=2, has_tables_hint=True),
        _make_features(page_num=3, image_coverage=0.9, char_count=0, image_count=1),
    ]
    decisions = route_document(feats, cfg)
    assert [d.page_num for d in decisions] == [1, 2, 3]
    assert [d.tier for d in decisions] == [
        Tier.TIER0_NATIVE,
        Tier.TIER1_LAYOUT,
        Tier.TIER2_HEAVY,
    ]
    assert [d.estimated_cost_usd for d in decisions] == [0.0002, 0.0020, 0.0200]
