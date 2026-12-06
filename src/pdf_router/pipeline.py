"""End-to-end 3-tier PDF routing, caching, quality-gate escalation, and reassembly pipeline."""

from __future__ import annotations

import math
import re
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pdf_router.cache import PageCache, compute_file_sha256, compute_tier_cache_variant
from pdf_router.config import RouterConfig
from pdf_router.inspector import inspect_page
from pdf_router.parsers import (
    BasePageParser,
    PageParseOutput,
    Tier0NativeParser,
    Tier1LayoutParser,
    Tier2HeavyParser,
)
from pdf_router.parsers.base import open_pymupdf_document
from pdf_router.policy import route_page, tier_cost
from pdf_router.quality_gate import evaluate_page_quality
from pdf_router.schemas import (
    DocumentOutput,
    DocumentStats,
    PageFeatures,
    PageResult,
    QualityCheckResult,
    RoutingDecision,
    RoutingReason,
    Tier,
)

_PAGE_NUM_TOKEN_RE = re.compile(
    r"(?i)\b(?:trang|page|pg\.?|p\.?)\s*\d+(?:\s*(?:/|of|trên)\s*\d+)?"
)
_STANDALONE_PAGE_NUM_RE = re.compile(
    r"^[\s\-–—|]*\d+(?:\s*(?:/|of)\s*\d+)?[\s\-–—|]*$"
)
_MULTI_SPACE_RE = re.compile(r"\s+")
_TABLE_BLOCK_RE = re.compile(r"<table\b[^>]*>.*?</table>", re.IGNORECASE | re.DOTALL)
_THEAD_RE = re.compile(r"<thead\b[^>]*>(.*?)</thead>", re.IGNORECASE | re.DOTALL)
_TBODY_RE = re.compile(r"<tbody\b[^>]*>(.*?)</tbody>", re.IGNORECASE | re.DOTALL)
_TR_RE = re.compile(r"<tr\b[^>]*>.*?</tr>", re.IGNORECASE | re.DOTALL)
_CELL_RE = re.compile(r"<(?:th|td)\b[^>]*>(.*?)</(?:th|td)>", re.IGNORECASE | re.DOTALL)


def _extract_row_cells(tr_html: str) -> list[str]:
    return [_MULTI_SPACE_RE.sub(" ", c.strip()) for c in _CELL_RE.findall(tr_html)]


def stitch_cross_page_tables(pages: list[PageResult]) -> int:
    """Merge HTML tables split across consecutive pages when column counts match.

    Mutates ``pages`` in place and returns the number of stitched table continuations.
    """
    stitched = 0
    for idx in range(len(pages) - 1):
        prev_md = pages[idx].markdown.rstrip()
        next_md = pages[idx + 1].markdown.lstrip()
        if not prev_md.lower().endswith("</table>") or not next_md.lower().startswith("<table"):
            continue

        prev_matches = list(_TABLE_BLOCK_RE.finditer(prev_md))
        next_match = _TABLE_BLOCK_RE.match(next_md)
        if not prev_matches or next_match is None:
            continue

        prev_table_match = prev_matches[-1]
        if prev_table_match.end() != len(prev_md):
            continue

        prev_table = prev_table_match.group(0)
        next_table = next_match.group(0)

        prev_rows = _TR_RE.findall(prev_table)
        next_rows = _TR_RE.findall(next_table)
        if not prev_rows or not next_rows:
            continue

        prev_col_count = len(_extract_row_cells(prev_rows[0]))
        next_col_count = len(_extract_row_cells(next_rows[0]))
        if prev_col_count == 0 or prev_col_count != next_col_count:
            continue

        # Determine rows to append from next_table (skip repeated header row if identical)
        prev_head_match = _THEAD_RE.search(prev_table)
        prev_head_cells = (
            _extract_row_cells(_TR_RE.findall(prev_head_match.group(1))[0])
            if prev_head_match and _TR_RE.findall(prev_head_match.group(1))
            else _extract_row_cells(prev_rows[0])
        )

        rows_to_append: list[str] = []
        next_head_match = _THEAD_RE.search(next_table)
        next_body_match = _TBODY_RE.search(next_table)
        if next_head_match:
            head_trs = _TR_RE.findall(next_head_match.group(1))
            for tr in head_trs:
                if _extract_row_cells(tr) != prev_head_cells:
                    # Convert continuation <th> row into <td> data row
                    rows_to_append.append(
                        re.sub(r"<(/?)th\b", r"<\1td", tr, flags=re.IGNORECASE)
                    )
        if next_body_match:
            rows_to_append.extend(_TR_RE.findall(next_body_match.group(1)))
        elif not next_head_match:
            for r_idx, tr in enumerate(next_rows):
                if r_idx == 0 and _extract_row_cells(tr) == prev_head_cells:
                    continue
                rows_to_append.append(tr)

        if not rows_to_append:
            continue

        append_html = "".join(rows_to_append)
        if "</tbody>" in prev_table.lower():
            merged_table = re.sub(
                r"</tbody>",
                f"{append_html}</tbody>",
                prev_table,
                count=1,
                flags=re.IGNORECASE,
            )
        else:
            merged_table = re.sub(
                r"</table>",
                f"{append_html}</table>",
                prev_table,
                count=1,
                flags=re.IGNORECASE,
            )

        pages[idx].markdown = (
            prev_md[: prev_table_match.start()] + merged_table
        ).strip()
        pages[idx + 1].markdown = next_md[next_match.end() :].strip()
        pages[idx].tables_html = _TABLE_BLOCK_RE.findall(pages[idx].markdown)
        pages[idx + 1].tables_html = _TABLE_BLOCK_RE.findall(pages[idx + 1].markdown)
        stitched += 1

    return stitched


def _normalize_header_footer_key(line: str) -> str:
    """Normalize dynamic page-number tokens while preserving numbered headings."""
    collapsed = _MULTI_SPACE_RE.sub(" ", line.strip())
    if len(collapsed) <= 120:
        if _STANDALONE_PAGE_NUM_RE.match(collapsed):
            return "<PAGE_NUM>"
        return _PAGE_NUM_TOKEN_RE.sub("<PAGE_NUM>", collapsed)
    return collapsed


def _is_non_header_markup(stripped_line: str) -> bool:
    """Return True if a top line is structural markup (table/comment) rather than a header."""
    lower = stripped_line.lower()
    return lower.startswith("<table") or stripped_line.startswith("<!--")


def _is_non_footer_markup(stripped_line: str) -> bool:
    """Return True if a bottom line is structural markup (table/comment) rather than a footer."""
    lower = stripped_line.lower()
    return (
        lower.startswith("<table")
        or lower.startswith("</table>")
        or lower.endswith("</table>")
        or stripped_line.startswith("<!--")
    )


def strip_repeated_headers_footers(
    pages_md: list[str], config: RouterConfig | None = None
) -> tuple[list[str], int, int]:
    """Detect and strip identical top/bottom lines recurring on >=50% of pages.

    Returns ``(stripped_pages_md, headers_stripped_count, footers_stripped_count)``.
    """
    cfg = config or RouterConfig()
    total_pages = len(pages_md)
    if not cfg.enable_header_footer_stripping or total_pages < 2:
        return list(pages_md), 0, 0

    min_occurrences = max(2, math.ceil(total_pages * cfg.header_footer_min_page_ratio))

    page_lines: list[list[str]] = [md.splitlines() for md in pages_md]
    orig_non_empty: list[list[int]] = [
        [idx for idx, line in enumerate(lines) if line.strip()]
        for lines in page_lines
    ]

    # 1. Identify repeated top header lines
    top_counts: dict[str, int] = {}
    top_candidates: list[tuple[int, str] | None] = []
    for non_empty, lines in zip(orig_non_empty, page_lines, strict=True):
        if not non_empty:
            top_candidates.append(None)
            continue
        top_idx = non_empty[0]
        top_text = lines[top_idx].strip()
        if _is_non_header_markup(top_text):
            top_candidates.append(None)
            continue
        top_key = _normalize_header_footer_key(top_text)
        top_candidates.append((top_idx, top_key))
        top_counts[top_key] = top_counts.get(top_key, 0) + 1

    repeated_headers = {
        line for line, count in top_counts.items() if count >= min_occurrences
    }

    headers_stripped_count = 0
    stripped_top_indices: list[int | None] = []
    for cand in top_candidates:
        if cand is not None and cand[1] in repeated_headers:
            headers_stripped_count += 1
            stripped_top_indices.append(cand[0])
        else:
            stripped_top_indices.append(None)

    # 2. Identify repeated bottom footer lines (respecting single-line edge case)
    bottom_counts: dict[str, int] = {}
    bottom_candidates: list[tuple[int, str] | None] = []
    for non_empty, lines, top_removed_idx in zip(
        orig_non_empty, page_lines, stripped_top_indices, strict=True
    ):
        # Single-line edge case: if the page had only 1 non-empty line initially
        # (or top stripping removed its sole non-empty line), never treat as a footer.
        if len(non_empty) <= 1:
            bottom_candidates.append(None)
            continue
        remaining_non_empty = [idx for idx in non_empty if idx != top_removed_idx]
        if len(remaining_non_empty) <= 1:
            bottom_candidates.append(None)
            continue
        bot_idx = remaining_non_empty[-1]
        bot_text = lines[bot_idx].strip()
        if _is_non_footer_markup(bot_text):
            bottom_candidates.append(None)
            continue
        bot_key = _normalize_header_footer_key(bot_text)
        bottom_candidates.append((bot_idx, bot_key))
        bottom_counts[bot_key] = bottom_counts.get(bot_key, 0) + 1

    repeated_footers = {
        line for line, count in bottom_counts.items() if count >= min_occurrences
    }

    footers_stripped_count = 0
    stripped_bottom_indices: list[int | None] = []
    for cand in bottom_candidates:
        if cand is not None and cand[1] in repeated_footers:
            footers_stripped_count += 1
            stripped_bottom_indices.append(cand[0])
        else:
            stripped_bottom_indices.append(None)

    # 3. Rebuild cleaned page markdown strings
    result_pages: list[str] = []
    for orig_md, lines, top_idx, bot_idx in zip(
        pages_md, page_lines, stripped_top_indices, stripped_bottom_indices, strict=True
    ):
        if top_idx is None and bot_idx is None:
            result_pages.append(orig_md)
            continue
        drop_indices = {idx for idx in (top_idx, bot_idx) if idx is not None}
        kept_lines = [line for idx, line in enumerate(lines) if idx not in drop_indices]
        cleaned = unicodedata.normalize("NFC", "\n".join(kept_lines)).strip()
        result_pages.append(cleaned)

    return result_pages, headers_stripped_count, footers_stripped_count


@dataclass
class _PendingPageState:
    page_num: int
    features: PageFeatures
    initial_tier: Tier
    final_tier: Tier
    routing_reason: str
    escalated: bool = False
    escalation_reason: str | None = None
    initial_cache_hit: bool = False
    tier2_cache_hit: bool = False
    parse_ms: float = 0.0
    quality: QualityCheckResult | None = None
    output: PageParseOutput | None = None
    initial_output: PageParseOutput | None = None
    needs_tier2: bool = False
    budget_downgraded: bool = False
    status: Literal["ok", "fallback", "failed"] = "ok"
    error: str | None = None


class PDFRouterPipeline:
    """Orchestrates inspection, cheap-first routing, caching, quality gate, and assembly."""

    def __init__(
        self,
        config: RouterConfig | None = None,
        parsers: dict[Tier, BasePageParser] | None = None,
    ) -> None:
        self.config = config or RouterConfig()
        self.cache = PageCache(self.config.cache_dir)

        default_parsers: dict[Tier, BasePageParser] = {
            Tier.TIER0_NATIVE: Tier0NativeParser(self.config),
            Tier.TIER1_LAYOUT: Tier1LayoutParser(self.config),
            Tier.TIER2_HEAVY: Tier2HeavyParser(self.config),
        }
        if parsers:
            default_parsers.update(parsers)
        self.parsers = default_parsers

    def inspect_pdf(self, pdf_path: Path) -> tuple[list[RoutingDecision], DocumentStats]:
        """Dry-run inspect and route all pages of a PDF without invoking parsers."""
        path = Path(pdf_path)
        if not path.is_file():
            raise FileNotFoundError(f"PDF file not found: {path}")

        t0 = time.perf_counter()
        decisions: list[RoutingDecision] = []
        with open_pymupdf_document(path, password=self.config.pdf_password) as doc:
            for idx, page in enumerate(doc):
                features = inspect_page(page, idx + 1, self.config)
                decisions.append(route_page(features, self.config))

        total_elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 4)
        total_pages = len(decisions)

        tier_counts: dict[str, int] = {
            Tier.TIER0_NATIVE.value: 0,
            Tier.TIER1_LAYOUT.value: 0,
            Tier.TIER2_HEAVY.value: 0,
        }
        for decision in decisions:
            tier_counts[decision.tier.value] += 1

        total_inspect_ms = round(sum(d.features.inspect_ms for d in decisions), 4)
        estimated_cost_usd = round(sum(d.estimated_cost_usd for d in decisions), 6)
        all_tier2_baseline_cost_usd = round(total_pages * self.config.cost_per_page_tier2, 6)
        cost_savings_pct = (
            round(
                ((all_tier2_baseline_cost_usd - estimated_cost_usd) / all_tier2_baseline_cost_usd)
                * 100.0,
                2,
            )
            if all_tier2_baseline_cost_usd > 0
            else 0.0
        )

        stats = DocumentStats(
            total_pages=total_pages,
            tier_counts=tier_counts,
            escalated_pages=0,
            cache_hits=0,
            total_inspect_ms=total_inspect_ms,
            total_parse_ms=0.0,
            total_elapsed_ms=total_elapsed_ms,
            estimated_cost_usd=estimated_cost_usd,
            all_tier2_baseline_cost_usd=all_tier2_baseline_cost_usd,
            cost_savings_pct=cost_savings_pct,
            headers_stripped_count=0,
            footers_stripped_count=0,
        )
        return decisions, stats

    def _run_tier2_job(
        self,
        path: Path,
        pdf_sha256: str,
        state: _PendingPageState,
        tier2_variant: str,
    ) -> None:
        """Execute Tier 2 parsing for one page with error isolation and optional fallback."""
        t_start = time.perf_counter()
        try:
            output = self.parsers[Tier.TIER2_HEAVY].parse_page(
                path,
                state.page_num,
                features=state.features,
                doc=None,
            )
            if self.config.cache_enabled:
                self.cache.set(
                    pdf_sha256,
                    state.page_num,
                    Tier.TIER2_HEAVY,
                    output,
                    variant=tier2_variant,
                )
            state.output = output
            state.status = "ok"
            state.error = None
        except Exception as exc:
            if self.config.fail_fast:
                raise
            state.error = f"{type(exc).__name__}: {exc}"
            if self.config.fallback_on_tier2_error:
                if state.initial_output is not None:
                    state.output = state.initial_output
                    state.final_tier = state.initial_tier
                    state.status = "fallback"
                else:
                    try:
                        state.output = self.parsers[Tier.TIER0_NATIVE].parse_page(
                            path,
                            state.page_num,
                            features=state.features,
                            doc=None,
                        )
                        state.final_tier = Tier.TIER0_NATIVE
                        state.status = "fallback"
                    except Exception:
                        state.output = PageParseOutput(markdown="", tables_html=[])
                        state.status = "failed"
            else:
                state.output = PageParseOutput(markdown="", tables_html=[])
                state.status = "failed"
        finally:
            state.parse_ms += (time.perf_counter() - t_start) * 1000.0

    def parse_pdf(self, pdf_path: Path, force_tier: Tier | None = None) -> DocumentOutput:
        """Inspect, route, parse, quality-check, cache, and reassemble a PDF document."""
        path = Path(pdf_path)
        if not path.is_file():
            raise FileNotFoundError(f"PDF file not found: {path}")

        t_doc_start = time.perf_counter()
        pdf_sha256 = compute_file_sha256(path)
        tier2_variant = compute_tier_cache_variant(Tier.TIER2_HEAVY, self.config)
        states: list[_PendingPageState] = []

        # Pass 1: Fast CPU inspection, Tier 0/1 parsing (reusing shared handles), and cache lookup
        with (
            open_pymupdf_document(path, password=self.config.pdf_password) as doc,
            self.parsers[Tier.TIER1_LAYOUT].document_session(path),
        ):
            total_pages = doc.page_count
            for idx, page in enumerate(doc):
                page_num = idx + 1
                features = inspect_page(page, page_num, self.config)

                if force_tier is not None:
                    initial_tier = force_tier
                    routing_reason = RoutingReason.FORCED_TIER.value
                else:
                    decision = route_page(features, self.config)
                    initial_tier = decision.tier
                    routing_reason = decision.reason

                state = _PendingPageState(
                    page_num=page_num,
                    features=features,
                    initial_tier=initial_tier,
                    final_tier=initial_tier,
                    routing_reason=routing_reason,
                )

                if initial_tier == Tier.TIER2_HEAVY:
                    t_c = time.perf_counter()
                    cached_t2 = (
                        self.cache.get(
                            pdf_sha256,
                            page_num,
                            Tier.TIER2_HEAVY,
                            variant=tier2_variant,
                        )
                        if self.config.cache_enabled
                        else None
                    )
                    if cached_t2 is not None:
                        state.initial_cache_hit = True
                        state.output = cached_t2
                        state.parse_ms += (time.perf_counter() - t_c) * 1000.0
                    else:
                        state.needs_tier2 = True
                else:
                    t_parse_start = time.perf_counter()
                    initial_variant = compute_tier_cache_variant(initial_tier, self.config)
                    parse_output = (
                        self.cache.get(
                            pdf_sha256,
                            page_num,
                            initial_tier,
                            variant=initial_variant,
                        )
                        if self.config.cache_enabled
                        else None
                    )
                    if parse_output is not None:
                        state.initial_cache_hit = True
                    else:
                        parse_output = self.parsers[initial_tier].parse_page(
                            path,
                            page_num,
                            features=features,
                            doc=doc,
                        )
                        if self.config.cache_enabled:
                            self.cache.set(
                                pdf_sha256,
                                page_num,
                                initial_tier,
                                parse_output,
                                variant=initial_variant,
                            )
                    state.parse_ms += (time.perf_counter() - t_parse_start) * 1000.0
                    state.initial_output = parse_output
                    state.output = parse_output

                    if force_tier is None and self.config.enable_quality_gate:
                        quality = evaluate_page_quality(
                            parse_output.markdown,
                            features,
                            self.config,
                        )
                        state.quality = quality
                        if not quality.passed:
                            state.escalated = True
                            state.final_tier = Tier.TIER2_HEAVY
                            state.escalation_reason = ",".join(quality.reasons)

                            t_c2 = time.perf_counter()
                            cached_t2 = (
                                self.cache.get(
                                    pdf_sha256,
                                    page_num,
                                    Tier.TIER2_HEAVY,
                                    variant=tier2_variant,
                                )
                                if self.config.cache_enabled
                                else None
                            )
                            if cached_t2 is not None:
                                state.tier2_cache_hit = True
                                state.output = cached_t2
                                state.parse_ms += (time.perf_counter() - t_c2) * 1000.0
                            else:
                                state.needs_tier2 = True

                states.append(state)

        # Budget guardrail: cap uncached Tier 2 jobs when max_cost_usd would be exceeded
        tier2_jobs = [st for st in states if st.needs_tier2]
        if tier2_jobs and self.config.max_cost_usd is not None:
            already_spent = sum(
                0.0
                if (st.initial_cache_hit or st.initial_tier == Tier.TIER2_HEAVY)
                else tier_cost(st.initial_tier, self.config)
                for st in states
            )
            remaining_budget = max(0.0, self.config.max_cost_usd - already_spent)
            t2_unit = self.config.cost_per_page_tier2
            allowed_t2 = (
                len(tier2_jobs)
                if t2_unit <= 0
                else int((remaining_budget + 1e-12) // t2_unit)
            )
            if allowed_t2 < len(tier2_jobs):
                # Prioritize highest-severity pages (scanned/image-only, garbled ratio, img cov)
                def _severity_key(st: _PendingPageState) -> tuple[int, float, float, int]:
                    severe_scan = (
                        1
                        if st.routing_reason
                        in {
                            RoutingReason.SCANNED_PAGE.value,
                            RoutingReason.IMAGE_ONLY_PAGE.value,
                        }
                        else 0
                    )
                    return (
                        severe_scan,
                        st.features.garbled_ratio,
                        st.features.image_coverage,
                        -st.page_num,
                    )

                ranked = sorted(tier2_jobs, key=_severity_key, reverse=True)
                kept_set = {st.page_num for st in ranked[:allowed_t2]}
                downgraded = [st for st in tier2_jobs if st.page_num not in kept_set]
                tier2_jobs = [st for st in tier2_jobs if st.page_num in kept_set]

                for st in downgraded:
                    st.needs_tier2 = False
                    st.budget_downgraded = True
                    st.status = "fallback"
                    st.error = (
                        f"{RoutingReason.BUDGET_CAP_DOWNGRADED.value}: "
                        f"exceeded max_cost_usd=${self.config.max_cost_usd:.4f}"
                    )
                    if st.initial_output is not None:
                        st.output = st.initial_output
                        st.final_tier = st.initial_tier
                    else:
                        st.output = self.parsers[Tier.TIER0_NATIVE].parse_page(
                            path,
                            st.page_num,
                            features=st.features,
                            doc=None,
                        )
                        st.final_tier = Tier.TIER0_NATIVE

        # Pass 2: Run uncached Tier 2 pages (direct + escalated) concurrently
        if tier2_jobs:
            max_workers = max(1, min(self.config.tier2_max_workers, len(tier2_jobs)))
            if max_workers == 1:
                for st in tier2_jobs:
                    self._run_tier2_job(path, pdf_sha256, st, tier2_variant)
            else:
                with ThreadPoolExecutor(max_workers=max_workers) as executor:
                    futures = [
                        executor.submit(self._run_tier2_job, path, pdf_sha256, st, tier2_variant)
                        for st in tier2_jobs
                    ]
                    for fut in as_completed(futures):
                        fut.result()

        # Pass 3: Materialize PageResult list in strict 1..N order
        pages: list[PageResult] = []
        for st in states:
            page_output = st.output or PageParseOutput(markdown="", tables_html=[])
            page_cache_hit = st.tier2_cache_hit if st.escalated else st.initial_cache_hit

            tier2_succeeded = st.final_tier == Tier.TIER2_HEAVY and st.status == "ok"
            if st.escalated:
                base_cost = (
                    0.0 if st.initial_cache_hit else tier_cost(st.initial_tier, self.config)
                )
                esc_cost = (
                    0.0
                    if (st.tier2_cache_hit or not tier2_succeeded)
                    else tier_cost(Tier.TIER2_HEAVY, self.config)
                )
                cost_usd = base_cost + esc_cost
            elif st.initial_tier == Tier.TIER2_HEAVY:
                if st.initial_cache_hit:
                    cost_usd = 0.0
                elif tier2_succeeded:
                    cost_usd = tier_cost(Tier.TIER2_HEAVY, self.config)
                elif st.status == "fallback":
                    cost_usd = tier_cost(st.final_tier, self.config)
                else:
                    cost_usd = 0.0
            else:
                cost_usd = (
                    0.0 if st.initial_cache_hit else tier_cost(st.initial_tier, self.config)
                )

            pages.append(
                PageResult(
                    page_num=st.page_num,
                    initial_tier=st.initial_tier,
                    final_tier=st.final_tier,
                    routing_reason=st.routing_reason,
                    escalated=st.escalated,
                    escalation_reason=st.escalation_reason,
                    status=st.status,
                    error=st.error,
                    cache_hit=page_cache_hit,
                    markdown=page_output.markdown,
                    tables_html=list(page_output.tables_html),
                    inspect_ms=st.features.inspect_ms,
                    parse_ms=round(st.parse_ms, 4),
                    cost_usd=round(cost_usd, 6),
                    quality=st.quality,
                    features=st.features,
                )
            )

        # Document-level RAG post-processing: strip repeated headers & footers
        stripped_pages_md, headers_stripped_count, footers_stripped_count = (
            strip_repeated_headers_footers(
                [p.markdown for p in pages],
                self.config,
            )
        )
        for page_result, clean_md in zip(pages, stripped_pages_md, strict=True):
            page_result.markdown = clean_md

        stitched_tables_count = (
            stitch_cross_page_tables(pages)
            if self.config.enable_cross_page_table_stitching
            else 0
        )

        # Assemble ordered Markdown with provenance markers
        page_sections: list[str] = []
        for p in pages:
            marker = (
                f"<!-- page: {p.page_num} | tier: {p.final_tier.value} "
                f"| reason: {p.routing_reason} -->"
            )
            if p.markdown:
                page_sections.append(f"{marker}\n{p.markdown}")
            else:
                page_sections.append(marker)
        assembled_markdown = unicodedata.normalize("NFC", "\n\n".join(page_sections))

        total_elapsed_ms = round((time.perf_counter() - t_doc_start) * 1000.0, 4)

        tier_counts: dict[str, int] = {
            Tier.TIER0_NATIVE.value: 0,
            Tier.TIER1_LAYOUT.value: 0,
            Tier.TIER2_HEAVY.value: 0,
        }
        for p in pages:
            tier_counts[p.final_tier.value] += 1

        escalated_pages = sum(1 for p in pages if p.escalated)
        fallback_pages = sum(1 for p in pages if p.status == "fallback")
        failed_pages = sum(1 for p in pages if p.status == "failed")
        budget_downgraded_pages = sum(1 for st in states if st.budget_downgraded)
        cache_hits = sum(1 for p in pages if p.cache_hit)
        total_inspect_ms = round(sum(p.inspect_ms for p in pages), 4)
        total_parse_ms = round(sum(p.parse_ms for p in pages), 4)
        estimated_cost_usd = round(sum(p.cost_usd for p in pages), 6)
        all_tier2_baseline_cost_usd = round(total_pages * self.config.cost_per_page_tier2, 6)
        cost_savings_pct = (
            round(
                ((all_tier2_baseline_cost_usd - estimated_cost_usd) / all_tier2_baseline_cost_usd)
                * 100.0,
                2,
            )
            if all_tier2_baseline_cost_usd > 0
            else 0.0
        )

        stats = DocumentStats(
            total_pages=total_pages,
            tier_counts=tier_counts,
            escalated_pages=escalated_pages,
            fallback_pages=fallback_pages,
            failed_pages=failed_pages,
            budget_downgraded_pages=budget_downgraded_pages,
            stitched_tables_count=stitched_tables_count,
            cache_hits=cache_hits,
            total_inspect_ms=total_inspect_ms,
            total_parse_ms=total_parse_ms,
            total_elapsed_ms=total_elapsed_ms,
            estimated_cost_usd=estimated_cost_usd,
            all_tier2_baseline_cost_usd=all_tier2_baseline_cost_usd,
            cost_savings_pct=cost_savings_pct,
            headers_stripped_count=headers_stripped_count,
            footers_stripped_count=footers_stripped_count,
        )

        return DocumentOutput(
            source_path=str(path),
            pdf_sha256=pdf_sha256,
            total_pages=total_pages,
            markdown=assembled_markdown,
            pages=pages,
            stats=stats,
        )
