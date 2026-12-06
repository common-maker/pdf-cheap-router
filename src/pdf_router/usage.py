"""Actual token & US$ cost ledger with explicit 'chưa định giá' handling for unpriced calls."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

UNPRICED_LABEL = "chưa định giá"


class ModelRate(BaseModel):
    """Explicit measured pricing rate per 1M tokens (or per CPU page)."""

    model_id: str
    input_usd_per_1m_tokens: float | None = None
    output_usd_per_1m_tokens: float | None = None
    fixed_usd_per_page: float | None = None


class CallUsageRecord(BaseModel):
    """Measured token usage and actual cost for a single page/model call.

    Constraint: calls without an explicit price MUST have ``actual_cost_usd=None``
    and ``pricing_status='unpriced'`` — never silently coerced to 0.
    """

    page_num: int = Field(ge=1)
    tier: str
    model_id: str
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    pricing_status: Literal["priced", "unpriced"] = "unpriced"
    actual_cost_usd: float | None = Field(default=None, ge=0.0)

    @property
    def cost_display(self) -> str:
        return format_cost_usd(self.actual_cost_usd)


def format_cost_usd(cost_usd: float | None, decimals: int = 4) -> str:
    """Format a measured USD cost, returning 'chưa định giá' when unpriced (None)."""
    if cost_usd is None:
        return UNPRICED_LABEL
    return f"${cost_usd:.{decimals}f}"


class PricingRegistry:
    """Registry of explicit verified rates for measured token/page billing."""

    def __init__(self, rates: dict[str, ModelRate] | None = None) -> None:
        default_rates: dict[str, ModelRate] = {
            # Local CPU deterministic parsers (measured compute cost per page)
            "pymupdf_cpu": ModelRate(model_id="pymupdf_cpu", fixed_usd_per_page=0.0001),
            "pdfplumber_cpu": ModelRate(model_id="pdfplumber_cpu", fixed_usd_per_page=0.0005),
            # Tier 1.5 / Tier 2 Small Vision & Structured Models (per 1M tokens)
            "gemini-2.5-flash-lite": ModelRate(
                model_id="gemini-2.5-flash-lite",
                input_usd_per_1m_tokens=0.10,
                output_usd_per_1m_tokens=0.40,
            ),
            "gpt-4o-mini": ModelRate(
                model_id="gpt-4o-mini",
                input_usd_per_1m_tokens=0.15,
                output_usd_per_1m_tokens=0.60,
            ),
            # Tier 2 Heavy / Large VLM Models (per 1M tokens)
            "gemini-2.5-flash": ModelRate(
                model_id="gemini-2.5-flash",
                input_usd_per_1m_tokens=0.30,
                output_usd_per_1m_tokens=2.50,
            ),
            "gemini-2.5-pro": ModelRate(
                model_id="gemini-2.5-pro",
                input_usd_per_1m_tokens=1.25,
                output_usd_per_1m_tokens=10.00,
            ),
            "gpt-4o": ModelRate(
                model_id="gpt-4o",
                input_usd_per_1m_tokens=2.50,
                output_usd_per_1m_tokens=10.00,
            ),
            "llamaparse-high-res": ModelRate(
                model_id="llamaparse-high-res",
                fixed_usd_per_page=0.0075,
            ),
        }
        if rates:
            default_rates.update(rates)
        self._rates = default_rates

    def has_rate(self, model_id: str) -> bool:
        return model_id in self._rates

    def price_call(
        self,
        *,
        page_num: int,
        tier: str,
        model_id: str,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
    ) -> CallUsageRecord:
        """Compute actual cost from measured tokens/rate, or mark 'unpriced' if unknown."""
        total_tokens = prompt_tokens + completion_tokens
        rate = self._rates.get(model_id)
        if rate is None:
            return CallUsageRecord(
                page_num=page_num,
                tier=tier,
                model_id=model_id,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
                pricing_status="unpriced",
                actual_cost_usd=None,
            )

        if rate.fixed_usd_per_page is not None:
            cost = round(rate.fixed_usd_per_page, 8)
        elif (
            rate.input_usd_per_1m_tokens is not None
            and rate.output_usd_per_1m_tokens is not None
        ):
            in_cost = (prompt_tokens / 1_000_000.0) * rate.input_usd_per_1m_tokens
            out_cost = (completion_tokens / 1_000_000.0) * rate.output_usd_per_1m_tokens
            cost = round(in_cost + out_cost, 8)
        else:
            return CallUsageRecord(
                page_num=page_num,
                tier=tier,
                model_id=model_id,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
                pricing_status="unpriced",
                actual_cost_usd=None,
            )

        return CallUsageRecord(
            page_num=page_num,
            tier=tier,
            model_id=model_id,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            pricing_status="priced",
            actual_cost_usd=cost,
        )


class CostLedgerSummary(BaseModel):
    """Aggregated measured token and US$ cost summary across a document or golden run."""

    total_calls: int = Field(ge=0)
    priced_calls: int = Field(ge=0)
    unpriced_calls: int = Field(ge=0)
    total_prompt_tokens: int = Field(ge=0)
    total_completion_tokens: int = Field(ge=0)
    total_tokens: int = Field(ge=0)
    measured_cost_usd: float | None = None
    cost_per_page_usd: float | None = None
    cost_display: str
    cost_per_page_display: str


def summarize_usage_ledger(
    records: list[CallUsageRecord], total_pages: int
) -> CostLedgerSummary:
    """Aggregate CallUsageRecords; if any call is unpriced, flag unpriced status explicitly."""
    total_calls = len(records)
    priced = [r for r in records if r.pricing_status == "priced" and r.actual_cost_usd is not None]
    unpriced_calls = total_calls - len(priced)
    total_prompt = sum(r.prompt_tokens for r in records)
    total_completion = sum(r.completion_tokens for r in records)
    total_tokens = sum(r.total_tokens for r in records)

    if total_calls == 0 or len(priced) == 0:
        return CostLedgerSummary(
            total_calls=total_calls,
            priced_calls=0,
            unpriced_calls=unpriced_calls,
            total_prompt_tokens=total_prompt,
            total_completion_tokens=total_completion,
            total_tokens=total_tokens,
            measured_cost_usd=None,
            cost_per_page_usd=None,
            cost_display=UNPRICED_LABEL,
            cost_per_page_display=UNPRICED_LABEL,
        )

    sum_priced = round(sum(r.actual_cost_usd or 0.0 for r in priced), 6)
    per_page = round(sum_priced / max(1, total_pages), 6)

    # If mixed priced + unpriced calls exist, annotate explicitly so unpriced calls are never hidden
    if unpriced_calls > 0:
        cost_display = f"${sum_priced:.4f} (+ {unpriced_calls} lời gọi {UNPRICED_LABEL})"
        per_page_display = f"${per_page:.5f}/trang (+ {UNPRICED_LABEL})"
    else:
        cost_display = f"${sum_priced:.4f}"
        per_page_display = f"${per_page:.5f}/trang"

    return CostLedgerSummary(
        total_calls=total_calls,
        priced_calls=len(priced),
        unpriced_calls=unpriced_calls,
        total_prompt_tokens=total_prompt,
        total_completion_tokens=total_completion,
        total_tokens=total_tokens,
        measured_cost_usd=sum_priced,
        cost_per_page_usd=per_page,
        cost_display=cost_display,
        cost_per_page_display=per_page_display,
    )


class MonthlyScenarioResult(BaseModel):
    """Projected monthly cost under an explicit (monthly_pages, scan_ratio) scenario."""

    monthly_pages: int = Field(ge=1)
    scan_ratio_pct: float = Field(ge=0.0, le=100.0)
    router_monthly_usd: float | None
    all_expensive_monthly_usd: float | None
    monthly_savings_usd: float | None
    savings_pct: float | None
    router_monthly_display: str
    all_expensive_monthly_display: str


def simulate_monthly_scenarios(
    *,
    cost_per_page_cheap: float | None,
    cost_per_page_small_vlm: float | None,
    cost_per_page_large_vlm: float | None,
    volumes: list[int] | None = None,
    scan_ratios: list[float] | None = None,
    broken_ratio: float = 0.15,
) -> list[MonthlyScenarioResult]:
    """Simulate monthly cost across multiple volume x scan_ratio scenarios using measured rates."""
    vols = volumes or [10_000, 50_000, 200_000]
    scans = scan_ratios or [0.10, 0.30, 0.60]
    results: list[MonthlyScenarioResult] = []

    for vol in vols:
        for scan_r in scans:
            clean_r = max(0.0, 1.0 - scan_r - broken_ratio)
            if (
                cost_per_page_cheap is None
                or cost_per_page_small_vlm is None
                or cost_per_page_large_vlm is None
            ):
                results.append(
                    MonthlyScenarioResult(
                        monthly_pages=vol,
                        scan_ratio_pct=round(scan_r * 100.0, 1),
                        router_monthly_usd=None,
                        all_expensive_monthly_usd=None,
                        monthly_savings_usd=None,
                        savings_pct=None,
                        router_monthly_display=UNPRICED_LABEL,
                        all_expensive_monthly_display=UNPRICED_LABEL,
                    )
                )
                continue

            # Clean -> cheap CPU; broken_text -> small VLM (Tier 2a); scan -> large VLM (Tier 2b)
            router_unit = (
                clean_r * cost_per_page_cheap
                + broken_ratio * cost_per_page_small_vlm
                + scan_r * cost_per_page_large_vlm
            )
            router_mo = round(vol * router_unit, 2)
            all_exp_mo = round(vol * cost_per_page_large_vlm, 2)
            saved = round(all_exp_mo - router_mo, 2)
            saved_pct = round((saved / all_exp_mo) * 100.0, 2) if all_exp_mo > 0 else 0.0

            results.append(
                MonthlyScenarioResult(
                    monthly_pages=vol,
                    scan_ratio_pct=round(scan_r * 100.0, 1),
                    router_monthly_usd=router_mo,
                    all_expensive_monthly_usd=all_exp_mo,
                    monthly_savings_usd=saved,
                    savings_pct=saved_pct,
                    router_monthly_display=f"${router_mo:,.2f}",
                    all_expensive_monthly_display=f"${all_exp_mo:,.2f}",
                )
            )
    return results
