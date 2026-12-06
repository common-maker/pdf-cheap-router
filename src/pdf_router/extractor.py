"""Structured business-field extractor with per-field confidence and escalation signals."""

from __future__ import annotations

import re
import unicodedata

from pydantic import BaseModel, Field

from pdf_router.adaptive import AdaptiveTemplateRegistry
from pdf_router.inspector import compute_garbled_ratio

TRACKED_FIELDS: tuple[str, ...] = (
    "doc_id",
    "doc_type",
    "vendor_name",
    "issue_date",
    "total_amount",
    "tax_code",
)

_FIELD_REGEXES: dict[str, list[re.Pattern[str]]] = {
    "doc_id": [
        re.compile(
            r"(?im)^[^\n]{0,4}(?:số chứng từ|mã hồ sơ|mã chứng từ|invoice no\.?|doc id)"
            r"\s*[:\-]\s*([^\n]+)"
        ),
    ],
    "doc_type": [
        re.compile(r"(?im)^[^\n]{0,4}(?:loại tài liệu|document type)\s*[:\-]\s*([^\n]+)"),
    ],
    "vendor_name": [
        re.compile(
            r"(?im)^[^\n]{0,4}(?:đơn vị phát hành|nhà cung cấp|vendor|company)\s*[:\-]\s*([^\n]+)"
        ),
    ],
    "issue_date": [
        re.compile(
            r"(?im)^[^\n]{0,4}(?:ngày phát hành|ngày lập|issue date|date)\s*[:\-]\s*([^\n]+)"
        ),
    ],
    "total_amount": [
        re.compile(
            r"(?im)^[^\n]{0,4}(?:tổng cộng|tổng tiền|tổng giá trị|total amount|total)"
            r"\s*[:\-]\s*([^\n]+)"
        ),
    ],
    "tax_code": [
        re.compile(r"(?im)^[^\n]{0,4}(?:mã số thuế|mst|tax id|tax code)\s*[:\-]\s*([^\n]+)"),
    ],
}


class ExtractedFields(BaseModel):
    """Structured output schema for enterprise document ingestion."""

    doc_id: str | None = None
    doc_type: str | None = None
    vendor_name: str | None = None
    issue_date: str | None = None
    total_amount: str | None = None
    tax_code: str | None = None


class ExtractionResult(BaseModel):
    """Structured extraction output with per-field confidence and escalation flags."""

    fields: ExtractedFields
    field_confidences: dict[str, float] = Field(default_factory=dict)
    overall_confidence: float = Field(ge=0.0, le=1.0)
    needs_escalation: bool = False
    needs_human_review: bool = False
    applied_template_id: str | None = None
    missing_fields: list[str] = Field(default_factory=list)


def extract_structured_fields(
    text: str,
    *,
    adaptive_registry: AdaptiveTemplateRegistry | None = None,
    confidence_threshold: float = 0.80,
) -> ExtractionResult:
    """Extract structured fields with deterministic confidence scoring and adaptive templates."""
    normalized = unicodedata.normalize("NFC", text or "")
    garbled = compute_garbled_ratio(normalized, extended=True)

    values: dict[str, str | None] = {f: None for f in TRACKED_FIELDS}
    confidences: dict[str, float] = {f: 0.0 for f in TRACKED_FIELDS}
    applied_template_id: str | None = None

    # 1. Try adaptive learned templates first (if registry provided)
    if adaptive_registry is not None and normalized.strip():
        tpl_id, learned_vals = adaptive_registry.match_and_extract(normalized)
        if tpl_id and learned_vals:
            applied_template_id = tpl_id
            for field_name, val in learned_vals.items():
                if field_name in values and val:
                    values[field_name] = val
                    confidences[field_name] = max(0.0, round(0.94 - garbled, 4))

    # 2. Fill remaining fields via standard deterministic patterns
    for field_name, patterns in _FIELD_REGEXES.items():
        if values[field_name] is not None:
            continue
        for pat in patterns:
            m = pat.search(normalized)
            if m:
                val = m.group(1).strip()
                if val:
                    val_garbled = compute_garbled_ratio(val, extended=True)
                    values[field_name] = val
                    confidences[field_name] = max(0.0, round(0.95 - val_garbled * 2.0, 4))
                    break

    missing = [f for f in TRACKED_FIELDS if not values[f]]
    overall = round(sum(confidences.values()) / len(TRACKED_FIELDS), 4)
    if garbled >= 0.02:
        overall = round(overall * max(0.0, 1.0 - garbled * 3.0), 4)

    needs_escalation = overall < confidence_threshold or len(missing) > 0
    needs_human_review = overall < confidence_threshold

    return ExtractionResult(
        fields=ExtractedFields(**values),
        field_confidences=confidences,
        overall_confidence=overall,
        needs_escalation=needs_escalation,
        needs_human_review=needs_human_review,
        applied_template_id=applied_template_id,
        missing_fields=missing,
    )
