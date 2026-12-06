"""Post-parse quality gate for escalating degraded Tier 0/1 outputs."""

from __future__ import annotations

import re
import unicodedata

from pdf_router.config import RouterConfig
from pdf_router.inspector import compute_garbled_ratio
from pdf_router.schemas import PageFeatures, QualityCheckResult, RoutingReason

_HTML_TABLE_RE = re.compile(
    r"<table\b[^>]*>.*?<tr\b[^>]*>.*?<(?:td|th)\b.*?</table>",
    re.IGNORECASE | re.DOTALL,
)
_MD_PIPE_SEP_RE = re.compile(
    r"^\s*\|?(\s*:?-{3,}:?\s*\|)+\s*:?-{3,}:?\s*\|?\s*$"
)
_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_MD_LINE_PREFIX_RE = re.compile(r"^\s*(?:#{1,6}\s+|[-*+]\s+|>\s+)", re.MULTILINE)
_URL_OR_PATH_RE = re.compile(r"^(?:https?://|ftp://|www\.)", re.IGNORECASE)
_STRIP_PUNCT = ".,;:!?()[]{}\"'“”‘’`*_~|"

_VALID_SINGLE_CHAR_WORDS = frozenset(
    {
        "a",
        "i",
        "à",
        "á",
        "ả",
        "ã",
        "ạ",
        "â",
        "ă",
        "đ",
        "e",
        "è",
        "é",
        "ẻ",
        "ẽ",
        "ẹ",
        "ê",
        "ề",
        "ế",
        "ể",
        "ễ",
        "ệ",
        "ì",
        "í",
        "ỉ",
        "ĩ",
        "ị",
        "o",
        "ò",
        "ó",
        "ỏ",
        "õ",
        "ọ",
        "ô",
        "ồ",
        "ố",
        "ổ",
        "ỗ",
        "ộ",
        "ơ",
        "ờ",
        "ớ",
        "ở",
        "ỡ",
        "ợ",
        "u",
        "ù",
        "ú",
        "ủ",
        "ũ",
        "ụ",
        "ư",
        "ừ",
        "ứ",
        "ử",
        "ữ",
        "ự",
        "y",
        "ỳ",
        "ý",
        "ỷ",
        "ỹ",
        "ỵ",
    }
)


def has_valid_table_markup(markdown: str) -> bool:
    """Return True if markdown contains an HTML table or a Markdown pipe table."""
    if not markdown:
        return False

    if _HTML_TABLE_RE.search(markdown):
        return True

    lines = markdown.splitlines()
    for idx, line in enumerate(lines):
        if _MD_PIPE_SEP_RE.match(line):
            has_prev = idx > 0 and "|" in lines[idx - 1] and bool(lines[idx - 1].strip())
            has_next = (
                idx + 1 < len(lines)
                and "|" in lines[idx + 1]
                and bool(lines[idx + 1].strip())
            )
            if has_prev or has_next:
                return True
    return False


def _extract_word_tokens(markdown: str) -> list[str]:
    """Strip HTML tags and Markdown wrappers and return word tokens."""
    cleaned = _HTML_COMMENT_RE.sub(" ", markdown)
    cleaned = _HTML_TAG_RE.sub(" ", cleaned)
    cleaned = _MD_LINK_RE.sub(r"\1", cleaned)
    cleaned = _MD_LINE_PREFIX_RE.sub("", cleaned)

    tokens: list[str] = []
    for raw_tok in cleaned.split():
        tok = raw_tok.strip(_STRIP_PUNCT)
        if not tok:
            continue
        if _MD_PIPE_SEP_RE.match(tok) or set(tok) <= {"-", "|", ":"}:
            continue
        tokens.append(tok)
    return tokens


def compute_abnormal_word_ratio(
    markdown: str, config: RouterConfig | None = None
) -> float:
    """Compute fraction of abnormally merged words or isolated single-char fragments."""
    cfg = config or RouterConfig()
    tokens = _extract_word_tokens(unicodedata.normalize("NFC", markdown))
    if not tokens:
        return 0.0

    abnormal = 0
    for tok in tokens:
        is_url_or_path = bool(_URL_OR_PATH_RE.match(tok)) or (
            ("/" in tok or "\\" in tok) and len(tok) >= 4
        )
        if is_url_or_path:
            continue
        if len(tok) >= cfg.quality_merged_word_min_len or (
            len(tok) == 1
            and not (tok.isdigit() or tok.lower() in _VALID_SINGLE_CHAR_WORDS)
        ):
            abnormal += 1

    return abnormal / len(tokens)


def evaluate_page_quality(
    markdown: str,
    features: PageFeatures,
    config: RouterConfig | None = None,
) -> QualityCheckResult:
    """Evaluate post-parse output quality and determine escalation reasons."""
    cfg = config or RouterConfig()
    normalized = unicodedata.normalize("NFC", markdown)

    garbled_ratio = compute_garbled_ratio(
        normalized, extended=cfg.enable_extended_encoding_check
    )
    tokens = _extract_word_tokens(normalized)
    abnormal_word_ratio = compute_abnormal_word_ratio(normalized, cfg)
    table_markup = has_valid_table_markup(normalized)

    reasons: list[str] = []
    if garbled_ratio >= cfg.quality_garbled_threshold:
        reasons.append(RoutingReason.QUALITY_GARBLED_TEXT.value)

    if (
        len(tokens) >= 5
        and abnormal_word_ratio >= cfg.quality_abnormal_word_ratio_threshold
    ):
        reasons.append(RoutingReason.QUALITY_ABNORMAL_WORDS.value)

    if (
        cfg.quality_require_table_when_hinted
        and features.has_tables_hint
        and not table_markup
    ):
        reasons.append(RoutingReason.TABLE_EXTRACTION_FAILED.value)

    return QualityCheckResult(
        passed=len(reasons) == 0,
        reasons=reasons,
        garbled_ratio=round(garbled_ratio, 6),
        abnormal_word_ratio=round(abnormal_word_ratio, 6),
        has_table_markup=table_markup,
    )
