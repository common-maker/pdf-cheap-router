"""Tier 2 heavy OCR / Vision LLM / LlamaParse page parser with tenacity retries."""

from __future__ import annotations

import base64
import json
import re
import tempfile
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pymupdf
import tenacity

from pdf_router.config import RouterConfig
from pdf_router.inspector import compute_garbled_ratio
from pdf_router.parsers.base import (
    BasePageParser,
    PageParseOutput,
    extract_html_tables,
    normalize_nfc,
    open_pymupdf_page,
)
from pdf_router.parsers.tier1_layout import Tier1LayoutParser
from pdf_router.schemas import PageFeatures, Tier

_VISION_PROMPT = (
    "Transcribe all content from this PDF page image accurately into Markdown. "
    "Preserve all Vietnamese and English diacritics verbatim, maintain reading order, "
    "and format any tables as clean HTML <table><thead><tr><th>...</th></tr></thead>"
    "<tbody><tr><td>...</td></tr></tbody></table> blocks."
)

_NON_RETRYABLE_ERROR_TYPES = (
    ImportError,
    ValueError,
    TypeError,
    KeyError,
    AttributeError,
    PermissionError,
    FileNotFoundError,
    FileExistsError,
    IsADirectoryError,
    NotADirectoryError,
)

_NON_RETRYABLE_HTTP_CODES = {400, 401, 403, 404, 422}
_RETRYABLE_HTTP_CODES = {408, 429, 500, 502, 503, 504}


def _extract_http_status_code(exc: BaseException) -> int | None:
    """Best-effort extraction of HTTP status code from provider or HTTP exceptions."""
    for attr in ("status_code", "code", "status"):
        val = getattr(exc, attr, None)
        if isinstance(val, int):
            return val
    response = getattr(exc, "response", None)
    if response is not None:
        val = getattr(response, "status_code", None)
        if isinstance(val, int):
            return val
    return None


def _is_transient_tier2_error(exc: BaseException) -> bool:
    """Return True only for transient network/timeout/429/5xx errors; never auth/config errors."""
    if isinstance(exc, _NON_RETRYABLE_ERROR_TYPES):
        return False

    status_code = _extract_http_status_code(exc)
    if status_code is not None:
        if status_code in _NON_RETRYABLE_HTTP_CODES:
            return False
        if status_code in _RETRYABLE_HTTP_CODES:
            return True

    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True

    cls_name = type(exc).__name__.lower()
    non_retryable_names = (
        "auth",
        "permission",
        "forbidden",
        "unauthorized",
        "notfound",
        "badrequest",
        "invalid",
        "validation",
    )
    if any(token in cls_name for token in non_retryable_names):
        return False

    retryable_names = (
        "ratelimit",
        "rate_limit",
        "toomanyrequests",
        "timeout",
        "timedout",
        "apiconnection",
        "connection",
        "serviceunavailable",
        "internalservererror",
        "servererror",
        "transient",
        "resourceexhausted",
    )
    if any(token in cls_name for token in retryable_names):
        return True

    if isinstance(exc, OSError):
        return True

    msg = str(exc).lower()
    if any(code in msg for code in ("400", "401", "403", "404")):
        return False

    transient_keywords = (
        "429",
        "rate limit",
        "too many requests",
        "resource exhausted",
        "timed out",
        "timeout",
        "500",
        "502",
        "503",
        "504",
        "temporarily unavailable",
        "service unavailable",
        "connection reset",
        "connection aborted",
    )
    return any(kw in msg for kw in transient_keywords)


def _decode_mojibake_segment(segment: str) -> str:
    """Attempt Latin-1 or CP1252 -> UTF-8 recovery on a single string segment."""
    for encoding in ("latin-1", "cp1252"):
        try:
            decoded = segment.encode(encoding).decode("utf-8")
            if decoded:
                return decoded
        except (UnicodeEncodeError, UnicodeDecodeError):
            continue
    return segment


def _try_recover_mojibake(text: str) -> str:
    """Attempt line-level then token-level UTF-8-as-Latin-1/CP1252 mojibake recovery."""
    recovered_lines: list[str] = []
    for line in text.splitlines():
        whole = _decode_mojibake_segment(line)
        if whole != line:
            recovered_lines.append(whole)
            continue

        parts = re.split(r"(\s+)", line)
        recovered_parts = [
            _decode_mojibake_segment(part) if part and not part.isspace() else part
            for part in parts
        ]
        recovered_lines.append("".join(recovered_parts))

    return "\n".join(recovered_lines)


def _extract_mock_sidecar_from_page(
    doc: pymupdf.Document,
    page: pymupdf.Page,
    page_num: int,
    raw_text: str,
) -> str | None:
    """Check /Annots (Text/FreeText), embedded mock sidecar files, or text sidecar markers."""
    for annot in page.annots() or []:
        info = annot.info or {}
        content = (info.get("content") or "").strip()
        if not content:
            continue
        if content.startswith("pdf-router-mock:"):
            return content[len("pdf-router-mock:") :].strip()
        annot_type = annot.type[1] if annot.type and len(annot.type) > 1 else ""
        if annot_type in {"Text", "FreeText"}:
            return content

    try:
        emb_names = set(doc.embfile_names())
    except Exception:
        emb_names = set()

    for candidate in (f"pdf-router-mock-page-{page_num}.txt", f"pdf-router-mock-{page_num}.txt"):
        if candidate in emb_names:
            payload = doc.embfile_get(candidate).decode("utf-8", errors="replace").strip()
            if payload:
                return payload

    if "pdf-router-mock.json" in emb_names:
        try:
            mapping = json.loads(doc.embfile_get("pdf-router-mock.json").decode("utf-8"))
            if isinstance(mapping, dict) and str(page_num) in mapping:
                return str(mapping[str(page_num)]).strip()
        except Exception:
            pass

    stripped = raw_text.lstrip()
    if stripped.startswith("pdf-router-mock:"):
        return stripped[len("pdf-router-mock:") :].strip()

    return None


def _detect_hidden_or_scanned_fallback(
    page: pymupdf.Page,
    raw_text: str,
    config: RouterConfig,
) -> tuple[int, bool]:
    """Compute ``(image_count, is_scanned_or_hidden)`` when PageFeatures was not provided."""
    images = page.get_image_info(xrefs=False)
    image_count = len(images)
    page_area = float(page.rect.get_area())
    if page_area > 0 and images:
        covered = sum((pymupdf.Rect(img["bbox"]) & page.rect).get_area() for img in images)
        image_coverage = min(1.0, max(0.0, covered / page_area))
    else:
        image_coverage = 0.0

    char_count = len(raw_text.strip())
    hidden_ocr = False
    if config.enable_extended_encoding_check and image_coverage >= 0.50 and char_count > 0:
        for block in page.get_text("dict").get("blocks", []):
            if block.get("type") != 0:
                continue
            for line in block.get("lines", []):
                for span in line.get("spans", []):
                    if not (span.get("text") or "").strip():
                        continue
                    alpha = span.get("alpha", 255)
                    color = span.get("color", 0)
                    size = float(span.get("size", 12.0))
                    if alpha == 0 or (alpha > 0 and color == 0xFFFFFF) or size < 3.0:
                        hidden_ocr = True
                        break
                if hidden_ocr:
                    break
            if hidden_ocr:
                break

    is_scanned = (
        hidden_ocr
        or (
            image_coverage >= config.scanned_image_coverage_threshold
            and char_count < config.scanned_max_chars
        )
        or (
            char_count < config.image_only_max_chars
            and image_count >= config.image_only_min_images
        )
    )
    return image_count, is_scanned


class Tier2HeavyParser(BasePageParser):
    """Tier 2 heavy parser supporting offline mock, Vision LLMs (Gemini/OpenAI), and LlamaParse."""

    tier = Tier.TIER2_HEAVY

    def __init__(
        self,
        config: RouterConfig | None = None,
        mock_ocr_fn: Callable[[pymupdf.Page, int], str] | None = None,
    ) -> None:
        super().__init__(config)
        self.mock_ocr_fn = mock_ocr_fn
        tier1_cfg = self.config.model_copy(update={"tier1_backend": "pdfplumber"})
        self._tier1_fallback = Tier1LayoutParser(tier1_cfg)
        self._client_lock = threading.Lock()
        self._gemini_client: Any | None = None
        self._openai_client: Any | None = None
        self._llamaparse_client: Any | None = None

    def _get_gemini_client(self) -> tuple[Any, Any]:
        with self._client_lock:
            try:
                from google import genai
                from google.genai import types
            except ImportError as exc:
                raise ImportError(
                    "Gemini backend requires optional extra: "
                    "pip install 'pdf-cheap-router[gemini]'"
                ) from exc
            if self._gemini_client is None:
                self._gemini_client = genai.Client()
            return self._gemini_client, types

    def _get_openai_client(self) -> Any:
        with self._client_lock:
            try:
                from openai import OpenAI
            except ImportError as exc:
                raise ImportError(
                    "OpenAI backend requires optional extra: "
                    "pip install 'pdf-cheap-router[openai]'"
                ) from exc
            if self._openai_client is None:
                self._openai_client = OpenAI()
            return self._openai_client

    def _get_llamaparse_client(self) -> Any:
        with self._client_lock:
            try:
                from llama_parse import LlamaParse
            except ImportError as exc:
                raise ImportError(
                    "LlamaParse backend requires optional extra: "
                    "pip install 'pdf-cheap-router[llamaparse]'"
                ) from exc
            if self._llamaparse_client is None:
                self._llamaparse_client = LlamaParse(result_type="markdown")
            return self._llamaparse_client

    def _build_retrying(self) -> tenacity.Retrying:
        return tenacity.Retrying(
            stop=tenacity.stop_after_attempt(self.config.tier2_max_retries),
            wait=tenacity.wait_exponential(
                multiplier=self.config.tier2_retry_min_wait,
                min=self.config.tier2_retry_min_wait,
                max=self.config.tier2_retry_max_wait,
            ),
            retry=tenacity.retry_if_exception(_is_transient_tier2_error),
            reraise=True,
        )

    def parse_page(
        self,
        pdf_path: Path,
        page_num: int,
        features: PageFeatures | None = None,
        doc: pymupdf.Document | None = None,
    ) -> PageParseOutput:
        backend = self.config.tier2_backend
        if backend == "mock":
            return self._parse_mock(pdf_path, page_num, features=features, doc=doc)
        if backend == "vision_llm":
            return self._parse_vision_llm(pdf_path, page_num, doc=doc)
        if backend == "llamaparse":
            return self._parse_llamaparse(pdf_path, page_num, doc=doc)
        raise ValueError(f"Unsupported tier2_backend: {backend!r}")

    def _parse_mock(
        self,
        pdf_path: Path,
        page_num: int,
        features: PageFeatures | None = None,
        doc: pymupdf.Document | None = None,
    ) -> PageParseOutput:
        if self.config.tier2_mock_latency_ms > 0:
            time.sleep(self.config.tier2_mock_latency_ms / 1000.0)

        with open_pymupdf_page(
            pdf_path, page_num, doc=doc, password=self.config.pdf_password
        ) as (active_doc, page):
            if self.mock_ocr_fn is not None:
                text = normalize_nfc(self.mock_ocr_fn(page, page_num)).strip()
                return PageParseOutput(markdown=text, tables_html=extract_html_tables(text))

            raw_text = page.get_text("text")

            sidecar = _extract_mock_sidecar_from_page(active_doc, page, page_num, raw_text)
            if sidecar is not None:
                text = normalize_nfc(sidecar).strip()
                return PageParseOutput(markdown=text, tables_html=extract_html_tables(text))

            raw_garbled = compute_garbled_ratio(
                raw_text,
                extended=self.config.enable_extended_encoding_check,
            )
            feat_garbled = features.garbled_ratio if features is not None else 0.0
            garbled_ratio = max(raw_garbled, feat_garbled)

            if features is not None:
                image_count = features.image_count
                is_scanned_or_hidden = (
                    features.hidden_ocr_layer_suspected
                    or (
                        features.image_coverage >= self.config.scanned_image_coverage_threshold
                        and features.char_count < self.config.scanned_max_chars
                    )
                    or (
                        features.char_count < self.config.image_only_max_chars
                        and features.image_count >= self.config.image_only_min_images
                    )
                )
            else:
                image_count, is_scanned_or_hidden = _detect_hidden_or_scanned_fallback(
                    page, raw_text, self.config
                )

            if (
                not is_scanned_or_hidden
                and raw_text.strip()
                and garbled_ratio >= self.config.garbled_ratio_threshold
            ):
                recovered = normalize_nfc(_try_recover_mojibake(raw_text)).strip()
                if (
                    recovered
                    and compute_garbled_ratio(
                        recovered,
                        extended=self.config.enable_extended_encoding_check,
                    )
                    < self.config.garbled_ratio_threshold
                ):
                    return PageParseOutput(
                        markdown=recovered,
                        tables_html=extract_html_tables(recovered),
                    )

            if (
                garbled_ratio >= self.config.garbled_ratio_threshold
                or is_scanned_or_hidden
                or not raw_text.strip()
            ):
                width = int(page.rect.width)
                height = int(page.rect.height)
                placeholder = (
                    f"[MOCK_OCR page={page_num} images={image_count} size={width}x{height}]"
                )
                return PageParseOutput(markdown=placeholder, tables_html=[])

            return self._tier1_fallback.parse_page(
                pdf_path,
                page_num,
                features=features,
                doc=active_doc,
            )

    def _parse_vision_llm(
        self,
        pdf_path: Path,
        page_num: int,
        doc: pymupdf.Document | None = None,
    ) -> PageParseOutput:
        with open_pymupdf_page(
            pdf_path, page_num, doc=doc, password=self.config.pdf_password
        ) as (_, page):
            pix = page.get_pixmap(dpi=self.config.tier2_dpi)
            png_bytes = pix.tobytes("png")

        provider = self.config.tier2_provider
        retrying = self._build_retrying()

        if provider == "gemini":
            client, types = self._get_gemini_client()
            model = self.config.tier2_model or "gemini-2.5-flash"

            def _call_gemini() -> str:
                response = client.models.generate_content(
                    model=model,
                    contents=[
                        types.Part.from_bytes(data=png_bytes, mime_type="image/png"),
                        _VISION_PROMPT,
                    ],
                )
                return response.text or ""

            raw_output = retrying(_call_gemini)

        elif provider == "openai":
            client = self._get_openai_client()
            model = self.config.tier2_model or "gpt-4o-mini"
            b64_png = base64.b64encode(png_bytes).decode("ascii")

            def _call_openai() -> str:
                response = client.chat.completions.create(
                    model=model,
                    messages=[
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": _VISION_PROMPT},
                                {
                                    "type": "image_url",
                                    "image_url": {"url": f"data:image/png;base64,{b64_png}"},
                                },
                            ],
                        }
                    ],
                )
                return response.choices[0].message.content or ""

            raw_output = retrying(_call_openai)

        else:
            raise ValueError(f"Unsupported tier2_provider: {provider!r}")

        markdown = normalize_nfc(raw_output).strip()
        return PageParseOutput(markdown=markdown, tables_html=extract_html_tables(markdown))

    def _parse_llamaparse(
        self,
        pdf_path: Path,
        page_num: int,
        doc: pymupdf.Document | None = None,
    ) -> PageParseOutput:
        parser = self._get_llamaparse_client()

        with open_pymupdf_page(
            pdf_path, page_num, doc=doc, password=self.config.pdf_password
        ) as (active_doc, _):
            single_doc = pymupdf.open()
            try:
                single_doc.insert_pdf(active_doc, from_page=page_num - 1, to_page=page_num - 1)
                pdf_bytes = single_doc.tobytes()
            finally:
                single_doc.close()

        retrying = self._build_retrying()
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            tmp.write(pdf_bytes)
            tmp_path = Path(tmp.name)

        try:
            def _call_llamaparse() -> str:
                docs = parser.load_data(str(tmp_path))
                return "\n\n".join(getattr(d, "text", str(d)) for d in docs)

            raw_output = retrying(_call_llamaparse)
        finally:
            tmp_path.unlink(missing_ok=True)

        markdown = normalize_nfc(raw_output).strip()
        return PageParseOutput(markdown=markdown, tables_html=extract_html_tables(markdown))
