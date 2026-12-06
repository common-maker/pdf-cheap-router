"""Table-safe RAG semantic chunker emitting JSONL chunks with page and heading provenance."""

from __future__ import annotations

import json
import re
from pathlib import Path

from pydantic import BaseModel, Field

from pdf_router.schemas import DocumentOutput

_HTML_TABLE_SPLIT_RE = re.compile(
    r"(<table\b[^>]*>.*?</table>)",
    flags=re.IGNORECASE | re.DOTALL,
)
_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+(.+?)\s*$")


class RAGChunk(BaseModel):
    """Atomic RAG chunk preserving page range, section heading, tier provenance, and tables."""

    chunk_id: str
    chunk_index: int = Field(ge=0)
    source_path: str
    page_start: int = Field(ge=1)
    page_end: int = Field(ge=1)
    section_heading: str | None = None
    tiers: list[str] = Field(default_factory=list)
    has_table: bool = False
    char_count: int = Field(ge=0)
    text: str


def _split_page_into_atomic_units(markdown: str) -> list[tuple[str, bool]]:
    """Split a page's Markdown into (unit_text, is_table) without ever splitting HTML tables."""
    if not markdown or not markdown.strip():
        return []

    units: list[tuple[str, bool]] = []
    parts = _HTML_TABLE_SPLIT_RE.split(markdown)
    for part in parts:
        stripped = part.strip()
        if not stripped:
            continue
        if stripped.lower().startswith("<table") and stripped.lower().endswith("</table>"):
            units.append((stripped, True))
        else:
            for para in re.split(r"\n{2,}", stripped):
                p_clean = para.strip()
                if p_clean:
                    units.append((p_clean, False))
    return units


def chunk_document(
    doc_output: DocumentOutput,
    max_chars: int = 1200,
    overlap_chars: int = 150,
) -> list[RAGChunk]:
    """Chunk a DocumentOutput into RAG-ready chunks without ever splitting <table> blocks."""
    if max_chars < 100:
        raise ValueError(f"max_chars must be >= 100, got {max_chars}")
    if overlap_chars < 0 or overlap_chars >= max_chars:
        raise ValueError("overlap_chars must satisfy 0 <= overlap_chars < max_chars")

    source_name = Path(doc_output.source_path).stem or "doc"
    chunks: list[RAGChunk] = []

    buf_texts: list[str] = []
    buf_pages: list[int] = []
    buf_tiers: list[str] = []
    buf_has_table = False
    buf_heading: str | None = None
    current_heading: str | None = None

    def _flush() -> None:
        nonlocal buf_texts, buf_pages, buf_tiers, buf_has_table, buf_heading
        if not buf_texts:
            return
        text = "\n\n".join(buf_texts).strip()
        if not text:
            buf_texts = []
            buf_pages = []
            buf_tiers = []
            buf_has_table = False
            return
        idx = len(chunks)
        unique_tiers = list(dict.fromkeys(buf_tiers))
        chunks.append(
            RAGChunk(
                chunk_id=f"{source_name}_chunk_{idx:04d}",
                chunk_index=idx,
                source_path=doc_output.source_path,
                page_start=min(buf_pages),
                page_end=max(buf_pages),
                section_heading=buf_heading,
                tiers=unique_tiers,
                has_table=buf_has_table,
                char_count=len(text),
                text=text,
            )
        )
        # Keep short prose overlap only when the previous chunk did not end with a table
        carry_text = ""
        if overlap_chars > 0 and not buf_has_table and len(text) > overlap_chars:
            tail = text[-overlap_chars:].lstrip()
            if tail:
                carry_text = tail
        last_page = buf_pages[-1]
        last_tier = buf_tiers[-1]

        buf_texts = [carry_text] if carry_text else []
        buf_pages = [last_page] if carry_text else []
        buf_tiers = [last_tier] if carry_text else []
        buf_has_table = False
        buf_heading = current_heading

    for page in doc_output.pages:
        units = _split_page_into_atomic_units(page.markdown)
        tier_val = page.final_tier.value

        for unit_text, is_table in units:
            if not is_table:
                first_line = unit_text.splitlines()[0]
                m_head = _HEADING_RE.match(first_line)
                if m_head:
                    # Start a fresh chunk at a new heading if buffer already has substantial text
                    if buf_texts and sum(len(t) for t in buf_texts) >= max_chars // 3:
                        _flush()
                    current_heading = m_head.group(1).strip()
                    if not buf_texts:
                        buf_heading = current_heading

            current_len = sum(len(t) for t in buf_texts) + max(0, len(buf_texts) - 1) * 2

            if is_table:
                # Never split a table. Flush prose first if adding table exceeds max_chars.
                if buf_texts and (current_len + 2 + len(unit_text) > max_chars):
                    _flush()
                    # Clear overlap before an atomic table so the table chunk stays clean
                    buf_texts = []
                    buf_pages = []
                    buf_tiers = []
                    buf_has_table = False
                    buf_heading = current_heading

                if not buf_texts:
                    buf_heading = current_heading
                buf_texts.append(unit_text)
                buf_pages.append(page.page_num)
                buf_tiers.append(tier_val)
                buf_has_table = True

                # Emit immediately as an atomic chunk when the table itself >= max_chars
                if len(unit_text) >= max_chars:
                    _flush()
                    buf_texts = []
                    buf_pages = []
                    buf_tiers = []
                    buf_has_table = False
                continue

            # Regular prose paragraph
            if buf_texts and (current_len + 2 + len(unit_text) > max_chars):
                _flush()

            if not buf_texts:
                buf_heading = current_heading
            buf_texts.append(unit_text)
            buf_pages.append(page.page_num)
            buf_tiers.append(tier_val)

    _flush()
    return chunks


def write_chunks_jsonl(chunks: list[RAGChunk], out_path: Path) -> Path:
    """Write RAG chunks to a UTF-8 JSONL file (one JSON object per line)."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [chunk.model_dump_json() for chunk in chunks]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return path


def load_chunks_jsonl(path: Path) -> list[RAGChunk]:
    """Load RAG chunks back from a JSONL file."""
    return [
        RAGChunk.model_validate(json.loads(line))
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
