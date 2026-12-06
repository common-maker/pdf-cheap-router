"""Per-page disk cache keyed by (pdf_sha256, page_num, tier)."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import tempfile
import threading
import time
import weakref
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, Field

from pdf_router.schemas import Tier

if TYPE_CHECKING:
    from pdf_router.config import RouterConfig
    from pdf_router.parsers.base import PageParseOutput


class _FallbackPageParseOutput(BaseModel):
    """Fallback schema used only when pdf_router.parsers.base is unavailable."""

    markdown: str
    tables_html: list[str] = Field(default_factory=list)


def _get_parse_output_model() -> type[Any]:
    try:
        from pdf_router.parsers.base import PageParseOutput

        return PageParseOutput
    except ImportError:
        return _FallbackPageParseOutput


def compute_file_sha256(pdf_path: Path) -> str:
    """Compute SHA-256 hex digest of a file in 64 KiB chunks."""
    digest = hashlib.sha256()
    with Path(pdf_path).open("rb") as fh:
        while chunk := fh.read(65536):
            digest.update(chunk)
    return digest.hexdigest()


def compute_tier_cache_variant(tier: Tier, config: RouterConfig) -> str:
    """Compute a deterministic short fingerprint of parser settings for a tier.

    Prevents cross-backend/model/DPI cache collisions (e.g. mock vs vision_llm).
    """
    if tier == Tier.TIER0_NATIVE:
        payload: dict[str, Any] = {
            "tier": tier.value,
            "use_pymupdf4llm": config.tier0_use_pymupdf4llm,
        }
    elif tier == Tier.TIER1_LAYOUT:
        payload = {
            "tier": tier.value,
            "backend": config.tier1_backend,
            "borderless": config.enable_borderless_table_heuristic,
            "column_x_tolerance": config.column_x_tolerance,
        }
    else:
        payload = {
            "tier": tier.value,
            "backend": config.tier2_backend,
            "provider": config.tier2_provider,
            "model": config.tier2_model,
            "dpi": config.tier2_dpi,
        }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]


class _DirLock:
    """Weak-referenceable wrapper around a reentrant lock for a cache directory."""

    __slots__ = ("__weakref__", "lock")

    def __init__(self) -> None:
        self.lock = threading.RLock()


_REGISTRY_LOCK = threading.Lock()
_CACHE_LOCKS: weakref.WeakValueDictionary[Path, _DirLock] = (
    weakref.WeakValueDictionary()
)


def _get_cache_lock(cache_dir: Path) -> _DirLock:
    resolved = cache_dir.resolve()
    with _REGISTRY_LOCK:
        entry = _CACHE_LOCKS.get(resolved)
        if entry is None:
            entry = _DirLock()
            _CACHE_LOCKS[resolved] = entry
        return entry


class PageCache:
    """Atomic disk cache storing raw per-page parser outputs."""

    def __init__(self, cache_dir: Path = Path(".pdf_router_cache")) -> None:
        self.cache_dir = Path(cache_dir)
        self._dir_lock = _get_cache_lock(self.cache_dir)

    def _entry_path(
        self,
        pdf_sha256: str,
        page_num: int,
        tier: Tier,
        variant: str | None = None,
    ) -> Path:
        if page_num < 1:
            raise ValueError(f"page_num must be >= 1, got {page_num}")
        safe_sha = "".join(c for c in pdf_sha256 if c.isalnum())
        if variant:
            safe_var = "".join(c for c in variant if c.isalnum() or c in {"_", "-"})
            if safe_var:
                return (
                    self.cache_dir
                    / safe_sha
                    / f"page_{page_num:04d}_{tier.value}_{safe_var}.json"
                )
        return self.cache_dir / safe_sha / f"page_{page_num:04d}_{tier.value}.json"

    def get(
        self,
        pdf_sha256: str,
        page_num: int,
        tier: Tier,
        variant: str | None = None,
    ) -> PageParseOutput | None:
        """Load cached PageParseOutput if present and valid."""
        path = self._entry_path(pdf_sha256, page_num, tier, variant=variant)
        with self._dir_lock.lock:
            if not path.is_file():
                return None
            raw_text: str | None = None
            for attempt in range(5):
                try:
                    raw_text = path.read_text(encoding="utf-8")
                    break
                except PermissionError:
                    if attempt == 4:
                        return None
                    time.sleep(0.005 * (attempt + 1))
                except OSError:
                    return None
            if raw_text is None:
                return None
            try:
                payload = json.loads(raw_text)
                model_cls = _get_parse_output_model()
                return model_cls.model_validate(payload)
            except ValueError:
                return None

    def set(
        self,
        pdf_sha256: str,
        page_num: int,
        tier: Tier,
        value: PageParseOutput,
        variant: str | None = None,
    ) -> None:
        """Atomically persist PageParseOutput to disk."""
        path = self._entry_path(pdf_sha256, page_num, tier, variant=variant)
        serialized = json.dumps(value.model_dump(mode="json"), ensure_ascii=False)
        with self._dir_lock.lock:
            path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(
                dir=str(path.parent), prefix=f".{path.stem}_", suffix=".tmp"
            )
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    fh.write(serialized)
                for attempt in range(5):
                    try:
                        os.replace(tmp_name, path)
                        break
                    except PermissionError:
                        if attempt == 4:
                            raise
                        time.sleep(0.005 * (attempt + 1))
            except BaseException:
                with contextlib.suppress(OSError):
                    os.unlink(tmp_name)
                raise

    def stats(self) -> dict[str, int | str]:
        """Return summary statistics (document count, entry count, total bytes) for cache_dir."""
        with self._dir_lock.lock:
            if not self.cache_dir.exists():
                return {
                    "cache_dir": str(self.cache_dir),
                    "documents": 0,
                    "entries": 0,
                    "total_bytes": 0,
                }
            entries = 0
            total_bytes = 0
            doc_dirs: set[Path] = set()
            for file_path in self.cache_dir.rglob("*.json"):
                if file_path.is_file():
                    entries += 1
                    total_bytes += file_path.stat().st_size
                    doc_dirs.add(file_path.parent)
            return {
                "cache_dir": str(self.cache_dir),
                "documents": len(doc_dirs),
                "entries": entries,
                "total_bytes": total_bytes,
            }

    def clear(self) -> int:
        """Delete all cached JSON files under cache_dir and return removed count."""
        with self._dir_lock.lock:
            if not self.cache_dir.exists():
                return 0
            removed = 0
            for file_path in self.cache_dir.rglob("*.json"):
                if file_path.is_file():
                    file_path.unlink()
                    removed += 1
            for dir_path in sorted(self.cache_dir.rglob("*"), reverse=True):
                if dir_path.is_dir():
                    with contextlib.suppress(OSError):
                        dir_path.rmdir()
            return removed
