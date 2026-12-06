"""Configuration model for pdf-cheap-router."""

from __future__ import annotations

import json
import tomllib
from pathlib import Path
from typing import Any, Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class RouterConfig(BaseSettings):
    """Configurable thresholds, backend selections, costs, and post-processing flags."""

    model_config = SettingsConfigDict(
        env_prefix="PDF_ROUTER_",
        env_file=".env",
        extra="ignore",
    )

    # Inspector & routing thresholds
    scanned_image_coverage_threshold: float = 0.60
    scanned_max_chars: int = 80
    garbled_ratio_threshold: float = 0.02
    image_only_max_chars: int = 20
    image_only_min_images: int = 1
    multi_column_min_clusters: int = 2
    bordered_table_min_drawings: int = 8

    # R3 enhancement toggles (enabled by default)
    enable_extended_encoding_check: bool = True
    enable_borderless_table_heuristic: bool = True
    enable_quality_gate: bool = True
    enable_header_footer_stripping: bool = True

    # Borderless table grid parameters
    borderless_min_cols: int = 3
    borderless_min_rows: int = 3
    borderless_x_tolerance: float = 12.0
    borderless_y_tolerance: float = 6.0

    # Column clustering parameters
    column_x_tolerance: float = 28.0
    column_min_blocks_per_cluster: int = 2

    # Per-page tier cost assumptions (USD)
    cost_per_page_tier0: float = 0.0001
    cost_per_page_tier1: float = 0.0010
    cost_per_page_tier2: float = 0.0150

    # Parser backend options
    tier0_use_pymupdf4llm: bool = False
    tier1_backend: Literal["pdfplumber", "docling"] = "pdfplumber"
    tier2_backend: Literal["mock", "vision_llm", "llamaparse"] = "mock"
    tier2_provider: Literal["gemini", "openai"] = "gemini"
    tier2_model: str | None = None
    tier2_dpi: int = 150
    tier2_max_retries: int = 3
    tier2_retry_min_wait: float = 0.5
    tier2_retry_max_wait: float = 8.0
    tier2_mock_latency_ms: float = 0.0
    tier2_max_workers: int = 4

    # Fault tolerance & encrypted PDFs
    fail_fast: bool = False
    fallback_on_tier2_error: bool = True
    pdf_password: str | None = None

    # Phase 3: Budget guardrail & cross-page table stitching
    max_cost_usd: float | None = None
    enable_cross_page_table_stitching: bool = False

    # Disk cache
    cache_enabled: bool = True
    cache_dir: Path = Path(".pdf_router_cache")

    # Post-parse quality gate
    quality_garbled_threshold: float = 0.02
    quality_abnormal_word_ratio_threshold: float = 0.35
    quality_merged_word_min_len: int = 32
    quality_require_table_when_hinted: bool = True

    # Header/footer stripping
    header_footer_min_page_ratio: float = 0.50

    @classmethod
    def from_file(cls, path: Path, overrides: dict[str, Any] | None = None) -> RouterConfig:
        """Load RouterConfig from a .toml or .json file, applying optional overrides."""
        cfg_path = Path(path)
        if not cfg_path.is_file():
            raise FileNotFoundError(f"Config file not found: {cfg_path}")

        suffix = cfg_path.suffix.lower()
        if suffix == ".toml":
            raw = tomllib.loads(cfg_path.read_text(encoding="utf-8"))
            data: dict[str, Any] = dict(raw.get("pdf_router", raw))
        elif suffix == ".json":
            raw = json.loads(cfg_path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                raise ValueError(f"Config JSON must be an object, got {type(raw).__name__}")
            data = dict(raw)
        else:
            raise ValueError(
                f"Unsupported config file extension {suffix!r}. Use .toml or .json."
            )

        if overrides:
            data.update({k: v for k, v in overrides.items() if v is not None})
        return cls(**data)
