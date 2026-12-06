# `pdf-cheap-router`

[![CI](https://github.com/common-maker/pdf-cheap-router/actions/workflows/ci.yml/badge.svg)](https://github.com/common-maker/pdf-cheap-router/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Tests](https://img.shields.io/badge/tests-74%20passed%20offline-brightgreen.svg)](#testing--ci)

**Production-grade, cheap-path-first, 3-tier page-level PDF router, RAG chunker, and interactive FastAPI Studio for document ingestion pipelines.**

Instead of sending 100% of pages to expensive Vision LLMs or OCR APIs (slow, costly) or relying on naive text extraction (broken tables, dropped scans, garbled Vietnamese fonts), `pdf-cheap-router` classifies every PDF page deterministically on CPU in **`< 5 ms/page`** and escalates only the pages that genuinely require heavier extraction.

---

## Highlights & Engineering Capabilities

- **Zero-LLM Page-Level Routing (`< 5 ms/page` warm)**: Single-pass PyMuPDF inspector extracts `char_count`, `image_coverage`, `garbled_ratio`, axis-aligned `line_drawing_count` (ignoring vector curves/charts), `column_clusters`, bordered & multi-table borderless `>= 3x3` grids, and hidden/noisy OCR text layers.
- **3-Tier Cheap-Path-First Parsers**:
  - **Tier 0 (`tier0_native` — `$0.0001/page`)**: Fast PyMuPDF dict-to-Markdown reconstruction with heading promotion (or optional `pymupdf4llm`).
  - **Tier 1 (`tier1_layout` — `$0.0010/page`)**: Document-scoped shared `pdfplumber` handle (opened once per PDF) + multi-table borderless word-grid extractor + **line-level table bounding-box masking** (prevents table text duplication) + multi-column reading-order sorting. Optional `[docling]` adapter with lazy singleton model reuse.
  - **Tier 2 (`tier2_heavy` — `$0.0150/page`)**: Parallel execution (`ThreadPoolExecutor` + `--max-workers`) supporting `mock` (offline/CI), `vision_llm` (`gemini` via `google-genai`, `openai` via `openai`), and `llamaparse`, with `tenacity` exponential-backoff retries and per-page error isolation (graceful fallback unless `--fail-fast`).
- **Vietnamese & Multilingual Encoding Safeguards**:
  - Preserves Unicode NFC Vietnamese diacritics (`ă, â, đ, ê, ô, ơ, ư`, tone marks, uppercase `ĐÃ`/`MÃ`/`TÂM`).
  - Detects `\ufffd`, `cid:*`, control chars, Private Use Area (`\uE000-\uF8FF`), UTF-8-as-Latin-1/CP1252 mojibake, and invisible/white-on-white/tiny hidden OCR layers on scanned pages.
- **Post-Parse Quality Gate & Cost Budget Guardrail**:
  - Automatically escalates degraded Tier 0/1 pages (`QUALITY_GARBLED_TEXT`, `QUALITY_ABNORMAL_WORDS`, `TABLE_EXTRACTION_FAILED`) to Tier 2.
  - `--max-cost-usd`: enforces a per-document spend ceiling by prioritizing highest-severity pages (scans/broken encoding) for Tier 2 and gracefully downgrading excess pages (`BUDGET_CAP_DOWNGRADED`).
- **Collision-Free Atomic Disk Cache**:
  - Keyed by `(pdf_sha256, page_num, tier, config_variant_hash)` with thread-safe Windows/POSIX atomic writes (`tempfile` + `os.replace`) — switching backends, models, or DPI never serves stale cache entries.
- **RAG-Ready Post-Processing & Visual Observability**:
  - Strips repeated headers/footers (including dynamic page numbers like `Trang 1 / 20`, `Page 2 of 10`) while protecting numbered section headings.
  - `--stitch-tables`: merges HTML tables split across consecutive pages and deduplicates repeated headers.
  - `--chunks out.jsonl`: emits table-safe RAG JSONL chunks that **never split `<table>...</table>` mid-row**, complete with `page_start`, `page_end`, `section_heading`, `tiers`, and `has_table`.
  - `--html-report debug.html`: generates a self-contained HTML visual debug dashboard with embedded page thumbnails, tier distribution bars, and Markdown previews.
- **Interactive FastAPI Web Studio (`pdf-router serve`) with 3-Role RBAC & HITL Review Queue**:
  - **3 RBAC roles** enforced server-side (`X-User-Role`): `ops_engineer` (golden set, cache, visual error analysis), `business_reviewer` (HITL field review + **Adaptive Template Registry** learning from corrections to cut manual review rate), and `manager` (executive cost & non-inferiority dashboard).
  - **OpenCV Image Quality Evaluator** (`image_quality.py`): measures Laplacian blur, luminance contrast, and skew angle purely in code.
  - **Actual Token & US$ Cost Ledger (`usage.py`)**: tracks measured `prompt_tokens`/`completion_tokens`/`actual_cost_usd` per call; any unpriced call explicitly renders as **`"chưa định giá"`** (never `$0.00`).
  - **Statistical Non-Inferiority Gate & Cost–Quality Pareto Curve (`pdf-router golden --num-docs 60`)**: runs a 1-command 50–150 doc golden set (clean text, broken text layer, scanned), reports per-field accuracy with `n`, enforces one-sided 95% CI non-inferiority (`APPROVED` / `REJECTED`) per document group, and projects monthly cost across volume × scan-ratio scenarios.

---

## Architecture

```mermaid
flowchart TD
    PDF["Input PDF (Single / Batch Dir / Encrypted)"] --> INS["Page Inspector<br/>(&lt; 5 ms/page warm | PyMuPDF single-pass)"]
    INS --> POL["Deterministic Page Policy"]

    POL -->|"Clean 1-col prose"| T0["Tier 0: tier0_native<br/>PyMuPDF Fast Native"]
    POL -->|"TABLE_DETECTED<br/>MULTI_COLUMN_LAYOUT"| T1["Tier 1: tier1_layout<br/>Shared pdfplumber + BBox Masking<br/>+ Multi-Borderless + Multi-Col (or Docling)"]
    POL -->|"SCANNED_PAGE<br/>BROKEN_ENCODING<br/>IMAGE_ONLY_PAGE"| BUD["Budget Guardrail<br/>(--max-cost-usd)"]

    T0 --> QG{"Post-Parse Quality Gate<br/>(garbled / abnormal words /<br/>missing table markup)"}
    T1 --> QG

    QG -->|"Pass"| RE["Document Reassembler & RAG Outputs<br/>• Dynamic Header/Footer Stripper<br/>• Cross-Page Table Stitching<br/>• Provenance Markers + Table-Safe JSONL Chunks<br/>• JSON Report + HTML Visual Dashboard"]
    QG -->|"Fail -> Escalate"| BUD

    BUD --> CACHE{"Atomic Disk Cache<br/>(sha256, page, tier, variant)"}
    CACHE -->|"Hit ($0.00)"| RE
    CACHE -->|"Miss"| T2["Tier 2: Parallel ThreadPool<br/>Mock / Gemini / OpenAI / LlamaParse<br/>(Tenacity Backoff + Fallback Isolation)"]
    T2 -->|"Write Cache"| CACHE
    T2 --> RE
```

### Deterministic Routing Precedence

| Priority | Condition | Target Tier | `RoutingReason` |
| :---: | :--- | :---: | :--- |
| 1 | `image_coverage >= 0.60` and `char_count < 80` | `tier2_heavy` | `SCANNED_PAGE` |
| 2 | `garbled_ratio >= 0.02` | `tier2_heavy` | `BROKEN_ENCODING` |
| 3 | `char_count < 20` and `image_count >= 1` | `tier2_heavy` | `IMAGE_ONLY_PAGE` |
| 4 | `has_tables_hint == True` (axis-aligned `>= 8` lines or `>= 3x3` borderless grid) | `tier1_layout` | `TABLE_DETECTED` |
| 5 | `column_clusters >= 2` | `tier1_layout` | `MULTI_COLUMN_LAYOUT` |
| 6 | Default | `tier0_native` | `DEFAULT_FAST_NATIVE` |

---

## Measured Benchmark Results

Measured offline with `python -m eval.run_bench` on the **18-page deterministic synthetic mixed Vietnamese/English corpus** (6 archetypes: clean Vietnamese/English prose, 2-column academic layouts, bordered tables, borderless tables, scanned pages, and broken-encoding pages):

| Metric | Measured Value | Notes |
| :--- | :---: | :--- |
| **Router Cost / 100 pages** | **$0.5517** | `T0=$0.0001`, `T1=$0.0010`, `T2=$0.0150` |
| **All-Tier-2 Baseline / 100 pages** | **$1.5000** | Routing every page through Tier 2 |
| **Cost Savings % (Cold)** | **63.22%** | **100.00%** on warm disk-cache replay (`$0.0000`) |
| **False-Cheap Rate** | **0.00%** | Zero under-routed pages |
| **Corpus CER / WER** | **0.0000 / 0.0000** | Exact Vietnamese NFC & English fidelity |
| **Table Row/Col Preservation** | **100.00%** | Clean HTML `<table>` without duplicated prose |
| **Tier Distribution (T0 / T1 / T2)** | **16.7% / 50.0% / 33.3%** | Matches oracle tier assignment |

### Dry-Run Output (`pdf-router inspect sample_mixed.pdf`)

```text
                    Dry-Run Routing Plan: sample_mixed.pdf
┌──────┬──────────────┬─────────────────────┬───────┬────────┬─────────┬────────┬──────┬──────────┐
│ Page │ Tier         │ Reason              │ Chars │ ImgCov │ Garbled │ Tables │ Cols │ Est Cost │
├──────┼──────────────┼─────────────────────┼───────┼────────┼─────────┼────────┼──────┼──────────┤
│    1 │ tier0_native │ DEFAULT_FAST_NATIVE │   384 │   0.00 │  0.0000 │   No   │    1 │  $0.0001 │
│    2 │ tier1_layout │ MULTI_COLUMN_LAYOUT │   617 │   0.00 │  0.0000 │   No   │    2 │  $0.0010 │
│    3 │ tier1_layout │ TABLE_DETECTED      │   327 │   0.00 │  0.0000 │  Yes   │    1 │  $0.0010 │
│    4 │ tier1_layout │ TABLE_DETECTED      │   330 │   0.00 │  0.0000 │  Yes   │    1 │  $0.0010 │
│    5 │ tier2_heavy  │ SCANNED_PAGE        │     0 │   0.87 │  0.0000 │   No   │    0 │  $0.0150 │
│    6 │ tier2_heavy  │ BROKEN_ENCODING     │    84 │   0.00 │  0.4167 │   No   │    1 │  $0.0150 │
└──────┴──────────────┴─────────────────────┴───────┴────────┴─────────┴────────┴──────┴──────────┘
Pages: 6 | Estimated Cost: $0.0331 | All-Tier2 Baseline: $0.0900 | Savings %: 63.22% | Elapsed ms: 368.46 ms
```

---

## Installation

Requires **Python 3.11+**.

```bash
# Core library & CLI
pip install -e .

# With interactive FastAPI Web Studio
pip install -e ".[web]"

# With optional heavy backends (install only what you need)
pip install -e ".[gemini]"      # Google Gemini Vision (google-genai)
pip install -e ".[openai]"      # OpenAI Vision (openai)
pip install -e ".[llamaparse]"  # LlamaParse OCR
pip install -e ".[docling]"     # Local Docling Tier 1 adapter

# Development & full test suite
pip install -e ".[dev,web]"
```

---

## Quick Start (CLI, Web Studio & Python API)

### 1. CLI

```bash
# Dry-run inspect & cost estimate (< 1s, zero API calls)
pdf-router inspect input.pdf

# Full RAG parse: Markdown + JSON provenance + table-safe JSONL chunks + HTML debug report
pdf-router parse input.pdf \
  --out out.md \
  --report report.json \
  --chunks chunks.jsonl \
  --html-report debug.html \
  --tier2 mock \
  --max-workers 4 \
  --max-cost-usd 0.50 \
  --stitch-tables

# Use real Vision LLM (Gemini or OpenAI) or TOML/JSON config
pdf-router parse input.pdf --out out.md --tier2 vision_llm --provider gemini --model gemini-2.5-flash --dpi 150
pdf-router parse input.pdf --out out.md --config router.toml

# Batch parse an entire directory of PDFs (with optional password for encrypted PDFs)
pdf-router parse ./docs/ --out-dir ./parsed_out/ --max-workers 4

# Manage per-page disk cache
pdf-router cache stats
pdf-router cache clear

# Run deterministic offline benchmark & 60-doc Golden Set with Non-Inferiority Gate
pdf-router bench --quick
pdf-router golden --num-docs 60 --out golden_report.json
```

### 2. Interactive Web Studio (FastAPI)

```bash
pdf-router serve --host 127.0.0.1 --port 8000
```

Open **http://127.0.0.1:8000** (Swagger API docs at `/docs`) to drag-and-drop PDFs, run the 1-click 6-page sample demo, inspect page thumbnails & telemetry, preview table-safe RAG chunks, and download `.md`, `.jsonl`, `.json`, or `.html`.

### 3. Python API

```python
from pathlib import Path
from pdf_router import (
    PDFRouterPipeline,
    RouterConfig,
    chunk_document,
    write_chunks_jsonl,
    write_html_report,
)

config = RouterConfig(
    tier2_backend="mock",       # or "vision_llm" / "llamaparse"
    tier2_max_workers=4,
    max_cost_usd=0.50,
    enable_cross_page_table_stitching=True,
)
pipeline = PDFRouterPipeline(config=config)

result = pipeline.parse_pdf(Path("input.pdf"))
print(f"Savings: {result.stats.cost_savings_pct:.2f}% | Cost: ${result.stats.estimated_cost_usd:.4f}")

chunks = chunk_document(result, max_chars=1200)
write_chunks_jsonl(chunks, Path("chunks.jsonl"))
write_html_report(result, Path("debug.html"), pdf_path=Path("input.pdf"))
```

### 4. Docker

```bash
docker build -t pdf-cheap-router .
docker run --rm -v "$(pwd):/data" pdf-cheap-router inspect /data/input.pdf
```

---

## Project Structure

```text
pdf-cheap-router/
├── .github/workflows/ci.yml      # GitHub Actions CI (ruff + 68 offline tests + bench)
├── Dockerfile
├── LICENSE                       # MIT License
├── Makefile
├── pyproject.toml
├── README.md
├── src/pdf_router/
│   ├── __init__.py
│   ├── schemas.py                # Pydantic v2 models (Tier, PageFeatures, PageResult, DocumentOutput)
│   ├── config.py                 # RouterConfig (env vars + .toml/.json file loader)
│   ├── inspector.py              # Fast PyMuPDF feature extraction + multi-borderless grids
│   ├── policy.py                 # Deterministic 3-tier router
│   ├── quality_gate.py           # Post-parse validation & escalation trigger
│   ├── cache.py                  # Collision-free atomic per-page disk cache
│   ├── pipeline.py               # Parallel Tier 2 orchestrator, budget cap, table stitching
│   ├── chunker.py                # Table-safe RAG semantic chunker (JSONL)
│   ├── report_html.py            # Self-contained HTML visual debug report generator
│   ├── web.py                    # FastAPI Web Studio backend
│   ├── static/studio.html        # Interactive Web Studio frontend
│   ├── cli.py                    # Typer CLI (inspect, parse, bench, cache, serve)
│   └── parsers/
│       ├── base.py
│       ├── tier0_native.py
│       ├── tier1_layout.py       # Shared pdfplumber + bbox masking + multi-col + optional Docling
│       └── tier2_heavy.py        # Mock / Gemini / OpenAI / LlamaParse + tenacity retries
├── eval/
│   ├── corpus_manifest.json
│   └── run_bench.py              # Deterministic offline benchmark harness
└── tests/
    ├── conftest.py
    ├── test_inspector.py
    ├── test_policy.py
    ├── test_quality_gate.py
    ├── test_pipeline.py
    ├── test_challenger_regressions.py
    ├── test_quick_wins.py
    ├── test_phase2_stability.py
    ├── test_phase3_product.py
    └── test_web_api.py
```

---

## Testing & CI

All 68 unit, integration, concurrency, and FastAPI tests run **100% offline with zero API keys**:

```bash
ruff check .
pytest -q
python -m eval.run_bench --quick
```

---

## License

MIT — see [LICENSE](LICENSE).
