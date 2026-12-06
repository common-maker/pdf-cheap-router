"""Typer CLI entrypoint for pdf-cheap-router."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from pdf_router.cache import PageCache
from pdf_router.chunker import chunk_document, write_chunks_jsonl
from pdf_router.config import RouterConfig
from pdf_router.pipeline import PDFRouterPipeline
from pdf_router.report_html import write_html_report
from pdf_router.schemas import Tier

app = typer.Typer(
    name="pdf-router",
    help="Cheap-path-first 3-tier page-level PDF router and extraction CLI.",
    no_args_is_help=True,
)
cache_app = typer.Typer(
    name="cache",
    help="Inspect or clear the per-page disk cache.",
    no_args_is_help=True,
)
app.add_typer(cache_app, name="cache")
console = Console()

_VALID_TIER1 = ("pdfplumber", "docling")
_VALID_TIER2 = ("mock", "vision_llm", "llamaparse")
_VALID_PROVIDERS = ("gemini", "openai")


def _load_router_config(
    config_path: Path | None,
    overrides: dict[str, object] | None = None,
) -> RouterConfig:
    """Build RouterConfig from optional TOML/JSON file plus CLI flag overrides."""
    clean_overrides = {k: v for k, v in (overrides or {}).items() if v is not None}
    if config_path is not None:
        try:
            return RouterConfig.from_file(config_path, overrides=clean_overrides)
        except (FileNotFoundError, ValueError) as exc:
            raise typer.BadParameter(str(exc)) from exc
    return RouterConfig(**clean_overrides)  # type: ignore[arg-type]


@app.command("inspect")
def inspect_cmd(
    pdf_path: Annotated[
        Path,
        typer.Argument(
            exists=True,
            file_okay=True,
            dir_okay=False,
            readable=True,
            help="Path to the PDF file to inspect.",
        ),
    ],
    json_output: Annotated[
        bool,
        typer.Option(
            "--json",
            help="Emit machine-readable JSON routing report.",
        ),
    ] = False,
    config_file: Annotated[
        Path | None,
        typer.Option(
            "--config",
            "-c",
            help="Optional path to a .toml or .json RouterConfig file.",
        ),
    ] = None,
    password: Annotated[
        str | None,
        typer.Option(
            "--password",
            "-p",
            help="Optional password for encrypted PDF files.",
        ),
    ] = None,
) -> None:
    """Dry-run page inspection and routing with cost savings estimate."""
    config = _load_router_config(config_file, overrides={"pdf_password": password})
    pipeline = PDFRouterPipeline(config=config)
    decisions, stats = pipeline.inspect_pdf(pdf_path)

    if json_output:
        payload = {
            "source_path": str(pdf_path),
            "decisions": [d.model_dump(mode="json") for d in decisions],
            "stats": stats.model_dump(mode="json"),
        }
        typer.echo(json.dumps(payload, indent=2, ensure_ascii=False))
        return

    table = Table(title=f"Dry-Run Routing Plan: {pdf_path.name}")
    table.add_column("Page", justify="right", style="cyan")
    table.add_column("Tier", style="magenta")
    table.add_column("Reason", style="green")
    table.add_column("Chars", justify="right")
    table.add_column("ImgCov", justify="right")
    table.add_column("Garbled", justify="right")
    table.add_column("Tables", justify="center")
    table.add_column("Cols", justify="right")
    table.add_column("Est Cost", justify="right", style="yellow")

    for d in decisions:
        f = d.features
        table.add_row(
            str(d.page_num),
            d.tier.value,
            d.reason,
            str(f.char_count),
            f"{f.image_coverage:.2f}",
            f"{f.garbled_ratio:.4f}",
            "Yes" if f.has_tables_hint else "No",
            str(f.column_clusters),
            f"${d.estimated_cost_usd:.4f}",
        )

    console.print(table)
    console.print(
        f"[bold]Pages:[/bold] {stats.total_pages} | "
        f"[bold]Estimated Cost:[/bold] ${stats.estimated_cost_usd:.4f} | "
        f"[bold]All-Tier2 Baseline:[/bold] ${stats.all_tier2_baseline_cost_usd:.4f} | "
        f"[bold]Savings %:[/bold] {stats.cost_savings_pct:.2f}% | "
        f"[bold]Elapsed ms:[/bold] {stats.total_elapsed_ms:.2f} ms"
    )


@app.command("parse")
def parse_cmd(
    pdf_path: Annotated[
        Path,
        typer.Argument(
            exists=True,
            file_okay=True,
            dir_okay=True,
            readable=True,
            help="Path to a PDF file or a directory of PDF files to parse.",
        ),
    ],
    out: Annotated[
        Path | None,
        typer.Option(
            "--out",
            "-o",
            help="Output Markdown file path (for single-file mode).",
        ),
    ] = None,
    out_dir: Annotated[
        Path | None,
        typer.Option(
            "--out-dir",
            help="Output directory for batch directory mode (writes <stem>.md and reports).",
        ),
    ] = None,
    report: Annotated[
        Path | None,
        typer.Option(
            "--report",
            "-r",
            help="Optional output path for DocumentOutput JSON provenance report (single-file).",
        ),
    ] = None,
    tier2: Annotated[
        str | None,
        typer.Option(
            "--tier2",
            help="Tier 2 backend: mock, vision_llm, or llamaparse.",
        ),
    ] = None,
    tier1: Annotated[
        str | None,
        typer.Option(
            "--tier1",
            help="Tier 1 backend: pdfplumber or docling.",
        ),
    ] = None,
    provider: Annotated[
        str | None,
        typer.Option(
            "--provider",
            help="Vision LLM provider for --tier2 vision_llm: gemini or openai.",
        ),
    ] = None,
    model: Annotated[
        str | None,
        typer.Option(
            "--model",
            help="Override Vision LLM model name (e.g. gemini-2.5-flash, gpt-4o-mini).",
        ),
    ] = None,
    dpi: Annotated[
        int | None,
        typer.Option(
            "--dpi",
            min=72,
            max=600,
            help="Render DPI for Tier 2 Vision LLM page images (72-600).",
        ),
    ] = None,
    max_workers: Annotated[
        int | None,
        typer.Option(
            "--max-workers",
            min=1,
            max=32,
            help="Maximum concurrent workers for Tier 2 page parsing (1-32).",
        ),
    ] = None,
    password: Annotated[
        str | None,
        typer.Option(
            "--password",
            "-p",
            help="Optional password for encrypted PDF files.",
        ),
    ] = None,
    fail_fast: Annotated[
        bool,
        typer.Option(
            "--fail-fast",
            help="Abort immediately on a Tier 2 page error instead of falling back.",
        ),
    ] = False,
    max_cost_usd: Annotated[
        float | None,
        typer.Option(
            "--max-cost-usd",
            min=0.0,
            help="Optional USD cost budget cap per document (downgrades excess Tier 2 pages).",
        ),
    ] = None,
    chunks: Annotated[
        Path | None,
        typer.Option(
            "--chunks",
            help="Optional output path for table-safe RAG JSONL chunks (single-file mode).",
        ),
    ] = None,
    chunk_max_chars: Annotated[
        int,
        typer.Option(
            "--chunk-max-chars",
            min=100,
            help="Target maximum characters per RAG chunk (tables are never split).",
        ),
    ] = 1200,
    html_report: Annotated[
        Path | None,
        typer.Option(
            "--html-report",
            help="Optional output path for self-contained HTML visual debug report.",
        ),
    ] = None,
    stitch_tables: Annotated[
        bool,
        typer.Option(
            "--stitch-tables",
            help="Merge HTML tables split across consecutive pages with matching columns.",
        ),
    ] = False,
    cache_dir: Annotated[
        Path | None,
        typer.Option(
            "--cache-dir",
            help="Directory for per-page disk cache.",
        ),
    ] = None,
    no_cache: Annotated[
        bool,
        typer.Option(
            "--no-cache",
            help="Disable per-page disk cache.",
        ),
    ] = False,
    config_file: Annotated[
        Path | None,
        typer.Option(
            "--config",
            "-c",
            help="Optional path to a .toml or .json RouterConfig file.",
        ),
    ] = None,
    force_tier: Annotated[
        Tier | None,
        typer.Option(
            "--force-tier",
            help="Force all pages through a single tier (tier0_native, tier1_layout, tier2_heavy).",
        ),
    ] = None,
) -> None:
    """Route and parse a PDF (or directory of PDFs) into Markdown and JSON provenance reports."""
    if tier1 is not None and tier1 not in _VALID_TIER1:
        raise typer.BadParameter(
            f"Invalid --tier1 backend {tier1!r}. Choose from: {', '.join(_VALID_TIER1)}."
        )
    if tier2 is not None and tier2 not in _VALID_TIER2:
        raise typer.BadParameter(
            f"Invalid --tier2 backend {tier2!r}. Choose from: {', '.join(_VALID_TIER2)}."
        )
    if provider is not None and provider not in _VALID_PROVIDERS:
        raise typer.BadParameter(
            f"Invalid --provider {provider!r}. Choose from: {', '.join(_VALID_PROVIDERS)}."
        )

    overrides: dict[str, object] = {
        "tier1_backend": tier1,
        "tier2_backend": tier2,
        "tier2_provider": provider,
        "tier2_model": model,
        "tier2_dpi": dpi,
        "tier2_max_workers": max_workers,
        "pdf_password": password,
        "max_cost_usd": max_cost_usd,
        "cache_dir": cache_dir,
    }
    if no_cache:
        overrides["cache_enabled"] = False
    if fail_fast:
        overrides["fail_fast"] = True
    if stitch_tables:
        overrides["enable_cross_page_table_stitching"] = True

    config = _load_router_config(config_file, overrides=overrides)
    pipeline = PDFRouterPipeline(config=config)

    if pdf_path.is_dir():
        if out_dir is None:
            raise typer.BadParameter(
                "Batch directory mode requires --out-dir to write output Markdown and reports."
            )
        pdf_files = sorted(p for p in pdf_path.glob("*.pdf") if p.is_file())
        if not pdf_files:
            raise typer.BadParameter(f"No .pdf files found in directory: {pdf_path}")

        out_dir.mkdir(parents=True, exist_ok=True)
        batch_table = Table(title=f"Batch Parse Summary: {pdf_path.name} ({len(pdf_files)} files)")
        batch_table.add_column("File", style="cyan")
        batch_table.add_column("Pages", justify="right")
        batch_table.add_column("Savings %", justify="right", style="green")
        batch_table.add_column("Fallback/Failed", justify="right")
        batch_table.add_column("Elapsed ms", justify="right")

        for item_pdf in pdf_files:
            res = pipeline.parse_pdf(item_pdf, force_tier=force_tier)
            md_path = out_dir / f"{item_pdf.stem}.md"
            rep_path = out_dir / f"{item_pdf.stem}.report.json"
            md_path.write_text(res.markdown, encoding="utf-8")
            rep_path.write_text(res.model_dump_json(indent=2), encoding="utf-8")
            st = res.stats
            batch_table.add_row(
                item_pdf.name,
                str(st.total_pages),
                f"{st.cost_savings_pct:.2f}%",
                f"{st.fallback_pages}/{st.failed_pages}",
                f"{st.total_elapsed_ms:.1f}",
            )

        console.print(batch_table)
        return

    if out is None:
        if out_dir is not None:
            out = out_dir / f"{pdf_path.stem}.md"
        else:
            raise typer.BadParameter("Single-file parse requires --out (or --out-dir).")

    result = pipeline.parse_pdf(pdf_path, force_tier=force_tier)

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(result.markdown, encoding="utf-8")

    if report is not None:
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(result.model_dump_json(indent=2), encoding="utf-8")

    chunk_count = 0
    if chunks is not None:
        rag_chunks = chunk_document(result, max_chars=chunk_max_chars)
        write_chunks_jsonl(rag_chunks, chunks)
        chunk_count = len(rag_chunks)

    if html_report is not None:
        write_html_report(
            result,
            html_report,
            pdf_path=pdf_path,
            password=config.pdf_password,
        )

    stats = result.stats
    summary = Table(title=f"Parse Summary: {pdf_path.name}")
    summary.add_column("Metric", style="cyan")
    summary.add_column("Value", style="green")
    summary.add_row("Total Pages", str(stats.total_pages))
    summary.add_row(
        "Tier Counts",
        f"T0={stats.tier_counts.get(Tier.TIER0_NATIVE.value, 0)}, "
        f"T1={stats.tier_counts.get(Tier.TIER1_LAYOUT.value, 0)}, "
        f"T2={stats.tier_counts.get(Tier.TIER2_HEAVY.value, 0)}",
    )
    summary.add_row("Escalated Pages", str(stats.escalated_pages))
    summary.add_row("Fallback / Failed", f"{stats.fallback_pages} / {stats.failed_pages}")
    summary.add_row("Cache Hits", str(stats.cache_hits))
    summary.add_row(
        "Headers / Footers Stripped",
        f"{stats.headers_stripped_count} / {stats.footers_stripped_count}",
    )
    summary.add_row("Estimated Cost", f"${stats.estimated_cost_usd:.4f}")
    summary.add_row("All-Tier2 Baseline", f"${stats.all_tier2_baseline_cost_usd:.4f}")
    summary.add_row("Savings %", f"{stats.cost_savings_pct:.2f}%")
    summary.add_row("Elapsed ms", f"{stats.total_elapsed_ms:.2f} ms")
    summary.add_row("Markdown Output", str(out))
    if report is not None:
        summary.add_row("JSON Report", str(report))
    if chunks is not None:
        summary.add_row("RAG Chunks", f"{chunk_count} chunks -> {chunks}")
    if html_report is not None:
        summary.add_row("HTML Debug Report", str(html_report))

    console.print(summary)


@cache_app.command("stats")
def cache_stats_cmd(
    cache_dir: Annotated[
        Path,
        typer.Option(
            "--cache-dir",
            help="Directory for per-page disk cache.",
        ),
    ] = Path(".pdf_router_cache"),
    json_output: Annotated[
        bool,
        typer.Option(
            "--json",
            help="Emit machine-readable JSON cache statistics.",
        ),
    ] = False,
) -> None:
    """Show cached document count, page entry count, and disk size."""
    info = PageCache(cache_dir).stats()
    if json_output:
        typer.echo(json.dumps(info, indent=2))
        return
    table = Table(title="Disk Cache Stats")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="green")
    table.add_row("Cache Dir", str(info["cache_dir"]))
    table.add_row("Documents", str(info["documents"]))
    table.add_row("Entries", str(info["entries"]))
    table.add_row("Total Bytes", str(info["total_bytes"]))
    console.print(table)


@cache_app.command("clear")
def cache_clear_cmd(
    cache_dir: Annotated[
        Path,
        typer.Option(
            "--cache-dir",
            help="Directory for per-page disk cache.",
        ),
    ] = Path(".pdf_router_cache"),
) -> None:
    """Remove all cached page entries from the disk cache directory."""
    removed = PageCache(cache_dir).clear()
    console.print(
        f"[bold green]Cleared {removed} cached page entries[/bold green] from {cache_dir}"
    )


@app.command("bench")
def bench_cmd(
    quick: Annotated[
        bool,
        typer.Option(
            "--quick",
            help="Run the 6-page quick benchmark subset (1 page per archetype).",
        ),
    ] = False,
    out: Annotated[
        Path | None,
        typer.Option(
            "--out",
            "-o",
            help="Optional output path for JSON benchmark results.",
        ),
    ] = None,
) -> None:
    """Run the deterministic offline synthetic benchmark harness."""
    try:
        from eval.run_bench import run_benchmark
    except ImportError as exc:
        typer.echo(
            "Benchmark module 'eval.run_bench' is unavailable in this environment.",
            err=True,
        )
        raise typer.Exit(code=1) from exc

    results = run_benchmark(quick=quick, out_path=out)
    cost = results["cost"]
    latency = results["latency"]
    tiers = results["tiers"]
    accuracy = results["accuracy"]
    fidelity = results["fidelity"]

    table = Table(
        title=f"pdf-cheap-router Benchmark ({'quick' if quick else 'full'} - "
        f"{results['total_pages']} pages)"
    )
    table.add_column("Metric", style="cyan")
    table.add_column("Value", justify="right", style="green")

    table.add_row("Router Cost / 100 pages", f"${cost['router_cost_per_100']:.4f}")
    table.add_row("All-Tier2 Cost / 100 pages", f"${cost['baseline_cost_per_100']:.4f}")
    table.add_row("Cost Savings %", f"{cost['savings_pct']:.2f}%")
    table.add_row("Throughput", f"{latency['pages_per_sec']:.2f} pages/s")
    table.add_row("Inspect Latency", f"{latency['inspect_ms_per_page']:.2f} ms/page")
    table.add_row("Parse Latency", f"{latency['parse_ms_per_page']:.2f} ms/page")
    table.add_row(
        "Tier Distribution (T0 / T1 / T2)",
        f"{tiers['tier0_count']} ({tiers['tier0_pct']:.1f}%) / "
        f"{tiers['tier1_count']} ({tiers['tier1_pct']:.1f}%) / "
        f"{tiers['tier2_count']} ({tiers['tier2_pct']:.1f}%)",
    )
    table.add_row(
        "Escalations",
        f"{tiers['escalated_pages']} ({tiers['escalation_pct']:.1f}%)",
    )
    table.add_row(
        "False-Cheap Rate",
        f"{accuracy['false_cheap_count']} ({accuracy['false_cheap_rate_pct']:.2f}%)",
    )
    table.add_row("Character Error Rate (CER)", f"{fidelity['cer']:.4f}")
    table.add_row("Word Error Rate (WER)", f"{fidelity['wer']:.4f}")
    table.add_row(
        "Table Row/Col Preservation",
        f"{fidelity['table_row_col_preservation_pct']:.2f}%",
    )

    console.print(table)
    if out is not None:
        console.print(f"[bold]Saved benchmark results to:[/bold] {out}")


@app.command("golden")
def golden_cmd(
    num_docs: Annotated[
        int,
        typer.Option(
            "--num-docs",
            min=50,
            max=150,
            help="Number of mixed synthetic PDFs in the golden set (50-150).",
        ),
    ] = 60,
    margin_delta: Annotated[
        float,
        typer.Option(
            "--margin-delta",
            min=0.005,
            max=0.10,
            help="Non-inferiority margin delta (default 0.02 = 2%).",
        ),
    ] = 0.02,
    out: Annotated[
        Path | None,
        typer.Option(
            "--out",
            "-o",
            help="Optional output path for full JSON golden set report.",
        ),
    ] = None,
) -> None:
    """Run 1-command golden set (50-150 docs) with non-inferiority gate & Pareto curve."""
    from eval.run_golden import run_golden_evaluation

    rep = run_golden_evaluation(num_docs=num_docs, margin_delta=margin_delta, out_path=out)

    ni_table = Table(title=f"Non-Inferiority Gate (Golden Set: {num_docs} docs, Δ={margin_delta})")
    ni_table.add_column("Group", style="cyan")
    ni_table.add_column("Candidate")
    ni_table.add_column("n", justify="right")
    ni_table.add_column("Cand Acc", justify="right")
    ni_table.add_column("Exp Acc", justify="right")
    ni_table.add_column("CI95 Lower", justify="right")
    ni_table.add_column("Verdict", style="bold")
    for row in rep["non_inferiority"]:
        color = "green" if row["passed"] else "red"
        ni_table.add_row(
            row["group"],
            row["candidate_name"],
            str(row["n"]),
            f"{row['candidate_accuracy'] * 100:.2f}%",
            f"{row['reference_accuracy'] * 100:.2f}%",
            f"{row['ci_lower_95'] * 100:.2f}%",
            f"[{color}]{row['verdict']}[/{color}]",
        )
    console.print(ni_table)

    led = rep["cost_ledgers"]
    console.print(
        f"[bold]Measured Cost (Router 3-Tier):[/bold] {led['router_3tier']['cost_display']} "
        f"({led['router_3tier']['cost_per_page_display']}) | "
        f"[bold]All-Expensive:[/bold] {led['expensive_only']['cost_display']} | "
        f"[bold]Unpriced Probe:[/bold] {led['unpriced_probe']['cost_display']}"
    )
    if out is not None:
        console.print(f"[bold]Saved full golden report to:[/bold] {out}")


@app.command("serve")
def serve_cmd(
    host: Annotated[
        str,
        typer.Option("--host", help="Host interface to bind."),
    ] = "127.0.0.1",
    port: Annotated[
        int,
        typer.Option("--port", min=1, max=65535, help="Port to listen on."),
    ] = 8000,
    cache_dir: Annotated[
        Path,
        typer.Option("--cache-dir", help="Disk cache directory used by the Web Studio."),
    ] = Path(".pdf_router_cache"),
) -> None:
    """Launch the interactive PDF Cheap Router Studio web app (FastAPI + Uvicorn)."""
    try:
        import uvicorn

        from pdf_router.web import create_app
    except ImportError as exc:
        typer.echo(
            "Web Studio requires optional extra: pip install 'pdf-cheap-router[web]'",
            err=True,
        )
        raise typer.Exit(code=1) from exc

    console.print(
        f"[bold green]Starting pdf-cheap-router Studio[/bold green] at "
        f"[link=http://{host}:{port}]http://{host}:{port}[/link]"
    )
    uvicorn.run(create_app(default_cache_dir=cache_dir), host=host, port=port)


if __name__ == "__main__":
    app()
