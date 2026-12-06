"""Self-contained HTML visual debug report generator for pdf-cheap-router."""

from __future__ import annotations

import base64
import html
from pathlib import Path

from pdf_router.parsers.base import open_pymupdf_document
from pdf_router.schemas import DocumentOutput, Tier

_TIER_BADGE_COLORS: dict[str, tuple[str, str]] = {
    Tier.TIER0_NATIVE.value: ("#0f766e", "#ccfbf1"),
    Tier.TIER1_LAYOUT.value: ("#1d4ed8", "#dbeafe"),
    Tier.TIER2_HEAVY.value: ("#b45309", "#fef3c7"),
}

_STATUS_BADGE_COLORS: dict[str, tuple[str, str]] = {
    "ok": ("#15803d", "#dcfce7"),
    "fallback": ("#a16207", "#fef9c3"),
    "failed": ("#b91c1c", "#fee2e2"),
}


def _render_thumbnails(
    pdf_path: Path,
    max_pages: int = 100,
    dpi: int = 48,
    password: str | None = None,
) -> dict[int, str]:
    """Render compact base64 PNG thumbnails for up to max_pages of pdf_path."""
    thumbs: dict[int, str] = {}
    if not pdf_path.is_file():
        return thumbs
    try:
        with open_pymupdf_document(pdf_path, password=password) as doc:
            for idx in range(min(doc.page_count, max_pages)):
                pix = doc[idx].get_pixmap(dpi=dpi)
                b64 = base64.b64encode(pix.tobytes("png")).decode("ascii")
                thumbs[idx + 1] = f"data:image/png;base64,{b64}"
    except Exception:
        return thumbs
    return thumbs


def render_html_report(
    doc_output: DocumentOutput,
    pdf_path: Path | None = None,
    include_thumbnails: bool = True,
    password: str | None = None,
) -> str:
    """Render a self-contained HTML visual debug dashboard for a parsed DocumentOutput."""
    stats = doc_output.stats
    total_pages = max(1, stats.total_pages)
    t0_cnt = stats.tier_counts.get(Tier.TIER0_NATIVE.value, 0)
    t1_cnt = stats.tier_counts.get(Tier.TIER1_LAYOUT.value, 0)
    t2_cnt = stats.tier_counts.get(Tier.TIER2_HEAVY.value, 0)
    t0_pct = (t0_cnt / total_pages) * 100.0
    t1_pct = (t1_cnt / total_pages) * 100.0
    t2_pct = (t2_cnt / total_pages) * 100.0

    source_pdf = pdf_path if pdf_path is not None else Path(doc_output.source_path)
    thumbs = (
        _render_thumbnails(source_pdf, password=password)
        if include_thumbnails
        else {}
    )

    page_cards: list[str] = []
    for p in doc_output.pages:
        t_fg, t_bg = _TIER_BADGE_COLORS.get(p.final_tier.value, ("#334155", "#e2e8f0"))
        s_fg, s_bg = _STATUS_BADGE_COLORS.get(p.status, ("#334155", "#e2e8f0"))

        thumb_html = ""
        if p.page_num in thumbs:
            thumb_html = (
                f'<img class="thumb" src="{thumbs[p.page_num]}" '
                f'alt="Page {p.page_num} thumbnail" />'
            )

        esc_html = (
            f'<span class="badge" style="color:#9a3412;background:#ffedd5">'
            f"Escalated: {html.escape(p.escalation_reason or '')}</span>"
            if p.escalated
            else ""
        )
        cache_html = (
            '<span class="badge" style="color:#4338ca;background:#e0e7ff">Cache Hit</span>'
            if p.cache_hit
            else ""
        )
        err_html = (
            f'<div class="error-box">{html.escape(p.error)}</div>'
            if p.error
            else ""
        )

        feat_html = ""
        if p.features is not None:
            f = p.features
            feat_html = (
                f"Chars: <b>{f.char_count}</b> · "
                f"ImgCov: <b>{f.image_coverage:.2f}</b> · "
                f"Garbled: <b>{f.garbled_ratio:.4f}</b> · "
                f"Lines: <b>{f.line_drawing_count}</b> · "
                f"Cols: <b>{f.column_clusters}</b> · "
                f"TableHint: <b>{'Yes' if f.has_tables_hint else 'No'}</b>"
            )

        preview_text = p.markdown[:1800] + (
            "\n... [truncated]" if len(p.markdown) > 1800 else ""
        )
        tier_badge = (
            f'<span class="badge" style="color:{t_fg};background:{t_bg}">'
            f"{html.escape(p.final_tier.value)}</span>"
        )
        status_badge = (
            f'<span class="badge" style="color:{s_fg};background:{s_bg}">'
            f"{html.escape(p.status)}</span>"
        )
        reason_badge = (
            '<span class="badge" style="color:#334155;background:#f1f5f9">'
            f"{html.escape(p.routing_reason)}</span>"
        )
        page_cards.append(
            f"""
            <article class="page-card">
              <div class="card-header">
                <div class="card-title">Page {p.page_num}</div>
                <div class="badges">
                  {tier_badge}
                  {status_badge}
                  {reason_badge}
                  {esc_html}
                  {cache_html}
                </div>
              </div>
              <div class="card-body">
                {thumb_html}
                <div class="card-meta">
                  <div class="meta-line">{feat_html}</div>
                  <div class="meta-line">
                    Inspect: <b>{p.inspect_ms:.2f} ms</b> ·
                    Parse: <b>{p.parse_ms:.2f} ms</b> ·
                    Cost: <b>${p.cost_usd:.4f}</b> ·
                    HTML Tables: <b>{len(p.tables_html)}</b>
                  </div>
                  {err_html}
                  <details>
                    <summary>Extracted Markdown Preview ({len(p.markdown)} chars)</summary>
                    <pre class="md-preview">{html.escape(preview_text)}</pre>
                  </details>
                </div>
              </div>
            </article>
            """
        )

    title = html.escape(Path(doc_output.source_path).name)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>pdf-cheap-router Debug Report - {title}</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
           background: #f8fafc; color: #0f172a; margin: 0; padding: 24px; }}
    .container {{ max-width: 1120px; margin: 0 auto; }}
    h1 {{ font-size: 22px; margin: 0 0 6px 0; }}
    .subtitle {{ color: #475569; font-size: 13px; margin-bottom: 20px; }}
    .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
                 gap: 12px; margin-bottom: 18px; }}
    .kpi {{ background: #ffffff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 14px; }}
    .kpi-label {{ font-size: 12px; color: #64748b; text-transform: uppercase; }}
    .kpi-value {{ font-size: 22px; font-weight: 700; margin-top: 4px; }}
    .tier-bar {{ display: flex; height: 14px; border-radius: 999px; overflow: hidden;
                 background: #e2e8f0; margin-bottom: 8px; }}
    .tier-legend {{ display: flex; gap: 16px; font-size: 13px; color: #334155;
                    margin-bottom: 22px; flex-wrap: wrap; }}
    .page-card {{ background: #ffffff; border: 1px solid #e2e8f0; border-radius: 10px;
                  padding: 16px; margin-bottom: 14px; }}
    .card-header {{ display: flex; justify-content: space-between; align-items: center;
                    gap: 10px; flex-wrap: wrap; margin-bottom: 12px; }}
    .card-title {{ font-weight: 700; font-size: 16px; }}
    .badges {{ display: flex; gap: 6px; flex-wrap: wrap; }}
    .badge {{ font-size: 12px; font-weight: 600; padding: 3px 8px; border-radius: 999px; }}
    .card-body {{ display: flex; gap: 16px; align-items: flex-start; }}
    .thumb {{ width: 110px; border: 1px solid #cbd5e1; border-radius: 6px; flex-shrink: 0; }}
    .card-meta {{ flex: 1; min-width: 0; }}
    .meta-line {{ font-size: 13px; color: #334155; margin-bottom: 6px; }}
    .error-box {{ background: #fef2f2; border: 1px solid #fecaca; color: #991b1b;
                  padding: 8px 10px; border-radius: 6px; font-size: 12px; margin: 8px 0; }}
    details summary {{ cursor: pointer; font-size: 13px; font-weight: 600; color: #1d4ed8;
                       margin-top: 8px; }}
    .md-preview {{ background: #0f172a; color: #e2e8f0; padding: 12px; border-radius: 8px;
                   font-size: 12px; overflow-x: auto; white-space: pre-wrap; margin-top: 8px; }}
  </style>
</head>
<body>
  <div class="container">
    <h1>pdf-cheap-router Visual Debug Report</h1>
    <div class="subtitle">
      File: <b>{title}</b> · SHA-256: <code>{html.escape(doc_output.pdf_sha256[:16])}...</code>
    </div>
    <section class="kpi-grid">
      <div class="kpi">
        <div class="kpi-label">Total Pages</div>
        <div class="kpi-value">{stats.total_pages}</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Estimated Cost</div>
        <div class="kpi-value">${stats.estimated_cost_usd:.4f}</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Cost Savings</div>
        <div class="kpi-value" style="color:#0f766e">{stats.cost_savings_pct:.2f}%</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Elapsed Time</div>
        <div class="kpi-value">{stats.total_elapsed_ms:.1f} ms</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Escalated / Downgraded</div>
        <div class="kpi-value">{stats.escalated_pages} / {stats.budget_downgraded_pages}</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Stitched Tables</div>
        <div class="kpi-value">{stats.stitched_tables_count}</div>
      </div>
    </section>
    <div class="tier-bar">
      <div style="width:{t0_pct:.2f}%;background:#0f766e" title="Tier 0: {t0_cnt}"></div>
      <div style="width:{t1_pct:.2f}%;background:#2563eb" title="Tier 1: {t1_cnt}"></div>
      <div style="width:{t2_pct:.2f}%;background:#d97706" title="Tier 2: {t2_cnt}"></div>
    </div>
    <div class="tier-legend">
      <span>● Tier 0 Native: <b>{t0_cnt}</b> ({t0_pct:.1f}%)</span>
      <span>● Tier 1 Layout: <b>{t1_cnt}</b> ({t1_pct:.1f}%)</span>
      <span>● Tier 2 Heavy: <b>{t2_cnt}</b> ({t2_pct:.1f}%)</span>
      <span>● Cache Hits: <b>{stats.cache_hits}</b></span>
      <span>● Headers/Footers Stripped:
        <b>{stats.headers_stripped_count}/{stats.footers_stripped_count}</b></span>
    </div>
    {"".join(page_cards)}
  </div>
</body>
</html>
"""


def write_html_report(
    doc_output: DocumentOutput,
    out_path: Path,
    pdf_path: Path | None = None,
    include_thumbnails: bool = True,
    password: str | None = None,
) -> Path:
    """Write the self-contained HTML debug report to out_path."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    html_str = render_html_report(
        doc_output,
        pdf_path=pdf_path,
        include_thumbnails=include_thumbnails,
        password=password,
    )
    path.write_text(html_str, encoding="utf-8")
    return path
