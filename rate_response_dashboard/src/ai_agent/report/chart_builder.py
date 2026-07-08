"""Plotly figures → base64-encoded PNGs for HTML inlining.

Visual contract: matches the existing dashboard pivot view's combo pattern
exactly — stacked bars of volume by a dimension + overlay line of the
rate metric on a secondary y-axis. Analyst muscle memory carries straight
from the dashboard to the report.

Every chart function returns a base64 string (no `data:image/png;base64,`
prefix — the template adds it). On kaleido failure the function returns
None; the template renders a "chart unavailable" placeholder so a single
broken chart never tanks the whole report.

Import order intentionally pulls dashboard.plotly_template so the
omni_light template is registered as the Plotly default even when the
report is generated outside the Dash process (e.g. CLI smoke tests).
"""
from __future__ import annotations

import base64
import logging
import threading
from typing import Iterable, Sequence

import plotly.graph_objects as go


# Per-chart render timeout in seconds. Kaleido + Chromium occasionally
# deadlocks on a tab (we saw a 16-minute hang on chart 11 of 12 on
# 2026-06-17 21:06), and `fig.to_image()` itself does not honor a
# timeout argument. The render runs on a daemon thread; if it doesn't
# finish in this window we abandon it and return None so the rest of
# the pipeline keeps moving. Empirically a healthy chart renders in
# ~2s, so 30s is a comfortable safety margin without hiding real slow
# regressions.
_CHART_RENDER_TIMEOUT = 30

# Register omni_light as the Plotly default. Side-effect import.
from dashboard import plotly_template  # noqa: F401

from ..facts import (
    BigMacAnalysis,
    CalibrationPoint,
    KPIRow,
    ReportFacts,
    SliceTrendBundle,
    TopCombinationAnalysis,
)

log = logging.getLogger(__name__)


# Mirrors dashboard.plotly_template.OMNI_PALETTE for visual continuity.
PALETTE = [
    "#1a4d8c", "#4a7bb7", "#2e7a52", "#c98a25", "#b3434a",
    "#6b7d92", "#7e9bc0", "#4f6378", "#a9b8c8", "#384a5e",
]
LINE_COLOR = "#b3434a"   # rate-overlay color, matches pivot view "BAD" tone
MUTED = "#6b7d92"


def _plotly_safe(text) -> str:
    """Escape `$` so Plotly + Kaleido don't treat `$X / $Y` as a MathJax
    formula. The annual_fee values (`$0 / $0`, `$95 / $95`) trigger
    MathJax inline-math mode and the chart ends up rendering only the
    fragment between the dollars ('0/' instead of '$0 / $0').

    Tried three escapes side-by-side via kaleido:
      • `\\$`  → backslash renders literally ('annual_fee=\\$0 / \\$0').
      • `＄`   (U+FF04 fullwidth) → renders fine but visibly wider glyph
                with extra padding.
      • `&#36;` → renders as a plain `$`, no artifact, no MathJax trigger.

    HTML entity wins: Plotly decodes the entity AFTER MathJax sees the
    text, so MathJax never sees a `$` to parse, but the reader sees one.
    The escape is a no-op when no `$` is present, so it's safe to apply
    to every label."""
    s = "" if text is None else str(text)
    return s.replace("$", "&#36;")


def fig_to_base64(
    fig: go.Figure, width: int = 960, height: int = 380,
    *, name: str = "chart",
) -> str | None:
    """Render to PNG. Never raises — a chart failure must not break the report.

    Runs `fig.to_image()` on a daemon thread with a hard timeout so a
    kaleido / chromium deadlock can never freeze the pipeline. On 2026-06-17
    a stuck kaleido tab silently hung a production report for 16 minutes
    before the user ^C'd; this wrapper makes the worst case a single
    placeholder chart, not a frozen run.

    `name` is logged on success (debug) and on timeout (warning) so the
    next failed run tells us which chart died.
    """
    result: dict = {"png": None, "err": None}

    def _render() -> None:
        try:
            result["png"] = fig.to_image(
                format="png", width=width, height=height, scale=2,
            )
        except Exception as e:                         # noqa: BLE001
            result["err"] = e

    t = threading.Thread(target=_render, daemon=True, name=f"chart-render:{name}")
    t.start()
    t.join(timeout=_CHART_RENDER_TIMEOUT)

    if t.is_alive():
        log.warning(
            "chart render %r hung past %ds — abandoning so the pipeline can "
            "continue. The rendered report will show a placeholder for this "
            "chart.", name, _CHART_RENDER_TIMEOUT,
        )
        return None
    if result["err"] is not None:
        log.warning("chart render %r failed: %s", name, result["err"])
        return None
    log.debug("chart render %r OK", name)
    return base64.b64encode(result["png"]).decode("ascii")


# ============================================================================
# Combo chart — stacked bars of volume by `dim` + overlay line of overall rate
# ============================================================================


def combo_volume_rate(
    rows: Iterable[KPIRow],
    dim_label: str,
    overall_trend: Sequence[KPIRow],
    rate_metric: str = "nrr",
    rate_label: str = "Overall NRR",
    title: str | None = None,
    top_n_values: int = 10,
    *,
    name: str = "combo",
) -> str | None:
    """Stacked bars (volume by dim_value, ordered by latest-month volume)
    + overlay line of overall NRR on the secondary y-axis.

    Long-tail dim_values are bucketed into "Other" so the legend stays
    readable — same trick the pivot view uses for high-cardinality dims.
    """
    rows = list(rows)
    if not rows:
        return None
    months = sorted({r.campaign_month for r in rows})
    if not months:
        return None
    latest = months[-1]

    # Rank dim_values by latest-month volume, take top_n, bucket rest as "Other".
    latest_by_v: dict = {}
    for r in rows:
        if r.campaign_month != latest:
            continue
        latest_by_v[r.dim_value] = (r.volume or 0) + latest_by_v.get(r.dim_value, 0)
    sorted_vs = sorted(latest_by_v.items(), key=lambda kv: kv[1], reverse=True)
    keep_set = {v for v, _ in sorted_vs[:top_n_values]}
    has_other = len(sorted_vs) > top_n_values

    # Aggregate volume by (canonical_value, month).
    series: dict = {}  # value → {month: volume}
    for r in rows:
        v = r.dim_value if r.dim_value in keep_set else ("Other" if r.dim_value is not None else "Other")
        series.setdefault(v, {})
        series[v][r.campaign_month] = (r.volume or 0) + series[v].get(r.campaign_month, 0)

    # Preserve legend order: top values by latest-month volume, then Other last.
    legend_order = [v for v, _ in sorted_vs[:top_n_values]]
    if has_other:
        legend_order.append("Other")

    fig = go.Figure()
    for i, v in enumerate(legend_order):
        ys = [series.get(v, {}).get(m, 0) for m in months]
        fig.add_bar(
            x=months, y=ys, name=_plotly_safe(v),
            marker_color=PALETTE[i % len(PALETTE)],
        )

    # Overlay line of overall rate on the secondary axis. Sourced from
    # overall_trend (the full mart aggregated over all dims), aligned to
    # the same `months` list so the x-axis lines up cleanly.
    overall_by_m = {r.campaign_month: r for r in overall_trend}
    line_y = [_get_metric(overall_by_m.get(m), rate_metric) for m in months]
    fig.add_scatter(
        x=months, y=line_y,
        mode="lines+markers", name=rate_label,
        yaxis="y2",
        line=dict(color=LINE_COLOR, width=2.5),
        marker=dict(size=7, line=dict(color="#ffffff", width=1.5)),
    )

    fig.update_layout(
        barmode="stack",
        title=dict(text=title, x=0.02, xanchor="left",
                   font=dict(size=14, color="#0e2238")) if title else None,
        xaxis=dict(title=None),
        yaxis=dict(title="Volume", tickformat=",.0f"),
        yaxis2=dict(
            title=rate_label, overlaying="y", side="right",
            tickformat=".2%", showgrid=False, rangemode="tozero",
        ),
        legend=dict(orientation="h", yanchor="bottom", y=1.02,
                    xanchor="right", x=1, font=dict(size=11)),
        margin=dict(l=64, r=72, t=48, b=48),
    )
    return fig_to_base64(fig, name=name)


# ============================================================================
# Convenience wrappers — each section's main chart
# ============================================================================


def overall_combo(facts: ReportFacts) -> str | None:
    """Section A combo: stacked bars by annual_fee + overlay overall NRR."""
    rows = [r for r in facts.product_trend]
    return combo_volume_rate(
        rows=rows,
        dim_label="annual_fee",
        overall_trend=facts.overall_trend,
        title="Volume mix by product &amp; overall NRR",
        name="overall_combo",
    )


def slice_combo(rows: list[KPIRow], dim: str, facts: ReportFacts) -> str | None:
    """One combo per slice dim. Bars by dim_value, line of overall NRR."""
    return combo_volume_rate(
        rows=rows,
        dim_label=dim,
        overall_trend=facts.overall_trend,
        title=f"Volume mix by {dim} &amp; overall NRR",
        name=f"slice_{dim}",
    )


def big_mac_overall_combo(bm: BigMacAnalysis) -> str | None:
    """Big Mac overall: bars by drill_dim within the cohort + line of cohort NRR."""
    if bm.cohort_empty or not bm.by_drill_trend:
        return None
    return combo_volume_rate(
        rows=bm.by_drill_trend,
        dim_label=bm.drill_dim or "drill",
        overall_trend=bm.overall_trend,
        rate_label="Big Mac NRR",
        title=f"Big Mac — volume by {bm.drill_dim} &amp; cohort NRR",
        name="big_mac_overall",
    )


# ============================================================================
# Big Mac drill — multi-line of per-value NRR (no mix bars)
# ============================================================================


def big_mac_drill_trend(bm: BigMacAnalysis) -> str | None:
    """Per-vs_band NRR within Big Mac cohort. Multi-line — the point here
    is per-slice rate, not mix."""
    if bm.cohort_empty or not bm.by_drill_trend:
        return None
    rows = bm.by_drill_trend
    values = sorted({r.dim_value for r in rows if r.dim_value is not None})
    fig = go.Figure()
    for i, v in enumerate(values):
        ser = sorted([r for r in rows if r.dim_value == v], key=lambda r: r.campaign_month)
        fig.add_scatter(
            x=[r.campaign_month for r in ser],
            y=[r.nrr for r in ser],
            mode="lines+markers", name=_plotly_safe(v),
            line=dict(color=PALETTE[i % len(PALETTE)], width=2),
            marker=dict(size=6),
        )
    fig.update_layout(
        title=dict(text=f"Big Mac NRR by {bm.drill_dim} — per-slice rate",
                   x=0.02, xanchor="left", font=dict(size=14, color="#0e2238")),
        yaxis=dict(title="NRR", tickformat=".2%", rangemode="tozero"),
        xaxis=dict(title=None),
        legend=dict(orientation="h", yanchor="bottom", y=1.02,
                    xanchor="right", x=1, font=dict(size=11)),
        margin=dict(l=64, r=24, t=48, b=48),
    )
    return fig_to_base64(fig, name="big_mac_drill")


# ============================================================================
# Top combination movers — diverging horizontal bar (gainers vs losers)
# ============================================================================


def top_combo_movers_chart(combos: TopCombinationAnalysis) -> str | None:
    """MoM view of Section D top combination movers."""
    return _combo_movers_chart_base(
        gainers=combos.top_gainers, losers=combos.top_losers,
        prior=combos.prior_month, latest=combos.latest_month,
        period_label="MoM", name="top_combo_movers",
    )


def top_combo_movers_yoy_chart(combos: TopCombinationAnalysis) -> str | None:
    """YoY view of Section D top combination movers. Returns None when no
    YoY anchor is available (mart history < 12 months from latest)."""
    if not combos.yoy_anchor_month:
        return None
    return _combo_movers_chart_base(
        gainers=combos.top_gainers_yoy, losers=combos.top_losers_yoy,
        prior=combos.yoy_anchor_month, latest=combos.latest_month,
        period_label="YoY", name="top_combo_movers_yoy",
    )


def _combo_movers_chart_base(
    *, gainers, losers, prior: str | None, latest: str, period_label: str,
    name: str,
) -> str | None:
    """Horizontal bar: gainers (green, right) and losers (red, left), each
    bar labeled with the combination's dim_values. Most extreme movers at
    the top of each half. Shared by the MoM and YoY variants — only the
    title differs."""
    if not gainers and not losers:
        return None

    # Stack losers on top (red), gainers below (green), so absolute biggest
    # appears furthest from the zero line — visually obvious.
    rows = []
    for m in losers:
        rows.append((_combo_label(m), m.delta_bps, "loser"))
    for m in reversed(gainers):
        rows.append((_combo_label(m), m.delta_bps, "gainer"))

    labels = [r[0] for r in rows]
    deltas = [r[1] for r in rows]
    colors = ["#b3434a" if r[2] == "loser" else "#2e7a52" for r in rows]

    fig = go.Figure()
    fig.add_bar(
        x=deltas, y=labels, orientation="h",
        marker_color=colors,
        text=[f"{d:+.0f} bps" for d in deltas],
        # `auto` lets Plotly slide the bps value INSIDE the bar when
        # there's no room outside — keeps the longest negative bar's
        # value from spilling left into the y-axis label area.
        textposition="auto",
        textfont=dict(size=10),
        cliponaxis=False,
    )
    fig.update_layout(
        title=dict(
            text=f"Top combination NRR movers — {period_label} ({prior} → {latest})",
            x=0.02, xanchor="left", font=dict(size=14, color="#0e2238"),
        ),
        xaxis=dict(title="Δ NRR (bps)", zeroline=True, zerolinecolor="#5a6573"),
        yaxis=dict(title=None, automargin=True),
        showlegend=False,
        # Wider left margin: longest label so far is ~46 chars
        # ('vs_band=731-830 × Prospect_type=Retargeting'). 200 px gives
        # ~12 chars-per-100px headroom and the y-axis `automargin=True`
        # still expands further if a longer combo lands later.
        margin=dict(l=200, r=64, t=48, b=48),
    )
    return fig_to_base64(fig, height=max(280, 28 * len(rows) + 80), name=name)


def _combo_label(m) -> str:
    """Render dim_values into a compact 'dim=val × dim=val' label.
    `$X / $Y` annual_fee values are MathJax-escaped via _plotly_safe so
    Plotly doesn't strip them down to the inner '0/' fragment."""
    parts = [f"{k}={_plotly_safe(v)}" for k, v in m.dim_values.items()]
    return " × ".join(parts)


# ============================================================================
# Calibration trend — TRM vs XPM A/E over time
# ============================================================================


def calibration_trend(points: Sequence[CalibrationPoint]) -> str | None:
    """Multi-line A/E calibration chart, one line per registered model.

    Iterates `models.MODELS` for the legend / color list so adding a new
    prediction model (e.g. MLM, XPM07) doesn't require touching this
    function — just append the ModelDef in `src/ai_agent/models.py`."""
    if not points:
        return None
    from .. import models as _models

    months = sorted({p.campaign_month for p in points})
    fig = go.Figure()
    for m_def in _models.MODELS:
        ys = []
        for m in months:
            pt = next((p for p in points if p.campaign_month == m and p.model == m_def.name), None)
            ys.append(pt.ae_ratio if (pt and pt.available) else None)
        fig.add_scatter(
            x=months, y=ys,
            mode="lines+markers", name=f"{m_def.name} A/E",
            line=dict(color=m_def.chart_color, width=2),
            marker=dict(size=6),
            connectgaps=False,
        )
    fig.add_hline(y=1.0, line=dict(color=MUTED, width=1, dash="dash"))
    title_models = " vs ".join(m.name for m in _models.MODELS)
    fig.update_layout(
        title=dict(text=f"A/E calibration — {title_models}",
                   x=0.02, xanchor="left", font=dict(size=14, color="#0e2238")),
        yaxis=dict(title="A/E ratio"),
        xaxis=dict(title=None),
        legend=dict(orientation="h", yanchor="bottom", y=1.02,
                    xanchor="right", x=1, font=dict(size=11)),
        margin=dict(l=64, r=24, t=48, b=48),
    )
    return fig_to_base64(fig, name="calibration")


# ---------------------------------------------------------------- helpers


def _get_metric(row: KPIRow | None, metric: str) -> float | None:
    if row is None:
        return None
    return getattr(row, metric, None)
