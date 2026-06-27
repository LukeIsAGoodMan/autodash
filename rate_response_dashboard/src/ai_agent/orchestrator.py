"""Top-level pipeline: marts → ReportPackage.

Reads all parquet/csv inputs once, then hands pure DataFrames to each
analysis module. Charts are built last (after all analysis is done) so the
chart layer can compose multiple fact bundles into a single figure.
"""
from __future__ import annotations

import polars as pl

from src.build_mart import read_mart
from src.ingest_decile import read_decile_port_mart, read_decile_sc_mart

from pathlib import Path

from . import action_items, big_mac, combinations, commentary_cleanup, mix_analysis, model_catch, model_compare, mom_yoy, slice_trends, snapshot_builder, tldr as tldr_mod
from .facts import ReportPackage
from .llm import auditor as llm_auditor
from .llm import factory as llm_factory
from .llm import writer as llm_writer
from .llm.client import LLMClient, LLMError
from .paf.cache import load_or_extract as paf_load_or_extract
from .paf.reader import month_from_filename
from .report import chart_builder


log = __import__("logging").getLogger(__name__)


# ----- reproducibility helpers (P4.1) -----
# Captured into ReportPackage.config_snapshot at build time. Failures are
# swallowed and become None / False — a missing git binary or a non-repo
# checkout must NEVER fail report generation.

def _git_sha() -> str | None:
    """Short HEAD SHA of the current working tree, or None when git
    isn't available (e.g. running from a tarball)."""
    try:
        import subprocess
        out = subprocess.check_output(
            ["git", "rev-parse", "--short=12", "HEAD"],
            stderr=subprocess.DEVNULL, timeout=2,
        )
        return out.decode("ascii", errors="replace").strip() or None
    except Exception:
        return None


def _git_is_dirty() -> bool:
    """True when the working tree has uncommitted changes — the report's
    code state is not exactly the named SHA. Surfaced in the header so a
    reader knows the SHA is approximate."""
    try:
        import subprocess
        out = subprocess.check_output(
            ["git", "status", "--porcelain"],
            stderr=subprocess.DEVNULL, timeout=2,
        )
        return bool(out.strip())
    except Exception:
        return False


def build_report_package(cfg: dict, target_month: str | None = None) -> ReportPackage:
    """Build the report.

    `target_month` lets the caller pick the report's "as-of" month
    (format YYYY-MM). The mart, decile mart, and maturity dict are
    truncated to months `<= target_month` so every downstream analysis —
    MoM/YoY anchors, lookback windows, chart trends — treats the chosen
    month as the latest. When None (default), the latest month available
    in the mart is used, matching the original behavior.
    """
    rollup_df = read_mart(cfg["paths"]["mart_dir"])
    decile_port = read_decile_port_mart(cfg["paths"]["decile_port_mart_dir"])
    _ = read_decile_sc_mart(cfg["paths"]["decile_sc_mart_dir"])  # reserved
    maturity = snapshot_builder.load_maturity(cfg)

    if target_month:
        # Pin the report's latest month to the user-chosen one by dropping
        # any data beyond it. Everything downstream auto-derives "latest"
        # from max(months) so no other module needs to know.
        if "campaign_month" in rollup_df.columns:
            rollup_df = rollup_df.filter(pl.col("campaign_month") <= target_month)
        if decile_port is not None and "campaign_month" in decile_port.columns:
            decile_port = decile_port.filter(pl.col("campaign_month") <= target_month)
        maturity = {m: info for m, info in maturity.items() if m <= target_month}

    ai_cfg = cfg.get("ai_agent", {})

    facts = snapshot_builder.build(rollup_df, maturity, cfg)
    mm = mom_yoy.compute(facts)
    mix = mix_analysis.compute(facts)
    slice_bundle = slice_trends.compute(facts, lookback_months=int(ai_cfg.get("chart_lookback_months", 15)))
    bm = big_mac.compute(facts, ai_cfg.get("big_mac", {}))
    combos = combinations.compute(rollup_df, cfg)
    catch = model_catch.compute(facts, mm)
    model = model_compare.compute(rollup_df, decile_port, facts)

    charts = _build_charts(facts, mix, slice_bundle, bm, combos, model, ai_cfg)

    pkg = ReportPackage(
        facts=facts,
        mom_yoy=mm,
        mix=mix,
        slice_trends=slice_bundle,
        big_mac=bm,
        combinations=combos,
        model_catch=catch,
        model=model,
        config_snapshot={
            "small_cell_threshold": cfg.get("dashboard", {}).get("small_cell_threshold"),
            "maturity_threshold_months": cfg.get("mart", {}).get("maturity_threshold_months"),
            "report_title": cfg.get("dashboard", {}).get("title"),
            "big_mac": ai_cfg.get("big_mac"),
            "llm_provider": (ai_cfg.get("llm") or {}).get("provider"),
            # Reproducibility metadata. The template surfaces these in the
            # header watermark and a one-line footer command so a reader
            # can re-run the exact same report when something looks off.
            "git_sha":              _git_sha(),
            "git_dirty":            _git_is_dirty(),
            "llm_model":            (ai_cfg.get("llm") or {}).get("model"),
            "audit_enabled":        (ai_cfg.get("llm") or {}).get("audit_enabled", True),
            "global_audit_enabled": (ai_cfg.get("llm") or {}).get("global_audit_enabled", True),
        },
        charts=charts,
    )

    # Stage 2 LLM commentary. Skipped entirely when ai_agent.llm.enabled
    # is false — pipeline stays Stage-1-compatible. When enabled, never
    # raise out of this block: a missing API key, a network outage, or
    # an empty model response all get translated into per-slot fallback
    # commentary that names the reason in the rendered report.
    llm_cfg = ai_cfg.get("llm") or {}
    if llm_cfg.get("enabled", False):
        try:
            client = llm_factory.build_client(cfg)
        except LLMError as e:
            log.warning("LLM client unavailable, every slot will show fallback: %s", e)
            pkg.commentary = llm_writer.populate_all_fallback(pkg, str(e))
        else:
            # Stage 3: load PAF events for the target month BEFORE writer
            # runs — writer needs them in pkg to thread into section
            # payloads and unlock causal-language commentary with citation.
            paf_cfg = ai_cfg.get("paf") or {}
            if paf_cfg.get("enabled", False):
                pkg.paf_events = _load_paf_events(
                    paf_cfg, target_month or pkg.facts.latest_month, client,
                )
            pkg.commentary = llm_writer.write_commentary(pkg, client)
            # Deterministic post-write cleanup — INDEPENDENT of audit_enabled.
            # Causal-phrase rewrite + annual-fee normalize + mart-vocab check.
            # Lives outside the audit pipeline so convention guarantees hold
            # even when the LLM auditor is off (the 2026-06-17 manager review
            # caught $X/$Y unspaced, 'due to' without backing, and a '531-830'
            # vs_band hallucination all because cleanup used to live inside
            # audit_commentary). See `commentary_cleanup.apply_post_write_cleanup`.
            commentary_cleanup.apply_post_write_cleanup(pkg)
            # Sprint B: independent audit pass over the writer's output.
            # Same LLM endpoint, fresh system prompt that frames the model
            # as a reviewer rather than an author. Costs ~1 extra call per
            # section; disable via ai_agent.llm.audit_enabled: false if
            # spend matters more than quality control.
            if llm_cfg.get("audit_enabled", True):
                pkg.audit_findings = llm_auditor.audit_commentary(
                    pkg, pkg.commentary, client,
                )
                # Tier-2 reducer — needs per-section findings as input, so
                # only runs when audit_enabled is on. Adds ~1 LLM call per
                # report (compressed payload, ~5-10K input tokens).
                if llm_cfg.get("global_audit_enabled", True):
                    pkg.global_audit = llm_auditor.audit_global(
                        pkg, pkg.commentary, pkg.audit_findings, client,
                    )

    # P3.1: deterministic Action Items — walks the (possibly auditor-
    # patched + cleanup-rewritten) commentary plus facts. Runs LAST so
    # it sees the final published state. Pure rule-based; no LLM call.
    pkg.action_items = action_items.extract(pkg)

    # P4.3: executive 3-bullet TL;DR. Reads `pkg.action_items` for the
    # concern bullet, so must run AFTER action_items.extract. Pure
    # deterministic; no LLM call.
    pkg.tldr = tldr_mod.extract(pkg)

    return pkg


def _build_charts(facts, mix, slice_bundle, bm, combos, model, ai_cfg) -> dict[str, str]:
    """Each chart is independent — one failure does not fail the report.

    Combo charts (stacked-bar volume by dim_value + overlay rate line) are
    the primary visualization, matching the pivot view in the dashboard.

    Built sequentially with an info log per chart so a kaleido stall is
    visible in the terminal (we ate a 16-minute silent hang on 2026-06-17
    when chart 11 of 12 deadlocked and `fig_to_base64` had no timeout).
    """
    # Each entry: (key, callable producing the base64 PNG or None)
    fixed = [
        ("overall_combo",        lambda: chart_builder.overall_combo(facts)),
        ("big_mac_overall",      lambda: chart_builder.big_mac_overall_combo(bm)),
        ("big_mac_drill",        lambda: chart_builder.big_mac_drill_trend(bm)),
        ("calibration",          lambda: chart_builder.calibration_trend(model.calibration_trend)),
        ("top_combo_movers",     lambda: chart_builder.top_combo_movers_chart(combos)),
        # YoY companion; chart_builder returns None when mart history < 12
        # months, in which case the dict filter at the end drops the key
        # and the template's YoY block doesn't render.
        ("top_combo_movers_yoy", lambda: chart_builder.top_combo_movers_yoy_chart(combos)),
    ]
    slice_keys = [(f"slice_{dim}",
                   (lambda d=dim, r=rows: chart_builder.slice_combo(r, d, facts)))
                  for dim, rows in slice_bundle.by_dim.items()]
    items = fixed + slice_keys
    total = len(items)
    raw: dict[str, str | None] = {}
    for i, (key, build) in enumerate(items, 1):
        log.info("chart %d/%d: %s …", i, total, key)
        raw[key] = build()
    return {k: v for k, v in raw.items() if v}


def _resolve_paf_pdf_dir(paf_cfg: dict, month: str) -> Path | None:
    """Map a target YYYY-MM to the directory holding that month's PAF PDF.

    Two configuration modes — they are NOT mutually exclusive; the
    template wins when both are set:

      1. paf.pdf_path_template — a path with {YYYY}, {MM}, {YY}
         placeholders. Use this for the company's organized share where
         each month has its own folder. Example
         (Windows UNC, the production location):

           \\\\fnbm.corp\\share\\Risk\\Portfolio Growth\\Personal Folders\\
           Lucas Lin\\Direct Mail\\PAF\\{YYYY}\\{MM}'{YY}\\Print

         For target_month '2026-05' this resolves to
           …\\PAF\\2026\\05'26\\Print

      2. paf.pdf_dir — a flat directory holding every PDF. Use for Mac
         dev / fixtures.

    Returns None when `month` is not YYYY-MM (caller bails out)."""
    if not month or len(month) != 7 or month[4] != "-":
        return None
    yyyy, mm = month.split("-", 1)
    yy = yyyy[2:]

    template = paf_cfg.get("pdf_path_template")
    if template:
        return Path(template.format(YYYY=yyyy, MM=mm, YY=yy))
    return Path(paf_cfg.get("pdf_dir", "./tests/fixtures/paf_real_samples"))


def _pick_pdf_in_dir(pdf_dir: Path, month: str) -> Path | None:
    """Pick the PDF in `pdf_dir` that corresponds to `month`.

    Strategy:
      1. Prefer a file whose filename starts with the MM'YY prefix
         (the standard PAF naming convention).
      2. If no filename-matched PDF exists BUT exactly one PDF lives
         in the directory, take it — the organized-path mode already
         scoped to one month via the folder, so a single PDF inside
         it is unambiguous even if an analyst renamed it.
      3. Otherwise return None (caller logs and skips).
    """
    pdfs = sorted(pdf_dir.glob("*.pdf"))
    for p in pdfs:
        if month_from_filename(p.name) == month:
            return p
    if len(pdfs) == 1:
        log.warning("PAF: %s contains one PDF (%s) but its filename "
                    "does not match month %s — taking it anyway "
                    "(organized-folder fallback)",
                    pdf_dir, pdfs[0].name, month)
        return pdfs[0]
    return None


def _load_paf_events(paf_cfg: dict, month: str, client: LLMClient) -> list:
    """Find the PAF PDF for `month`, run cached extraction, return events.

    Never raises — any failure (no pdf_dir, no matching PDF, extractor
    error) returns []. The writer / auditor then behave as if no PAF
    was supplied for the month (no causal language unlocked).
    """
    if not month:
        log.warning("PAF: no target month provided; skipping")
        return []
    cache_dir = Path(paf_cfg.get("cache_dir", "./data/paf_cache"))

    pdf_dir = _resolve_paf_pdf_dir(paf_cfg, month)
    if pdf_dir is None:
        log.warning("PAF: could not resolve pdf_dir for month=%r", month)
        return []
    if not pdf_dir.exists():
        log.warning("PAF: resolved pdf_dir %s does not exist for month %s; "
                    "skipping PAF integration", pdf_dir, month)
        return []

    matched_pdf = _pick_pdf_in_dir(pdf_dir, month)
    if matched_pdf is None:
        log.warning("PAF: no PDF in %s matches month %s", pdf_dir, month)
        return []

    try:
        events = paf_load_or_extract(matched_pdf, month, client, cache_dir=cache_dir)
        log.info("PAF: loaded %d events for %s from %s",
                 len(events), month, matched_pdf.name)
        return events
    except Exception as e:
        log.exception("PAF: extraction failed for %s: %s", month, e)
        return []
