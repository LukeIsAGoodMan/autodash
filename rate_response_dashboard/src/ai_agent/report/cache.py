"""Report-level HTML cache.

Generating a full AI report costs $0.50–$1.00 and 3–7 minutes (LLM
TPM-bound) per click. Once a report is generated for a given
(target_month, mart state, PAF state, config, code version), the
output is deterministic enough that we should serve it from disk on
every subsequent request — and only re-generate when the analyst
explicitly clicks "Force regenerate" OR one of the inputs has changed.

Cache key = md5 of a JSON-stable dict containing every input that
affects output. If any input changes, the key changes, the old cache
file becomes orphaned (cleanup is manual / periodic).

Two backup locations are supported via `paths` list in config — files
are written to all paths on success; lookup tries them in order on
read. The first path is treated as the primary; failures on secondary
paths log warnings but don't block.

The cache stores the rendered HTML directly + a tiny manifest JSON
beside it. We do NOT pickle ReportPackage objects — they contain ~2 MB
of base64 chart strings each, and there's no use case for re-loading
the structured pkg after rendering.
"""
from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime, timezone
from pathlib import Path


log = logging.getLogger(__name__)


DEFAULT_CACHE_PATHS = ("./data/report_cache",)

# Subset of cfg that actually affects report output. Adding fields here
# expands the cache key — change carefully and bump CODE_VERSION when
# adding to invalidate every existing cache.
_CACHEABLE_CFG_KEYS_AI_AGENT = (
    "chart_lookback_months",
    "big_mac",
    "slice_dims",
    "combinations",
    "llm",          # full subdict; provider/model/enabled/audit flags all matter
    "paf",          # full subdict; enabled/pdf_path/etc all matter
)
_CACHEABLE_CFG_KEYS_DASHBOARD = ("small_cell_threshold", "title")
_CACHEABLE_CFG_KEYS_MART = ("maturity_threshold_months",)

# Bump when prompt / schema / renderer code changes in a way that
# would alter output even for the same inputs. Auto-derived from
# source file mtimes below; this constant is a manual override / floor.
_CODE_VERSION_SALT = "v3"   # bumped when Stage 3 PAF integration landed


def _hash_files(paths: list[Path]) -> str:
    """Stable hash of file CONTENTS for each path that exists.

    Switched from mtime-based to content-based because editor saves
    update mtime without changing meaning — every cosmetic re-save was
    invalidating the report cache and forcing a 20-minute fresh run.
    Content hashing means: a literal noop edit (same bytes after save)
    still hits cache; only real source changes invalidate.
    """
    h = hashlib.md5()
    for p in sorted(paths, key=str):
        if not p.exists():
            continue
        try:
            h.update(p.name.encode("utf-8"))
            h.update(b"|")
            h.update(p.read_bytes())
            h.update(b"\n---\n")
        except OSError:
            continue
    return h.hexdigest()[:8]


def _code_version() -> str:
    """Hash of source files that affect rendered output. When any of
    these change (Edit / Write), cache invalidates automatically."""
    root = Path(__file__).resolve().parent.parent     # src/ai_agent/
    interesting: list[Path] = []
    for rel in [
        "llm/prompts.py", "llm/auditor.py", "llm/writer.py",
        "llm/schemas.py", "llm/factory.py",
        "paf/extractor.py", "paf/schemas.py", "paf/matcher.py",
        "report/renderer.py", "report/templates/report.html.j2",
        "report/chart_builder.py",
        "orchestrator.py", "facts.py",
    ]:
        interesting.append(root / rel)
    return f"{_CODE_VERSION_SALT}-{_hash_files(interesting)}"


def _mart_signature(mart_dir: Path, target_month: str | None) -> str:
    """Hash of (path, mtime, size) for every mart parquet partition that
    contributes to the report. When SAS re-runs a partition or new month
    lands, the signature changes → cache invalidates."""
    parts: list[str] = []
    if not mart_dir.exists():
        return "empty"
    for p in sorted(mart_dir.glob("campaign_month=*/rollup.parquet")):
        # Cap to <= target_month so trailing months don't invalidate
        # historical reports.
        if target_month:
            cm = p.parent.name.removeprefix("campaign_month=")
            if cm > target_month:
                continue
        try:
            st = p.stat()
            parts.append(f"{p.parent.name}:{int(st.st_mtime)}:{st.st_size}")
        except OSError:
            continue
    return hashlib.md5("|".join(parts).encode("utf-8")).hexdigest()[:12]


def _paf_signature(paf_cache_dir: Path, target_month: str | None) -> str:
    """Hash of PAF cache JSON content for the target month. If the PAF
    is re-extracted (PDF changed → new hash file) or replaced, the
    signature changes."""
    if not paf_cache_dir.exists():
        return "no-paf"
    parts: list[str] = []
    # We only care about the cached extraction for the target month;
    # file naming is "<pdf-stem>.<hash>.json" so we match by reading
    # each JSON's manifest month.
    for jf in sorted(paf_cache_dir.glob("*.json")):
        try:
            d = json.loads(jf.read_text(encoding="utf-8"))
            if target_month and d.get("manifest", {}).get("month") != target_month:
                continue
            parts.append(f"{jf.name}:{d.get('manifest', {}).get('pdf_hash', '?')}"
                         f":{d.get('manifest', {}).get('event_count', 0)}")
        except (OSError, ValueError, KeyError):
            continue
    return hashlib.md5("|".join(parts).encode("utf-8")).hexdigest()[:8] or "no-paf"


def _cfg_subset(cfg: dict) -> dict:
    """Extract only the cfg keys that affect report output. Stable across
    cosmetic config edits (e.g. paths to non-mart resources)."""
    ai = cfg.get("ai_agent", {}) or {}
    dash = cfg.get("dashboard", {}) or {}
    mart = cfg.get("mart", {}) or {}
    return {
        "ai_agent": {k: ai.get(k) for k in _CACHEABLE_CFG_KEYS_AI_AGENT
                     if ai.get(k) is not None},
        "dashboard": {k: dash.get(k) for k in _CACHEABLE_CFG_KEYS_DASHBOARD
                      if dash.get(k) is not None},
        "mart": {k: mart.get(k) for k in _CACHEABLE_CFG_KEYS_MART
                 if mart.get(k) is not None},
    }


def cache_key_breakdown(
    cfg: dict, target_month: str | None,
    *,
    mart_dir: str | Path | None = None,
    paf_cache_dir: str | Path | None = None,
) -> dict:
    """Return the raw component dict that feeds into the cache key.
    Lets the caller diff two breakdowns when investigating cache-miss
    surprise ('why did my cached report not get served?')."""
    mart_dir = Path(mart_dir or cfg.get("paths", {}).get("mart_dir", "./data/mart/rate_response_rollup"))
    paf_cache_dir = Path(paf_cache_dir
                         or cfg.get("ai_agent", {}).get("paf", {}).get("cache_dir", "./data/paf_cache"))
    return {
        "target_month": target_month or "latest",
        "cfg_subset": _cfg_subset(cfg),
        "mart_signature": _mart_signature(mart_dir, target_month),
        "paf_signature": _paf_signature(paf_cache_dir, target_month),
        "code_version": _code_version(),
    }


def compute_cache_key(
    cfg: dict, target_month: str | None,
    *,
    mart_dir: str | Path | None = None,
    paf_cache_dir: str | Path | None = None,
) -> str:
    """Deterministic 16-char key for the report (cfg, month, mart, PAF, code).

    Used as the cache filename stem. Two reports that should produce
    byte-identical HTML will have the same key; any change to an input
    flips the key."""
    payload = cache_key_breakdown(cfg, target_month,
                                   mart_dir=mart_dir,
                                   paf_cache_dir=paf_cache_dir)
    blob = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.md5(blob.encode("utf-8")).hexdigest()[:16]


# ----------------------------------------------------------------------
# Disk I/O
# ----------------------------------------------------------------------


def _cache_paths(cfg: dict) -> list[Path]:
    """Resolved list of cache directories. First entry is primary; the
    rest are optional secondary backups (e.g. company shared drive)."""
    rc = (cfg.get("ai_agent", {}).get("report_cache") or {})
    raw = rc.get("paths") or list(DEFAULT_CACHE_PATHS)
    return [Path(p) for p in raw]


def try_load_cached_html(cfg: dict, key: str) -> tuple[str, Path] | None:
    """Look for a cached HTML across all configured cache dirs in order.
    Returns (html, path_loaded_from) on hit, None on miss."""
    for d in _cache_paths(cfg):
        html_file = d / f"{key}.html"
        if html_file.exists():
            try:
                return html_file.read_text(encoding="utf-8"), html_file
            except OSError as e:
                log.warning("report cache: read of %s failed: %s", html_file, e)
                continue
    return None


def save_cached_html(cfg: dict, key: str, html: str, manifest: dict) -> list[Path]:
    """Write the HTML + a sidecar manifest JSON to every configured
    cache dir. Returns the list of paths that were successfully written.
    Secondary-path write failures log warnings but do not raise — the
    primary location is enough to consider the save successful."""
    written: list[Path] = []
    body = {
        "key": key,
        "saved_at": datetime.now(timezone.utc).isoformat(),
        **manifest,
    }
    for d in _cache_paths(cfg):
        try:
            d.mkdir(parents=True, exist_ok=True)
            (d / f"{key}.html").write_text(html, encoding="utf-8")
            (d / f"{key}.json").write_text(json.dumps(body, indent=2), encoding="utf-8")
            written.append(d)
        except OSError as e:
            log.warning("report cache: write to %s failed: %s", d, e)
    if not written:
        log.error("report cache: ALL configured paths failed to write key %s", key)
    return written
