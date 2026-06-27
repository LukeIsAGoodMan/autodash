"""Disk-backed cache for PAF extraction results.

Extraction is the most expensive step in Stage 3 — one LLM call per PAF,
~80K input tokens. Once a PAF PDF is extracted, the events don't change
unless the underlying PDF does. We key the cache on (filename stem,
content hash prefix) so:

  - same PDF on the same day → cache hit, $0 spend
  - PDF replaced (analyst edits and re-uploads) → hash differs → re-extract
  - cache file deleted manually → re-extract

Cache format is one JSON file per (PDF, hash) pair. The JSON contains
both events and a tiny manifest so a quick grep against the cache dir
shows what's been extracted and when.
"""
from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

from ..llm.client import LLMClient
from .extractor import extract_events
from .reader import read_pdf_text
from .schemas import PAFEvent


log = logging.getLogger(__name__)


DEFAULT_CACHE_DIR = Path("./data/paf_cache")


def _content_hash(pdf_path: Path) -> str:
    """8-char md5 prefix of the file bytes — collision-safe enough for
    cache invalidation (we only need to detect "this PDF is different
    from the one I cached")."""
    return hashlib.md5(pdf_path.read_bytes()).hexdigest()[:8]


def _cache_path(cache_dir: Path, pdf_path: Path, content_hash: str) -> Path:
    """One file per (PDF, hash): keeps stale entries readable as a paper trail."""
    safe_stem = pdf_path.stem.replace("/", "_").replace("\\", "_")
    return cache_dir / f"{safe_stem}.{content_hash}.json"


def load_or_extract(
    pdf_path: Path | str,
    month: str,
    client: LLMClient,
    cache_dir: Path | str | None = None,
) -> list[PAFEvent]:
    """Return PAFEvents for one PDF, extracting + caching on cache miss.

    `client` is only used on cache miss — a cache hit means zero LLM
    calls. The caller can therefore pass a stub client for batch
    backfills where every PAF has already been extracted.
    """
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        log.warning("PAF cache: %s does not exist", pdf_path)
        return []
    cache_dir = Path(cache_dir) if cache_dir is not None else DEFAULT_CACHE_DIR
    chash = _content_hash(pdf_path)
    cfile = _cache_path(cache_dir, pdf_path, chash)

    if cfile.exists():
        try:
            payload = json.loads(cfile.read_text(encoding="utf-8"))
            events_data = payload.get("events", [])
            if events_data:
                events = [PAFEvent.model_validate(e) for e in events_data]
                log.info("PAF cache: hit for %s (%d events)", pdf_path.name, len(events))
                return events
            # Empty cache = either prior extraction failed (rate-limited /
            # crashed) and silently saved [], or the PDF is genuinely
            # narrative-free. Either way, treat as miss and re-extract.
            # If the PDF really has no narrative, the re-extract will
            # still return [] but won't poison the cache (we skip the
            # write below). If it was a transient failure, the next
            # call gets real events.
            log.warning("PAF cache: %s has 0 events (likely a poisoned "
                        "cache from a failed prior extract) — re-extracting",
                        cfile.name)
        except Exception as e:
            log.warning("PAF cache: %s unreadable, re-extracting: %s", cfile, e)

    text = read_pdf_text(pdf_path)
    events = extract_events(text, month, client)

    if not events:
        # Don't cache empty results. They poison every subsequent run
        # for that month: the writer never sees PAF events, citations
        # and possible_reasons stay empty, and the analyst gets a
        # report with no PAF integration. Better to re-attempt next
        # call than to lock in the failure.
        log.warning("PAF extract: 0 events from %s — NOT caching, "
                    "next call will re-extract", pdf_path.name)
        return events

    cache_dir.mkdir(parents=True, exist_ok=True)
    try:
        cfile.write_text(json.dumps({
            "manifest": {
                "pdf_filename": pdf_path.name,
                "pdf_hash": chash,
                "month": month,
                "extracted_at": datetime.now(timezone.utc).isoformat(),
                "event_count": len(events),
            },
            "events": [e.model_dump(mode="json") for e in events],
        }, indent=2), encoding="utf-8")
        log.info("PAF cache: wrote %d events to %s", len(events), cfile)
    except Exception as e:
        log.warning("PAF cache: failed to write %s: %s", cfile, e)

    return events


def clear_cache(cache_dir: Path | str | None = None) -> int:
    """Delete every cached extraction. Returns count of files removed.
    Use when the prompt is changed and you want to force re-extraction."""
    cache_dir = Path(cache_dir) if cache_dir is not None else DEFAULT_CACHE_DIR
    if not cache_dir.exists():
        return 0
    n = 0
    for f in cache_dir.glob("*.json"):
        try:
            f.unlink()
            n += 1
        except Exception:
            pass
    return n
