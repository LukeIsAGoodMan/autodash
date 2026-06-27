"""PAF PDF → raw text.

Pure-Python via `pypdf` to avoid system-level (poppler) deps that would
complicate Windows deployment. PDF table cells come through as
whitespace-separated tokens, which is good enough for the LLM extractor:
we care about the narrative paragraphs ("New segments/tests/rollouts:
...") far more than the per-segment number tables.
"""
from __future__ import annotations

import logging
import re
from pathlib import Path


log = logging.getLogger(__name__)


# Real PAF filenames look like "03'26 DM P&L Forecast Official.pdf".
# The mm'yy at the start is the campaign month the PAF governs.
_FNAME_MONTH = re.compile(r"^\s*(\d{2})'(\d{2})\b")


def month_from_filename(filename: str) -> str | None:
    """Map "03'26 DM P&L Forecast Official.pdf" → "2026-03".

    Returns None if the leading mm'yy pattern is missing — callers must
    handle this rather than assume; we never want to silently misroute
    a PAF to the wrong campaign month.
    """
    m = _FNAME_MONTH.match(filename)
    if not m:
        return None
    mm, yy = m.groups()
    # Two-digit years: 00-69 → 2000s, 70-99 → 1900s. We only mail in the
    # 21st century but keeping the convention sane for sanity-check tests.
    yyyy = ("20" if int(yy) < 70 else "19") + yy
    return f"{yyyy}-{mm}"


def read_pdf_text(pdf_path: Path | str) -> str:
    """Concatenate every page's extracted text into one string.

    Returns empty string on failure (corrupt PDF, password-protected,
    extractor unhappy) so the caller's extraction flow still produces
    an empty event list rather than raising.
    """
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        log.warning("PAF read: file missing: %s", pdf_path)
        return ""
    try:
        import pypdf      # local import keeps the module-import cost off the cold path
    except ImportError:
        log.error("PAF read: pypdf not installed; pip install pypdf>=4.0")
        return ""
    try:
        reader = pypdf.PdfReader(str(pdf_path))
        parts = []
        for i, page in enumerate(reader.pages):
            try:
                parts.append(page.extract_text() or "")
            except Exception as e:  # one bad page shouldn't kill the rest
                log.warning("PAF read: page %d of %s failed: %s",
                            i, pdf_path.name, e)
        return "\n".join(parts)
    except Exception as e:
        log.exception("PAF read: %s failed: %s", pdf_path, e)
        return ""
