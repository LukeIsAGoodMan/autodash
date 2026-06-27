"""Deterministic post-write cleanup of LLM commentary.

Runs in the orchestrator right after `llm_writer.write_commentary`, BEFORE
the audit_enabled flag check. The point: keep mart-convention guarantees
(annual-fee whitespace, causal-language discipline, vs_band vocab) intact
even when the LLM auditor is disabled — the 2026-06-17 incident report
showed those guarantees regressed within hours of audit_enabled=false
because the deterministic filters lived inside `audit_commentary`.

Three filters:
  1. `causal phrase rewrite`  — reuses the auditor's closed-set rewriter
     (`due to` → `coincides with`, etc.) on slots with empty paf_citations.
  2. `annual-fee normalize`   — reuses the auditor's whitespace fixer
     (`$0/$0` → `$0 / $0`) preserving the triplet `$0/$75/$95` verbatim.
  3. `mart vocab vigilance`   — NEW. Scans commentary for `\\d+-\\d+`
     range strings and compares to the mart's actual vs_band closed set;
     a writer-emitted '531-830' that isn't in the mart (the 2026-05 report
     had this exact hallucination) gets flagged as a noise_flag chip on
     the affected slot, and high-confidence single-character typos
     auto-correct to the nearest vocab member.

Wins over the previous auditor-only path:
  - Independent of `audit_enabled` — runs regardless.
  - One canonical place for analysts / future me to look when convention
    bugs come back.
  - Mart-vocab check is brand new and catches a real category of LLM
    hallucinations the auditor itself couldn't detect (auditor prompt was
    told NEVER to verify numeric values per RULE #0).
"""
from __future__ import annotations

import logging
import re
from typing import Iterable

from .facts import ReportPackage
from .llm import auditor as _auditor
from .llm.schemas import CommentarySlot


log = logging.getLogger(__name__)


# `\d+-\d+` patterns that aren't a year range (e.g. 2025-04). The
# constraints are: first number 3 digits OR (first number 4 digits and
# second number IS NOT 1-12) — second case is conservative to avoid
# flagging actual year ranges if they ever appear. vs_band values are
# always 3-digit ranges in this mart (530-549 .. 731-830).
_RANGE_RE = re.compile(r"\b(\d{3})-(\d{3})\b")


def _levenshtein(a: str, b: str) -> int:
    """Standard DP edit distance — short strings only, no perf concern."""
    if a == b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            ins = curr[j - 1] + 1
            dele = prev[j] + 1
            sub = prev[j - 1] + (ca != cb)
            curr.append(min(ins, dele, sub))
        prev = curr
    return prev[-1]


def _nearest_vocab(value: str, vocab: set[str]) -> tuple[str | None, int]:
    """Return (closest_member, distance). None when vocab is empty."""
    if not vocab:
        return None, 99
    best, best_d = None, 99
    for v in vocab:
        d = _levenshtein(value, v)
        if d < best_d:
            best, best_d = v, d
    return best, best_d


def build_mart_vocab(pkg: ReportPackage) -> dict[str, set[str]]:
    """Pull the closed sets per slice dim from `pkg.facts.segment_trend`.

    Returns `{dim_name → set of distinct non-null mart values}`. Only
    string-valued dims are included (numeric dims like times_mailed_12mo_cnt
    aren't range-like and don't need the linter).
    """
    out: dict[str, set[str]] = {}
    seg = getattr(pkg.facts, "segment_trend", None) or {}
    for dim, rows in seg.items():
        values: set[str] = set()
        for r in rows:
            v = getattr(r, "dim_value", None)
            if v is None:
                continue
            if not isinstance(v, str):
                continue
            values.add(v)
        if values:
            out[dim] = values
    return out


def _apply_mart_vocab_check(
    expected_slot_ids: Iterable[str],
    commentary: dict[str, CommentarySlot],
    mart_vocab: dict[str, set[str]],
) -> int:
    """For each slot, scan the headline+body for `\\d+-\\d+` ranges. If a
    range isn't a member of any string-valued dim vocab, decide:
      - HIGH confidence typo (distance 1 from a vocab member) → auto-rewrite
        in place AND tag the slot with a noise_flag describing the fix.
      - LOW confidence (distance >1 from every vocab member) → leave the
        text alone (don't risk fabricating a correction) but ADD a
        noise_flag chip so the reader spots the issue.

    Returns the number of slots that were either rewritten or tagged.
    """
    if not mart_vocab:
        return 0
    range_vocabs: list[set[str]] = [
        v for v in mart_vocab.values() if any("-" in m for m in v)
    ]
    if not range_vocabs:
        return 0
    combined: set[str] = set().union(*range_vocabs)

    touched = 0
    for sid in expected_slot_ids:
        slot = commentary.get(sid)
        if slot is None:
            continue
        if slot.headline.lower().startswith("commentary unavailable"):
            continue

        headline, body = slot.headline, slot.body
        new_flags: list[str] = []

        # Walk every `\d{3}-\d{3}` pattern in headline+body, dedupe matches
        # so a value used 4 times doesn't generate 4 chips.
        seen: set[str] = set()
        for m in _RANGE_RE.finditer(f"{headline}\n{body}"):
            candidate = m.group(0)
            if candidate in seen or candidate in combined:
                continue
            seen.add(candidate)
            nearest, dist = _nearest_vocab(candidate, combined)
            if nearest is not None and dist == 1:
                # High-confidence typo — rewrite in place.
                headline = headline.replace(candidate, nearest)
                body = body.replace(candidate, nearest)
                new_flags.append(
                    f"Vocab fix: '{candidate}' → '{nearest}' (typo, "
                    f"original not in mart)"
                )
                log.info(
                    "Mart vocab: slot %s — rewrote %r → %r (dist=1)",
                    sid, candidate, nearest,
                )
            else:
                # Low confidence — flag but don't rewrite. Analyst decides.
                new_flags.append(
                    f"Vocab check: '{candidate}' not in mart vs_band — verify"
                )
                log.warning(
                    "Mart vocab: slot %s — %r is NOT in mart and has no "
                    "high-confidence match (nearest=%r dist=%d). Tagged as "
                    "noise_flag.",
                    sid, candidate, nearest, dist,
                )

        if not new_flags:
            continue

        # Append flags WITHOUT duplicating existing ones (paranoid: a
        # second cleanup run on the same slot shouldn't double-chip).
        existing = set(slot.noise_flags or [])
        merged = list(slot.noise_flags or [])
        for f in new_flags:
            if f not in existing:
                merged.append(f)
                existing.add(f)

        commentary[sid] = CommentarySlot(
            slot_id=slot.slot_id,
            headline=headline,
            body=body,
            material_movers=list(slot.material_movers),
            noise_flags=merged[:8],   # bound the chip count
            paf_citations=list(slot.paf_citations),
            possible_reasons=list(getattr(slot, "possible_reasons", []) or []),
        )
        touched += 1

    return touched


def _apply_dim_pair_completeness_check(
    expected_slot_ids: Iterable[str],
    commentary: dict[str, CommentarySlot],
    dim_names: Iterable[str],
) -> int:
    """Scan commentary for combo-attribution patterns 'DIM × DIM' where
    one or both sides lacks a `=value`. Manager review of 20260617T214054
    caught `'vs_band x times_mailed 13 showing a +19.49 bps gain'` —
    writer attributed a specific NRR delta to a combo but the left dim
    has no value attached. That can't be traced back to a mart cell.

    Flag (don't rewrite) — we can't safely guess which dim_value the
    writer meant. The slot gets a `noise_flag` chip starting with
    'Incomplete combo attribution:'; `action_items` surfaces these as
    medium-priority audit follow-ups.

    Returns the number of slots that got at least one new chip.
    """
    dim_list = sorted({d for d in (dim_names or []) if d}, key=len, reverse=True)
    if not dim_list:
        return 0
    dim_alt = "|".join(re.escape(d) for d in dim_list)
    # Capture: (dim1) (=val1)?  ×|x  (dim2) (=val2)?
    # val is non-greedy run of non-newline non-× chars up to 40 chars.
    pattern = re.compile(
        rf"\b(?P<d1>{dim_alt})\b"
        r"(?P<v1>\s*=\s*[^\n×x]{1,40}?)?"
        r"\s*[×x]\s*"
        rf"\b(?P<d2>{dim_alt})\b"
        r"(?P<v2>\s*=\s*[^\n×x]{1,40}?)?"
        r"(?=[\s,.;:()]|$)",
    )

    touched = 0
    for sid in expected_slot_ids:
        slot = commentary.get(sid)
        if slot is None:
            continue
        if slot.headline.lower().startswith("commentary unavailable"):
            continue

        text = f"{slot.headline}\n{slot.body}"
        seen: set[str] = set()
        new_flags: list[str] = []

        for m in pattern.finditer(text):
            d1, d2 = m.group("d1"), m.group("d2")
            v1, v2 = m.group("v1"), m.group("v2")
            if v1 and v2:
                # Both sides have explicit values — complete attribution.
                continue
            # Build a canonical flag string showing what's missing.
            left  = f"{d1}{(v1 or '=?').strip()}"
            right = f"{d2}{(v2 or '=?').strip()}"
            attr = f"{left} × {right}"
            if attr in seen:
                continue
            seen.add(attr)
            new_flags.append(
                f"Incomplete combo attribution: '{attr}' — missing dim value"
            )
            log.warning(
                "Dim-pair completeness: slot %s — incomplete attribution %r",
                sid, attr,
            )

        if not new_flags:
            continue

        existing = set(slot.noise_flags or [])
        merged = list(slot.noise_flags or [])
        for f in new_flags[:3]:                 # cap per-slot to avoid spam
            if f not in existing:
                merged.append(f)
                existing.add(f)

        commentary[sid] = CommentarySlot(
            slot_id=slot.slot_id,
            headline=slot.headline,
            body=slot.body,
            material_movers=list(slot.material_movers),
            noise_flags=merged[:8],
            paf_citations=list(slot.paf_citations),
            possible_reasons=list(getattr(slot, "possible_reasons", []) or []),
        )
        touched += 1
    return touched


def apply_post_write_cleanup(pkg: ReportPackage) -> None:
    """Run all three deterministic filters on `pkg.commentary` in place.

    Idempotent: safe to call twice (everything already normalized is a
    no-op the second pass). The orchestrator calls this immediately
    after `llm_writer.write_commentary` and the auditor — if enabled —
    will re-run the same filters internally, but that's fine because
    they don't introduce new state.
    """
    if not getattr(pkg, "commentary", None):
        return
    sids = list(pkg.commentary.keys())

    rewritten = _auditor._apply_causal_rewrite(sids, pkg.commentary)
    if rewritten:
        log.info("Cleanup: causal-rewrote %d slot(s): %s",
                 len(rewritten), ", ".join(rewritten))

    n_fee = _auditor._apply_annual_fee_normalize(sids, pkg.commentary)
    if n_fee:
        log.info("Cleanup: annual-fee normalized %d substring(s)", n_fee)

    vocab = build_mart_vocab(pkg)
    n_vocab = _apply_mart_vocab_check(sids, pkg.commentary, vocab)
    if n_vocab:
        log.info("Cleanup: mart-vocab check touched %d slot(s)", n_vocab)

    # P2.1 — Dim-pair completeness for combo attributions. Pulls dim
    # names from the live slice_trends keys (authoritative source for
    # what's a real dim in this report's mart).
    dim_names = list((pkg.slice_trends.by_dim or {}).keys()) \
        if getattr(pkg, "slice_trends", None) else []
    n_dimpair = _apply_dim_pair_completeness_check(sids, pkg.commentary, dim_names)
    if n_dimpair:
        log.info("Cleanup: dim-pair completeness flagged %d slot(s)", n_dimpair)
