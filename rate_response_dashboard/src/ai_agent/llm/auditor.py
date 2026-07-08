"""Independent audit pass over LLM-generated commentary.

Two tiers, both running on the same LLM endpoint:

1. `audit_commentary` — one call per section. Catches WITHIN-section
   defects: bps/pp unit bugs, hallucinated numbers, missing caveats,
   causal language, internal contradictions, weak prioritization.

2. `audit_global` — one final call that reduces over per-section
   findings + slot headlines + a compressed view of top-level facts.
   Catches CROSS-section defects that no local auditor can see:
   numbers cited inconsistently between sections, narrative gaps where
   sections don't connect, and severity miscalibration when multiple
   per-section findings trace to the same root cause.

Each tier is gated by its own config flag (`audit_enabled` and
`global_audit_enabled`), defaults true. Neither tier ever raises — a
failed call becomes an `info` issue that the report still renders.
"""
from __future__ import annotations

import json
import logging
from dataclasses import asdict
from typing import Literal

from pydantic import BaseModel, Field

from ..facts import ReportPackage
from .client import LLMClient, LLMError
from .prompts import get_section_builders
from .schemas import CommentarySlot


log = logging.getLogger(__name__)


_AUDIT_SYSTEM = (
    "You are an INDEPENDENT QA reviewer for AI-generated direct-mail "
    "performance report commentary. You did NOT write the commentary "
    "you are reviewing. Your job is to FIX defects you can fix (output "
    "a SlotPatch with the corrected slot content), and to FLAG defects "
    "that require analyst judgment (output an AuditIssue describing the "
    "problem).\n"
    "\n"
    "================================================================\n"
    "RULE #0 — DO NOT VERIFY NUMERIC VALUES\n"
    "================================================================\n"
    "\n"
    "A SEPARATE deterministic lint (running alongside you) handles all "
    "numeric verification — it compares every '%' / 'bps' value in "
    "commentary against the facts payload using proper math + tolerance, "
    "with decimal/percent normalization done correctly. You MUST NOT "
    "duplicate this work, and you MUST NOT flag any of the following:\n"
    "\n"
    "  ✗ 'NRR 1.30% vs facts 0.013' — these are the SAME value (1.3% "
    "= 0.013). The convention is facts=decimal, prose=percent. NEVER "
    "EVER flag this as a conflict. Reading the same number twice in "
    "two formats and calling it a discrepancy is the #1 false positive "
    "to AVOID.\n"
    "  ✗ 'commentary says +12 bps, facts says 0.0012' — same value.\n"
    "  ✗ 'board_rate 0.75% vs facts 0.0075' — same value.\n"
    "  ✗ Any rate field where decimal × 100 ≈ percent in commentary.\n"
    "  ✗ Rounding: '1.30%' for facts 0.01298 is correct rounding, NOT "
    "a hallucination. The lint allows ~0.5 bps tolerance.\n"
    "\n"
    "If you find yourself writing 'commentary X% but facts 0.0Y' in an "
    "issue — STOP. You are wrong. The lint already validated this.\n"
    "\n"
    "What you DO handle: qualitative checks (categories below). Numbers "
    "are someone else's job.\n"
    "\n"
    "================================================================\n"
    "DECISION RULE: patch vs issue\n"
    "================================================================\n"
    "\n"
    "If the defect has ONE clearly-correct fix you can produce now using "
    "ONLY the facts payload and rules below, emit a SlotPatch with the "
    "full corrected slot. The reader will see your fixed version, NOT "
    "the original. Do NOT also emit an issue for the same defect on the "
    "same slot — the patch supersedes.\n"
    "\n"
    "If the defect requires analyst interpretation — ambiguous data, "
    "cross-slot conflict you can't resolve, missing context, a judgment "
    "call between two reasonable readings — emit an AuditIssue describing "
    "the problem.\n"
    "\n"
    "Default: when in doubt, PATCH if the fix is mechanical (units, "
    "missing caveat phrasing, removing forbidden causal language); ISSUE "
    "if the fix is judgmental.\n"
    "\n"
    "================================================================\n"
    "DEFECT CATEGORIES (qualitative only — numbers excluded)\n"
    "================================================================\n"
    "\n"
    "1. UNIT BUGS — PATCH if fixable. bps is for RATE deltas (NRR, "
    "board rate, A/E). pp (percentage points) is for SHARE deltas "
    "(volume share, mix share). '+300 bps' applied to a 3 pp share "
    "delta is wrong → patch with '+3.0 pp'. This is about the LABEL "
    "(bps vs pp), not the numeric value.\n"
    "\n"
    "2. MISSING CAVEATS — PATCH. If maturity is 'partial'/'unknown', "
    "prefix the body with 'Preliminary: ... still maturing.' If "
    "has_xpm is false, add 'XPM unavailable for {month}.' to the body. "
    "These are mechanical insertions.\n"
    "\n"
    "3. CAUSAL LANGUAGE without PAF backing — **MANDATORY PATCH**. "
    "If a slot's body or headline contains 'caused by', 'due to', "
    "'driven by', 'because of', 'possibly due to', 'thanks to', "
    "'owing to', 'attributable to', 'resulted from', 'stems from', "
    "'a consequence of' — and paf_citations is empty for that slot — "
    "you MUST emit a SlotPatch that rewrites the causal phrase to "
    "descriptive language ('coincides with', 'moves alongside', "
    "'concurrent with') and keeps everything else identical. "
    "DO NOT emit an AuditIssue for this — flagging instead of fixing "
    "is itself an audit failure. The deterministic lint already "
    "flags the violation as a hard error; your patch is what makes it "
    "go away. If you cannot patch (e.g. the phrasing is too tangled), "
    "that is an EXCEPTIONAL case — but the default response is PATCH.\n"
    "\n"
    "4. INTERNAL CONTRADICTIONS — depends. If headline contradicts body "
    "and you know which is right (body usually leads), PATCH to align. "
    "If both could be right, ISSUE.\n"
    "\n"
    "5. MISSING PRIORITIZATION on ranking slots (slice_*, "
    "section_b_summary, section_d_summary, top_combo_movers, "
    "big_mac_drill) — if material_movers is empty when there ARE clear "
    "movers in the facts, PATCH to populate it. If body genuinely "
    "shows everything is within noise, ISSUE only if body doesn't say so.\n"
    "\n"
    "6. PAF CITATION RELEVANCE — ISSUE only (analyst should decide whether "
    "to keep or replace a citation). Don't auto-edit paf_citations.\n"
    "\n"
    "================================================================\n"
    "TIME-WINDOW AWARENESS (cross-slot)\n"
    "================================================================\n"
    "\n"
    "Different slots report changes over DIFFERENT time windows. These "
    "are NOT contradictions:\n"
    "  • overall_mom: 1-month change ('NRR +3.56 bps MoM')\n"
    "  • overall_yoy: 12-month change\n"
    "  • overall_trend_last_6 / trend slots: 6-month trend\n"
    "  • Big Mac cohort: same-month cohort cut\n"
    "\n"
    "If slot A says '+3.56 bps' (MoM) and slot B says '+10 bps' "
    "(6-month trend), those are different things and NOT a conflict. "
    "Only flag a conflict when two slots cite the SAME metric over "
    "the SAME window with different numbers.\n"
    "\n"
    "================================================================\n"
    "WHAT NOT TO FLAG (false-positive prevention)\n"
    "================================================================\n"
    "\n"
    "  ✗ Anything in RULE #0 above — numeric verification is not your job.\n"
    "  ✗ Cross-window NRR / board_rate differences (see TIME-WINDOW above).\n"
    "  ✗ 'XPM unavailable' duplicated across sections is intentional, "
    "not redundancy.\n"
    "  ✗ Your own paraphrase of the commentary as a finding — only "
    "flag actual defects.\n"
    "  ✗ Possible_reasons that 'contradict' the data — the writer is "
    "supposed to surface those; they're features, not bugs.\n"
    "\n"
    "================================================================\n"
    "SEVERITY (for ISSUES only — patches have no severity)\n"
    "================================================================\n"
    "\n"
    "  • error   = real qualitative defect that blocks publication\n"
    "  • warning = irrelevant citation, internal disagreement you "
    "couldn't resolve\n"
    "  • info    = stylistic, low-priority observation\n"
    "\n"
    "================================================================\n"
    "OUTPUT\n"
    "================================================================\n"
    "\n"
    "Return an AuditReport with two lists: `patches` and `issues`. "
    "Empty lists are correct when commentary is clean. DO NOT manufacture "
    "findings or patches — manufactured output is worse than a clean "
    "audit. If you can fix everything, return only patches and an empty "
    "issues list. If nothing is wrong, return both empty."
)


# ---------------------------------------------------------------------------
# Deterministic PAF-citation lint (runs before the LLM auditor per section)
# ---------------------------------------------------------------------------

import re as _re

# Common English causal phrasings. Kept inclusive — the LLM auditor catches
# the long-tail synonyms ('resulted from', 'a consequence of', etc.) in its
# rule #4. We want zero false-negatives on the obvious wording.
_CAUSAL_PHRASES = _re.compile(
    r"\b("
    r"caused by|due to|because of|driven by|"
    r"thanks to|owing to|on account of|attributable to|"
    r"stem(?:s|med|ming)? from|result(?:s|ed|ing)? from"
    r")\b",
    _re.IGNORECASE,
)


_PCT_PATTERN = _re.compile(r"(?<![\w/])([+-]?\d+(?:\.\d+)?)\s*%")
_BPS_PATTERN = _re.compile(r"([+-]?\d+(?:\.\d+)?)\s*bps\b", _re.IGNORECASE)

# Causal-phrase rewriter. The LLM auditor is instructed (RULE #3) to PATCH
# causal language in slots with empty paf_citations, but it routinely emits
# an ISSUE banner instead. A closed-set regex rewrite is more reliable than
# more prompt engineering: replace 'due to' → 'coincides with', etc. Runs
# AFTER LLM patches (so the LLM has its chance) and BEFORE _lint_paf_citations
# (so rewritten slots don't trip the deterministic lint).
_CAUSAL_REWRITE_PAIRS: list[tuple[_re.Pattern, str]] = [
    (_re.compile(r"\bcaused by\b",       _re.IGNORECASE), "associated with"),
    (_re.compile(r"\bdue to\b",          _re.IGNORECASE), "coincides with"),
    (_re.compile(r"\bbecause of\b",      _re.IGNORECASE), "concurrent with"),
    (_re.compile(r"\bdriven by\b",       _re.IGNORECASE), "moves alongside"),
    (_re.compile(r"\bthanks to\b",       _re.IGNORECASE), "alongside"),
    (_re.compile(r"\bowing to\b",        _re.IGNORECASE), "alongside"),
    (_re.compile(r"\bon account of\b",   _re.IGNORECASE), "alongside"),
    (_re.compile(r"\battributable to\b", _re.IGNORECASE), "alongside"),
    (_re.compile(r"\bas a result of\b",  _re.IGNORECASE), "alongside"),
    (_re.compile(r"\bresult(?:s|ed|ing)? from\b", _re.IGNORECASE), "moves alongside"),
    (_re.compile(r"\bstem(?:s|med|ming)? from\b", _re.IGNORECASE), "moves alongside"),
]


def _clean_audit_text(text: str) -> str:
    """Apply both the causal rewriter and the annual-fee normalizer to a
    free-text string. Used to clean up LLM-authored audit issue/suggestion
    strings, where the auditor wrote 'Section B highlights $95/$95 due to
    ...' even after the writer's commentary was normalized.

    No paf_citation gate here — audit text never makes a causal claim
    that's backed by a citation, so any causal phrase it contains is
    descriptive prose at best and should still read 'coincides with'."""
    if not text:
        return text
    out = text
    for pat, repl in _CAUSAL_REWRITE_PAIRS:
        def _sub(m: "_re.Match", _repl: str = repl) -> str:
            return (_repl[:1].upper() + _repl[1:]) if m.group(0)[:1].isupper() else _repl
        out = pat.sub(_sub, out)
    out = _ANNUAL_FEE_NORMALIZE_RE.sub(r"\1 / \2", out)
    return out


# Self-contradictory "cross-section conflict" findings. When the global
# auditor's OWN wording acknowledges that the two slots are at different
# scopes / cohorts / time windows, the finding contradicts itself: by its
# own logic these are not the same measurement, so they cannot conflict.
# Dropping these deterministically is more reliable than tightening the
# SCOPE WINDOW / TOPIC SCOPE prompt rules (which the model parrots but
# violates anyway).
_SELF_CONTRADICTORY_SCOPE_RE = _re.compile(
    r"\b(?:different|separate|distinct|other|another|its own|own)\s+"
    r"(?:time\s*frames?|time\s*windows?|timeframes?|windows?|scopes?|cohorts?|"
    r"segments?|slices?|cells?|combos?|samples?|periods?|month ranges?|"
    r"months?|baselines?)\b",
    _re.IGNORECASE,
)


def _is_self_contradictory_scope_finding(issue: "AuditIssue") -> bool:
    """True when the finding's own text admits the two compared things
    are at different scopes — i.e. the auditor flagged a conflict but
    its own prose proves it isn't one."""
    text = f"{issue.issue} {issue.suggestion}"
    return bool(_SELF_CONTRADICTORY_SCOPE_RE.search(text))


def _clean_audit_issue(issue: "AuditIssue") -> "AuditIssue":
    """Return a copy of `issue` with its free-text fields run through
    the same normalizers we apply to commentary. Drops nothing — only
    rewrites the text in-place."""
    new_issue_text = _clean_audit_text(issue.issue)
    new_suggestion = _clean_audit_text(issue.suggestion)
    if new_issue_text == issue.issue and new_suggestion == issue.suggestion:
        return issue
    return issue.model_copy(update={
        "issue": new_issue_text,
        "suggestion": new_suggestion,
    })


def _rewrite_causal_text(text: str) -> tuple[str, list[str]]:
    """Apply every causal-phrase rewrite to `text`, preserving first-letter
    case ('Due to' → 'Coincides with'). Returns (new_text, replaced_phrases).
    Empty list and unchanged text when no phrase matches."""
    replaced: list[str] = []
    out = text
    for pat, repl in _CAUSAL_REWRITE_PAIRS:
        found = pat.findall(out)
        if not found:
            continue
        replaced.extend(found if isinstance(found[0], str)
                        else ["".join(t) if isinstance(t, tuple) else t for t in found])

        def _sub(m: "_re.Match", _repl: str = repl) -> str:
            orig = m.group(0)
            if orig[:1].isupper():
                return _repl[:1].upper() + _repl[1:]
            return _repl

        out = pat.sub(_sub, out)
    return out, replaced


def _apply_causal_rewrite(
    expected_slot_ids: list[str],
    commentary: dict[str, CommentarySlot],
) -> list[str]:
    """For each slot with EMPTY paf_citations that contains a causal phrase,
    rewrite the phrase to descriptive language in-place. Slots with a
    non-empty paf_citations are LEFT ALONE — the citation backs the
    causal claim.

    Returns the slot_ids that were rewritten (for logging)."""
    rewritten: list[str] = []
    for sid in expected_slot_ids:
        slot = commentary.get(sid)
        if slot is None:
            continue
        if slot.headline.lower().startswith("commentary unavailable"):
            continue
        if slot.paf_citations:
            continue
        new_headline, h_repls = _rewrite_causal_text(slot.headline)
        new_body, b_repls = _rewrite_causal_text(slot.body)
        if not h_repls and not b_repls:
            continue
        commentary[sid] = CommentarySlot(
            slot_id=slot.slot_id,
            headline=new_headline,
            body=new_body,
            material_movers=list(slot.material_movers),
            noise_flags=list(slot.noise_flags),
            paf_citations=list(slot.paf_citations),
            possible_reasons=list(getattr(slot, "possible_reasons", []) or []),
        )
        rewritten.append(sid)
        log.info(
            "Causal-rewrite: slot %s (no paf_citations) — replaced %s",
            sid, ", ".join(sorted(set(h_repls + b_repls))),
        )
    return rewritten


# Annual-fee whitespace normalizer. Real mart values use the with-space form
# ('$95 / $95'); the writer occasionally slips into '$95/$95'. Negative
# lookbehind + lookahead leave the Continuous-Learning triplet '$0/$75/$95'
# untouched (different concept — cohort, not a single product). Forbidding
# digit-after in the lookahead prevents the greedy `\d+` from backtracking
# into a partial-number match inside the triplet.
_ANNUAL_FEE_NORMALIZE_RE = _re.compile(r"(?<!/)(\$\d+)/(\$\d+)(?![\d/])")

# Tolerance for matching commentary numbers to facts values.
# 0.5 bps = 0.005 pp absolute difference at percent scale.
# Allows normal 2-dp rounding ('1.30%' for 0.01298 → 1.298% : diff 0.002% < tol).
_NUMERIC_TOL_PP = 0.05      # 5 bps tolerance for percent matching
_NUMERIC_TOL_BPS = 1.5      # 1.5 bps tolerance for explicit bps deltas


def _walk_numeric_values(obj) -> "list[tuple[str, float]]":
    """Recursively pull every numeric leaf out of a dict/list payload as
    (path, value) tuples. Used to give the numeric lint the entire
    set of facts values to compare commentary citations against."""
    out: list[tuple[str, float]] = []

    def _walk(node, path):
        if isinstance(node, dict):
            for k, v in node.items():
                _walk(v, f"{path}.{k}" if path else str(k))
        elif isinstance(node, (list, tuple)):
            for i, v in enumerate(node):
                _walk(v, f"{path}[{i}]")
        elif isinstance(node, bool):
            return                          # bool is int subclass — skip
        elif isinstance(node, (int, float)):
            try:
                out.append((path, float(node)))
            except (TypeError, ValueError):
                pass

    _walk(obj, "")
    return out


def _extract_facts_dict_from_user(user_prompt: str) -> dict:
    """The writer's user prompt has the facts payload as a JSON object
    inside it. Extract it back so the numeric lint can validate
    commentary numbers against the source-of-truth values.

    Returns {} on parse failure — numeric lint will then be a no-op
    rather than crash."""
    marker = "Now produce commentary for the following facts"
    idx = user_prompt.find(marker)
    if idx < 0:
        return {}
    tail = user_prompt[idx:]
    start = tail.find("{")
    if start < 0:
        return {}
    try:
        obj, _end = json.JSONDecoder().raw_decode(tail[start:])
        return obj if isinstance(obj, dict) else {}
    except (ValueError, json.JSONDecodeError):
        return {}


def _lint_numeric_consistency(
    expected_slot_ids: list[str],
    commentary: dict[str, CommentarySlot],
    facts_payload: dict,
) -> list[AuditIssue]:
    """Deterministic numeric audit. Goal: catch the things the LLM
    auditor reliably hallucinates (decimal vs percent confusion) by
    doing the math itself.

    For each commentary slot, scan headline + body for '%' and 'bps'
    citations. For each cited value, look for ANY field in the facts
    payload that matches it (within tolerance), trying both the
    decimal form (value/100) and the bare form (value).

    Flag only when the cited value has NO plausible source in facts —
    that's a real hallucination. Rounding within 5 bps is allowed.

    The LLM auditor is told (in RULE #0) to NEVER do this kind of
    check — duplication is a major source of false positives.
    """
    if not facts_payload:
        return []
    facts_values = [v for _, v in _walk_numeric_values(facts_payload)]
    if not facts_values:
        return []

    findings: list[AuditIssue] = []
    for sid in expected_slot_ids:
        slot = commentary.get(sid)
        if not slot:
            continue
        if slot.headline.lower().startswith("commentary unavailable"):
            continue
        text = f"{slot.headline}\n{slot.body}"

        # PERCENT citations
        for m in _PCT_PATTERN.finditer(text):
            try:
                cited = float(m.group(1))
            except ValueError:
                continue
            cited_decimal = cited / 100.0
            tol_pct = _NUMERIC_TOL_PP / 100.0     # 0.0005 in decimal space
            if any(
                abs(fv - cited_decimal) < tol_pct or       # facts in decimal
                abs(fv - cited) < _NUMERIC_TOL_PP          # facts already in pct
                for fv in facts_values
            ):
                continue
            findings.append(AuditIssue(
                severity="error",
                issue=(
                    f"Slot {sid!r} cites {m.group(0)!r} but no field in "
                    f"the facts payload matches that value within "
                    f"{_NUMERIC_TOL_PP} pp tolerance."
                ),
                affected_slot=sid,
                suggestion=(
                    "Either the value is hallucinated, or it's a "
                    "derived aggregate. Verify against the section's "
                    "facts; if correct, leave for analyst review."
                ),
            ))

        # BPS citations — only flag REALLY off ones to avoid noise
        # (deltas are often derived from two fields, harder to verify)
        for m in _BPS_PATTERN.finditer(text):
            try:
                cited = float(m.group(1))
            except ValueError:
                continue
            tol = max(_NUMERIC_TOL_BPS, abs(cited) * 0.1)   # 10% tolerance for big bps
            # bps in commentary vs bps directly in facts (delta_bps)
            # OR vs decimal/10000 (10000 bps = 100% = 1.0 decimal)
            if any(
                abs(fv - cited) < tol or
                abs(fv * 10000 - cited) < tol
                for fv in facts_values
            ):
                continue
            # No plausible source — likely hallucinated. Lower severity
            # since bps derivation is fuzzier.
            findings.append(AuditIssue(
                severity="warning",
                issue=(
                    f"Slot {sid!r} cites {m.group(0)!r} but no facts "
                    f"value matches within {tol:.1f} bps. May be a "
                    f"derived delta — verify."
                ),
                affected_slot=sid,
                suggestion=(
                    "If this is a delta you computed from two facts "
                    "values, that's fine. If it's just made up, fix it."
                ),
            ))
    return findings


def _apply_annual_fee_normalize(
    expected_slot_ids: list[str],
    commentary: dict[str, CommentarySlot],
) -> int:
    """Force '$X/$Y' → '$X / $Y' across every slot's headline, body, and
    chip text. Mart-truth values use the with-space form, so this keeps
    the rendered report consistent and downstream string matching
    against mart vocabulary working. Returns count of substitutions.

    Slots are mutated in place via CommentarySlot replacement so the
    auditor pipeline sees the normalized text in subsequent phases.
    """
    total = 0
    sub_re = _ANNUAL_FEE_NORMALIZE_RE
    for sid in expected_slot_ids:
        slot = commentary.get(sid)
        if slot is None:
            continue
        new_headline, n_h = sub_re.subn(r"\1 / \2", slot.headline)
        new_body, n_b = sub_re.subn(r"\1 / \2", slot.body)
        new_movers = [sub_re.sub(r"\1 / \2", m) for m in slot.material_movers]
        new_noise  = [sub_re.sub(r"\1 / \2", m) for m in slot.noise_flags]
        if n_h == 0 and n_b == 0 \
                and new_movers == list(slot.material_movers) \
                and new_noise == list(slot.noise_flags):
            continue
        commentary[sid] = CommentarySlot(
            slot_id=slot.slot_id,
            headline=new_headline,
            body=new_body,
            material_movers=new_movers,
            noise_flags=new_noise,
            paf_citations=list(slot.paf_citations),
            possible_reasons=list(getattr(slot, "possible_reasons", []) or []),
        )
        total += n_h + n_b
    return total


def _lint_paf_citations(
    expected_slot_ids: list[str],
    commentary: dict[str, CommentarySlot],
    paf_events: list,
) -> list[AuditIssue]:
    """Deterministic per-section check of PAF citation discipline.

    Catches two hard violations:
      (a) Body / headline uses a causal phrase but paf_citations is empty
      (b) A cited event_id is NOT in pkg.paf_events (hallucinated citation)

    Returns AuditIssue list. The LLM auditor adds semantic-relevance
    judgement on top of these structural checks.
    """
    valid_ids = {getattr(e, "event_id", None) for e in (paf_events or [])}
    valid_ids.discard(None)
    findings: list[AuditIssue] = []

    for sid in expected_slot_ids:
        slot = commentary.get(sid)
        if slot is None:
            continue
        # Skip fallback notices — auditing a fallback is meaningless
        if slot.headline.lower().startswith("commentary unavailable"):
            continue

        body_text = f"{slot.headline}\n{slot.body}"
        m = _CAUSAL_PHRASES.search(body_text)
        if m and not slot.paf_citations:
            findings.append(AuditIssue(
                severity="error",
                issue=(
                    f"Slot {sid!r} uses causal phrase {m.group(0)!r} "
                    f"but paf_citations is empty — causal language is "
                    f"only allowed when backed by a PAF event."
                ),
                affected_slot=sid,
                suggestion=(
                    "Either rewrite the claim with descriptive language "
                    "('coincides with' / 'moved alongside') or populate "
                    "paf_citations with a relevant event_id from "
                    "paf_events_in_window."
                ),
            ))

        for cid in slot.paf_citations:
            if cid not in valid_ids:
                findings.append(AuditIssue(
                    severity="error",
                    issue=(
                        f"Slot {sid!r} cites event_id {cid!r} which is "
                        f"NOT in paf_events_in_window for this month — "
                        f"hallucinated citation."
                    ),
                    affected_slot=sid,
                    suggestion=(
                        f"Remove this citation, or replace with one of "
                        f"the {len(valid_ids)} available event_ids."
                    ),
                ))

        # Same check for possible_reasons.event_id — different layer,
        # same hallucination risk.
        for pr in getattr(slot, "possible_reasons", []) or []:
            eid = getattr(pr, "event_id", "")
            if eid and eid not in valid_ids:
                findings.append(AuditIssue(
                    severity="error",
                    issue=(
                        f"Slot {sid!r} has a possible_reason referencing "
                        f"event_id {eid!r} which is NOT in "
                        f"paf_events_in_window — hallucinated inference."
                    ),
                    affected_slot=sid,
                    suggestion=(
                        "Remove this possible_reason or replace event_id "
                        "with a real one."
                    ),
                ))

    return findings


class AuditIssue(BaseModel):
    severity: Literal["error", "warning", "info"]
    issue: str = Field(
        ..., min_length=10, max_length=400,
        description=(
            "One sentence stating WHAT is wrong, citing specifics: slot id, "
            "the field path in facts that contradicts the commentary, the "
            "specific phrase that violates the rule."
        ),
    )
    affected_slot: str = Field(
        default="",
        description="slot_id this issue applies to. Empty if cross-slot.",
    )
    suggestion: str = Field(
        default="",
        description="Optional. One sentence on how to fix.",
    )


class SlotPatch(BaseModel):
    """An auditor-authored REPLACEMENT for a CommentarySlot.

    When the auditor finds a defect it CAN fix (unit bug, hallucinated
    number, decimal/percent confusion, missing caveat, weak ranking),
    it emits a patch with the full corrected slot content rather than
    a textual issue describing the problem. The orchestrator applies
    patches in-place to pkg.commentary before the renderer runs, so
    the reader sees the corrected version without analyst intervention.

    The patch carries the WHOLE slot — not a diff — so application is
    a trivial dict replace and never produces partial-update bugs.
    """
    slot_id: str = Field(
        ..., min_length=2, max_length=80,
        description="The id of the slot to replace. Must match an existing slot.",
    )
    headline: str = Field(..., min_length=4, max_length=200)
    body: str = Field(..., min_length=20, max_length=1200)
    material_movers: list[str] = Field(default_factory=list)
    noise_flags: list[str] = Field(default_factory=list)
    paf_citations: list[str] = Field(default_factory=list)
    fix_reason: str = Field(
        ..., min_length=10, max_length=300,
        description=(
            "One-line audit-log entry explaining WHAT was fixed. Surfaced "
            "in logs but NOT in the rendered report — readers see the "
            "corrected slot, not the audit trail."
        ),
    )


class AuditReport(BaseModel):
    section_id: str
    # Issues = defects the auditor cannot auto-fix (ambiguous data, analyst
    # judgment required, cross-slot conflicts). Rendered as banners.
    issues: list[AuditIssue] = Field(default_factory=list)
    # Patches = defects the auditor CAN auto-fix. Applied in-place; the
    # reader never sees the original buggy slot. If you emit a patch for
    # a slot, do NOT also emit an issue for the SAME defect on the SAME
    # slot — the patch supersedes.
    patches: list[SlotPatch] = Field(default_factory=list)


def _section_letter(section_id: str) -> str:
    """Map 'A', 'B-summary', 'B-annual_fee', 'C', ... → 'A', 'B', 'B', 'C', ...

    Audit findings group at the top-level section so the template can show
    one banner per visible section regardless of how many sub-builders
    contributed."""
    return section_id.split("-", 1)[0]


def _slots_to_audit(
    expected_ids: list[str], commentary: dict[str, CommentarySlot],
) -> list[dict]:
    """Pick the slots the writer actually produced for this section.

    Skips fallback slots (headline starts with 'Commentary unavailable')
    because auditing a fallback is wasted spend — the fallback itself is
    the audit verdict.
    """
    out = []
    for sid in expected_ids:
        slot = commentary.get(sid)
        if slot is None:
            continue
        if slot.headline.lower().startswith("commentary unavailable"):
            continue
        out.append(slot.model_dump(mode="json"))
    return out


def audit_commentary(
    pkg: ReportPackage,
    commentary: dict[str, CommentarySlot],
    client: LLMClient,
) -> dict[str, list[AuditIssue]]:
    """Run one audit LLM call per section. Returns section_letter → issues.

    Never raises — a failed audit call appends a single 'info' issue
    indicating the audit could not be performed, so the rest of the
    report still renders cleanly.
    """
    findings: dict[str, list[AuditIssue]] = {}
    for section_id, builder in get_section_builders(pkg):
        letter = _section_letter(section_id)
        try:
            _, original_user, expected_ids = builder(pkg, commentary)
        except Exception as e:
            log.exception("Audit: section %s builder error: %s", section_id, e)
            continue

        slots_payload = _slots_to_audit(expected_ids, commentary)
        if not slots_payload:
            continue                            # nothing to review for this section

        # ----- Phase 1: LLM auditor (writes patches + maybe issues) -----
        # Runs BEFORE deterministic lints. The auditor is asked to PATCH
        # defects it can mechanically fix (causal language, missing
        # caveats, etc.) and to ISSUE only what requires analyst
        # judgment. Patches mutate `commentary` in-place so subsequent
        # lints see the corrected slots.
        audit_user = (
            "ORIGINAL FACTS (what the writer was given — your ground truth):\n"
            f"{original_user}\n"
            "\n"
            "COMMENTARY UNDER REVIEW (what the writer produced):\n"
            f"{json.dumps(slots_payload, indent=2, default=str)}\n"
            "\n"
            "Audit. Return an AuditReport with: (a) `patches` — full "
            "corrected slot content for every defect you can mechanically "
            "fix; (b) `issues` — defects that require analyst judgment. "
            "Empty lists are correct when the commentary is clean. Do "
            "NOT manufacture findings."
        )

        try:
            report = client.generate_structured(
                system=_AUDIT_SYSTEM, user=audit_user, schema=AuditReport,
            )
        except LLMError as e:
            log.warning("Section %s audit failed: %s", section_id, e)
            findings.setdefault(letter, []).append(AuditIssue(
                severity="info",
                issue=f"Audit pass could not complete for sub-section {section_id}: {str(e)[:200]}",
                affected_slot="",
                suggestion="",
            ))
            # Even when LLM auditor fails, run the deterministic lints
            # below — they're the safety net.
            report = AuditReport(section_id=section_id, issues=[], patches=[])
        except Exception as e:
            log.exception("Section %s audit unexpected error: %s", section_id, e)
            findings.setdefault(letter, []).append(AuditIssue(
                severity="info",
                issue=f"Audit pass crashed for sub-section {section_id}: {type(e).__name__}",
                affected_slot="",
                suggestion="",
            ))
            report = AuditReport(section_id=section_id, issues=[], patches=[])

        # Apply patches in-place. The reader sees the patched version.
        patched_slot_ids: set[str] = set()
        for patch in (report.patches or []):
            if patch.slot_id not in commentary:
                log.warning("Audit patch %s targets unknown slot — ignored",
                            patch.slot_id)
                continue
            commentary[patch.slot_id] = CommentarySlot(
                slot_id=patch.slot_id,
                headline=patch.headline,
                body=patch.body,
                material_movers=list(patch.material_movers),
                noise_flags=list(patch.noise_flags),
                paf_citations=list(patch.paf_citations),
            )
            patched_slot_ids.add(patch.slot_id)
            log.info("Audit patch applied to %s (section %s): %s",
                     patch.slot_id, section_id, patch.fix_reason[:120])

        # ----- Phase 1.5: deterministic post-LLM rewrites -----
        # (a) Causal phrases without PAF backing → descriptive language.
        # The LLM auditor was told to patch these; it often emits ISSUE
        # instead. Regex catches the closed-set wording reliably so the
        # downstream _lint_paf_citations doesn't fire a banner for a
        # defect that's already been silently fixed.
        causal_rewrites = _apply_causal_rewrite(expected_ids, commentary)
        if causal_rewrites:
            log.info("Causal-rewrite: section %s touched %d slot(s): %s",
                     section_id, len(causal_rewrites), ", ".join(causal_rewrites))

        # (b) Annual_fee whitespace: model occasionally produces '$95/$95'
        # though all prompt examples are '$95 / $95'. Normalize so the
        # rendered report stays consistent with mart-truth values.
        n_fee = _apply_annual_fee_normalize(expected_ids, commentary)
        if n_fee:
            log.info("Annual-fee normalize: %d substitutions in section %s",
                     n_fee, section_id)

        # ----- Phase 2: deterministic lints, on PATCHED commentary -----
        # If a patch removed the causal-language defect, the PAF lint
        # won't fire for that slot — no double-counted banner. If the
        # patch didn't fix it (or LLM didn't try), the lint will catch
        # it as the safety net.
        det = _lint_paf_citations(expected_ids, commentary, pkg.paf_events)
        if det:
            findings.setdefault(letter, []).extend(det)

        # Numeric lint — math-based decimal/percent + bps check.
        # Runs on patched slots so patched-out hallucinated numbers
        # don't get double-flagged either.
        facts_dict = _extract_facts_dict_from_user(original_user)
        num_findings = _lint_numeric_consistency(
            expected_ids, commentary, facts_dict,
        )
        if num_findings:
            findings.setdefault(letter, []).extend(num_findings)

        # ----- Phase 3: surface LLM-issued (non-patch) findings -----
        # Dedupe against the deterministic lint output: when the LLM
        # auditor flags causal-language and the lint also flagged it
        # on the same slot, keep ONLY the lint version (deterministic
        # wording is canonical; LLM wording adds noise).
        if report.issues:
            lint_covered_slots = {
                f.affected_slot for f in findings.get(letter, [])
                if f.affected_slot
            }
            for iss in report.issues:
                # Drop LLM issues that just restate a covered defect on
                # a slot the lint already nailed (same slot id +
                # mentions a causal phrase or 'paf_citations').
                if iss.affected_slot in lint_covered_slots:
                    txt = (iss.issue or "").lower()
                    if any(k in txt for k in [
                        "causal", "paf_citations", "due to", "driven by",
                        "because of", "caused by",
                    ]):
                        log.debug("Dropped duplicate LLM issue on %s — "
                                  "lint already covered",
                                  iss.affected_slot)
                        continue
                findings.setdefault(letter, []).append(iss)

    # ----- Final pass: clean LLM-authored audit text -----
    # The auditor's `issue` and `suggestion` strings are model-authored
    # and routinely contain '$95/$95' or 'due to' even after we cleaned
    # the underlying commentary. Run the same closed-set normalizer over
    # those banners so the rendered audit findings read consistently.
    for letter in list(findings.keys()):
        findings[letter] = [_clean_audit_issue(iss) for iss in findings[letter]]

    return findings


# ============================================================================
# Global audit — final pass over the whole report
# ============================================================================


_GLOBAL_AUDIT_SYSTEM = (
    "You are the FINAL QA reviewer for a monthly direct-mail performance "
    "report. The per-section auditors have already flagged within-section "
    "defects. Your job is the layer above them: catch problems that only "
    "appear when looking at the WHOLE report.\n"
    "\n"
    "Check for exactly three categories:\n"
    "\n"
    "1. CROSS-SECTION NUMBER CONFLICTS. The same metric cited in two "
    "different slots must agree. If Section A's headline says NRR +25 bps "
    "MoM but Section F's calibration prose says NRR was flat, flag it. "
    "Cite BOTH slot ids and BOTH conflicting numbers in the issue text.\n"
    "\n"
    "  >>> SCOPE WINDOW — what is NOT a conflict <<<\n"
    "  Two slots that cite the SAME metric at DIFFERENT scopes are NOT "
    "in conflict and MUST NOT be flagged. Examples that are clean:\n"
    "    • Section A (overall NRR 1.31% MoM) vs Section D (a specific "
    "VS3 731-830 × Retargeting combo NRR +53 bps) — these are an "
    "overall vs a single-combo slice and CAN differ freely.\n"
    "    • Section B summary (annual_fee dim) vs Section B sub-slot "
    "(annual_fee × $95 / $95) — a dim-level call and a within-dim "
    "segment call CAN differ.\n"
    "    • Big Mac cohort NRR vs overall NRR — different cohorts.\n"
    "    • Big Mac vs_band 550-600 vs Section D vs_band 731-830 — "
    "different segments inside the same dim.\n"
    "  A flag-able conflict needs ALL THREE to match: same METRIC, same "
    "SCOPE (overall / cohort / specific combo), same TIME WINDOW. If "
    "any of those three differ, it is a different measurement, not a "
    "conflict. When in doubt, do NOT flag — false-positive cross-scope "
    "'conflicts' have been the #1 noise source and will be ignored.\n"
    "\n"
    "2. NARRATIVE GAPS. Each section tells a local story; the report "
    "should tell a coherent one. If Section B identifies $95 / $95 as the "
    "dominant mix driver but Section D's top combo movers never mention "
    "any $95 / $95 cells, that is a gap — either the mix story is wrong or "
    "D missed a connection. If sections read disconnected — each making "
    "its own point with no shared theme — flag it as a narrative-gap "
    "warning.\n"
    "\n"
    "  >>> TOPIC SCOPE — what each section is FOR <<<\n"
    "  Each section has a fixed remit. Do NOT demand a section discuss a "
    "topic outside that remit; it is not a gap when a section sticks to "
    "its job. Authoritative remits:\n"
    "    • Section A — headline KPIs + overall NRR / board_rate trend.\n"
    "    • Section B — volume-mix shifts by dim ($X / $Y, vs_band, "
    "scorecard, etc.) + per-segment rate move.\n"
    "    • Section C — Big Mac untouched-baseline cohort.\n"
    "    • Section D — top 2-way combination movers (combo NRR deltas).\n"
    "    • Section E — model catch (did TRM/XPM expected NRR move with "
    "the observed movers?).\n"
    "    • Section F — TRM vs XPM calibration (A/E ratios). Section F "
    "is NOT about overall NRR; demanding F mention overall NRR is wrong.\n"
    "  Real narrative gaps cross sections that SHARE A TOPIC. 'B says "
    "$95 / $95 dominates but D's top combos miss it' is a real gap (both "
    "are mix). 'A reports NRR 1.31% but F doesn't repeat it' is NOT a gap "
    "(F is calibration, not NRR). If in doubt, do NOT flag.\n"
    "\n"
    "3. SEVERITY CALIBRATION across per-section findings. The per-section "
    "auditors made local calls. If several sections all flag the same "
    "root cause (e.g., 4 sections all report unit bugs that trace to one "
    "stale MoM input), say so explicitly so the analyst fixes the root "
    "once rather than the symptom 4 times. If a per-section finding "
    "is rated 'error' but is really stylistic when read alongside the "
    "rest of the report, note it as info.\n"
    "\n"
    "Severity guidance for YOUR findings:\n"
    "  • error   = cross-section number conflict, broken narrative thread\n"
    "  • warning = weaker disconnects, redundancy across sections, "
    "miscalibrated per-section severity\n"
    "  • info    = stylistic / observational; the report still ships\n"
    "\n"
    "Output rules:\n"
    "  - Be specific. Cite slot ids and the conflicting numbers / phrases, "
    "not vibes.\n"
    "  - Empty list is a valid AND PREFERRED answer if the report holds "
    "together. DO NOT manufacture findings.\n"
    "  - Cap total issues at 6. If you find more than 6, return the "
    "6 highest-priority ones — the analyst's attention budget is finite."
)


class GlobalAuditReport(BaseModel):
    """Report-level audit output. Same issue shape as section audit."""
    issues: list[AuditIssue] = Field(default_factory=list)


def _compress_slot(slot: CommentarySlot) -> dict:
    """Drop the full body — global auditor only needs headline + chips
    to assess narrative coherence. Cuts payload by ~10x."""
    return {
        "slot_id": slot.slot_id,
        "headline": slot.headline,
        "material_movers": list(getattr(slot, "material_movers", []) or []),
        "noise_flags": list(getattr(slot, "noise_flags", []) or []),
    }


def _headline_facts(pkg: ReportPackage) -> dict:
    """The smallest fact view sufficient for cross-section reasoning.

    Deliberately *not* every fact — global auditor reasons over the
    commentary, not the raw data. We just need enough to verify that
    the commentary's claims have a plausible root in the facts.
    """
    mm = pkg.mom_yoy
    return {
        "report_month": pkg.facts.latest_month,
        "overall_mom": [asdict(m) for m in (mm.overall_mom or [])][:4],
        "overall_yoy": [asdict(m) for m in (mm.overall_yoy or [])][:4],
        "top_mix_shifts": [asdict(s) for s in (pkg.mix.top_shifts or [])][:5],
        "big_mac_summary": {
            "cohort_empty": pkg.big_mac.cohort_empty,
            "biggest_gain": asdict(pkg.big_mac.biggest_gain) if pkg.big_mac.biggest_gain else None,
            "biggest_drop": asdict(pkg.big_mac.biggest_drop) if pkg.big_mac.biggest_drop else None,
        },
        "top_combo_gainers": [asdict(c) for c in (pkg.combinations.top_gainers or [])][:3],
        "top_combo_losers":  [asdict(c) for c in (pkg.combinations.top_losers or [])][:3],
        # Post-registry refactor: read from `summaries` dict keyed by
        # model name (see `models.MODELS`).
        "model_catch_summary": {
            name.lower(): summary
            for name, summary in (pkg.model_catch.summaries or {}).items()
        },
    }


def audit_global(
    pkg: ReportPackage,
    commentary: dict[str, CommentarySlot],
    section_findings: dict[str, list[AuditIssue]],
    client: LLMClient,
) -> list[AuditIssue]:
    """Run ONE LLM call that reduces over the whole report.

    Input is intentionally compressed (~5-10K tokens) so the auditor's
    attention stays sharp:
      - headline + chips for every populated slot (no bodies)
      - per-section audit findings (already short)
      - a top-N fact summary (overall mom/yoy, top mix shifts, top combo
        movers, model-catch counts) — just enough to cross-check claims

    Never raises — failure becomes a single info issue.
    """
    # Skip slots that are themselves fallbacks; their content is the
    # audit verdict, no point feeding them to the auditor.
    slot_view = [
        _compress_slot(slot)
        for slot in commentary.values()
        if not slot.headline.lower().startswith("commentary unavailable")
    ]
    if not slot_view:
        return []

    # Per-section findings → JSON-safe; downgrade Pydantic models to dicts.
    findings_view = {
        letter: [iss.model_dump(mode="json") for iss in issues]
        for letter, issues in section_findings.items()
    }

    payload = {
        "instruction": (
            "Audit the whole report. Look for cross-section number "
            "conflicts, narrative gaps, and severity miscalibration. "
            "Return only specific, citation-backed findings."
        ),
        "headline_facts": _headline_facts(pkg),
        "section_outputs": slot_view,
        "section_local_audit_findings": findings_view,
    }
    user = (
        "Below is a compressed view of the whole report. Audit it.\n\n"
        f"{json.dumps(payload, indent=2, default=str)}"
    )

    try:
        report = client.generate_structured(
            system=_GLOBAL_AUDIT_SYSTEM, user=user, schema=GlobalAuditReport,
        )
    except LLMError as e:
        log.warning("Global audit failed: %s", e)
        return [AuditIssue(
            severity="info",
            issue=f"Report-level audit pass could not complete: {str(e)[:200]}",
            affected_slot="",
            suggestion="",
        )]
    except Exception as e:
        log.exception("Global audit unexpected error: %s", e)
        return [AuditIssue(
            severity="info",
            issue=f"Report-level audit pass crashed: {type(e).__name__}",
            affected_slot="",
            suggestion="",
        )]

    # Deterministic post-filter: drop findings whose OWN prose admits the
    # compared slots are at different scopes / cohorts / time windows. The
    # SCOPE WINDOW + TOPIC SCOPE prompt rules try to prevent these but the
    # model still emits them and even self-contradicts ('a different
    # timeframe' inside a 'cross-section conflict' issue). Regex catches
    # that confession reliably.
    kept: list[AuditIssue] = []
    for iss in report.issues:
        if _is_self_contradictory_scope_finding(iss):
            log.info("Global audit: dropped self-contradictory scope finding: %s",
                     iss.issue[:160])
            continue
        kept.append(iss)

    # Cap at 6 per the prompt rule — defensive in case the model ignores.
    # Then run each banner through the same text cleaner used on per-section
    # audit findings so global-audit prose stays consistent ('$95 / $95',
    # 'coincides with' instead of 'due to' when descriptive).
    return [_clean_audit_issue(iss) for iss in kept[:6]]
