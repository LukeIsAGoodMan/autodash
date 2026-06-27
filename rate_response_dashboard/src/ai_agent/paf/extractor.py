"""LLM-driven extraction of structured PAFEvents from raw PAF text.

Uses the same LLMClient as the rest of the AI agent — when the company
runs on Gemini Enterprise, PAF extraction runs on Gemini too. No extra
vendor provisioning.

The system prompt is tightly focused on the NARRATIVE sections of the
PAF (the bullet lists describing tests, rollouts, policy changes,
external factors). It explicitly tells the model NOT to extract every
row of the segment table — those are the universe, not events.

Never raises — extractor failures return an empty event list so the
commentary writer just falls back to its current causal-language-off
behavior.
"""
from __future__ import annotations

import hashlib
import logging
import re

from ..llm.client import LLMClient, LLMError
from .schemas import PAFEvent, PAFExtractionResult


log = logging.getLogger(__name__)


# Hard cap on the text we ship to the LLM. PAFs run ~40 pages and ~60K
# chars; gpt-4o / Gemini both handle this easily but the narrative we
# care about lives in the first ~10 pages, so we trim defensively to
# keep extraction prompts predictable and cheap. If the PAF format
# expands, raise this.
_MAX_INPUT_CHARS = 80_000


_EXTRACT_SYSTEM = (
    "You are a structured-extraction agent. The input is the full text "
    "of a monthly Direct Mail Performance Action File (PAF). Your job "
    "is to extract every NARRATIVE EVENT — items that explain WHY the "
    "current month's mail strategy differs from prior months — as "
    "structured PAFEvent records.\n"
    "\n"
    "EXTRACT these kinds of items:\n"
    "  • Tests (A/B, pilot, expansion of credit line / risk threshold)\n"
    "  • Rollouts (production deployment of a previously-tested change)\n"
    "  • Selection changes (cuts to a segment, expansions, suppressions)\n"
    "  • Creative tests (copy, persona targeting, kit variants)\n"
    "  • Policy changes (APR change, fee change, credit line change, "
    "underwriting threshold)\n"
    "  • External factors (postal credits, bureau changes, regulatory)\n"
    "\n"
    "DO NOT EXTRACT:\n"
    "  • Routine segment table rows (the per-segment performance table "
    "lists the universe, not events)\n"
    "  • Approval signatures, page numbers, headers, footers\n"
    "  • Vague MoM deltas like 'boards down 15%' UNLESS tied to a "
    "specific cause in the same sentence\n"
    "  • Restatements of prior-month events that are simply continuing "
    "without change\n"
    "\n"
    "ONE BULLET = ONE EVENT (strict): Each bullet point or numbered item "
    "in the narrative becomes ONE PAFEvent. NEVER merge multiple "
    "bullets into one description. NEVER paste a whole numbered "
    "paragraph (like '1. The ~3.5k decrease in boards: ...') into one "
    "description — that paragraph has sub-bullets, each sub-bullet is "
    "its own event.\n"
    "\n"
    "EVERY NARRATIVE BULLET IS AN EVENT — even when no mart-mappable "
    "segment is present. If a bullet's segments are entirely unmappable "
    "(Emerging Consumer alone, OMNI product variant, Platinum Stratis, "
    "or just a bare network like 'Visa back test'), STILL extract the "
    "event. Set affected_segments to whatever names are mentioned and "
    "leave affected_scopes=[]. Empty scopes is correct — it tells the "
    "matcher 'this event applies but I can't structurally join it to "
    "movers'. DO NOT silently drop the bullet.\n"
    "\n"
    "For each PAFEvent:\n"
    "  - description: KEEP THE ORIGINAL TEXT of ONE bullet. Don't "
    "paraphrase. Don't summarize. Don't concatenate sibling bullets. "
    "The matcher relies on segment names and numbers being verbatim.\n"
    "  - event_type: classify into the 6 categories above.\n"
    "  - affected_segments: list raw segment names mentioned (e.g. "
    "['Vantage 550-639 $75 / $99', 'Closed Remarket 640-730 X5']). "
    "Include ALL mentioned segment names, even unmappable ones — they "
    "show up in citation chips for human readers.\n"
    "  - affected_scopes: ONE SegmentScope per mappable segment. "
    "Multiple scopes are OR'd by the matcher; dim_filters inside a "
    "scope are AND'd. See SCOPE BUILDING RULES below.\n"
    "  - effective_month: the PAF's month, format YYYY-MM. The caller "
    "passes this in via the user prompt — use it directly, do not "
    "infer from prose.\n"
    "  - expected_direction: '+' if expansive / improves metric, '-' "
    "if restrictive / cuts, 'unknown' if not stated.\n"
    "  - expected_metric: response_rate / boards / volume / cpa / roa "
    "/ unknown. Prefer 'unknown' over guessing.\n"
    "\n"
    "================================================================\n"
    "SCOPE BUILDING RULES (read carefully — most extraction errors are "
    "here)\n"
    "================================================================\n"
    "\n"
    "Each SegmentScope represents ONE specific segment named in the "
    "description. Its `label` is the raw segment string verbatim; its "
    "`dim_filters` are the mart-mappable pieces of that segment as a "
    "list of (dim_name, values).\n"
    "\n"
    "Allowed dim_name values — closed set, anything else fails schema:\n"
    "  annual_fee, vs_band, Prospect_type, scorecard,\n"
    "  times_mailed_12mo_cnt,\n"
    "  rm_flag, prdecline_flag, pqabandon_flag,\n"
    "  prclosure_flag, prchargeoff_flag\n"
    "\n"
    "For the flag columns the only meaningful value is '1' (string). "
    "Never emit '0' — just omit the filter.\n"
    "\n"
    "VALUES — KEEP VERBATIM FROM THE PAF (no coercion):\n"
    "\n"
    "  The PAF describes the actual business state — including ranges "
    "the SAS rollup mart doesn't yet bucket. The downstream matcher "
    "handles vocabulary differences with range-aware joins. Your job "
    "is to preserve PAF wording, NOT to align it to mart buckets.\n"
    "\n"
    "  For each dim, emit values EXACTLY as the PAF wrote them:\n"
    "    vs_band            : whatever range the PAF wrote — '550-639', "
    "'660-730', '640-659', '731+', '<=600', etc. DO NOT split, merge, "
    "or rewrite. If PAF says '660-730', emit '660-730'.\n"
    "    annual_fee         : verbatim — '$0 / $0', '$75 / $99', '$95 / $95', "
    "or any new value the PAF introduces ('$39 / $39', '$0 / $75 / $95', etc).\n"
    "    Prospect_type      : 'Prospecting' / 'Retargeting' as the PAF says.\n"
    "    scorecard          : ONLY emit when the PAF gives an actual "
    "scorecard tier value. The prefix 'VS3'/'VS4' is the vintage-"
    "scorecard product PREFIX (Vantage Score 3 / Vantage Score 4) — "
    "NOT a scorecard tier. Drop those prefixes; never emit "
    "scorecard='VS3' or 'VS4'.\n"
    "    times_mailed_12mo_cnt: integer-string ('0', '1', '5', etc.) "
    "or PAF wording ('TM0-1', '12+').\n"
    "    flag columns       : '1' only — never '0'.\n"
    "\n"
    "  WHY VERBATIM: the mart's bucket choice (e.g. '640-700') may not "
    "match a current business cutoff (e.g. '660+'). If you collapse the "
    "PAF's '660-730' into ['640-700','701-730'] you LOSE the 660 cutoff "
    "signal and let the matcher false-match all 640-659 rows. Preserve "
    "the truth; the matcher reconciles.\n"
    "\n"
    "SEGMENT-FAMILY → FLAG MAPPING:\n"
    "  'PQ Declines' / 'PQ Declines 601-639 X5' / 'Transunion PQ "
    "Declines'  → prdecline_flag = '1'\n"
    "  'PQ Abandon' / 'PQ Abandon X5'                              "
    "        → pqabandon_flag = '1'\n"
    "  'Closed Remarket ...' / 'Prior Closure ...' / 'Transunion "
    "Closed Remarket'  → prclosure_flag = '1'\n"
    "  'Charge-Offs' / 'Prior Charge-Off' / 'Charge-Offs 601-730 X5' "
    "/ 'Transunion Charge-Offs'  → prchargeoff_flag = '1'\n"
    "  'Remail Core' / 'Remail Non-Core X5' / 'Remail ...'         "
    "       → rm_flag = '1'\n"
    "\n"
    "X5 ALWAYS means annual_fee = '$95 / $95'.\n"
    "\n"
    "UNMAPPABLE (mention in affected_segments only; do NOT include in "
    "any SegmentScope's dim_filters):\n"
    "  • 'Visa' / 'AMEX' / 'NASCAR AMEX' / network labels — no network "
    "column in the mart.\n"
    "  • 'Emerging Consumer' / 'EC' — no flag in the mart; derived "
    "offline from offer_code via a separate SAS table. Do NOT emit a "
    "SegmentScope for an Emerging-Consumer-only segment.\n"
    "  • 'Transunion' / 'Experian' / 'Equifax' bureau labels — no "
    "bureau column. KEEP the rest of the segment parse (vs_band, "
    "annual_fee, retargeting flag) — only the bureau prefix is "
    "discarded.\n"
    "  • 'VS3' / 'VS4' vintage-scorecard PREFIX (when followed by a "
    "vs_band) — drop the prefix; keep the vs_band.\n"
    "\n"
    "EXAMPLES — one segment per scope, vs_band VERBATIM from PAF:\n"
    "\n"
    "  'Vantage 550-639 $75 / $99' → ONE scope:\n"
    "    label: 'Vantage 550-639 $75 / $99'\n"
    "    dim_filters: [\n"
    "      {dim_name: 'vs_band', values: ['550-639']},     ← verbatim\n"
    "      {dim_name: 'annual_fee', values: ['$75 / $99']}\n"
    "    ]\n"
    "\n"
    "  'Experian Prospecting VS3 731-800' → ONE scope:\n"
    "    label: 'Experian Prospecting VS3 731-800'\n"
    "    dim_filters: [\n"
    "      {dim_name: 'Prospect_type', values: ['Prospecting']},\n"
    "      {dim_name: 'vs_band', values: ['731-800']}      ← verbatim "
    "(VS3 prefix dropped because it's a vintage-scorecard product label, "
    "not a tier value)\n"
    "    ]\n"
    "\n"
    "  'Closed Remarket 640-730 $0' → ONE scope:\n"
    "    label: 'Closed Remarket 640-730 $0'\n"
    "    dim_filters: [\n"
    "      {dim_name: 'prclosure_flag', values: ['1']},\n"
    "      {dim_name: 'vs_band', values: ['640-730']},     ← verbatim\n"
    "      {dim_name: 'annual_fee', values: ['$0 / $0']}\n"
    "    ]\n"
    "\n"
    "  'Volume test ... Experian Prospecting VS3 660-730 AMEX' → "
    "ONE scope (AMEX dropped; 660-730 PRESERVED — this is a real "
    "business cutoff that may differ from any mart bucketing):\n"
    "    label: 'Experian Prospecting VS3 660-730 AMEX'\n"
    "    dim_filters: [\n"
    "      {dim_name: 'Prospect_type', values: ['Prospecting']},\n"
    "      {dim_name: 'vs_band', values: ['660-730']}      ← verbatim\n"
    "    ]\n"
    "\n"
    "  'Charge-Offs 640-730 $0 AMEX' → ONE scope (AMEX dropped):\n"
    "    label: 'Charge-Offs 640-730 $0 AMEX'\n"
    "    dim_filters: [\n"
    "      {dim_name: 'prchargeoff_flag', values: ['1']},\n"
    "      {dim_name: 'vs_band', values: ['640-730']},     ← verbatim\n"
    "      {dim_name: 'annual_fee', values: ['$0 / $0']}\n"
    "    ]\n"
    "\n"
    "MULTI-SEGMENT EXAMPLE (this is THE most important pattern):\n"
    "\n"
    "Description: 'Marketing creative tests in VS3 550-639 AMEX "
    "$75 / $99, 601-730 VISA $95 / $95, Charge-Offs $75 / $99, TU 550-639 "
    "$75 / $99 and Emerging Consumer (Marketing).'\n"
    "\n"
    "  affected_segments: [\n"
    "    'VS3 550-639 AMEX $75 / $99',\n"
    "    '601-730 VISA $95 / $95',\n"
    "    'Charge-Offs $75 / $99',\n"
    "    'TU 550-639 $75 / $99',\n"
    "    'Emerging Consumer'\n"
    "  ]\n"
    "\n"
    "  affected_scopes:  ← ONE scope per MAPPABLE segment, vs_band "
    "VERBATIM (4 of 5 — Emerging Consumer drops out):\n"
    "    [\n"
    "      {label: 'VS3 550-639 AMEX $75 / $99',\n"
    "       dim_filters: [\n"
    "         {dim_name: 'vs_band', values: ['550-639']},\n"
    "         {dim_name: 'annual_fee', values: ['$75 / $99']}\n"
    "       ]},\n"
    "      {label: '601-730 VISA $95 / $95',\n"
    "       dim_filters: [\n"
    "         {dim_name: 'vs_band', values: ['601-730']},\n"
    "         {dim_name: 'annual_fee', values: ['$95 / $95']}\n"
    "       ]},\n"
    "      {label: 'Charge-Offs $75 / $99',\n"
    "       dim_filters: [\n"
    "         {dim_name: 'prchargeoff_flag', values: ['1']},\n"
    "         {dim_name: 'annual_fee', values: ['$75 / $99']}\n"
    "       ]},\n"
    "      {label: 'TU 550-639 $75 / $99',\n"
    "       dim_filters: [\n"
    "         {dim_name: 'vs_band', values: ['550-639']},\n"
    "         {dim_name: 'annual_fee', values: ['$75 / $99']}\n"
    "       ]}\n"
    "    ]\n"
    "  ← NOT a single flat union of dims. The matcher would otherwise "
    "false-match a mover at (vs_band='550-600', annual_fee='$95 / $95') "
    "— which is a combo NO segment above claims.\n"
    "\n"
    "EXTERNAL EVENT EXAMPLE (no segment, no scope):\n"
    "  Description: '$540K of USPS Growth Incentive postal credit "
    "being applied towards March CPAs.'\n"
    "  affected_segments: []\n"
    "  affected_scopes: []\n"
    "\n"
    "BARE annual_fee TOPIC EXAMPLES — important and easy to miss:\n"
    "When '$X/$X' appears anywhere in the description as the test "
    "subject (including as a topic prefix like '$75 / $99:' or in phrases "
    "like 'higher line test in $0 / $0' or '$400 lower line test in "
    "$95 / $95'), the $X/$X IS a mart-mappable annual_fee — emit ONE "
    "scope with just that annual_fee filter. The bullet is still ONE "
    "event.\n"
    "\n"
    "  '$75 / $99: ~10k decrease in expected boards due to seasonally "
    "lower response rates' →\n"
    "    label: '$75 / $99'\n"
    "    dim_filters: [{dim_name: 'annual_fee', values: ['$75 / $99']}]\n"
    "\n"
    "  '$0 / $0 higher line test with 50% test / 50% control' →\n"
    "    label: '$0 / $0'\n"
    "    dim_filters: [{dim_name: 'annual_fee', values: ['$0 / $0']}]\n"
    "\n"
    "  '$400 lower line test in $95 / $95 with 50% test / 50% control' →\n"
    "    label: '$95 / $95'\n"
    "    dim_filters: [{dim_name: 'annual_fee', values: ['$95 / $95']}]\n"
    "\n"
    "UNMAPPABLE-ONLY EVENT EXAMPLES — keep the event, leave scopes empty:\n"
    "\n"
    "  'Visa $75 / $99 in Emerging Consumer LIFT 500-585 test at 25k "
    "volume (Risk).' — Emerging Consumer is unmappable, but $75 / $99 "
    "IS — so emit ONE scope for the annual_fee:\n"
    "    affected_segments: ['Visa $75 / $99 Emerging Consumer LIFT 500-585']\n"
    "    affected_scopes: [{label: '$75 / $99',\n"
    "                       dim_filters: [{dim_name: 'annual_fee', values: ['$75 / $99']}]}]\n"
    "\n"
    "  'Platinum Stratis test in VS3 550-600 $75 / $99 Visa (Product)' "
    "— Platinum Stratis is unmappable, but the VS3 550-600 $75 / $99 "
    "portion IS — so emit a scope for those:\n"
    "    affected_segments: ['Platinum Stratis VS3 550-600 $75 / $99 Visa']\n"
    "    affected_scopes: [{label: 'VS3 550-600 $75 / $99',\n"
    "                       dim_filters: [\n"
    "                         {dim_name: 'vs_band', values: ['550-600']},\n"
    "                         {dim_name: 'annual_fee', values: ['$75 / $99']}\n"
    "                       ]}]\n"
    "\n"
    "  'Test the new model XPM07 versus TRM10' — pure model test, no "
    "segment in description at all:\n"
    "    affected_segments: []\n"
    "    affected_scopes: []                  (event still extracted)\n"
    "\n"
    "ALWAYS-WRONG PATTERNS to avoid:\n"
    "  ✗ One scope per dim_name (flat union across segments) — defeats "
    "the per-segment OR semantics\n"
    "  ✗ scorecard: 'VS3' or 'VS4' — those are vintage-scorecard "
    "PREFIXES in segment names, not tier values\n"
    "  ✗ Rewriting vs_band values: '660-730' must NOT become "
    "['640-700','701-730']; '550-639' must NOT become "
    "['550-600','601-639']. Preserve PAF wording. The matcher does "
    "the range-aware join.\n"
    "  ✗ Concatenating 2+ bullets into one description\n"
    "  ✗ Inventing dim_name values outside the closed set "
    "(annual_fee/vs_band/Prospect_type/scorecard/times_mailed_12mo_cnt/"
    "rm_flag/prdecline_flag/pqabandon_flag/prclosure_flag/prchargeoff_flag)\n"
    "  ✗ DROPPING a bullet because its segments are unmappable — every "
    "bullet is an event; empty affected_scopes is fine\n"
    "  ✗ Skipping a '$X/$X: ...' topic-prefix bullet without emitting "
    "a scope for the annual_fee\n"
    "\n"
    "================================================================\n"
    "EVENT_ID FORMAT\n"
    "================================================================\n"
    "\n"
    "MUST be 'PAF-{YYYY-MM}-{kebab-key}' where {kebab-key} is a short "
    "slug derived from the description (e.g. 'prescreen-risk-exp', "
    "'xpm07-test', 'usps-postal-credit'). Keep event_ids stable and "
    "human-readable — they appear as chips in the rendered report.\n"
    "\n"
    "Return an empty events list if the PDF has no narrative section "
    "(some legacy PAFs are tables-only). Empty is correct; do NOT "
    "invent events to look thorough."
)


def _stable_event_id(month: str, description: str) -> str:
    """Fallback id when the LLM produces a malformed event_id.

    Format: PAF-YYYY-MM-{4-hex-chars} so we never collide and never get
    an empty/invalid id past Pydantic.
    """
    h = hashlib.md5(description.encode("utf-8")).hexdigest()[:4]
    return f"PAF-{month}-{h}"


def _normalize_event_ids(events: list[PAFEvent], month: str) -> list[PAFEvent]:
    """Defensive: enforce the PAF-{month}- prefix even when the model strays."""
    fixed = []
    seen: set[str] = set()
    for ev in events:
        eid = ev.event_id
        if not eid.startswith(f"PAF-{month}-"):
            eid = _stable_event_id(month, ev.description)
        # Dedupe — if the model emits two events with the same id (it
        # sometimes does for similar bullets), append a suffix.
        base = eid
        suffix = 0
        while eid in seen:
            suffix += 1
            eid = f"{base}-{suffix}"
        seen.add(eid)
        fixed.append(ev.model_copy(update={"event_id": eid,
                                            "effective_month": month}))
    return fixed


def extract_events(
    pdf_text: str, month: str, client: LLMClient,
) -> list[PAFEvent]:
    """Run the LLM extractor over one PAF's text. Returns [] on any failure.

    `month` (YYYY-MM) is authoritative — it overrides whatever the model
    might infer from the prose, because the filename is the source of
    truth for which campaign this PAF governs.
    """
    if not pdf_text.strip():
        return []
    if not re.fullmatch(r"\d{4}-\d{2}", month):
        log.warning("PAF extract: invalid month %r", month)
        return []

    text = pdf_text[:_MAX_INPUT_CHARS]
    user = (
        f"PAF campaign month: {month}\n\n"
        f"PDF TEXT (truncated to {_MAX_INPUT_CHARS} chars):\n"
        "---\n"
        f"{text}\n"
        "---\n"
        f"Extract every narrative event per the rules. Use {month!r} as "
        f"every event's effective_month."
    )

    try:
        result = client.generate_structured(
            system=_EXTRACT_SYSTEM, user=user, schema=PAFExtractionResult,
        )
    except LLMError as e:
        log.warning("PAF extract: LLM call failed for %s: %s", month, e)
        return []
    except Exception as e:
        log.exception("PAF extract: unexpected error for %s: %s", month, e)
        return []

    return _normalize_event_ids(list(result.events), month)
