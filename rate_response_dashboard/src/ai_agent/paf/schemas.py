"""Pydantic schemas for PAF event extraction.

A `PAFEvent` is one bullet from the PAF narrative — a test, a rollout, a
selection change, a policy change, or an external factor (e.g. postal
credit). It must be specific enough that the matcher can join it to a
mover by dim+month, AND specific enough that the commentary writer can
cite it as causal evidence.

We deliberately keep the schema minimal: extra fields the LLM may want
to invent (subjective severity, "confidence", etc.) become extraction
noise. The matcher does the inference, the schema just records what
the PDF SAID.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


EventType = Literal[
    "test",                  # explicit A/B or pilot, expected outcome unproven
    "rollout",               # promoting a previously-tested change to production
    "selection_change",      # who gets / doesn't get mailed (cuts, expansions)
    "creative_test",         # marketing copy / creative variant
    "policy_change",         # APR, fee, credit line, underwriting threshold
    "external",              # postal credits, bureau changes, regulatory
]


Direction = Literal["+", "-", "unknown"]

Metric = Literal["response_rate", "boards", "volume", "cpa", "roa", "unknown"]


# Closed-set of dimensions the matcher (Stage 3b) knows how to join against.
# We use Literal rather than a free-form string so OpenAI strict mode can
# enforce the constraint server-side: if the model emits a typo it gets
# rejected immediately rather than producing a silent dim-name mismatch
# downstream. Add columns here only when both the mart and the matcher
# can handle them.
DimName = Literal[
    "annual_fee", "vs_band", "Prospect_type", "scorecard",
    "times_mailed_12mo_cnt",
    "rm_flag", "prdecline_flag", "pqabandon_flag",
    "prclosure_flag", "prchargeoff_flag",
]


class DimFilter(BaseModel):
    """One (dim, values) filter that scopes an event to specific mart rows.

    Modeled as a small named struct rather than a free-form
    `dict[str, list[str]]` because OpenAI's strict structured-output
    mode does not support dict-with-arbitrary-keys at the schema level
    — it requires every property be enumerated. A list of named structs
    is the idiomatic workaround and also gives us `dim_name` Literal
    enforcement.

    For flag columns (rm_flag, prdecline_flag, pqabandon_flag,
    prclosure_flag, prchargeoff_flag) `values` should contain only
    "1" — the matcher coerces back to int when joining the int column.
    """
    dim_name: DimName = Field(
        ..., description="Which mart column this filter scopes.",
    )
    values: list[str] = Field(
        ..., min_length=1, max_length=20,
        description=(
            "Allowed values for this dim. For flag columns the only "
            "meaningful value is '1' — never emit '0' (omit the filter "
            "entirely if the event isn't flag-restricted)."
        ),
    )


class SegmentScope(BaseModel):
    """One specific segment from a PAF description, expressed as AND of
    dim filters. Multiple SegmentScope entries on a PAFEvent are OR'd
    by the matcher.

    Why this layer exists (read this if confused):
      A PAF event often names multiple segments in one sentence:
        'Marketing creative tests in VS3 550-639 AMEX $75 / $99,
         601-730 VISA $95 / $95, Charge-Offs $75 / $99'
      The naive flatten-to-dim-list approach yields a cross product
      that falsely matches movers in (vs_band=550-600, annual_fee=$95 / $95)
      — a combo the PAF never asserted. Instead we emit ONE SegmentScope
      per segment:
        scope1: vs_band IN (550-600, 601-639) AND annual_fee = $75 / $99
        scope2: vs_band IN (601-639, 640-700, 701-730) AND annual_fee = $95 / $95
        scope3: prchargeoff_flag = 1 AND annual_fee = $75 / $99
      A mover matches the EVENT if it matches ANY scope (OR). Each
      scope's dim_filters are AND'd internally.
    """
    label: str = Field(
        ..., min_length=2, max_length=200,
        description=(
            "Raw segment string as it appears in the PAF, for debug + "
            "citation provenance. Example: 'VS3 550-639 AMEX $75 / $99'. "
            "Keep verbatim — don't paraphrase."
        ),
    )
    dim_filters: list[DimFilter] = Field(
        ..., min_length=1, max_length=10,
        description=(
            "The structured dim filters that scope this ONE segment. "
            "AND'd internally — a mover must satisfy every filter to "
            "match this scope. Must have at least one filter (if a "
            "segment has nothing mart-mappable, don't emit a scope at "
            "all — keep the name in PAFEvent.affected_segments only)."
        ),
    )


class PAFEvent(BaseModel):
    """One narrative item from a PAF.

    `event_id` is assigned by the extractor (stable hash of month +
    description prefix). Keep it short — it becomes a chip in the
    rendered commentary so the analyst can click to see the source.
    """
    event_id: str = Field(
        ..., min_length=3, max_length=40,
        description=(
            "Stable short id like 'PAF-2026-03-prescreen-exp'. "
            "Format: 'PAF-{YYYY-MM}-{kebab-case-key}'. The matcher uses "
            "this when linking events back to movers in commentary."
        ),
    )
    event_type: EventType = Field(
        ...,
        description=(
            "Classify into one of: test, rollout, selection_change, "
            "creative_test, policy_change, external."
        ),
    )
    description: str = Field(
        ..., min_length=10, max_length=600,
        description=(
            "Verbatim or near-verbatim bullet text from the PAF. Keep "
            "the original numbers, segment names, and acronyms — the "
            "matcher uses them for fuzzy joins."
        ),
    )
    affected_segments: list[str] = Field(
        default_factory=list,
        description=(
            "Raw segment names as they appear in the PAF, e.g. "
            "['Vantage 550-639', 'Closed Remarket 640-730 X5']. May be "
            "empty for external events that don't target a segment."
        ),
    )
    affected_scopes: list[SegmentScope] = Field(
        default_factory=list,
        description=(
            "ONE SegmentScope per segment in affected_segments that is "
            "mart-mappable. Multiple scopes are OR'd by the matcher. "
            "Empty list = event applies report-wide (e.g. USPS postal "
            "credit, model retrain). Unmappable segments (Visa/AMEX/"
            "NASCAR AMEX network labels, Transunion/Experian/Equifax "
            "bureau labels, Emerging Consumer) DO appear in "
            "affected_segments but DO NOT produce a SegmentScope."
        ),
    )
    effective_month: str = Field(
        ..., min_length=7, max_length=7,
        description=(
            "Format YYYY-MM. The campaign month this PAF governs (passed "
            "in by the caller from the filename, not inferred from prose)."
        ),
    )
    expected_direction: Direction = Field(
        default="unknown",
        description=(
            "Sign of the expected impact based on the PAF text — '+' for "
            "expansions / improvements, '-' for cuts / restrictions, "
            "'unknown' when not stated."
        ),
    )
    expected_metric: Metric = Field(
        default="unknown",
        description=(
            "Which metric the event is expected to move (response_rate, "
            "boards, volume, cpa, roa, unknown). 'unknown' is fine and "
            "preferred over guessing."
        ),
    )


class PAFExtractionResult(BaseModel):
    """Wrapper for OpenAI structured output (which needs a top-level
    BaseModel, not a bare list)."""
    month: str = Field(..., description="YYYY-MM the PDF governs.")
    events: list[PAFEvent] = Field(default_factory=list)
