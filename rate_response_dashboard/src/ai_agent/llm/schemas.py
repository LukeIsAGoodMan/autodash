"""Pydantic schemas for LLM commentary output.

Every LLM call returns a `SectionCommentary` containing one or more
`CommentarySlot` items. Each slot's `slot_id` corresponds to an anchor in
the Jinja template (chart name like 'overall_combo', or a section-level
id like 'section_a_summary'). The template looks up commentary by slot_id
at render time; missing slots fall back to a "Commentary pending"
placeholder so a partial LLM response can never crash the report.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


# PossibleReason direction: how the writer thinks the event would shift
# the slot's metric, even if the observed data is noisy or contradicts.
ReasonDirection = Literal["+", "-", "mixed", "unknown"]

# Which mart-level metric the prediction is about. Kept tight — these
# are the metrics the report actually surfaces.
ReasonMetric = Literal[
    "volume", "boards", "board_rate", "nrr",
    "response_rate", "cpa", "roa", "mix_share",
]

# How the predicted direction lines up with what the data actually shows.
# Captures the writer's reading; the auditor sanity-checks it.
ObservedAlignment = Literal["matches", "contradicts", "ambiguous", "data_too_thin"]


class PossibleReason(BaseModel):
    """Inference layer: for each in-scope PAF event the writer thinks
    plausibly relates to this slot's mover, predict the directional
    impact and note whether the observed data matches.

    This is DELIBERATELY NOT a causal assertion. It's marked 'possible'
    in the rendered report so the reader knows it's reasoned conjecture,
    not fact. The body prose may stay descriptive ('coincides with');
    possible_reasons is the side channel that says "here's what the
    analyst should look at if investigating causality further".

    A PossibleReason can be promoted to a real paf_citation when the
    writer is confident enough to make a causal claim in the body. The
    two layers can coexist on the same slot.
    """
    event_id: str = Field(
        ..., min_length=3, max_length=40,
        description="PAFEvent.event_id this reason references. Must be in paf_events_in_window.",
    )
    predicted_direction: ReasonDirection = Field(
        ...,
        description=(
            "Expected sign of impact: '+' means the event should push "
            "the metric UP; '-' DOWN; 'mixed' if two effects offset "
            "(e.g. risk expansion +volume but -board_rate); 'unknown' "
            "only when the event genuinely gives no directional signal."
        ),
    )
    predicted_metric: ReasonMetric = Field(
        ...,
        description=(
            "Which metric the event is expected to move. Pick the most "
            "specific one — 'board_rate' over 'boards' if the prediction "
            "is about quality vs quantity."
        ),
    )
    reasoning: str = Field(
        ..., min_length=10, max_length=400,
        description=(
            "One-line domain reasoning. Example: 'raising VS3 cutoff "
            "tightens the cohort → -volume, but the remaining segment "
            "is higher-quality so board_rate likely +UP'."
        ),
    )
    observed_alignment: ObservedAlignment = Field(
        ...,
        description=(
            "How the data this month lines up with the prediction: "
            "'matches' (data moved the predicted way), 'contradicts' "
            "(data moved opposite — interesting!), 'ambiguous' (small "
            "or noisy), 'data_too_thin' (sample below threshold)."
        ),
    )


class CommentarySlot(BaseModel):
    """One narrative slot tied to a chart or section summary.

    `headline`: 6-15 words, one declarative sentence describing what moved.
    `body`: 40-120 words of structured prose. MUST cite specific numbers
            from the provided facts. NO causal language without explicit
            evidence (e.g. PAF event) — stick to descriptions.
    `material_movers` / `noise_flags`: forced materiality call so the LLM
            has to commit to a ranking rather than just listing numbers.
    """
    slot_id: str
    headline: str = Field(..., min_length=4, max_length=200)
    body: str = Field(..., min_length=20, max_length=1200)
    material_movers: list[str] = Field(
        default_factory=list,
        description=(
            "Up to 4 short phrases naming the movers the analyst should "
            "focus on. Order from most to least material. Empty list is "
            "fine when the slot is a pure trend chart with no ranking, "
            "or when everything looks like noise."
        ),
    )
    noise_flags: list[str] = Field(
        default_factory=list,
        description=(
            "Up to 4 short phrases naming movers that look big at first "
            "glance but should be DEMOTED — small cell, partial-month, "
            "single-month spike that reverses a trend. Empty is fine."
        ),
    )
    paf_citations: list[str] = Field(
        default_factory=list,
        description=(
            "Stage 3: list of PAFEvent.event_id values that justify any "
            "causal language used in headline or body. Required ONLY when "
            "the body contains causal phrases (caused by, due to, driven "
            "by, because of) — otherwise leave empty. Each cited id MUST "
            "appear in `paf_events_in_window` in the prompt's facts "
            "payload; the auditor rejects citations to absent ids."
        ),
    )
    possible_reasons: list[PossibleReason] = Field(
        default_factory=list,
        description=(
            "Stage 3 insight layer: for each in-scope PAF event the "
            "writer thinks plausibly relates to this slot's mover, predict "
            "the directional impact (+/-/mixed) on a specific metric and "
            "note whether the observed data matches. Marked 'possible' in "
            "the report — not a causal assertion, just a reasoned hypothesis "
            "for the analyst to investigate. Populate even when data is "
            "ambiguous or contradicts — surfacing 'PAF said X, but data "
            "shows Y' is itself a useful finding."
        ),
    )


class SectionCommentary(BaseModel):
    """A section's commentary bundle. The LLM returns this per section."""
    section_id: str
    slots: list[CommentarySlot] = Field(default_factory=list)
    # Caveats are surfaced at the top of the section in a yellow note box
    # — for "this month is partial, treat NRR as preliminary" style warnings.
    caveats: list[str] = Field(default_factory=list)
