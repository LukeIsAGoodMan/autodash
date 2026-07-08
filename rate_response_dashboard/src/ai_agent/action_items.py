"""Deterministic Action Items extractor — P3.1.

Walks the commentary + facts AFTER the LLM pipeline runs and produces a
checklist of concrete follow-ups for the analyst / manager. Pure rule-
based: NO LLM call. The point is that this section is reproducible and
auditable — every action item maps back to a specific source slot or
fact path.

Five sources, in priority order:

  1. **PossibleReason `observed_alignment='contradicts'`** — writer
     hypothesized a PAF event would move the metric one way, the data
     went the other. High-priority "investigate" item.
  2. **Fallback slots** (`headline.startswith('Commentary unavailable')`)
     — the LLM step failed for one or more sections. Ops item.
  3. **Calibration model unavailability** — Section F's calibration_trend
     shows the latest month's XPM or TRM as `available=false`. Ops item
     (SAS decile mart rebuild needed).
  4. **Partial-month maturity** — latest month maturity is `partial` or
     `unknown`. Data-quality item asking for a re-run after maturation.
  5. **Mart-vocab auto-fixes** — `commentary_cleanup` may have rewritten
     a hallucinated value (e.g. `531-830` → `731-830`). Worth flagging
     for spot-check so the analyst confirms the auto-correction was
     semantically right.

`observed_alignment='data_too_thin'` is treated as **medium-priority**
data-quality item (the writer wanted to evaluate the event but couldn't
because the sample is too small).

The dataclass `ActionItem` is loose enough that future extractors can
add more without changing the renderer.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from .facts import ReportPackage


ActionPriority = Literal["high", "medium", "low"]
ActionCategory = Literal["investigate", "ops", "data_quality", "audit"]


@dataclass(frozen=True)
class ActionItem:
    priority: ActionPriority
    category: ActionCategory
    title: str
    detail: str
    source: str          # slot_id or "data_quality" or "model.calibration"


def extract(pkg: ReportPackage) -> list[ActionItem]:
    """Produce the action-items checklist. Deterministic; no LLM call.

    Items are returned in priority order (high → medium → low). Within a
    priority, items are sorted by source so the same report twice in a
    row produces a byte-identical list.
    """
    items: list[ActionItem] = []
    items.extend(_from_contradictions(pkg))
    items.extend(_from_thin_data(pkg))
    items.extend(_from_fallbacks(pkg))
    items.extend(_from_calibration_gaps(pkg))
    items.extend(_from_maturity(pkg))
    items.extend(_from_vocab_fixes(pkg))
    items.extend(_from_incomplete_attributions(pkg))

    pri_rank = {"high": 0, "medium": 1, "low": 2}
    return sorted(items, key=lambda a: (pri_rank.get(a.priority, 3), a.source, a.title))


# ----------------------------------------------------------------- sources

def _from_contradictions(pkg: ReportPackage) -> list[ActionItem]:
    """PAF-said-X-but-data-shows-Y → high-priority investigation."""
    out: list[ActionItem] = []
    for sid, slot in (pkg.commentary or {}).items():
        for pr in (getattr(slot, "possible_reasons", None) or []):
            if getattr(pr, "observed_alignment", "") != "contradicts":
                continue
            out.append(ActionItem(
                priority="high",
                category="investigate",
                title=f"Investigate PAF contradiction in {sid}",
                detail=(
                    f"PAF event {pr.event_id} predicted "
                    f"{pr.predicted_direction}{pr.predicted_metric}; "
                    f"observed data moved the opposite way. "
                    f"Writer's reasoning: {pr.reasoning[:200]}"
                ),
                source=sid,
            ))
    return out


def _from_thin_data(pkg: ReportPackage) -> list[ActionItem]:
    """PossibleReason `data_too_thin` → medium-priority data-quality item."""
    out: list[ActionItem] = []
    seen: set[tuple[str, str]] = set()       # (event_id, slot) dedupe
    for sid, slot in (pkg.commentary or {}).items():
        for pr in (getattr(slot, "possible_reasons", None) or []):
            if getattr(pr, "observed_alignment", "") != "data_too_thin":
                continue
            key = (pr.event_id, sid)
            if key in seen:
                continue
            seen.add(key)
            out.append(ActionItem(
                priority="medium",
                category="data_quality",
                title=f"Insufficient sample for {pr.event_id}",
                detail=(
                    f"Slot {sid}: predicted impact on {pr.predicted_metric} "
                    f"can't be evaluated — sample below threshold. "
                    f"Re-evaluate next month when more volume accrues."
                ),
                source=sid,
            ))
    return out


def _from_fallbacks(pkg: ReportPackage) -> list[ActionItem]:
    """Any slot with `Commentary unavailable — ...` → LLM ops failure."""
    out: list[ActionItem] = []
    for sid, slot in (pkg.commentary or {}).items():
        if not str(getattr(slot, "headline", "")).lower().startswith(
            "commentary unavailable"
        ):
            continue
        reason = slot.headline.replace("Commentary unavailable — ", "")[:240]
        out.append(ActionItem(
            priority="high",
            category="ops",
            title=f"LLM commentary failed for {sid}",
            detail=(
                f"This slot fell through to a placeholder. Reason: {reason}. "
                f"Check API key, network, and OpenAI status; force regenerate "
                f"once resolved."
            ),
            source=sid,
        ))
    return out


def _from_calibration_gaps(pkg: ReportPackage) -> list[ActionItem]:
    """Section F: any registered model unavailable for the latest month
    → SAS rebuild op item. Iterates `models.MODELS` so adding a new
    prediction model is automatically picked up by this check."""
    out: list[ActionItem] = []
    cal = getattr(getattr(pkg, "model", None), "calibration_trend", None) or []
    latest = getattr(pkg.model, "latest_month", None) if getattr(pkg, "model", None) else None
    if not (cal and latest):
        return out
    from . import models as _models
    for m_def in _models.MODELS:
        latest_row = next(
            (c for c in cal
             if c.campaign_month == latest and c.model == m_def.name),
            None,
        )
        if latest_row is None or getattr(latest_row, "available", True):
            continue
        out.append(ActionItem(
            priority="medium",
            category="ops",
            title=f"{m_def.name} decile mart missing for {latest}",
            detail=(
                f"Section F cannot compute {m_def.name} A/E for {latest}. "
                f"Trigger SAS rebuild of the {m_def.name.lower()}_decile "
                f"partition for this month."
            ),
            source="model.calibration",
        ))
    return out


def _from_maturity(pkg: ReportPackage) -> list[ActionItem]:
    """Partial / unknown maturity on the latest month → re-run reminder."""
    out: list[ActionItem] = []
    facts = pkg.facts
    if not facts or not facts.latest_month:
        return out
    info = (facts.maturity or {}).get(facts.latest_month)
    if info is None:
        return out
    status = str(getattr(info, "status", "")).lower()
    if status not in ("partial", "unknown"):
        return out
    out.append(ActionItem(
        priority="low",
        category="data_quality",
        title=f"Re-run after {facts.latest_month} matures",
        detail=(
            f"Latest month maturity is '{status}'. Rate metrics are "
            f"preliminary; revisit when response window closes."
        ),
        source="data_quality",
    ))
    return out


def _from_incomplete_attributions(pkg: ReportPackage) -> list[ActionItem]:
    """`commentary_cleanup._apply_dim_pair_completeness_check` tags slots
    with noise_flags starting 'Incomplete combo attribution:'. Each one
    means a writer-emitted combo mover can't be traced back to a single
    mart cell — analyst must guess or re-derive. Medium-priority audit
    follow-up so it shows up in the Action Items list."""
    out: list[ActionItem] = []
    for sid, slot in (pkg.commentary or {}).items():
        for flag in (getattr(slot, "noise_flags", None) or []):
            f = str(flag)
            if not f.startswith("Incomplete combo attribution:"):
                continue
            out.append(ActionItem(
                priority="medium",
                category="audit",
                title=f"Fill in combo attribution in {sid}",
                detail=(
                    f"{f} Re-derive from facts and either complete the "
                    f"`dim=value × dim=value` pair or rewrite the prose "
                    f"to mark the missing side explicitly "
                    f"(`dim (unspecified) × ...`)."
                ),
                source=sid,
            ))
    return out


def _from_vocab_fixes(pkg: ReportPackage) -> list[ActionItem]:
    """`commentary_cleanup._apply_mart_vocab_check` tags slots with
    noise_flags starting 'Vocab fix:' (auto-rewrite) or 'Vocab check:'
    (low-confidence flag). Both warrant analyst spot-check."""
    out: list[ActionItem] = []
    for sid, slot in (pkg.commentary or {}).items():
        for flag in (getattr(slot, "noise_flags", None) or []):
            f = str(flag)
            if not (f.startswith("Vocab fix:") or f.startswith("Vocab check:")):
                continue
            is_fix = f.startswith("Vocab fix:")
            out.append(ActionItem(
                priority="medium" if is_fix else "high",
                category="audit",
                title=(
                    f"Verify vocab auto-correction in {sid}"
                    if is_fix else
                    f"Vocab hallucination in {sid}"
                ),
                detail=(
                    f"{f} Confirm the writer's intended segment matches "
                    f"the mart-truth value before publishing."
                ),
                source=sid,
            ))
    return out
