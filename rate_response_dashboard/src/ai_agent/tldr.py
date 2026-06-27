"""Executive TL;DR — three deterministic bullets at the top of the report.

Distills the whole report into "what happened / why it matters / what to
do next" so a director can absorb the month in 10 seconds without
scrolling. NO LLM call — every bullet derives from facts + commentary +
action_items so the same inputs always produce the same TL;DR.

Three bullets:
  1. **headline** — overall NRR direction MoM and (when anchor exists) YoY.
     This is the lens leadership cares about first.
  2. **mover** — biggest absolute material mover this month, picked from
     mix shifts and combination movers (whichever has the larger |delta|).
     Names the segment + delta in one line.
  3. **concern** — the highest-priority follow-up from
     `pkg.action_items`. Falls back to "Clean — no follow-ups flagged"
     when the action_items list is empty.

Each bullet carries a `_class` ('good' / 'warn' / 'bad' / 'muted') so the
template can color the panel without re-deriving sentiment.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from .facts import ReportPackage


Sentiment = Literal["good", "warn", "bad", "muted"]


@dataclass(frozen=True)
class TLDR:
    headline: str
    headline_class: Sentiment

    mover: str
    mover_class: Sentiment

    concern: str
    concern_class: Sentiment


def extract(pkg: ReportPackage) -> TLDR | None:
    """Build the executive TL;DR. Returns None when facts are empty (no
    data → nothing to summarize); the template hides the panel in that case.
    """
    if not pkg or not pkg.facts or not pkg.facts.latest_month:
        return None
    headline, h_class = _headline_bullet(pkg)
    mover, m_class = _mover_bullet(pkg)
    concern, c_class = _concern_bullet(pkg)
    return TLDR(
        headline=headline, headline_class=h_class,
        mover=mover,       mover_class=m_class,
        concern=concern,   concern_class=c_class,
    )


# ----------------------------------------------------------------- bullets

def _headline_bullet(pkg: ReportPackage) -> tuple[str, Sentiment]:
    """Pull the overall NRR delta MoM + (optional) YoY into one sentence.

    Sentiment is anchored on MoM direction; YoY is appended as context.
    'Up' is treated as good for NRR (analyst values rate increases); a
    multi-bps move with conflicting MoM/YoY sign degrades to 'warn'.
    """
    mm = pkg.mom_yoy
    nrr_mom = next((m for m in (mm.overall_mom or [])
                    if m.metric == "nrr"), None)
    nrr_yoy = next((m for m in (mm.overall_yoy or [])
                    if m.metric == "nrr"), None)

    if nrr_mom is None or nrr_mom.delta_bps is None:
        return ("Overall NRR delta unavailable for "
                f"{pkg.facts.latest_month}.", "muted")

    mom_bps = nrr_mom.delta_bps
    mom_str = _signed_bps(mom_bps)
    direction = "rose" if mom_bps > 0 else ("fell" if mom_bps < 0 else "held flat")

    current_pct = (nrr_mom.current_value or 0) * 100

    yoy_clause = ""
    sentiment: Sentiment = "good" if mom_bps > 1 else ("bad" if mom_bps < -1 else "muted")

    if nrr_yoy is not None and nrr_yoy.delta_bps is not None:
        yoy_bps = nrr_yoy.delta_bps
        yoy_str = _signed_bps(yoy_bps)
        # Same sign as MoM → trend; opposite sign → single-month spike
        same_sign = (mom_bps > 0 and yoy_bps > 0) or (mom_bps < 0 and yoy_bps < 0)
        if abs(mom_bps) <= 1 and abs(yoy_bps) <= 1:
            yoy_clause = f" and {yoy_str} YoY — both within noise band"
            sentiment = "muted"
        elif same_sign:
            yoy_clause = f" and {yoy_str} YoY — consistent multi-month trend"
            # keep MoM sentiment
        else:
            yoy_clause = (
                f" but {yoy_str} YoY — MoM and YoY disagree; "
                f"treat as single-month signal"
            )
            sentiment = "warn"

    return (
        f"Overall NRR {direction} to {current_pct:.2f}% — "
        f"{mom_str} MoM{yoy_clause}.",
        sentiment,
    )


def _mover_bullet(pkg: ReportPackage) -> tuple[str, Sentiment]:
    """Pick the largest |delta| mover across mix shifts AND combinations
    and surface it as one line with segment + delta. Tie-breaks favor the
    more specific (combo) over the broader (single-dim mix shift)."""
    best_text: str | None = None
    best_mag: float = 0.0
    best_sign: int = 0          # +1 / -1 / 0

    # mix top_shifts: delta_share_pp
    for s in (pkg.mix.top_shifts or []):
        if s.delta_share_pp is None:
            continue
        mag = abs(s.delta_share_pp)
        if mag <= best_mag:
            continue
        sign = 1 if s.delta_share_pp > 0 else (-1 if s.delta_share_pp < 0 else 0)
        best_mag = mag
        best_sign = sign
        best_text = (
            f"Top mix shift: {s.dim}={s.dim_value} "
            f"{_signed_pp(s.delta_share_pp)} share MoM "
            f"(now {(s.current_share or 0) * 100:.1f}%)."
        )

    # combinations (combos > mix on tie because they're more specific)
    pool = list(pkg.combinations.top_gainers or []) + list(pkg.combinations.top_losers or [])
    for c in pool:
        if c.delta_bps is None:
            continue
        # Combos are in bps; mix shifts are in pp — compare on bps scale.
        # 100 bps = 1 pp, so we scale the mix mag up by 100 for parity.
        combo_mag_in_bps = abs(c.delta_bps)
        mix_mag_in_bps = best_mag * 100
        if combo_mag_in_bps < mix_mag_in_bps:
            continue
        sign = 1 if c.delta_bps > 0 else -1
        best_mag = combo_mag_in_bps / 100  # bring back to pp scale for next iter
        best_sign = sign
        combo_lbl = " × ".join(f"{k}={v}" for k, v in c.dim_values.items())
        best_text = (
            f"Top combo mover: {combo_lbl} "
            f"{_signed_bps(c.delta_bps)} NRR MoM."
        )

    if best_text is None:
        return ("No material movers above the volume floor this month.", "muted")

    # Sentiment: large +mover is good, large -mover is bad. Below ~3 pp/15 bps → muted.
    if best_mag < 1.5:
        sentiment: Sentiment = "muted"
    elif best_sign > 0:
        sentiment = "good"
    elif best_sign < 0:
        sentiment = "bad"
    else:
        sentiment = "muted"
    return best_text, sentiment


def _concern_bullet(pkg: ReportPackage) -> tuple[str, Sentiment]:
    """Surface the highest-priority action item, falling back to a
    'clean run' message. Maps action priority to sentiment so the panel
    is color-consistent with the Action Items list below."""
    items = pkg.action_items or []
    if not items:
        return ("Clean run — no follow-ups flagged.", "good")
    top = items[0]
    # action_items.extract already sorts by (priority, source, title)
    # so items[0] is the highest-priority concern.
    pri = getattr(top, "priority", "low")
    sentiment: Sentiment = (
        "bad" if pri == "high"
        else "warn" if pri == "medium"
        else "muted"
    )
    detail = getattr(top, "detail", "") or ""
    detail_short = (detail[:160] + "…") if len(detail) > 160 else detail
    return (
        f"{top.title}. {detail_short}",
        sentiment,
    )


# ----------------------------------------------------------------- format

def _signed_bps(bps: float) -> str:
    """Format a basis-points value with explicit sign. 3.56 → '+3.6 bps'."""
    return f"{bps:+.1f} bps"


def _signed_pp(pp: float) -> str:
    """Format a percentage-point value with explicit sign. 4.5 → '+4.5 pp'."""
    return f"{pp:+.1f} pp"
