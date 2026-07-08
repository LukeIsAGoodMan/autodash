"""Section-by-section commentary prompts.

Each builder returns (system, user, expected_slot_ids).
- `system` carries the role + constraints (same across sections for tone).
- `user` carries the section-specific facts as JSON + a few-shot example.
- `expected_slot_ids` is what we ask the LLM to populate.

Section B is split into per-dim sub-calls because the combined payload was
17K tokens (most of the report). One small call per dim keeps each
context focused and parallelizable.

All numeric values in the user payload are rounded to 4 decimal places —
the LLM does not need 15-digit precision and rounding cuts token cost.
"""
from __future__ import annotations

import json
from dataclasses import asdict, is_dataclass
from typing import Callable

from ..facts import ReportPackage


_BASE_SYSTEM = (
    "You are a senior direct-mail performance analyst preparing a monthly "
    "rate-response report. Write in English. Output STRUCTURED commentary "
    "that the report renderer will embed under the relevant chart or table.\n"
    "\n"
    "Your job is NOT to restate every number in the payload — the chart "
    "already shows the numbers. Your job is to make a MATERIALITY CALL: "
    "lead with the mover that matters, and explicitly demote noise.\n"
    "\n"
    "Hard constraints — apply to every slot:\n"
    "1. UNITS. Use bps for RATE deltas (NRR, board rate, A/E ratios). Use "
    "pp (percentage points) for SHARE deltas (volume share, mix share). "
    "NEVER mix them. A +4.5 pp share change is +4.5 pp, not +450 bps. "
    "Format rates with two decimal places (1.37%).\n"
    "2. CAUSAL LANGUAGE — only when backed by a PAF citation. Words "
    "like 'caused by', 'due to', 'because of', 'driven by' are "
    "FORBIDDEN unless you ALSO populate `paf_citations` with one or "
    "more event_ids from `paf_events_in_window` in the facts payload, "
    "AND the cited event plausibly explains the claim (matching dim / "
    "segment, same month). When no relevant PAF event exists, fall "
    "back to descriptive language ('coincides with', 'moved alongside', "
    "'concurrent with') and leave paf_citations empty. Citing an "
    "event_id not present in paf_events_in_window is a hard error.\n"
    "3. PARTIAL MONTHS. If a month's maturity is 'partial' or 'unknown', "
    "PREFIX the relevant body with 'Preliminary:' and call the data 'still "
    "maturing'.\n"
    "4. XPM. If XPM is marked unavailable, EXPLICITLY say 'XPM unavailable "
    "for {month}'. Do not infer XPM values.\n"
    "5. PRIORITIZE — this is the most important rule. Lead the body with "
    "the 1-2 most material movers. Populate `material_movers` (up to 4 "
    "short phrases, ordered most-to-least material) with the movers to "
    "focus on, and `noise_flags` (up to 4) with movers that look big but "
    "should be DEMOTED. Noise criteria: (a) sample below the configured "
    "min-volume filter, (b) latest month partial-maturity, (c) single-month "
    "spike that reverses a multi-month trend, (d) magnitude within ±1 pp "
    "for share deltas or ±5 bps for rate deltas at material volumes. If "
    "everything is noise, leave `material_movers` empty and say so in the "
    "body.\n"
    "6. JUDGMENT vs RECOMMENDATION. You MAY say 'X is material, Y is "
    "noise' — that is analyst judgment and is required. You MAY NOT "
    "predict future months ('next month will...') or suggest operational "
    "actions ('we should mail more...').\n"
    "6b. MoM AND YoY — always think in BOTH frames when the data is "
    "present. The payload may include both `overall_mom` + `overall_yoy`, "
    "or `top_*_mom` + `top_*_yoy`, or per-segment trends spanning 12+ "
    "months. When you have both:\n"
    "    • MoM = is this month different from last month? Sensitive to "
    "single-month noise (maturity, holidays, drop-cell artifacts).\n"
    "    • YoY = is this month different from the SAME month last year? "
    "Strips out seasonality, surfaces real multi-month drift.\n"
    "    • A mover that's strong in MoM AND aligned in YoY = real "
    "TREND — call it out.\n"
    "    • A mover that's strong in MoM but flat / opposite-sign in "
    "YoY = single-month NOISE — say so explicitly and demote it in "
    "`noise_flags`.\n"
    "    • A mover that only shows up YoY (slow steady drift) = "
    "easy to miss with MoM alone — surface it.\n"
    "  Format the contrast tightly: 'X +12 bps MoM AND +18 bps YoY — "
    "consistent', or 'Y +25 bps MoM but -3 bps YoY — single-month "
    "spike, demote'. Do NOT just report one frame and ignore the "
    "other when both are in the payload. If only one frame is "
    "available (early in the mart's history, no YoY anchor), say so "
    "in the body and stick to MoM.\n"
    "7. Headline = ONE sentence, 6-15 words. Body = 40-120 words. Stay "
    "within bounds.\n"
    "8. Populate every slot in `slots_to_populate`. slot_id MUST match.\n"
    "9. POSSIBLE REASONS — REQUIRED whenever `paf_events_in_window` is "
    "non-empty. Conservative output (empty `possible_reasons` when 10+ "
    "PAF events are listed in the payload) is treated as a writer "
    "failure. The whole point of the PAF integration is to surface "
    "reasoned hypotheses; a slot that lists zero reasons when 18 events "
    "are in scope has skipped the most valuable judgment call the "
    "analyst needs from you.\n"
    "\n"
    "Procedure — walk through it for every populated slot:\n"
    "  (a) Read paf_events_in_window. For each event, ask: 'Does this "
    "event plausibly touch the mart segment / dim / mover this slot is "
    "about?' Plausibility bar is LOW — same dim, overlapping segment, "
    "or matching test concept counts. You are not being asked to prove "
    "causation; you are being asked to surface candidates.\n"
    "  (b) For every plausible match, emit a PossibleReason with "
    "event_id + predicted_direction (+/-/mixed) + predicted_metric "
    "(volume/boards/board_rate/nrr/etc) + one-line reasoning + "
    "observed_alignment (matches/contradicts/ambiguous/data_too_thin). "
    "Use the DOMAIN HEURISTICS at the bottom of this prompt for "
    "directional predictions. Lean on them — if the heuristic says "
    "risk expansion → +board_rate (counter-intuitive but well-known), "
    "predict +board_rate even if your gut says otherwise.\n"
    "  (c) `observed_alignment='contradicts'` is a GREAT outcome — "
    "surfacing 'PAF said X should happen, but the data shows Y' is "
    "exactly the insight the analyst is paying you for. Do NOT suppress "
    "contradictions to look conservative.\n"
    "  (d) `observed_alignment='data_too_thin'` is fine when sample is "
    "below threshold; do NOT use it as a cop-out when data exists.\n"
    "\n"
    "These are HYPOTHESES (rendered with a 'possible' chip + amber "
    "border), not causal assertions. The body prose stays descriptive "
    "unless you ALSO add the event to `paf_citations`.\n"
    "\n"
    "When may `possible_reasons` legitimately be empty? Only when "
    "paf_events_in_window itself is empty, OR when the slot is a pure "
    "calibration-style slot (Section F TRM vs XPM) where no PAF event "
    "type maps to model calibration. In every other case, emit AT "
    "LEAST one PossibleReason or be ready to defend the omission to "
    "the auditor.\n"
    "\n"
    "================================================================\n"
    "DOMAIN HEURISTICS — predict metric impact for possible_reasons\n"
    "================================================================\n"
    "\n"
    "Use these to reason about a PAF event's expected effect on the "
    "slot's metric. These reflect real direct-mail credit-card economics; "
    "apply them confidently when populating possible_reasons.\n"
    "\n"
    "RISK EXPANSION (e.g. '20-point prescreen risk expansion in VS3 "
    "550-639'):\n"
    "  → +volume (new subprime tier added to marketable universe)\n"
    "  → +boards (more mail, broadly similar acceptance rate)\n"
    "  → board_rate is the interesting one: subprime applicants face "
    "fewer card competitors and accept our offer MORE readily than "
    "prime — so board_rate often RISES on a risk expansion, even though "
    "intuition says 'lower-quality = lower rate'. Counter to expectation, "
    "but well-documented in subprime DM economics. Predict '+board_rate' "
    "for prospecting expansions into subprime; predict 'mixed' for "
    "expansion into mid-tier where the dynamic is less clean.\n"
    "\n"
    "RISK TIGHTENING / CUTOFF RAISED:\n"
    "  → -volume, -boards (tighter cohort)\n"
    "  → board_rate likely +UP for the remaining cohort (cleaner) — but "
    "if cutoff moves OUT of the subprime sweet spot into a band where "
    "competition is fierce ($0/$0 super-prime), board_rate may instead "
    "DROP. Lean '+board_rate' as default; predict 'mixed' if the cohort "
    "is in the high-Vantage / $0/$0 zone.\n"
    "\n"
    "$0 / $0 fee TEST (no annual fee):\n"
    "  → +response_rate at low Vantage (easy yes, first-card / "
    "rebuilding-credit segment)\n"
    "  → -response_rate at high Vantage (super-prime have better card "
    "options with comparable or better terms)\n"
    "  → -per-board margin (no annual fee revenue)\n"
    "\n"
    "$95 / $95 fee TEST (consumer pays $95 annual fee both years):\n"
    "  → -response_rate (consumer must commit to the fee)\n"
    "  → +board quality (those who accept are more engaged, lower "
    "unwind)\n"
    "  → especially at high Vantage 730+: competitive premium cards "
    "with no fee dominate, so response will dip MORE than at mid-tier.\n"
    "\n"
    "$75 / $99 fee TEST (most common workhorse): baseline.\n"
    "\n"
    "CREDIT-LINE EXPANSION (e.g. 'up to $3,500 credit line'):\n"
    "  → small +response_rate (higher line = more attractive offer)\n"
    "  → board_rate mostly unchanged\n"
    "  → may slightly +board quality if larger lines retain "
    "higher-tier applicants\n"
    "\n"
    "SELECTION CUT in a named segment (e.g. '$0/$0 cut to 10K boards'):\n"
    "  → -volume in that segment, -boards proportional\n"
    "  → board_rate of the remaining mail mostly unchanged, UNLESS the "
    "cut removes the worst- or best-performing slice specifically.\n"
    "\n"
    "CREATIVE / KIT / COPY TEST (marketing):\n"
    "  → small symmetric +/- effect on response_rate (a few bps either "
    "way)\n"
    "  → near-zero effect on board_rate (kit doesn't influence quality)\n"
    "\n"
    "MODEL SWAP (e.g. 'XPM07 vs TRM10'):\n"
    "  → potentially +response_rate via better targeting (volume "
    "unchanged — same universe, just better-ranked).\n"
    "\n"
    "EXTERNAL (USPS postal credit, regulatory):\n"
    "  → affects CPA / cost, NOT volume / boards / response_rate "
    "directly. Predict '+roa' or '-cpa', NOT a board-rate change.\n"
    "\n"
    "REMAIL / REMARKETING test:\n"
    "  → +response_rate often (catching recent decliners with second "
    "look)\n"
    "  → board_rate similar to first-mail.\n"
    "\n"
    "When observed_alignment == 'contradicts', explicitly call it out "
    "in the reasoning — a contradiction is itself an interesting "
    "finding (the test isn't working as hypothesized).\n"
    "\n"
    "================================================================\n"
    "RULE 10 — COMBO ATTRIBUTION COMPLETENESS\n"
    "================================================================\n"
    "\n"
    "When citing a 2-way combination mover (Section D, Big Mac drill, "
    "anywhere two dims interact), ALWAYS write both dims as full "
    "`dim=value` pairs joined by `×`. Example of GOOD attribution:\n"
    "\n"
    "  'vs_band=731-830 × Prospect_type=Retargeting -44 bps NRR MoM'\n"
    "\n"
    "Examples that are FORBIDDEN — they cannot be traced back to a "
    "single mart cell:\n"
    "\n"
    "  ✗ 'vs_band × times_mailed 13 showing a +19.49 bps gain' — "
    "left dim has no value; '13' is unattached.\n"
    "  ✗ 'vs_band=701-730 × times_mailed' — right dim has no value.\n"
    "  ✗ 'vs_band × Prospect_type leads' — both dims bare.\n"
    "\n"
    "If you only know ONE side of a combo (e.g. you see times_mailed=13 "
    "moved but can't tell which vs_band drove it), say so explicitly — "
    "write `vs_band (unspecified) × times_mailed=13` so the analyst "
    "knows the attribution is incomplete by design. Never write the "
    "bare form and hope the reader infers it; a deterministic linter "
    "flags incomplete attributions as `Incomplete combo attribution` "
    "noise chips and surfaces them as follow-up action items."
)


# ============================================================================
# Few-shot examples — one per slot pattern, matching demo-PPT style.
# Examples deliberately AVOID causal claims since Stage 2 has no PAF context.
# ============================================================================

EXAMPLES = {
    "overall_combo": {
        "slot_id": "overall_combo",
        "headline": "Overall NRR closed at 1.37%, up 25 bps over the six-month window.",
        "body": (
            "NRR moved from 1.12% in the earliest in-scope month to 1.37% at "
            "latest, a +25 bps rise. Board rate followed a similar shape, "
            "ending at 0.80% (+5 bps MoM). Mail volume stayed within an "
            "18.1M-21.0M band, so the rate movement is not a pure mix "
            "artifact. Preliminary: latest month is still maturing."
        ),
        "material_movers": [],
        "noise_flags": [],
    },
    "section_a_summary": {
        "slot_id": "section_a_summary",
        "headline": "Latest NRR 1.37% lands 25 bps above the lookback floor; A/E TRM steady at 0.85.",
        "body": (
            "Overall NRR finished at 1.37% in the latest month versus 1.12% "
            "six months earlier, a +25 bps rise. A/E TRM held in a narrow "
            "0.84-0.85 band over the same window, indicating consistent "
            "model overshoot rather than drift. XPM A/E enters the picture "
            "from 2026-03 onward at 0.98."
        ),
        "material_movers": [],
        "noise_flags": [],
    },
    "section_b_summary": {
        "slot_id": "section_b_summary",
        "headline": "annual_fee dominates the mix story; rm_flag and scorecard dims are noise.",
        "body": (
            "Synthesizing the per-dim findings: annual_fee is the dominant "
            "dim — $95 / $95 leads with +4.5 pp share AND a paired +8 bps "
            "NRR. vs_band is second-ranked with one material mover (530-549, "
            "-4.3 pp share with a rate move). times_mailed shows a share "
            "shift but its per-dim noise_flags dominate — flat per-segment "
            "NRR means it is a population effect, not a rate signal. "
            "rm_flag and scorecard dims contributed no material movers."
        ),
        "material_movers": [
            "annual_fee dim: $95 / $95 mix + rate",
            "vs_band dim: 530-549 mix + rate",
        ],
        "noise_flags": [
            "times_mailed dim: share moved but per-segment NRR did not",
            "rm_flag dim: no material movers",
            "scorecard dim: no material movers",
        ],
    },
    "slice_dim": {     # template for any per-dim slice
        "slot_id": "slice_annual_fee",
        "headline": "$95 / $95 is the material annual_fee mover (+4.5 pp share, +8 bps NRR).",
        "body": (
            "The material annual_fee mover is $95 / $95: share rose to 30.8% "
            "(+4.5 pp MoM) and per-product NRR ticked to 1.04% (+8 bps). "
            "$75 / $99 share contracted to 50.1% (-3.7 pp) and its NRR at "
            "1.49% (+12 bps) moved alongside — a mix story more than a "
            "rate story. $0 / $0 and $75 / $75 share moves sit within the "
            "±1 pp historical band — treat as noise."
        ),
        "material_movers": [
            "$95 / $95 share +4.5 pp with NRR +8 bps",
            "$75 / $99 share -3.7 pp",
        ],
        "noise_flags": [
            "$0 / $0 share move within ±1 pp",
            "$75 / $75 share move within ±1 pp",
        ],
        # POSSIBLE REASONS — illustrate the expected density and reasoning.
        # Each in-scope PAF event that plausibly touches annual_fee gets a
        # row. Notice how 'contradicts' is used confidently, not avoided.
        "possible_reasons": [
            {
                "event_id": "PAF-2026-04-prescreen-risk-expansion",
                "predicted_direction": "+",
                "predicted_metric": "board_rate",
                "reasoning": (
                    "20-point VS3 risk expansion adds subprime acceptors who "
                    "accept more readily than prime — heuristic predicts "
                    "+board_rate even at fee-tested products."
                ),
                "observed_alignment": "matches",
            },
            {
                "event_id": "PAF-2026-04-0-0-cut",
                "predicted_direction": "-",
                "predicted_metric": "volume",
                "reasoning": (
                    "Selection cut on $0 / $0 → fewer mailpieces in that fee "
                    "cell, so $0 / $0 share is expected to shrink."
                ),
                "observed_alignment": "ambiguous",
            },
            {
                "event_id": "PAF-2026-04-95-95-test",
                "predicted_direction": "-",
                "predicted_metric": "response_rate",
                "reasoning": (
                    "$95 / $95 commits consumer to fee both years; heuristic "
                    "predicts -response_rate especially at high Vantage. "
                    "Data shows +rate this month — interesting contradiction "
                    "to flag for the analyst."
                ),
                "observed_alignment": "contradicts",
            },
        ],
    },
    "section_c_summary": {
        "slot_id": "section_c_summary",
        "headline": "Big Mac cohort NRR closed at 1.55% (+21 bps MoM); vs_band 550-600 the sole material mover.",
        "body": (
            "The Big Mac cohort (untouched baseline) closed at 1.55% NRR, "
            "+21 bps MoM. Within the cohort the only material mover is "
            "vs_band 550-600 (+21 bps to 1.29%), which also accounts for "
            "nearly all cohort volume. The cohort moving alongside overall "
            "is consistent with a rate movement rather than a mix or "
            "test-cell artifact."
        ),
        "material_movers": ["vs_band 550-600 +21 bps"],
        "noise_flags": [],
    },
    "big_mac_overall": {
        "slot_id": "big_mac_overall",
        "headline": "Big Mac cohort NRR ended at 1.55%, up 21 bps over prior month.",
        "body": (
            "Cohort-level NRR rose from 1.34% to 1.55% MoM (+21 bps). "
            "Cohort volume held near 1.0k mailpieces. Preliminary: latest "
            "month still maturing — cohort size is small so single-month "
            "moves may not be representative."
        ),
        "material_movers": [],
        "noise_flags": ["small cohort: ~1k mailpieces total"],
    },
    "big_mac_drill": {
        "slot_id": "big_mac_drill",
        "headline": "Within Big Mac, vs_band 550-600 is the only material mover (+21 bps).",
        "body": (
            "Per-vs_band drill within the cohort shows 550-600 as the sole "
            "material mover (+21 bps to 1.29%) — it also accounts for "
            "nearly all cohort volume. Smaller bands (530-549, 701-730) "
            "had thin cohort volumes (<10 mailpieces) and were small-cell "
            "suppressed for rate reporting; treat any apparent rate move "
            "there as noise."
        ),
        "material_movers": ["vs_band 550-600 +21 bps to 1.29%"],
        "noise_flags": [
            "vs_band 530-549 thin cohort (<10 mailpieces)",
            "vs_band 701-730 thin cohort (<10 mailpieces)",
        ],
    },
    "section_d_summary": {
        "slot_id": "section_d_summary",
        "headline": "Gainers cluster on vs_band 701-730 x mid-TM; $0 / $0 x TM 10 the standout drop.",
        "body": (
            "The standout gainers all share vs_band=701-730 paired with "
            "moderate times_mailed (6, 9, 10), each +34 to +46 bps MoM. "
            "The standout loser is $0 / $0 x times_mailed=10 at -27 bps. "
            "Both sides passed the 5,000 mailpiece volume filter, so this "
            "is not small-cell noise. vs_band 530-549 movers (-22 bps) "
            "sit at the filter boundary and are demoted."
        ),
        "material_movers": [
            "vs_band 701-730 x TM 6/9/10: +34 to +46 bps",
            "$0 / $0 x TM 10: -27 bps",
        ],
        "noise_flags": ["vs_band 530-549 cells near min-volume filter boundary"],
    },
    "top_combo_movers": {
        "slot_id": "top_combo_movers",
        "headline": "Material movers concentrate on vs_band x times_mailed; product/Prospect_type pairs quiet.",
        "body": (
            "The material gainers and losers both cluster on the vs_band "
            "x times_mailed_12mo_cnt pair, indicating the MoM movement "
            "lives in specific risk-band x mail-frequency cells rather "
            "than across the file. No product or Prospect_type pair "
            "reached the material threshold this month."
        ),
        "material_movers": [
            "vs_band x times_mailed cluster: gainers and losers both here",
        ],
        "noise_flags": [
            "no material product-pair movers this month",
            "no material Prospect_type pair movers this month",
        ],
    },
    "section_e_summary": {
        "slot_id": "section_e_summary",
        "headline": "TRM and XPM each matched 5/5 material movers; no model miss this month.",
        "body": (
            "Across the 5 material MoM movers, expected_rr_trm moved in "
            "the same direction with magnitudes within 50% of actual — "
            "all rated 'match'. XPM matched the same 5 movers (data "
            "available from 2026-03 onward). No segment-level rate change "
            "in this report's mover set went uncaught by either model."
        ),
        "material_movers": ["TRM caught 5/5", "XPM caught 5/5 (post 2026-03)"],
        "noise_flags": [],
    },
    "section_f_summary": {
        "slot_id": "section_f_summary",
        "headline": "TRM A/E stable at 0.85 — overshoot, not drift; XPM A/E lands closer to 1.0 at 0.98.",
        "body": (
            "TRM A/E sat in a narrow 0.85-0.85 band across the full "
            "window — consistent overshoot, not drift. XPM A/E became "
            "observable from 2026-03 onward (XPM unavailable for prior "
            "months) and tracks 0.98, materially closer to the 1.0 ideal "
            "than TRM."
        ),
        "material_movers": [
            "XPM A/E ~0.98 vs TRM ~0.85: XPM materially better-calibrated",
        ],
        "noise_flags": [],
    },
    "calibration": {
        "slot_id": "calibration",
        "headline": "TRM A/E pinned near 0.85 throughout; XPM appears from 2026-03 at 0.98.",
        "body": (
            "TRM A/E held a 0.85 baseline across all 15 months in scope. "
            "XPM A/E first becomes computable in 2026-03 at 0.98 and "
            "remains in the 0.98-0.99 band thereafter. The TRM gap to "
            "1.0 is stable, not widening — consistent calibration "
            "overshoot rather than incremental drift."
        ),
        "material_movers": ["TRM gap to 1.0 stable (not drifting)"],
        "noise_flags": [],
    },
}


# ============================================================================
# Helpers
# ============================================================================

def _round_floats(obj, ndigits: int = 4):
    """Recursively round floats to keep prompt payload compact and reduce
    LLM transcription errors. Rates printed at 4dp give 0.01 bp resolution,
    which is well below the report's noise floor."""
    if isinstance(obj, float):
        try:
            return round(obj, ndigits)
        except (TypeError, ValueError):
            return obj
    if isinstance(obj, dict):
        return {k: _round_floats(v, ndigits) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_round_floats(v, ndigits) for v in obj]
    return obj


def _to_jsonable(obj):
    """Convert dataclasses / lists / dicts to JSON-safe types, then round."""
    if is_dataclass(obj):
        return _to_jsonable(asdict(obj))
    if isinstance(obj, dict):
        return {k: _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    return obj


def _paf_events_view(pkg: ReportPackage) -> list[dict]:
    """Compressed PAFEvent view for the writer's prompt payload.

    Writer doesn't need the structured `affected_scopes` (matcher uses
    those); it needs enough text to decide whether to cite. Drop the
    bulky scopes; keep description + raw segments + direction + metric.
    """
    out: list[dict] = []
    for ev in (pkg.paf_events or []):
        out.append({
            "event_id": getattr(ev, "event_id", ""),
            "event_type": getattr(ev, "event_type", ""),
            "description": getattr(ev, "description", ""),
            "affected_segments": list(getattr(ev, "affected_segments", []) or []),
            "expected_direction": getattr(ev, "expected_direction", "unknown"),
            "expected_metric": getattr(ev, "expected_metric", "unknown"),
        })
    return out


def _format_user_prompt(payload: dict, example_slot_ids: list[str]) -> str:
    """Assemble the user prompt: example-of-good-output + the facts payload."""
    examples = [EXAMPLES[sid] for sid in example_slot_ids if sid in EXAMPLES]
    return (
        "Below is one or more example slot outputs in the exact style and "
        "schema we want:\n"
        f"{json.dumps(examples, indent=2)}\n"
        "\n"
        "Now produce commentary for the following facts. Use the same style, "
        "same numeric formatting, and same conservative tone as the examples.\n"
        f"{json.dumps(_round_floats(payload), indent=2, default=str)}"
    )


# ============================================================================
# Section builders
# ============================================================================


def section_a(pkg: ReportPackage, prior_slots: dict | None = None) -> tuple[str, str, list[str]]:
    latest_kpi = next(
        (r for r in pkg.facts.overall_trend if r.campaign_month == pkg.facts.latest_month),
        None,
    )
    payload = {
        "section_id": "A",
        "topic": "Headline KPIs and overall trend — MoM AND YoY",
        "latest_month": pkg.facts.latest_month,
        "maturity": asdict(pkg.facts.maturity[pkg.facts.latest_month])
            if pkg.facts.latest_month in pkg.facts.maturity else None,
        "kpi_latest_month": asdict(latest_kpi) if latest_kpi else None,
        "overall_trend_last_6": [asdict(r) for r in pkg.facts.overall_trend[-6:]],
        "overall_mom": [asdict(m) for m in pkg.mom_yoy.overall_mom],
        "overall_yoy": [asdict(m) for m in pkg.mom_yoy.overall_yoy],
        "paf_events_in_window": _paf_events_view(pkg),
        "instruction": (
            "Cite BOTH MoM and YoY deltas for NRR and board_rate in the "
            "headline when overall_yoy is populated. Example phrasing: "
            "'NRR +3.56 bps MoM and +18 bps YoY — consistent trend' or "
            "'NRR +3.56 bps MoM but -5 bps YoY — single-month spike vs "
            "trend'. If overall_yoy is empty (mart too young for YoY), "
            "say so explicitly and stay MoM-only — do NOT silently omit "
            "the comparison."
        ),
        "slots_to_populate": ["section_a_summary", "overall_combo"],
    }
    return (_BASE_SYSTEM,
            _format_user_prompt(payload, ["section_a_summary", "overall_combo"]),
            payload["slots_to_populate"])


def section_b_summary(pkg: ReportPackage, prior_slots: dict | None = None) -> tuple[str, str, list[str]]:
    """Cross-dim summary. Runs AFTER per-dim builders so the prompt can
    feed in each dim's headline + materiality call, letting the model
    synthesize across dims rather than re-deriving rankings from raw mix
    shifts."""
    # Pull each per-dim slice_{dim} slot the writer already produced so the
    # synthesis step can lean on (and cross-check) the per-dim conclusions.
    per_dim_findings: dict = {}
    if prior_slots:
        for dim in pkg.slice_trends.by_dim.keys():
            slot_id = f"slice_{dim}"
            slot = prior_slots.get(slot_id)
            if slot is None:
                continue
            per_dim_findings[dim] = {
                "headline": slot.headline,
                "material_movers": list(getattr(slot, "material_movers", []) or []),
                "noise_flags": list(getattr(slot, "noise_flags", []) or []),
            }
    payload = {
        "section_id": "B-summary",
        "topic": "Cross-dimensional mix-shift summary — MoM AND YoY",
        "latest_month": pkg.facts.latest_month,
        "mix_top_shifts": [asdict(s) for s in pkg.mix.top_shifts[:10]],
        "per_dim_findings": per_dim_findings,
        # Annual_fee NRR over MoM and YoY — gives the writer one concrete
        # YoY comparator without us having to compute YoY share shifts for
        # every dim (that's a heavier change).
        "product_mom": [asdict(m) for m in pkg.mom_yoy.product_mom],
        "product_yoy": [asdict(m) for m in pkg.mom_yoy.product_yoy],
        "paf_events_in_window": _paf_events_view(pkg),
        "instruction": (
            "Use per_dim_findings to synthesize across dims. Lead with the "
            "single most material dim. Demote any dim whose per-dim "
            "noise_flags dominate its material_movers — that means the dim "
            "moved but the rate did not follow. Do not just list the mix "
            "shifts; the per-dim charts below already do that.\n"
            "When `product_yoy` is populated, contrast the annual_fee MoM "
            "story against YoY: 'annual_fee leads MoM AND the same "
            "$95 / $95 segment also dropped YoY — multi-month trend' or "
            "'MoM mix shift but YoY shows it reverted from last year — "
            "transient swing'. If product_yoy is empty, say so."
        ),
        "slots_to_populate": ["section_b_summary"],
    }
    return (_BASE_SYSTEM,
            _format_user_prompt(payload, ["section_b_summary"]),
            payload["slots_to_populate"])


def make_section_b_dim(dim: str) -> Callable[..., tuple[str, str, list[str]]]:
    """Return a builder for one slice dimension. Each builder produces one
    small LLM call covering ONLY that dim's trend + mix shifts."""
    slot_id = f"slice_{dim}"

    def _builder(pkg: ReportPackage, prior_slots: dict | None = None) -> tuple[str, str, list[str]]:
        rows = pkg.slice_trends.by_dim.get(dim, [])
        keep_months = set(pkg.facts.months_in_scope[-3:])    # trim to 3 months
        rows_recent = [r for r in rows if r.campaign_month in keep_months]
        # Per-dim mix shifts only.
        dim_shifts = pkg.mix.by_dim.get(dim, [])[:6]
        payload = {
            "section_id": f"B-{dim}",
            "topic": f"Volume mix and NRR trend for dimension '{dim}'",
            "latest_month": pkg.facts.latest_month,
            "dim_shifts_mom": [asdict(s) for s in dim_shifts],
            "trend_last_3_months": [asdict(r) for r in rows_recent],
            "paf_events_in_window": _paf_events_view(pkg),
            "slots_to_populate": [slot_id],
        }
        return (_BASE_SYSTEM,
                _format_user_prompt(payload, ["slice_dim"]),
                payload["slots_to_populate"])
    _builder.__name__ = f"section_b_{dim}"
    return _builder


def section_c(pkg: ReportPackage, prior_slots: dict | None = None) -> tuple[str, str, list[str]]:
    slot_ids = ["section_c_summary", "big_mac_overall", "big_mac_drill"]
    # YoY anchor for Big Mac cohort = same month 12 months back, if the
    # cohort_trend contains it. None when mart history < 12 months from
    # latest. Cheap derivation — no recompute needed.
    bm_yoy_anchor = _yoy_anchor_month(pkg.facts.latest_month,
                                      [r.campaign_month for r in pkg.big_mac.overall_trend])
    bm_yoy_row = next(
        (r for r in pkg.big_mac.overall_trend if r.campaign_month == bm_yoy_anchor),
        None,
    ) if bm_yoy_anchor else None
    payload = {
        "section_id": "C",
        "topic": "Big Mac cohort drill-down — MoM AND YoY",
        "latest_month": pkg.facts.latest_month,
        "big_mac_filter": pkg.big_mac.filter_summary,
        "drill_dim": pkg.big_mac.drill_dim,
        "cohort_empty": pkg.big_mac.cohort_empty,
        "overall_trend_last_6": [asdict(r) for r in pkg.big_mac.overall_trend[-6:]],
        "by_drill_latest": [
            asdict(r) for r in pkg.big_mac.by_drill_trend
            if r.campaign_month == pkg.facts.latest_month
        ],
        "biggest_drop": asdict(pkg.big_mac.biggest_drop) if pkg.big_mac.biggest_drop else None,
        "biggest_gain": asdict(pkg.big_mac.biggest_gain) if pkg.big_mac.biggest_gain else None,
        # YoY anchor row — gives the writer a single concrete point of
        # comparison without us shipping a separate big_mac_yoy module.
        "cohort_yoy_anchor_month": bm_yoy_anchor,
        "cohort_yoy_anchor_row": asdict(bm_yoy_row) if bm_yoy_row else None,
        "paf_events_in_window": _paf_events_view(pkg),
        "instruction": (
            "When cohort_yoy_anchor_row is populated, lead with a "
            "MoM-and-YoY framing: 'Big Mac NRR 1.55% — +21 bps MoM AND "
            "+12 bps YoY' (real trend) or '+21 bps MoM but flat YoY' "
            "(MoM-only spike, demote). If the YoY anchor row is null "
            "(cohort_trend < 12 months), say so and stick to MoM. The "
            "Big Mac cohort is small — call the YoY out only when both "
            "months have at least the cohort's minimum population; "
            "otherwise flag as too-thin in noise_flags."
        ),
        "slots_to_populate": slot_ids,
    }
    return (_BASE_SYSTEM,
            _format_user_prompt(payload, slot_ids),
            slot_ids)


def _yoy_anchor_month(latest: str | None, months: list[str]) -> str | None:
    """Return the YYYY-(MM-12) ISO month if it exists in `months`. Used
    by section_c (Big Mac cohort) and section_f (calibration). Mirrors
    mom_yoy._yoy_anchor — kept local so this module has no cross-import
    on a 4-line helper."""
    if not latest or len(latest) != 7 or latest[4] != "-":
        return None
    try:
        y, m = (int(x) for x in latest.split("-"))
    except ValueError:
        return None
    target = f"{y - 1:04d}-{m:02d}"
    return target if target in months else None


def section_d(pkg: ReportPackage, prior_slots: dict | None = None) -> tuple[str, str, list[str]]:
    slot_ids = ["section_d_summary", "top_combo_movers"]
    payload = {
        "section_id": "D",
        "topic": "Top 2-way combination movers — MoM and YoY",
        "latest_month": pkg.combinations.latest_month,
        "prior_month": pkg.combinations.prior_month,
        "yoy_anchor_month": pkg.combinations.yoy_anchor_month,
        "min_volume_filter": pkg.combinations.min_volume,
        "pairs_evaluated": pkg.combinations.pairs_evaluated,
        "top_gainers_mom": [asdict(m) for m in pkg.combinations.top_gainers],
        "top_losers_mom": [asdict(m) for m in pkg.combinations.top_losers],
        "top_gainers_yoy": [asdict(m) for m in pkg.combinations.top_gainers_yoy],
        "top_losers_yoy": [asdict(m) for m in pkg.combinations.top_losers_yoy],
        "paf_events_in_window": _paf_events_view(pkg),
        # Explicit instruction tells the writer how to use both views:
        # the MoM list is volatility, the YoY list is the trend filter.
        "instruction": (
            "Contrast the MoM and YoY mover lists. A combo that appears in "
            "both with the same sign is a real TREND — call it out. A combo "
            "that's a big MoM mover but flat / opposite-sign YoY is "
            "single-month NOISE — demote it explicitly. A combo that only "
            "shows up YoY (steady multi-month drift) is a slow-burn move "
            "the analyst would miss if we only looked at MoM. If YoY data "
            "is unavailable (yoy_anchor_month is null), say so and stay "
            "MoM-only."
        ),
        "slots_to_populate": slot_ids,
    }
    return (_BASE_SYSTEM,
            _format_user_prompt(payload, slot_ids),
            slot_ids)


def section_e(pkg: ReportPackage, prior_slots: dict | None = None) -> tuple[str, str, list[str]]:
    slot_ids = ["section_e_summary"]
    payload = {
        "section_id": "E",
        "topic": "Did the TRM/XPM expected NRR catch the observed movers?",
        "latest_month": pkg.facts.latest_month,
        # Post-registry refactor: model_catch surfaces verdict counts via
        # `summaries` (dict keyed by model name from `models.MODELS`).
        # Legacy `trm_summary` / `xpm_summary` shortcuts are derived here
        # so the prompt payload keeps its old key names for now — LLM
        # prompt shape isn't touched by the analyst-blank refactor.
        "trm_summary": pkg.model_catch.summaries.get("TRM", {}),
        "xpm_summary": pkg.model_catch.summaries.get("XPM", {}),
        "model_summaries": pkg.model_catch.summaries,
        "rows": [asdict(r) for r in pkg.model_catch.rows],
        "paf_events_in_window": _paf_events_view(pkg),
        "slots_to_populate": slot_ids,
    }
    return (_BASE_SYSTEM,
            _format_user_prompt(payload, slot_ids),
            slot_ids)


def section_f(pkg: ReportPackage, prior_slots: dict | None = None) -> tuple[str, str, list[str]]:
    slot_ids = ["section_f_summary", "calibration"]
    # Pull the YoY anchor row out of calibration_trend (which is already
    # 12+ months). Pre-extracted so the writer doesn't have to scan a
    # long array — same idea as section_c.
    cal_months = [c.campaign_month for c in pkg.model.calibration_trend]
    yoy_month = _yoy_anchor_month(pkg.model.latest_month, cal_months)
    trm_latest = next((c for c in pkg.model.calibration_trend
                       if c.campaign_month == pkg.model.latest_month and c.model == "TRM"), None)
    trm_yoy = next((c for c in pkg.model.calibration_trend
                    if c.campaign_month == yoy_month and c.model == "TRM"), None) if yoy_month else None
    xpm_latest = next((c for c in pkg.model.calibration_trend
                       if c.campaign_month == pkg.model.latest_month and c.model == "XPM"), None)
    xpm_yoy = next((c for c in pkg.model.calibration_trend
                    if c.campaign_month == yoy_month and c.model == "XPM"), None) if yoy_month else None
    payload = {
        "section_id": "F",
        "topic": "TRM vs XPM model choice — calibration and rank order, MoM AND YoY",
        "latest_month": pkg.model.latest_month,
        "headline_rank_order": [asdict(s) for s in pkg.model.headline],
        "calibration_trend": [asdict(c) for c in pkg.model.calibration_trend],
        # Pre-extracted A/E rows for the YoY comparison the writer should make.
        "calibration_yoy_anchor_month": yoy_month,
        "trm_ae_latest": asdict(trm_latest) if trm_latest else None,
        "trm_ae_yoy":    asdict(trm_yoy)    if trm_yoy    else None,
        "xpm_ae_latest": asdict(xpm_latest) if xpm_latest else None,
        "xpm_ae_yoy":    asdict(xpm_yoy)    if xpm_yoy    else None,
        "paf_events_in_window": _paf_events_view(pkg),
        "instruction": (
            "When `trm_ae_yoy` is populated, call out the TRM A/E shift "
            "between then and now: 'TRM A/E 0.85 now vs 0.83 a year "
            "ago — gap is widening' or '0.85 vs 0.85 — stable, not "
            "drifting'. Same for XPM if `xpm_ae_yoy` is populated. If "
            "either YoY anchor is null (model not available 12 months "
            "back), say so and stay MoM-only for that model. This is "
            "the lens the analyst actually uses to decide whether a "
            "model rebuild is overdue."
        ),
        "slots_to_populate": slot_ids,
        "note_for_llm": (
            "Comment on whether TRM A/E drifts away from 1.0 over time. "
            "Explicitly note the XPM availability gap (months where "
            "available=false). Compare XPM A/E to TRM A/E only in months "
            "where both are available."
        ),
    }
    return (_BASE_SYSTEM,
            _format_user_prompt(payload, slot_ids),
            slot_ids)


# ============================================================================
# Section dispatch table. Note Section B is expanded into 1 summary + N per-dim
# builders at runtime so the iteration order is stable but the dim count
# comes from the live ReportPackage.
# ============================================================================

def get_section_builders(pkg: ReportPackage) -> list[tuple[str, Callable]]:
    """Build the (section_id, builder) list for one report instance.

    Per-dim builders for Section B are generated on the fly so adding/removing
    a slice dim in config.yaml doesn't require touching this module.

    Dispatch order matters: per-dim B-{dim} builders run BEFORE B-summary so
    the summary call can see each dim's headline + materiality call via
    `prior_slots` and synthesize across dims rather than re-deriving the
    ranking from raw mix shifts.
    """
    builders: list[tuple[str, Callable]] = [("A", section_a)]
    for dim in pkg.slice_trends.by_dim.keys():
        builders.append((f"B-{dim}", make_section_b_dim(dim)))
    builders.extend([
        ("B-summary", section_b_summary),
        ("C", section_c),
        ("D", section_d),
        ("E", section_e),
        ("F", section_f),
    ])
    return builders
