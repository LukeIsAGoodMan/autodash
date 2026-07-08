"""Tests for the deterministic Stage-1 AI report pipeline.

Marts are constructed in-memory so the tests do not depend on parquet on
disk. Each unit confines itself to one stage (snapshot_builder, mom_yoy,
mix, big_mac, model_catch, model_compare) and asserts the boundary
contract, not implementation detail.
"""
from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

from src.ai_agent import (
    big_mac,
    combinations,
    mix_analysis,
    model_catch,
    model_compare,
    mom_yoy,
    slice_trends,
    snapshot_builder,
)
from src.ai_agent.facts import MaturityInfo
from src.ai_agent.report.renderer import render_html


# ============================================================================
# Fixtures
# ============================================================================


def _rollup_df() -> pl.DataFrame:
    """Three months × two products × two vs_bands × rm_flag {0,1} × tm {0,1}.
    Tier and Prospect_type are seeded so the Big Mac filter (Prospecting +
    rm_flag=0 + tm=0 + tier in {1,21}) matches some rows. NRR drifts up
    over months so MoM/YoY direction tests are predictable.

    Prospect_type uses the REAL mart's two-value vocabulary
    ('Prospecting' / 'Retargeting'). The 4 retargeting-subtype flag
    columns (prdecline/pqabandon/prclosure/prchargeoff) are present
    with deterministic round-robin values for Retargeting rows so
    Stage 3 matcher tests can verify dim-join correctness without
    randomness."""
    rows = []
    retarget_flag_cycle = [
        ("prdecline_flag",   {"prdecline_flag": 1, "pqabandon_flag": 0,
                              "prclosure_flag": 0, "prchargeoff_flag": 0}),
        ("pqabandon_flag",   {"prdecline_flag": 0, "pqabandon_flag": 1,
                              "prclosure_flag": 0, "prchargeoff_flag": 0}),
        ("prclosure_flag",   {"prdecline_flag": 0, "pqabandon_flag": 0,
                              "prclosure_flag": 1, "prchargeoff_flag": 0}),
        ("prchargeoff_flag", {"prdecline_flag": 0, "pqabandon_flag": 0,
                              "prclosure_flag": 0, "prchargeoff_flag": 1}),
    ]
    cycle_i = 0
    for cm in ["2025-06", "2026-05", "2026-06"]:
        for af in ["$75/$99", "$0/$0"]:
            for vb in ["550-600", "601-639"]:
                for rm in [0, 1]:
                    for tm in [0, 1]:
                        for prospect in ["Prospecting", "Retargeting"]:
                            for tier in [1, 5, 21, 30]:
                                vol = {"$75/$99": 5_000, "$0/$0": 2_500}[af]
                                base = ({"$75/$99": 0.010, "$0/$0": 0.007}[af]
                                        + {"2025-06": 0, "2026-05": 0.0005, "2026-06": 0.001}[cm])
                                resp = int(vol * base)
                                # Calibrate expected slightly off actual so model_catch
                                # produces a mix of verdicts.
                                exp_factor = 1.02 if tier <= 5 else 0.95
                                # Retargeting rows: rotate through subtype flags
                                # so each flag column has matching rows. Prospecting
                                # rows: all subtype flags zero (no retargeting).
                                if prospect == "Retargeting":
                                    _, flags = retarget_flag_cycle[cycle_i % 4]
                                    cycle_i += 1
                                else:
                                    flags = {"prdecline_flag": 0, "pqabandon_flag": 0,
                                             "prclosure_flag": 0, "prchargeoff_flag": 0}
                                rows.append({
                                    "campaign_month": cm,
                                    "annual_fee": af,
                                    "vs_band": vb,
                                    "scorecard": 12,
                                    "Prospect_type": prospect,
                                    "rm_flag": rm,
                                    "trm10_tier": tier,
                                    "times_mailed_12mo_cnt": tm,
                                    "volume": float(vol),
                                    "responders": float(resp),
                                    "Boards": float(int(resp * 0.85)),
                                    "expected_responses": float(resp * exp_factor),
                                    "expected_responses_xpm": float(resp * 0.98),
                                    **flags,
                                })
    return pl.DataFrame(rows)


def _maturity_full() -> dict[str, MaturityInfo]:
    return {
        "2025-06": MaturityInfo("2025-06", "full", True),
        "2026-05": MaturityInfo("2026-05", "full", True),
        "2026-06": MaturityInfo("2026-06", "partial", False),
    }


def _cfg() -> dict:
    return {
        "dashboard": {"small_cell_threshold": 100, "title": "Rate Response Dashboard"},
        "mart": {"maturity_threshold_months": 3},
        "paths": {"logs_dir": "./data/logs"},
        "ai_agent": {
            "chart_lookback_months": 15,
            "big_mac": {
                "Prospect_type": "Prospecting",
                "rm_flag": 0,
                "times_mailed_12mo_cnt": 0,
                "trm10_tier_in": [1, 21],
                "drill_dim": "vs_band",
            },
            "slice_dims": ["annual_fee", "vs_band", "rm_flag"],
            "combinations": {
                "dim_pairs": [
                    ["annual_fee", "vs_band"],
                    ["annual_fee", "Prospect_type"],
                ],
                "min_combo_volume": 1000,   # low to fit small fixture
                "top_k": 5,
            },
        },
    }


# ============================================================================
# snapshot_builder
# ============================================================================


def test_snapshot_picks_latest_and_populates_trends():
    facts = snapshot_builder.build(_rollup_df(), _maturity_full(), _cfg())
    assert facts.latest_month == "2026-06"
    assert facts.months_in_scope == ["2025-06", "2026-05", "2026-06"]
    assert len(facts.overall_trend) == 3
    # 3 months × 2 products = 6 product_trend rows
    assert len(facts.product_trend) == 6


def test_snapshot_segment_trend_covers_all_months():
    facts = snapshot_builder.build(_rollup_df(), _maturity_full(), _cfg())
    # The cfg specifies 3 slice dims; all must appear in segment_trend.
    assert set(facts.segment_trend.keys()) == {"annual_fee", "vs_band", "rm_flag"}
    # vs_band has 2 values × 3 months = 6 rows
    vs_band_rows = facts.segment_trend["vs_band"]
    months = {r.campaign_month for r in vs_band_rows}
    assert months == {"2025-06", "2026-05", "2026-06"}


def test_snapshot_big_mac_cohort_populated():
    facts = snapshot_builder.build(_rollup_df(), _maturity_full(), _cfg())
    # Fixture has Prospecting + rm_flag=0 + tm=0 + tier {1, 21} rows.
    assert not _is_empty_trend(facts.big_mac_trend)
    assert facts.big_mac_drill_dim == "vs_band"
    bm_months = {r.campaign_month for r in facts.big_mac_trend}
    assert bm_months == {"2025-06", "2026-05", "2026-06"}


def test_snapshot_empty_mart_returns_empty_facts():
    empty = pl.DataFrame()
    facts = snapshot_builder.build(empty, {}, _cfg())
    assert facts.latest_month == ""
    assert facts.months_in_scope == []
    assert facts.overall_trend == []
    assert facts.segment_trend == {}


def test_big_mac_filter_expr_handles_in_keys():
    expr = snapshot_builder.big_mac_filter_expr({
        "Prospect_type": "Prospecting",
        "trm10_tier_in": [1, 21],
        "drill_dim": "vs_band",   # must be ignored, not turned into a filter
    })
    assert expr is not None
    # Apply to a tiny frame and check it filters as expected.
    df = pl.DataFrame({
        "Prospect_type": ["Prospecting", "Prospecting", "Closed Remarket"],
        "trm10_tier": [1, 5, 1],
        "campaign_month": ["x", "x", "x"],
    })
    out = df.filter(expr)
    # Only the first row (Prospecting + tier 1) survives.
    assert out.height == 1


# ============================================================================
# mom_yoy
# ============================================================================


def test_mom_yoy_finds_correct_anchors_and_signs():
    facts = snapshot_builder.build(_rollup_df(), _maturity_full(), _cfg())
    mm = mom_yoy.compute(facts)
    assert mm.latest_month == "2026-06"
    assert len(mm.overall_mom) == 4
    nrr_mom = next(m for m in mm.overall_mom if m.metric == "nrr")
    assert nrr_mom.prior_month == "2026-05"
    # Direction must be up (base NRR drifts +0.0005 per month for both products);
    # exact magnitude depends on product-mix weighting + integer rounding in the
    # fixture, so we assert sign and a wide-tolerance range.
    assert nrr_mom.direction == "up"
    assert 2.0 < nrr_mom.delta_bps < 15.0


def test_mom_yoy_biggest_movers_sorted_and_non_null():
    facts = snapshot_builder.build(_rollup_df(), _maturity_full(), _cfg())
    mm = mom_yoy.compute(facts, top_k=10)
    if not mm.biggest_movers:
        pytest.skip("fixture too small to surface movers")
    deltas = [abs(m.delta_bps or 0) for m in mm.biggest_movers]
    assert deltas == sorted(deltas, reverse=True)
    # All entries should have non-null current and prior NRR.
    assert all(m.current_value is not None and m.prior_value is not None
               for m in mm.biggest_movers)


# ============================================================================
# mix_analysis
# ============================================================================


def test_mix_analysis_shares_sum_to_one_per_dim_per_month():
    facts = snapshot_builder.build(_rollup_df(), _maturity_full(), _cfg())
    mix = mix_analysis.compute(facts)
    for dim, shifts in mix.by_dim.items():
        # Latest-month shares should sum to ≈ 1.0.
        latest_share_total = sum(s.current_share or 0.0 for s in shifts)
        assert latest_share_total == pytest.approx(1.0, abs=1e-6), (
            f"{dim} latest shares sum to {latest_share_total}, expected ~1.0"
        )


def test_mix_analysis_top_shifts_ranked_by_magnitude():
    facts = snapshot_builder.build(_rollup_df(), _maturity_full(), _cfg())
    mix = mix_analysis.compute(facts, top_k=5)
    if not mix.top_shifts:
        pytest.skip("fixture has uniform mix")
    deltas = [abs(s.delta_share_pp or 0) for s in mix.top_shifts]
    assert deltas == sorted(deltas, reverse=True)


# ============================================================================
# big_mac
# ============================================================================


def test_big_mac_drilldown_picks_drop_and_gain():
    facts = snapshot_builder.build(_rollup_df(), _maturity_full(), _cfg())
    bm = big_mac.compute(facts, _cfg()["ai_agent"]["big_mac"])
    assert bm.cohort_empty is False
    assert bm.drill_dim == "vs_band"
    # In our fixture NRR is monotone-up across months, so biggest_drop may
    # be None while biggest_gain should be non-None.
    if bm.biggest_drop is not None:
        assert (bm.biggest_drop.delta_bps or 0) <= 0
    if bm.biggest_gain is not None:
        assert (bm.biggest_gain.delta_bps or 0) >= 0


def test_big_mac_empty_when_filter_unsatisfied():
    df = _rollup_df().filter(pl.col("Prospect_type") != "Prospecting")
    facts = snapshot_builder.build(df, _maturity_full(), _cfg())
    bm = big_mac.compute(facts, _cfg()["ai_agent"]["big_mac"])
    assert bm.cohort_empty is True


# ============================================================================
# combinations
# ============================================================================


def test_combinations_returns_gainers_and_losers_with_volume_filter():
    combos = combinations.compute(_rollup_df(), _cfg())
    assert combos.latest_month == "2026-06"
    assert combos.prior_month == "2026-05"
    assert combos.min_volume == 1000
    # NRR drifts up across months → expect at least one gainer or all flat.
    # Losers may be empty in this fixture; only the structure is asserted.
    for m in combos.top_gainers + combos.top_losers:
        # Volume floor must have been respected on the current month.
        assert m.current_volume >= 1000
        # Direction matches sign of delta_bps.
        if m.delta_bps > 1:
            assert m.direction == "up"
        elif m.delta_bps < -1:
            assert m.direction == "down"


def test_combinations_computes_yoy_when_anchor_exists():
    """Fixture months are 2025-06, 2026-05, 2026-06 → YoY anchor for
    2026-06 is 2025-06 (present). YoY top movers must populate, mirror
    the MoM list's shape, and use the YoY anchor as the prior reference."""
    combos = combinations.compute(_rollup_df(), _cfg())
    assert combos.yoy_anchor_month == "2025-06"
    # YoY produced at least one mover in either direction
    yoy_movers = combos.top_gainers_yoy + combos.top_losers_yoy
    assert yoy_movers, "fixture has 12-month gap; YoY movers must be non-empty"
    # Each YoY mover's current_month is latest and prior_month is the anchor.
    for m in yoy_movers:
        assert m.current_month == "2026-06"
        assert m.prior_month == "2025-06"
        # Direction matches signed delta
        if m.delta_bps > 1:
            assert m.direction == "up"
        elif m.delta_bps < -1:
            assert m.direction == "down"


def test_combinations_yoy_absent_when_no_anchor():
    """When the mart has < 12 months of history, yoy_anchor_month is None
    and YoY mover lists stay empty — the template's YoY block won't render."""
    # Drop the 2025-06 row so only 2026-05 and 2026-06 survive.
    df = _rollup_df().filter(pl.col("campaign_month") != "2025-06")
    combos = combinations.compute(df, _cfg())
    assert combos.yoy_anchor_month is None
    assert combos.top_gainers_yoy == []
    assert combos.top_losers_yoy == []
    # MoM still works
    assert combos.prior_month == "2026-05"


def test_top_combo_movers_yoy_chart_returns_none_when_no_anchor():
    """Chart helper returns None when YoY anchor is unset; orchestrator's
    dict filter then drops the key so the template's `chart(...)` call
    falls through to the placeholder."""
    from src.ai_agent.report import chart_builder
    from src.ai_agent.facts import TopCombinationAnalysis
    combos = TopCombinationAnalysis(
        latest_month="2026-06", prior_month="2026-05",
        min_volume=1000, pairs_evaluated=["foo"],
        # MoM populated, YoY anchor missing
        yoy_anchor_month=None,
    )
    assert chart_builder.top_combo_movers_yoy_chart(combos) is None


def test_section_a_payload_carries_yoy_data_and_instruction():
    """Section A must pass overall_yoy AND tell the writer to cite the
    YoY delta alongside MoM. The 2026-06-17 manager review caught the
    writer ignoring YoY everywhere except Section D because only D had
    an instruction; A had the data but no nudge."""
    from src.ai_agent.llm.prompts import section_a
    pkg = _pkg_for_llm_tests()
    _, user, _ = section_a(pkg)
    assert "overall_yoy" in user
    # instruction must name the both-frames expectation
    assert "MoM and YoY" in user or "MoM AND YoY" in user
    # Format example anchors the model's headline structure
    assert "consistent trend" in user.lower() or "single-month spike" in user.lower()


def test_section_b_summary_payload_carries_product_yoy():
    """B-summary now passes product_mom + product_yoy so the writer can
    contrast the annual_fee mix story year-over-year."""
    from src.ai_agent.llm.prompts import section_b_summary
    pkg = _pkg_for_llm_tests()
    _, user, _ = section_b_summary(pkg)
    assert "product_yoy" in user
    assert "product_mom" in user


def test_section_c_payload_carries_big_mac_yoy_anchor():
    """C must surface the Big Mac cohort YoY anchor row (or null when
    cohort_trend < 12 months) + instruction."""
    from src.ai_agent.llm.prompts import section_c
    pkg = _pkg_for_llm_tests()
    _, user, _ = section_c(pkg)
    assert "cohort_yoy_anchor_month" in user
    assert "cohort_yoy_anchor_row" in user
    # Instruction names the both-frames expectation
    assert "MoM-and-YoY framing" in user or "MoM AND YoY" in user


def test_section_f_payload_carries_calibration_yoy_anchors():
    """F must pre-extract TRM/XPM A/E latest + YoY anchor rows so the
    writer can call out the calibration drift over a year."""
    from src.ai_agent.llm.prompts import section_f
    pkg = _pkg_for_llm_tests()
    _, user, _ = section_f(pkg)
    assert "trm_ae_latest" in user
    assert "trm_ae_yoy" in user
    assert "xpm_ae_latest" in user
    assert "xpm_ae_yoy" in user
    assert "calibration_yoy_anchor_month" in user


def test_yoy_anchor_helper_returns_correct_month():
    """The internal _yoy_anchor_month helper must compute YYYY-(MM-12)
    correctly and only return when the target is actually in the
    months list."""
    from src.ai_agent.llm.prompts import _yoy_anchor_month
    assert _yoy_anchor_month("2026-05", ["2025-05", "2026-04", "2026-05"]) == "2025-05"
    assert _yoy_anchor_month("2026-01", ["2025-01", "2026-01"]) == "2025-01"
    # Not in months → None
    assert _yoy_anchor_month("2026-05", ["2025-06", "2026-05"]) is None
    # Malformed input → None
    assert _yoy_anchor_month(None, ["2025-05"]) is None
    assert _yoy_anchor_month("badmonth", ["2025-05"]) is None


def test_section_d_prompt_payload_includes_both_mom_and_yoy():
    """Writer must receive BOTH MoM and YoY mover lists in its facts
    payload, plus an instruction string telling it how to contrast them."""
    from src.ai_agent.llm.prompts import section_d
    pkg = _pkg_for_llm_tests()
    _, user, slot_ids = section_d(pkg)
    assert "top_gainers_mom" in user
    assert "top_losers_mom" in user
    assert "top_gainers_yoy" in user
    assert "top_losers_yoy" in user
    assert "yoy_anchor_month" in user
    # Instruction names the contrast play
    assert "MoM" in user and "YoY" in user
    assert "single-month" in user.lower() or "noise" in user.lower()


def test_base_system_prompts_writer_to_use_mom_and_yoy():
    """_BASE_SYSTEM rule 6b must direct the writer to think in both
    frames whenever both are in the payload, and to demote MoM-only
    spikes that don't confirm in YoY."""
    from src.ai_agent.llm.prompts import _BASE_SYSTEM
    assert "MoM AND YoY" in _BASE_SYSTEM or "MoM and YoY" in _BASE_SYSTEM
    assert "single-month" in _BASE_SYSTEM.lower()
    # Trend vs noise framing is the key insight
    for kw in ["trend", "noise"]:
        assert kw in _BASE_SYSTEM.lower(), f"_BASE_SYSTEM missing {kw!r}"


def test_combinations_empty_when_single_month():
    df = _rollup_df().filter(pl.col("campaign_month") == "2026-06")
    combos = combinations.compute(df, _cfg())
    assert combos.prior_month is None
    assert combos.top_gainers == []
    assert combos.top_losers == []


# ============================================================================
# model_catch
# ============================================================================


def test_model_catch_summary_buckets_each_row():
    """After the MODELS-registry refactor, model_catch surfaces per-model
    verdicts via `summaries` (dict keyed by model name) and per-row
    `verdicts`. Each registered model gets a full verdict-count bucket."""
    from src.ai_agent.models import MODELS
    facts = snapshot_builder.build(_rollup_df(), _maturity_full(), _cfg())
    mm = mom_yoy.compute(facts)
    mc = model_catch.compute(facts, mm)
    if not mc.rows:
        pytest.skip("no material movers in fixture")
    # Every registered model has a summary bucket that sums to row count.
    for m in MODELS:
        assert m.name in mc.summaries, f"summaries missing {m.name}"
        assert sum(mc.summaries[m.name].values()) == len(mc.rows)
    valid_verdicts = {"match", "partial", "miss", "n/a"}
    for r in mc.rows:
        for m in MODELS:
            assert m.name in r.verdicts
            assert r.verdicts[m.name] in valid_verdicts


# ============================================================================
# model_compare
# ============================================================================


def _decile_port_df() -> pl.DataFrame:
    rows = []
    for cm in ["2026-05", "2026-06"]:
        for d in range(1, 21):
            vol = 50_000.0
            rr = 0.025 * (1.0 - (d - 1) / 19) ** 1.3 + 0.003
            resp = vol * rr
            rows.append({
                "campaign_month": cm, "decile": d,
                "volume": vol, "responders": resp, "Boards": resp * 0.85,
            })
    return pl.DataFrame(rows)


def test_model_compare_trm_available_xpm_unavailable():
    facts = snapshot_builder.build(_rollup_df(), _maturity_full(), _cfg())
    comp = model_compare.compute(_rollup_df(), _decile_port_df(), facts)
    trm = next(s for s in comp.headline if s.model == "TRM")
    xpm = next(s for s in comp.headline if s.model == "XPM")
    assert trm.available is True
    assert trm.ks is not None and trm.ks > 0
    assert xpm.available is False


def test_calibration_trend_respects_has_xpm():
    facts = snapshot_builder.build(_rollup_df(), _maturity_full(), _cfg())
    comp = model_compare.compute(_rollup_df(), _decile_port_df(), facts)
    xpm_latest = next(
        c for c in comp.calibration_trend
        if c.campaign_month == "2026-06" and c.model == "XPM"
    )
    assert xpm_latest.available is False


# ============================================================================
# renderer end-to-end
# ============================================================================


def test_models_registry_well_formed():
    """The MODELS registry is the single source of truth — sanity-check
    it has at least the production TRM + XPM, each with the fields the
    rest of the code reads (color, KPIRow field names, mart cols)."""
    from src.ai_agent.models import MODELS, get_model, model_names
    names = model_names()
    assert "TRM" in names and "XPM" in names, names
    for m in MODELS:
        # Names must be uppercase ASCII so they're safe as dict keys + CSS.
        assert m.name == m.name.upper() and m.name.isascii(), m.name
        # Chart color must look like a hex string.
        assert m.chart_color.startswith("#") and len(m.chart_color) == 7
        # KPIRow field names follow the lowercase convention.
        assert m.expected_rr_field.startswith("expected_rr_")
        assert m.ae_field.startswith("ae_")
    # Lookup helper round-trips.
    assert get_model("TRM").name == "TRM"
    assert get_model("DOES_NOT_EXIST") is None


def test_sections_registry_files_resolve():
    """Every Section in the registry points at a real template file."""
    from pathlib import Path
    from src.ai_agent.report.sections import SECTIONS
    base = (Path(__file__).resolve().parent.parent
            / "src" / "ai_agent" / "report" / "templates")
    for sec in SECTIONS:
        path = base / sec.template
        assert path.exists(), f"sections.{sec.id} → missing {path}"


def test_analyst_blank_renderer_emits_form_fields_per_slot():
    """analyst-blank: every commentary slot must render as an HTML form
    block with a single Observation textarea. The output must be wrapped
    in a `<form id="analyst-form">` so all textareas share one scope,
    and the footer must announce 'Analyst Edition'."""
    from src.ai_agent.facts import ReportPackage
    facts = snapshot_builder.build(_rollup_df(), _maturity_full(), _cfg())
    mm = mom_yoy.compute(facts)
    mix = mix_analysis.compute(facts)
    slice_bundle = slice_trends.compute(facts, lookback_months=15)
    bm = big_mac.compute(facts, {"Prospect_type": "Prospecting", "rm_flag": 0,
                                  "times_mailed_12mo_cnt": 0,
                                  "trm10_tier_in": [1, 21], "drill_dim": "vs_band"})
    combos = combinations.compute(_rollup_df(), _cfg())
    mc = model_catch.compute(facts, mm)
    model = model_compare.compute(_rollup_df(), _decile_port_df(), facts)
    pkg = ReportPackage(
        facts=facts, mom_yoy=mm, mix=mix, slice_trends=slice_bundle,
        big_mac=bm, combinations=combos, model_catch=mc, model=model,
        config_snapshot={"git_sha": "test1234abcd", "git_dirty": False,
                          "llm_model": "gpt-4o", "audit_enabled": False,
                          "global_audit_enabled": False,
                          "report_title": "Rate Response Dashboard"},
    )
    from src.ai_agent.report.renderer import render_html
    html = render_html(pkg)

    # Single <form> wrapper around all inputs
    assert html.count('<form id="analyst-form"') == 1
    assert html.count('</form>') == 1

    # Each section_summary slot becomes a single Observation textarea
    for sid in ("section_a_summary", "section_b_summary",
                "section_c_summary", "section_d_summary",
                "section_e_summary", "section_f_summary"):
        assert f'data-slot="{sid}"' in html, f"{sid} not rendered as form"
        assert f'name="{sid}-observation"' in html, \
            f"{sid} missing single observation textarea"

    # Chart commentary slots ALSO get one Observation textarea
    assert 'data-slot="overall_combo"' in html
    assert 'name="overall_combo-observation"' in html
    assert 'data-slot="calibration"' in html

    # The old prescriptive sub-fields must NOT render anymore
    for suffix in ("-headline", "-body", "-movers", "-noise", "-paf", "-possible"):
        assert f'name="section_a_summary{suffix}"' not in html, \
            f"unexpected sub-field {suffix!r} survived simplification"

    # Watermark + footer flag the edition
    assert "Analyst Edition" in html
    assert "llm=<code>off</code>" in html


@pytest.mark.skip(reason=(
    "analyst-blank branch: template renders <textarea>/<input> form fields "
    "in place of LLM commentary chips. This test exercises the LLM-commentary "
    "rendering path which doesn't exist on this branch. See branch agent / "
    "tag llm-stable-v1 for the original rendering test."
))
def test_renderer_produces_html_with_all_sections():
    """All 7 lettered sections must render even if some are placeholders."""
    from src.ai_agent.facts import ReportPackage
    facts = snapshot_builder.build(_rollup_df(), _maturity_full(), _cfg())
    mm = mom_yoy.compute(facts)
    mx = mix_analysis.compute(facts)
    st = slice_trends.compute(facts, lookback_months=15)
    bm = big_mac.compute(facts, _cfg()["ai_agent"]["big_mac"])
    combos = combinations.compute(_rollup_df(), _cfg())
    mc = model_catch.compute(facts, mm)
    comp = model_compare.compute(_rollup_df(), _decile_port_df(), facts)
    pkg = ReportPackage(
        facts=facts, mom_yoy=mm, mix=mx, slice_trends=st,
        big_mac=bm, combinations=combos, model_catch=mc, model=comp,
        config_snapshot={"report_title": "Test Title"},
        charts={},
    )
    html = render_html(pkg)
    for letter in "ABCDEF":
        assert f"<h2>{letter}." in html, f"section {letter} missing"
    assert "AI-generated draft" in html
    # Missing charts must surface as placeholders, never as broken <img>.
    assert "chart unavailable" in html
    # Commentary placeholders must be reserved under every chart for Stage 2.
    assert "commentary-label" in html


# ============================================================================
# LLM fallback paths — every failure mode must produce per-slot reasons
# rather than silently dropping the section.
# ============================================================================


def _pkg_for_llm_tests():
    """Build a complete ReportPackage so the section builders have inputs."""
    from src.ai_agent.facts import ReportPackage
    facts = snapshot_builder.build(_rollup_df(), _maturity_full(), _cfg())
    mm = mom_yoy.compute(facts)
    mx = mix_analysis.compute(facts)
    st = slice_trends.compute(facts, lookback_months=15)
    bm = big_mac.compute(facts, _cfg()["ai_agent"]["big_mac"])
    combos = combinations.compute(_rollup_df(), _cfg())
    mc = model_catch.compute(facts, mm)
    comp = model_compare.compute(_rollup_df(), _decile_port_df(), facts)
    return ReportPackage(
        facts=facts, mom_yoy=mm, mix=mx, slice_trends=st,
        big_mac=bm, combinations=combos, model_catch=mc, model=comp,
        config_snapshot={}, charts={},
    )


def test_populate_all_fallback_fills_every_expected_slot():
    """When the LLM client can't even be built, every expected slot gets a
    fallback whose body names the reason."""
    from src.ai_agent.llm.writer import populate_all_fallback
    from src.ai_agent.llm.prompts import get_section_builders
    pkg = _pkg_for_llm_tests()
    reason = "Environment variable OPENAI_API_KEY is not set."

    commentary = populate_all_fallback(pkg, reason)

    # Every slot listed by every builder must be present.
    expected = set()
    for _, builder in get_section_builders(pkg):
        _, _, slot_ids = builder(pkg)
        expected.update(slot_ids)
    assert expected.issubset(commentary.keys()), \
        f"missing fallbacks for: {expected - commentary.keys()}"
    # Each slot must surface the reason in headline AND body.
    for sid, slot in commentary.items():
        assert "unavailable" in slot.headline.lower()
        assert reason in slot.body, f"{sid} body missing reason"
        # Noise chip surfaces the failure at a glance.
        assert any("LLM unavailable" in n for n in slot.noise_flags)


def test_write_commentary_per_section_failure_keeps_others():
    """One LLM call raising must produce fallbacks ONLY for that section's
    expected slots — other sections still render real commentary."""
    from src.ai_agent.llm.writer import write_commentary
    from src.ai_agent.llm.schemas import CommentarySlot, SectionCommentary
    from src.ai_agent.llm.client import LLMError
    pkg = _pkg_for_llm_tests()

    class FlakyClient:
        """Raises only on Section D (so D slots get fallbacks); other sections
        return a stub response with the expected slot_id populated."""
        def generate_structured(self, *, system, user, schema):
            # Detect Section D by a marker we know lives in its user prompt.
            if '"section_id": "D"' in user:
                raise LLMError("simulated transient API error on Section D")
            # For any other section, return a minimal valid SectionCommentary
            # that populates ONE slot id we can find in the user prompt.
            import re
            ids = re.findall(r'"slots_to_populate": \[(.+?)\]', user, re.DOTALL)
            slot_ids = re.findall(r'"([\w_]+)"', ids[0]) if ids else []
            return SectionCommentary(
                section_id="x",
                slots=[CommentarySlot(
                    slot_id=sid,
                    headline=f"stub headline for {sid}",
                    body="stub body " * 5,
                ) for sid in slot_ids],
            )

    commentary = write_commentary(pkg, FlakyClient())

    # Section D slots should all be fallbacks naming the simulated error.
    d_slot_ids = ["section_d_summary", "top_combo_movers"]
    for sid in d_slot_ids:
        assert sid in commentary, f"section D slot {sid} missing"
        assert "unavailable" in commentary[sid].headline.lower()
        assert "simulated transient API error" in commentary[sid].body
    # Other sections should render stub commentary, NOT fallbacks.
    assert "stub headline" in commentary["section_a_summary"].headline


def test_write_commentary_empty_response_triggers_fallback():
    """Model returning zero slots for a section must produce fallbacks for
    every expected slot in that section — no silent gap."""
    from src.ai_agent.llm.writer import write_commentary
    from src.ai_agent.llm.schemas import SectionCommentary
    pkg = _pkg_for_llm_tests()

    class EmptyClient:
        def generate_structured(self, *, system, user, schema):
            return SectionCommentary(section_id="x", slots=[], caveats=[])

    commentary = write_commentary(pkg, EmptyClient())
    # Pick any expected slot — should now be a fallback.
    assert "overall_combo" in commentary
    assert "empty slots list" in commentary["overall_combo"].body


def test_write_commentary_partial_response_fills_missing_slots():
    """Model returning some expected slots but omitting others gets fallbacks
    for the omitted ones."""
    from src.ai_agent.llm.writer import write_commentary
    from src.ai_agent.llm.schemas import CommentarySlot, SectionCommentary
    pkg = _pkg_for_llm_tests()

    class PartialClient:
        """Always returns exactly one slot — whatever the section expects
        first, leaving any second/third expected slot uncovered."""
        def generate_structured(self, *, system, user, schema):
            import re
            ids = re.findall(r'"slots_to_populate": \[(.+?)\]', user, re.DOTALL)
            first_id = re.findall(r'"([\w_]+)"', ids[0])[0] if ids else "missing"
            return SectionCommentary(
                section_id="x",
                slots=[CommentarySlot(
                    slot_id=first_id, headline=f"real headline for {first_id}",
                    body="real body " * 5,
                )],
            )

    commentary = write_commentary(pkg, PartialClient())
    # Section A expects 2 slots; the second should be a fallback.
    # First slot in section_a is section_a_summary, second is overall_combo.
    assert "real headline" in commentary["section_a_summary"].headline
    assert "omitted this slot" in commentary["overall_combo"].body


def test_orchestrator_target_month_clamps_latest_and_maturity(monkeypatch, tmp_path):
    """When the caller pins target_month, ReportFacts.latest_month must
    equal that month — even if newer data exists in the mart — and the
    maturity dict must not contain months past the cutoff."""
    cfg = _cfg()
    cfg["paths"] = {"mart_dir": str(tmp_path),
                    "decile_port_mart_dir": str(tmp_path),
                    "decile_sc_mart_dir": str(tmp_path)}
    cfg["ai_agent"]["llm"] = {"enabled": False, "provider": "stub"}

    from src.ai_agent import orchestrator
    monkeypatch.setattr(orchestrator, "read_mart", lambda _p: _rollup_df())
    monkeypatch.setattr(orchestrator, "read_decile_port_mart",
                        lambda _p: _decile_port_df())
    monkeypatch.setattr(orchestrator, "read_decile_sc_mart", lambda _p: None)
    monkeypatch.setattr(orchestrator.snapshot_builder, "load_maturity",
                        lambda _c: _maturity_full())

    # _rollup_df has 2025-06, 2026-05, 2026-06. Pin latest to 2026-05.
    pkg = orchestrator.build_report_package(cfg, target_month="2026-05")
    assert pkg.facts.latest_month == "2026-05"
    assert "2026-06" not in pkg.facts.months_in_scope
    assert "2026-06" not in pkg.facts.maturity
    # 2026-05 maturity (full per the fixture) must propagate.
    assert pkg.facts.maturity["2026-05"].status == "full"


def test_orchestrator_target_month_none_falls_back_to_latest(monkeypatch, tmp_path):
    """target_month=None must preserve the original 'pick max(months)'
    behavior so existing callers (CLI scripts, default Generate button
    before month-picker) continue to work."""
    cfg = _cfg()
    cfg["paths"] = {"mart_dir": str(tmp_path),
                    "decile_port_mart_dir": str(tmp_path),
                    "decile_sc_mart_dir": str(tmp_path)}
    cfg["ai_agent"]["llm"] = {"enabled": False, "provider": "stub"}
    from src.ai_agent import orchestrator
    monkeypatch.setattr(orchestrator, "read_mart", lambda _p: _rollup_df())
    monkeypatch.setattr(orchestrator, "read_decile_port_mart",
                        lambda _p: _decile_port_df())
    monkeypatch.setattr(orchestrator, "read_decile_sc_mart", lambda _p: None)
    monkeypatch.setattr(orchestrator.snapshot_builder, "load_maturity",
                        lambda _c: _maturity_full())

    pkg = orchestrator.build_report_package(cfg)
    assert pkg.facts.latest_month == "2026-06"  # max of the fixture


def test_dashboard_layout_exposes_month_picker():
    """The AI Report tab layout must include the month dropdown + maturity
    chip span so the new callbacks have outputs to bind to."""
    from dashboard.tab_ai_report import tab_ai_report
    from dash import dcc
    tab = tab_ai_report()
    found = {"dropdown": False, "maturity_span": False, "loading": False}

    def walk(el):
        if isinstance(el, dcc.Dropdown) and getattr(el, "id", None) == "ai-month-select":
            found["dropdown"] = True
        if getattr(el, "id", None) == "ai-month-maturity":
            found["maturity_span"] = True
        if isinstance(el, dcc.Loading):
            found["loading"] = True
        children = getattr(el, "children", None)
        if children is None:
            return
        items = children if isinstance(children, list) else [children]
        for c in items:
            walk(c)

    walk(tab)
    assert found["dropdown"], "month dropdown missing from AI Report layout"
    assert found["maturity_span"], "maturity chip span missing from layout"
    assert found["loading"], "dcc.Loading wrapper still present"


def test_maturity_chip_renders_partial_warning():
    """Selecting a partial month must produce a red-styled chip with
    explicit 'still maturing' wording so the user can't miss the warning."""
    from dashboard.callbacks_ai import _maturity_chip
    chip = _maturity_chip("partial", False)
    # Walk the html.Span to find its text
    text = chip.children if isinstance(chip.children, str) else ""
    assert "partial" in text and "still maturing" in text
    assert chip.style.get("color") == "#9e2a2a", "partial chip must be red-toned"


def test_maturity_chip_renders_full_status():
    """Full-maturity month gets a green chip; XPM availability shown inline."""
    from dashboard.callbacks_ai import _maturity_chip
    chip = _maturity_chip("full", True)
    text = chip.children if isinstance(chip.children, str) else ""
    assert "full" in text and "XPM on" in text
    assert chip.style.get("color") == "#137333"


def test_dispatch_order_b_summary_runs_last_in_b_group():
    """Sprint B: per-dim builders must run BEFORE B-summary so the summary
    call can see their outputs via prior_slots."""
    from src.ai_agent.llm.prompts import get_section_builders
    pkg = _pkg_for_llm_tests()
    ids = [sid for sid, _ in get_section_builders(pkg)]
    # B-summary must appear after EVERY B-{dim}.
    b_dims = [s for s in ids if s.startswith("B-") and s != "B-summary"]
    assert ids.index("B-summary") > max(ids.index(s) for s in b_dims), \
        f"B-summary did not move past per-dim builders: order={ids}"
    # A must still be first; F must still be last.
    assert ids[0] == "A" and ids[-1] == "F"


def test_section_b_summary_payload_includes_per_dim_findings():
    """B-summary builder must read prior_slots and expose per_dim_findings
    in its prompt payload — that's the entire point of the reorder."""
    from src.ai_agent.llm.prompts import section_b_summary
    from src.ai_agent.llm.schemas import CommentarySlot
    pkg = _pkg_for_llm_tests()
    # Seed prior_slots with one per-dim finding the writer would have
    # produced before B-summary's call.
    prior = {
        "slice_annual_fee": CommentarySlot(
            slot_id="slice_annual_fee",
            headline="$95/$95 is the material annual_fee mover (+4.5 pp).",
            body="x" * 50,
            material_movers=["$95/$95 share +4.5 pp"],
            noise_flags=[],
        ),
    }
    _system, user, slot_ids = section_b_summary(pkg, prior)
    assert "per_dim_findings" in user
    assert "annual_fee" in user
    assert "$95/$95" in user, "per-dim headline did not propagate into prompt"
    assert slot_ids == ["section_b_summary"]


def test_section_b_summary_payload_empty_when_no_prior_slots():
    """If called WITHOUT prior_slots (e.g. fallback path), B-summary must
    still build a valid prompt with per_dim_findings empty."""
    from src.ai_agent.llm.prompts import section_b_summary
    pkg = _pkg_for_llm_tests()
    _, user, _ = section_b_summary(pkg, None)
    assert "per_dim_findings" in user      # field present
    assert '"per_dim_findings": {}' in user or '"per_dim_findings": {' in user


# ----- Audit pass -----


def test_auditor_returns_findings_keyed_by_section_letter():
    """The auditor must collapse per-builder ids ('B-summary', 'B-annual_fee'...)
    into top-level letter keys so the template can show one banner per
    visible section."""
    from src.ai_agent.llm.auditor import audit_commentary, AuditIssue, AuditReport
    from src.ai_agent.llm.schemas import CommentarySlot
    pkg = _pkg_for_llm_tests()
    # Build minimal commentary so the auditor has something to review.
    commentary = {}
    from src.ai_agent.llm.prompts import get_section_builders
    for sid, builder in get_section_builders(pkg):
        _, _, slot_ids = builder(pkg, commentary)
        for sid_ in slot_ids:
            commentary.setdefault(sid_, CommentarySlot(
                slot_id=sid_, headline="real headline here for review",
                body="real body content for review " * 4,
            ))

    class FakeAuditClient:
        """Returns one 'error' issue for every section so we can verify
        the keying and pass-through logic."""
        def generate_structured(self, *, system, user, schema):
            # Parse out which section by spotting section_id in the original
            # user prompt (it's there because audit_user includes the full
            # original prompt as 'ORIGINAL FACTS').
            import re
            m = re.search(r'"section_id": "([A-Z\-_a-z]+)"', user)
            sec = m.group(1) if m else "X"
            return AuditReport(
                section_id=sec,
                issues=[AuditIssue(
                    severity="error",
                    issue=f"fake unit bug in {sec}: claims +300 bps for share delta",
                    affected_slot="section_b_summary",
                    suggestion="rewrite as +3.0 pp",
                )],
            )

    findings = audit_commentary(pkg, commentary, FakeAuditClient())
    # Keys must be top-level section letters, not sub-builder ids.
    assert "A" in findings and "C" in findings and "F" in findings
    assert "B-summary" not in findings, "audit findings must collapse to letters"
    assert "B" in findings
    # B should accumulate findings from every B-* sub-builder.
    assert len(findings["B"]) >= 2, "B must aggregate findings from sub-builders"
    # Each finding is an AuditIssue with the expected shape.
    a_issue = findings["A"][0]
    assert a_issue.severity == "error"
    assert "+300 bps" in a_issue.issue


def test_auditor_skips_fallback_slots():
    """Don't waste LLM spend auditing slots that are themselves fallback
    notices — the fallback IS the audit verdict for that slot."""
    from src.ai_agent.llm.auditor import audit_commentary
    from src.ai_agent.llm.writer import _fallback_slot
    pkg = _pkg_for_llm_tests()
    # Every slot is a fallback.
    commentary = {}
    from src.ai_agent.llm.prompts import get_section_builders
    for sid, builder in get_section_builders(pkg):
        _, _, slot_ids = builder(pkg, commentary)
        for sid_ in slot_ids:
            commentary[sid_] = _fallback_slot(sid_, "api key missing")

    called: list[str] = []

    class TrackingClient:
        def generate_structured(self, *, system, user, schema):
            called.append(user[:80])
            raise AssertionError("auditor should NOT have called the LLM")

    findings = audit_commentary(pkg, commentary, TrackingClient())
    assert findings == {}, "no findings expected when nothing reviewable"
    assert called == [], "audit must skip fallback-only sections"


def test_auditor_failure_records_info_issue():
    """When the audit call itself fails, the report still renders — and
    we surface the audit failure as an info-severity note rather than
    silently dropping it."""
    from src.ai_agent.llm.auditor import audit_commentary
    from src.ai_agent.llm.client import LLMError
    from src.ai_agent.llm.schemas import CommentarySlot
    pkg = _pkg_for_llm_tests()
    commentary = {}
    from src.ai_agent.llm.prompts import get_section_builders
    for sid, builder in get_section_builders(pkg):
        _, _, slot_ids = builder(pkg, commentary)
        for sid_ in slot_ids:
            commentary.setdefault(sid_, CommentarySlot(
                slot_id=sid_, headline="headline placeholder for review",
                body="body placeholder for review " * 4,
            ))

    class AlwaysFailClient:
        def generate_structured(self, *, system, user, schema):
            raise LLMError("simulated audit-pass network failure")

    findings = audit_commentary(pkg, commentary, AlwaysFailClient())
    # Every section letter that had reviewable content gets exactly one info
    # banner per failed sub-builder call — never errors out the report.
    assert findings, "expected info-severity audit-unavailable notes"
    for letter, issues in findings.items():
        for iss in issues:
            assert iss.severity == "info"
            assert "could not complete" in iss.issue or "crashed" in iss.issue


def test_audit_global_compresses_payload_and_returns_issues():
    """Tier-2 auditor must (a) skip slot bodies (just headlines + chips
    go into payload), (b) include per-section findings, and (c) return
    AuditIssue objects ready for rendering."""
    from src.ai_agent.llm.auditor import audit_global, AuditIssue, GlobalAuditReport
    from src.ai_agent.llm.schemas import CommentarySlot
    pkg = _pkg_for_llm_tests()
    # Two slots: one normal, one a fallback that should be excluded.
    commentary = {
        "section_a_summary": CommentarySlot(
            slot_id="section_a_summary",
            headline="Latest NRR closed at 1.37%, +25 bps MoM.",
            body="LONG_BODY_SENTINEL " * 20,        # ~400 chars, under 1200 max
            material_movers=["NRR +25 bps"],
        ),
        "calibration": CommentarySlot(
            slot_id="calibration",
            headline="Commentary unavailable — api key missing",
            body="fallback body content placeholder for the test",
        ),
    }
    section_findings = {
        "A": [AuditIssue(severity="warning",
                         issue="material movers list could be richer",
                         affected_slot="section_a_summary")],
    }

    captured_user_prompts: list[str] = []

    class FakeGlobalClient:
        def generate_structured(self, *, system, user, schema):
            captured_user_prompts.append(user)
            # Verify the payload shape we expect.
            assert "headline_facts" in user
            assert "section_outputs" in user
            assert "section_local_audit_findings" in user
            # Body content must NOT have been shipped — we compressed.
            assert "LONG_BODY_SENTINEL" not in user
            # Fallback slot must be excluded.
            assert "Commentary unavailable" not in user
            return GlobalAuditReport(issues=[
                AuditIssue(severity="error",
                           issue="A says NRR +25 bps but D's top combo movers do not corroborate",
                           affected_slot="section_a_summary, top_combo_movers",
                           suggestion="cross-check the MoM anchor"),
                AuditIssue(severity="warning",
                           issue="narrative gap: A and F describe different stories",
                           affected_slot="",
                           suggestion=""),
            ])

    issues = audit_global(pkg, commentary, section_findings, FakeGlobalClient())
    assert len(captured_user_prompts) == 1, "global audit must make exactly one call"
    assert len(issues) == 2
    assert issues[0].severity == "error"
    assert "NRR +25 bps" in issues[0].issue


def test_audit_global_caps_at_six_findings():
    """Defensive cap so a runaway model can't bury the analyst in noise."""
    from src.ai_agent.llm.auditor import audit_global, AuditIssue, GlobalAuditReport
    from src.ai_agent.llm.schemas import CommentarySlot
    pkg = _pkg_for_llm_tests()
    commentary = {"section_a_summary": CommentarySlot(
        slot_id="section_a_summary",
        headline="Headline real for review by global auditor.",
        body="Body content here for the auditor to review safely.",
    )}

    class ChattyClient:
        def generate_structured(self, *, system, user, schema):
            return GlobalAuditReport(issues=[
                AuditIssue(severity="info",
                           issue=f"finding number {i} from a chatty model that ignores the cap",
                           affected_slot="", suggestion="")
                for i in range(12)
            ])

    issues = audit_global(pkg, commentary, {}, ChattyClient())
    assert len(issues) == 6, f"expected cap=6, got {len(issues)}"


def test_audit_global_handles_failure_with_info_issue():
    """When the global call itself fails, return a single info issue so the
    report still renders WITHOUT silently dropping the audit signal."""
    from src.ai_agent.llm.auditor import audit_global
    from src.ai_agent.llm.client import LLMError
    from src.ai_agent.llm.schemas import CommentarySlot
    pkg = _pkg_for_llm_tests()
    commentary = {"section_a_summary": CommentarySlot(
        slot_id="section_a_summary",
        headline="Headline real for review by global auditor.",
        body="Body content here for the auditor to review safely.",
    )}

    class FailClient:
        def generate_structured(self, *, system, user, schema):
            raise LLMError("simulated global audit network failure")

    issues = audit_global(pkg, commentary, {}, FailClient())
    assert len(issues) == 1 and issues[0].severity == "info"
    assert "could not complete" in issues[0].issue


def test_audit_global_skips_when_no_real_commentary():
    """If every slot is itself a fallback, there's nothing for the global
    auditor to reason about — return empty list, no LLM call."""
    from src.ai_agent.llm.auditor import audit_global
    from src.ai_agent.llm.writer import _fallback_slot
    pkg = _pkg_for_llm_tests()
    commentary = {sid: _fallback_slot(sid, "api missing")
                  for sid in ["section_a_summary", "overall_combo"]}

    called: list[bool] = []
    class TrackingClient:
        def generate_structured(self, **_):
            called.append(True)
            raise AssertionError("global audit should NOT call when nothing reviewable")

    issues = audit_global(pkg, commentary, {}, TrackingClient())
    assert issues == [] and called == []


def test_orchestrator_skips_audit_when_disabled(monkeypatch, tmp_path):
    """ai_agent.llm.audit_enabled: false must skip the audit step entirely
    — verified by checking that audit_findings stays empty even when LLM
    is otherwise enabled and would produce commentary."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    cfg = _cfg()
    cfg["ai_agent"]["llm"] = {
        "provider": "openai", "model": "gpt-4o",
        "api_key_env": "OPENAI_API_KEY", "timeout_seconds": 30,
        "enabled": True, "audit_enabled": False,    # opt-out
    }
    cfg["paths"] = {"mart_dir": str(tmp_path),
                    "decile_port_mart_dir": str(tmp_path),
                    "decile_sc_mart_dir": str(tmp_path)}
    from src.ai_agent import orchestrator
    monkeypatch.setattr(orchestrator, "read_mart", lambda _p: _rollup_df())
    monkeypatch.setattr(orchestrator, "read_decile_port_mart",
                        lambda _p: _decile_port_df())
    monkeypatch.setattr(orchestrator, "read_decile_sc_mart", lambda _p: None)
    monkeypatch.setattr(orchestrator.snapshot_builder, "load_maturity",
                        lambda _c: _maturity_full())

    pkg = orchestrator.build_report_package(cfg)
    # Commentary populated via fallback path (no API key); audit skipped.
    assert pkg.commentary, "fallback commentary should still be populated"
    assert pkg.audit_findings == {}, "audit must be skipped when disabled"


def test_orchestrator_with_missing_api_key_does_not_raise(monkeypatch, tmp_path):
    """When ai_agent.llm.enabled=true but the API key env var is unset and
    provider=openai, the orchestrator must NOT raise — it must populate
    fallback commentary for every slot so the report still renders."""
    # Force-build a config that requests openai without the key set.
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("AI_REPORT_LLM_PROVIDER", raising=False)

    cfg = _cfg()
    cfg["ai_agent"]["llm"] = {
        "provider": "openai",
        "model": "gpt-4o",
        "api_key_env": "OPENAI_API_KEY",
        "timeout_seconds": 30,
        "enabled": True,
    }

    # Mock the mart readers since orchestrator pulls from disk paths.
    from src.ai_agent import orchestrator
    monkeypatch.setattr(orchestrator, "read_mart", lambda _p: _rollup_df())
    monkeypatch.setattr(orchestrator, "read_decile_port_mart",
                        lambda _p: _decile_port_df())
    monkeypatch.setattr(orchestrator, "read_decile_sc_mart", lambda _p: None)
    monkeypatch.setattr(orchestrator.snapshot_builder, "load_maturity",
                        lambda _c: _maturity_full())
    cfg["paths"] = {"mart_dir": str(tmp_path), "decile_port_mart_dir": str(tmp_path),
                    "decile_sc_mart_dir": str(tmp_path)}

    pkg = orchestrator.build_report_package(cfg)

    # No exception → graceful. Every slot must have fallback content.
    assert pkg.commentary, "commentary dict should be populated with fallbacks"
    sample = next(iter(pkg.commentary.values()))
    assert "OPENAI_API_KEY" in sample.body, \
        "fallback should name the missing env var"


# ============================================================================
# Stage 3a: PAF PDF extraction (reader + extractor + cache)
# ============================================================================


_PAF_FIXTURE_DIR = Path(__file__).parent / "fixtures" / "paf_real_samples"


def _paf_pdf(month: str) -> Path:
    """Return the real PAF PDF for a given YYYY-MM, or skip the test if
    the fixture set isn't present (CI without the fixtures should not
    fail — only Mac dev with the gitignored samples has them)."""
    mm = month.split("-")[1]
    yy = month[2:4]
    fname = f"{mm}'{yy} DM P&L Forecast Official.pdf"
    path = _PAF_FIXTURE_DIR / fname
    if not path.exists():
        pytest.skip(f"PAF fixture missing: {fname}")
    return path


def test_paf_month_from_filename_parses_real_samples():
    """The 4 real samples must all parse to the correct YYYY-MM."""
    from src.ai_agent.paf.reader import month_from_filename
    cases = {
        "03'26 DM P&L Forecast Official.pdf": "2026-03",
        "04'26 DM P&L Forecast Official.pdf": "2026-04",
        "05'26 DM P&L Forecast Official.pdf": "2026-05",
        "07'25 DM P&L Forecast Official.pdf": "2025-07",
    }
    for fname, expected in cases.items():
        assert month_from_filename(fname) == expected, \
            f"{fname} → expected {expected}"


def test_paf_month_from_filename_rejects_unknown_format():
    """A filename without the leading mm'yy must return None — we never
    want to silently misroute a PAF to the wrong campaign month."""
    from src.ai_agent.paf.reader import month_from_filename
    assert month_from_filename("random.pdf") is None
    assert month_from_filename("2026-03 sign-off.pdf") is None
    assert month_from_filename("") is None


def test_paf_reader_extracts_narrative_from_real_pdf():
    """Confirm pypdf surfaces the narrative bullets the extractor relies
    on (segment table data may render messily, but the prose sections
    must be intact)."""
    from src.ai_agent.paf.reader import read_pdf_text
    text = read_pdf_text(_paf_pdf("2026-03"))
    assert len(text) > 10_000, "PDF text suspiciously short"
    # Anchors known to be in the March 2026 narrative.
    assert "Continuing segments" in text
    assert "New segments" in text
    # External factor — USPS postal credit line.
    assert "USPS" in text and "postal credit" in text.lower() \
        or "USPS Growth Incentive" in text


def test_paf_reader_missing_file_returns_empty_string():
    """Reader must NOT raise on missing PDF — downstream extractor sees
    empty text and returns empty event list."""
    from src.ai_agent.paf.reader import read_pdf_text
    assert read_pdf_text("/does/not/exist.pdf") == ""


def test_paf_extractor_short_circuits_on_empty_text():
    """No PDF text → no LLM call → empty list."""
    from src.ai_agent.paf.extractor import extract_events

    called: list = []
    class TrackClient:
        def generate_structured(self, **_):
            called.append(True)
            raise AssertionError("extractor should NOT call LLM on empty text")

    out = extract_events("", "2026-03", TrackClient())
    assert out == [] and called == []


def test_paf_extractor_rejects_invalid_month():
    """A malformed month must short-circuit before the LLM call so we
    can't ever cache events under a bogus key."""
    from src.ai_agent.paf.extractor import extract_events
    class TrackClient:
        def generate_structured(self, **_):
            raise AssertionError("should not be called")
    assert extract_events("some text", "March 2026", TrackClient()) == []
    assert extract_events("some text", "2026-3", TrackClient()) == []


def test_paf_segment_scope_round_trip_and_strict_mode():
    """SegmentScope is the per-segment AND of DimFilter list. Verify it
    round-trips through JSON and is convertible to OpenAI strict-mode
    schema without raising (the same dict→strict failure we just fixed
    must not creep back in)."""
    from src.ai_agent.paf.schemas import (
        DimFilter, PAFEvent, PAFExtractionResult, SegmentScope,
    )
    from openai.lib._pydantic import to_strict_json_schema

    ev = PAFEvent(
        event_id="PAF-2026-03-multi-seg-test",
        event_type="creative_test",
        description="Marketing creative tests in VS3 550-639 AMEX $75/$99, 601-730 VISA $95/$95.",
        affected_segments=["VS3 550-639 AMEX $75/$99", "601-730 VISA $95/$95"],
        affected_scopes=[
            SegmentScope(
                label="VS3 550-639 AMEX $75/$99",
                dim_filters=[
                    DimFilter(dim_name="vs_band", values=["550-600", "601-639"]),
                    DimFilter(dim_name="annual_fee", values=["$75/$99"]),
                ],
            ),
            SegmentScope(
                label="601-730 VISA $95/$95",
                dim_filters=[
                    DimFilter(dim_name="vs_band",
                              values=["601-639", "640-700", "701-730"]),
                    DimFilter(dim_name="annual_fee", values=["$95/$95"]),
                ],
            ),
        ],
        effective_month="2026-03",
    )
    # Round-trip JSON.
    parsed = PAFEvent.model_validate_json(ev.model_dump_json())
    assert len(parsed.affected_scopes) == 2
    assert parsed.affected_scopes[0].label == "VS3 550-639 AMEX $75/$99"
    assert parsed.affected_scopes[1].dim_filters[1].values == ["$95/$95"]

    # OpenAI strict-mode conversion must NOT raise.
    strict = to_strict_json_schema(PAFExtractionResult)
    defs = strict["$defs"]
    assert "SegmentScope" in defs and "DimFilter" in defs
    # PAFEvent.affected_scopes must be an array of SegmentScope refs.
    pe = defs["PAFEvent"]["properties"]["affected_scopes"]
    assert pe["type"] == "array"
    assert pe["items"]["$ref"] == "#/$defs/SegmentScope"


def test_paf_extractor_normalizes_event_ids():
    """When the model produces a malformed event_id, the extractor must
    rewrite it to the standard PAF-{YYYY-MM}-{slug} format AND dedupe
    collisions — otherwise downstream citation chips break."""
    from src.ai_agent.paf.extractor import extract_events
    from src.ai_agent.paf.schemas import PAFEvent, PAFExtractionResult

    class BadIdClient:
        def generate_structured(self, *, system, user, schema):
            return PAFExtractionResult(
                month="2026-03",
                events=[
                    PAFEvent(
                        event_id="malformed",           # missing prefix
                        event_type="test",
                        description="20-point prescreen risk expansion in Experian Prospecting 550-639.",
                        effective_month="2026-03",
                    ),
                    PAFEvent(
                        event_id="also-bad",            # also missing prefix
                        event_type="test",
                        description="Test XPM07 model in remail campaigns.",
                        effective_month="2026-03",
                    ),
                    # Same description → would normally dedupe to same fallback id
                    PAFEvent(
                        event_id="also-bad",
                        event_type="test",
                        description="20-point prescreen risk expansion in Experian Prospecting 550-639.",
                        effective_month="2026-03",
                    ),
                ],
            )

    events = extract_events("some pdf text", "2026-03", BadIdClient())
    assert len(events) == 3
    for ev in events:
        assert ev.event_id.startswith("PAF-2026-03-"), \
            f"event_id not normalized: {ev.event_id}"
        assert ev.effective_month == "2026-03"
    ids = [ev.event_id for ev in events]
    assert len(set(ids)) == 3, f"duplicate event_ids: {ids}"


def test_paf_cache_hit_skips_llm_call(tmp_path):
    """Second call with same PDF + same hash must NOT invoke the LLM —
    that's the whole point of the cache."""
    from src.ai_agent.paf.cache import load_or_extract
    from src.ai_agent.paf.schemas import PAFExtractionResult, PAFEvent

    call_count = {"n": 0}
    class CountingClient:
        def generate_structured(self, *, system, user, schema):
            call_count["n"] += 1
            return PAFExtractionResult(
                month="2026-03",
                events=[PAFEvent(
                    event_id="PAF-2026-03-test",
                    event_type="test",
                    description="Test event from cache miss.",
                    effective_month="2026-03",
                )],
            )

    pdf = _paf_pdf("2026-03")
    events1 = load_or_extract(pdf, "2026-03", CountingClient(), cache_dir=tmp_path)
    assert len(events1) == 1
    assert call_count["n"] == 1, "first call must extract"

    events2 = load_or_extract(pdf, "2026-03", CountingClient(), cache_dir=tmp_path)
    assert events2[0].event_id == events1[0].event_id
    assert call_count["n"] == 1, "second call must hit cache, NOT re-extract"


def test_paf_cache_invalidates_on_pdf_change(tmp_path, monkeypatch):
    """Different content hash → cache miss → re-extract. Required for
    when an analyst edits and re-uploads a PAF mid-month. Now that
    empty extracts are NOT cached, we mock the extractor to return
    non-empty events so the cache actually gets written."""
    from src.ai_agent.paf import cache as cache_mod
    from src.ai_agent.paf.schemas import PAFExtractionResult, PAFEvent

    a = tmp_path / "fake_a.pdf"; a.write_bytes(b"%PDF-1.4 fake-A " + b"x" * 2000)
    b = tmp_path / "fake_b.pdf"; b.write_bytes(b"%PDF-1.4 fake-B " + b"y" * 2000)

    # Skip the real pypdf read (fake bytes don't parse). Just feed text.
    monkeypatch.setattr(cache_mod, "read_pdf_text",
                        lambda p: f"narrative text from {p.name}")

    class NonEmptyClient:
        def generate_structured(self, *, system, user, schema):
            return PAFExtractionResult(month="2026-03", events=[PAFEvent(
                event_id="PAF-2026-03-stub", event_type="test",
                description="placeholder for the cache invalidation test",
                effective_month="2026-03",
            )])

    cache_dir = tmp_path / "cache"
    out_a = cache_mod.load_or_extract(a, "2026-03", NonEmptyClient(), cache_dir=cache_dir)
    out_b = cache_mod.load_or_extract(b, "2026-03", NonEmptyClient(), cache_dir=cache_dir)
    json_files = list(cache_dir.glob("*.json"))
    assert len(json_files) == 2, (
        f"expected 2 cache files (one per content hash), got {len(json_files)}"
    )
    assert len(out_a) == 1 and len(out_b) == 1


# ============================================================================
# Stage 3b: PAF ↔ mart matcher
# ============================================================================


def _make_event(event_id="PAF-2026-03-test", scopes=None):
    """Small helper for assembling PAFEvents in matcher tests."""
    from src.ai_agent.paf.schemas import PAFEvent
    return PAFEvent(
        event_id=event_id,
        event_type="test",
        description="placeholder description for matcher unit test",
        affected_segments=[],
        affected_scopes=scopes or [],
        effective_month="2026-03",
    )


def _make_scope(label="seg", **dim_values):
    """SegmentScope with named (dim, [values...]) kwargs."""
    from src.ai_agent.paf.schemas import DimFilter, SegmentScope
    return SegmentScope(
        label=label,
        dim_filters=[DimFilter(dim_name=k, values=v if isinstance(v, list) else [v])
                     for k, v in dim_values.items()],
    )


# ----- range parsing -----


def test_paf_parse_range_handles_every_pattern():
    from src.ai_agent.paf.matcher import parse_range, _UPPER_INF
    cases = {
        "550-600":   (550, 600),
        "550–600":   (550, 600),       # en-dash (real PAFs use this)
        "550—600":   (550, 600),       # em-dash
        "731+":      (731, _UPPER_INF),
        "<=600":     (0, 600),
        ">=550":     (550, _UPPER_INF),
        "601":       (601, 601),
        "  640-700  ": (640, 700),     # whitespace tolerant
    }
    for s, expected in cases.items():
        assert parse_range(s) == expected, f"{s!r}"
    # Rejections — fall through to string equality at the matcher layer
    for bad in ["VS3", "TM0-1", "", "abc", None, "550-"]:
        assert parse_range(bad) is None, f"should reject {bad!r}"


# ----- range overlap (the heart of vs_band matching) -----


def test_paf_ranges_overlap_covers_realistic_pdf_cases():
    from src.ai_agent.paf.matcher import ranges_overlap
    # PAF '660-730' from real PDFs overlaps both mart buckets that touch it.
    assert ranges_overlap("660-730", "640-700"), "660-700 is common"
    assert ranges_overlap("660-730", "701-730"), "exact match on the upper half"
    # But NOT the bucket below — '640-700' starts at 640, '660-730' at 660.
    # 640-659 is NOT in '660-730' so '640-659' alone shouldn't overlap... wait
    # mart bucket is 640-700 which INCLUDES 660-700 → they DO overlap.
    # The matcher's job is "any shared point", not "PAF is subset of mart".
    assert ranges_overlap("640-659", "640-700"), "shared 640-659"
    assert not ranges_overlap("640-659", "701-730"), "disjoint above"
    assert not ranges_overlap("530-549", "550-600"), "adjacent but disjoint"
    # Open-ended
    assert ranges_overlap("731+", "731-830"), "731+ covers 731-830"
    assert ranges_overlap("731+", "640-700") is False, "above the open lo"
    assert ranges_overlap("<=600", "550-600"), "<=600 includes 550-600"
    # Fallback to string equality when either side can't parse
    assert ranges_overlap("TM0-1", "TM0-1"), "fallback when both unparseable"
    assert not ranges_overlap("TM0-1", "TM2-3")


# ----- dim_filter_matches -----


def test_report_cache_key_stable_across_file_mtime_touch(tmp_path, monkeypatch):
    """Editor save (mtime changes, content same) MUST NOT invalidate
    cache. Was the worst UX bug — every cosmetic re-save → 20-min rerun."""
    from src.ai_agent.report import cache as cmod
    cfg = {"ai_agent": {"llm": {"enabled": True}}}
    target = "2026-03"

    k1 = cmod.compute_cache_key(cfg, target, mart_dir=tmp_path,
                                 paf_cache_dir=tmp_path)
    # Touch every source file mtime (no content change)
    src_root = Path(cmod.__file__).resolve().parent.parent
    import time, os
    time.sleep(1.1)
    for p in src_root.rglob("*.py"):
        os.utime(p, None)  # update mtime to "now"
    k2 = cmod.compute_cache_key(cfg, target, mart_dir=tmp_path,
                                 paf_cache_dir=tmp_path)
    assert k1 == k2, (
        f"mtime touch must NOT invalidate cache. k1={k1} k2={k2}"
    )


def test_report_cache_key_changes_when_content_changes(tmp_path):
    """Sanity: changing actual file content SHOULD invalidate. Verifies
    content-hash is not entirely inert."""
    from src.ai_agent.report import cache as cmod
    cfg = {"ai_agent": {"llm": {"enabled": True}}}
    k1 = cmod.compute_cache_key(cfg, "2026-03", mart_dir=tmp_path,
                                 paf_cache_dir=tmp_path)
    # Append a real byte change to one of the hashed source files.
    src_root = Path(cmod.__file__).resolve().parent.parent
    target_file = src_root / "llm" / "prompts.py"
    original = target_file.read_bytes()
    try:
        target_file.write_bytes(original + b"\n# cache-bust-test\n")
        k2 = cmod.compute_cache_key(cfg, "2026-03", mart_dir=tmp_path,
                                     paf_cache_dir=tmp_path)
        assert k1 != k2, "real content change must invalidate cache"
    finally:
        target_file.write_bytes(original)


def test_audit_dedups_llm_causal_finding_when_lint_already_flagged():
    """When the deterministic PAF lint flagged 'slot X uses causal phrase
    without paf_citations', the LLM auditor MUST NOT also add an issue
    saying basically the same thing on the same slot. Was the worst
    audit-noise source (every offending slot got TWO banners)."""
    from src.ai_agent.llm.auditor import (
        audit_commentary, AuditReport, AuditIssue,
    )
    from src.ai_agent.llm.schemas import CommentarySlot
    from src.ai_agent.llm.prompts import get_section_builders

    pkg = _pkg_for_llm_tests()
    pkg.paf_events = []
    pkg.commentary = {}
    for sid, builder in get_section_builders(pkg):
        _, _, slot_ids = builder(pkg, {})
        for s in slot_ids:
            # Seed every slot with a causal phrase but no paf_citation
            pkg.commentary[s] = CommentarySlot(
                slot_id=s,
                headline=f"Slot {s}: changes due to other factors here.",
                body=("Body placeholder discussing changes due to the test. " * 4).strip(),
            )

    class DuplicatingClient:
        """LLM auditor also flags the same causal-language defect — we
        should drop those to avoid the double banner."""
        def generate_structured(self, *, system, user, schema):
            import re
            m = re.search(r'"slot_id":\s*"([^"]+)"', user)
            sid = m.group(1) if m else "section_a_summary"
            return AuditReport(
                section_id="X",
                patches=[],
                issues=[AuditIssue(
                    severity="error",
                    issue=f"Slot {sid!r} uses causal language 'due to' without paf_citations.",
                    affected_slot=sid,
                )],
            )

    findings = audit_commentary(pkg, pkg.commentary, DuplicatingClient())

    # Each section letter should have AT MOST the lint version, not also
    # the duplicate LLM-emitted issue with the same wording.
    for letter, issues in findings.items():
        for slot_id in {i.affected_slot for i in issues if i.affected_slot}:
            slot_issues = [i for i in issues if i.affected_slot == slot_id]
            causal_count = sum(
                1 for i in slot_issues
                if any(k in i.issue.lower()
                       for k in ["due to", "causal", "paf_citations"])
            )
            assert causal_count <= 1, (
                f"section {letter} slot {slot_id} got "
                f"{causal_count} duplicate causal-language findings: "
                f"{[i.issue for i in slot_issues]}"
            )


def test_paf_cache_does_not_persist_empty_extraction(tmp_path, monkeypatch):
    """Bug regression: PAF extractor returning [] should NOT write a
    cache file — empty extracts are usually transient failures (rate
    limit, parse error) and locking them in poisons every subsequent
    run for that month."""
    from src.ai_agent.paf import cache as cache_mod
    from src.ai_agent.paf.schemas import PAFExtractionResult

    pdf = tmp_path / "07'25 DM P&L Forecast Official.pdf"
    pdf.write_bytes(b"%PDF-1.4 fake")
    # Make the reader return non-empty text so extractor actually runs.
    monkeypatch.setattr(cache_mod, "read_pdf_text",
                        lambda p: "fake narrative text from PDF")
    cache_dir = tmp_path / "_cache"

    class EmptyExtractClient:
        """Mimics a rate-limited or refusing LLM: returns 0 events."""
        def generate_structured(self, *, system, user, schema):
            return PAFExtractionResult(month="2025-07", events=[])

    out = cache_mod.load_or_extract(pdf, "2025-07", EmptyExtractClient(),
                                    cache_dir=cache_dir)
    assert out == []
    cache_files = list(cache_dir.glob("*.json")) if cache_dir.exists() else []
    assert cache_files == [], (
        f"empty extract MUST NOT write cache (got {cache_files}). "
        f"Otherwise next call hits the empty cache and never re-attempts."
    )


def test_paf_cache_treats_existing_empty_cache_as_miss(tmp_path, monkeypatch):
    """If a previous run already wrote a poisoned (empty) cache file
    (under the OLD code), the NEW code must treat it as a cache miss
    and re-extract — not silently return []."""
    import json
    from src.ai_agent.paf import cache as cache_mod
    from src.ai_agent.paf.schemas import PAFExtractionResult, PAFEvent

    pdf = tmp_path / "07'25 DM P&L Forecast Official.pdf"
    pdf.write_bytes(b"%PDF-1.4 fake")
    cache_dir = tmp_path / "_cache"
    cache_dir.mkdir()

    chash = cache_mod._content_hash(pdf)
    cfile = cache_mod._cache_path(cache_dir, pdf, chash)
    cfile.write_text(json.dumps({
        "manifest": {"pdf_filename": pdf.name, "pdf_hash": chash,
                      "month": "2025-07", "event_count": 0},
        "events": [],
    }))
    assert cfile.exists()

    monkeypatch.setattr(cache_mod, "read_pdf_text",
                        lambda p: "fake narrative text from PDF")
    extracted = {"called": False}

    class GoodExtractClient:
        def generate_structured(self, *, system, user, schema):
            extracted["called"] = True
            return PAFExtractionResult(month="2025-07", events=[PAFEvent(
                event_id="PAF-2025-07-recovered", event_type="test",
                description="Recovered after empty-cache rejection.",
                effective_month="2025-07",
            )])

    out = cache_mod.load_or_extract(pdf, "2025-07", GoodExtractClient(),
                                    cache_dir=cache_dir)
    assert extracted["called"], "must re-extract, not honor the empty cache"
    assert len(out) == 1
    assert out[0].event_id == "PAF-2025-07-recovered"


def test_numeric_lint_does_not_flag_decimal_percent_match():
    """The exact false positive we kept seeing: commentary writes 1.30%,
    facts payload has nrr=0.013. These are the SAME value. Numeric
    lint must NOT flag."""
    from src.ai_agent.llm.auditor import _lint_numeric_consistency
    from src.ai_agent.llm.schemas import CommentarySlot
    slot = CommentarySlot(
        slot_id="section_a_summary",
        headline="NRR rose to 1.30% in March; board rate at 0.75%.",
        body="Body content placeholder describing 1.30% NRR and 0.75% board rate consistently.",
    )
    facts = {
        "kpi_latest_month": {"nrr": 0.013, "board_rate": 0.0075},
    }
    findings = _lint_numeric_consistency(["section_a_summary"], {slot.slot_id: slot}, facts)
    assert findings == [], (
        f"decimal-vs-percent IDENTICAL values must NOT flag. "
        f"got: {[f.issue for f in findings]}"
    )


def test_numeric_lint_does_not_flag_normal_rounding():
    """1.30% in prose for facts value 0.01298 (= 1.298%) is correct
    rounding — within the 5 bps tolerance, NOT a hallucination."""
    from src.ai_agent.llm.auditor import _lint_numeric_consistency
    from src.ai_agent.llm.schemas import CommentarySlot
    slot = CommentarySlot(
        slot_id="overall_combo",
        headline="Overall NRR landed at 1.30% in the latest month.",
        body=("Body content for the lint test with citation to 1.30% NRR for the rounding case here." * 1),
    )
    facts = {"latest": {"nrr": 0.01298}}  # rounds to 1.30%
    findings = _lint_numeric_consistency([slot.slot_id], {slot.slot_id: slot}, facts)
    assert findings == [], (
        "0.01298 rounds to 1.30% — must not flag as hallucination"
    )


def test_numeric_lint_flags_actually_hallucinated_value():
    """If commentary cites 5.00% but no facts value supports that
    even loosely, the lint SHOULD flag it as an error."""
    from src.ai_agent.llm.auditor import _lint_numeric_consistency
    from src.ai_agent.llm.schemas import CommentarySlot
    slot = CommentarySlot(
        slot_id="section_a_summary",
        headline="Headline placeholder content for hallucination test.",
        body=("NRR jumped to 5.00% this month — fictional value. " * 2).strip(),
    )
    facts = {"latest": {"nrr": 0.013, "board_rate": 0.0075}}  # nothing near 0.05 or 5.0
    findings = _lint_numeric_consistency([slot.slot_id], {slot.slot_id: slot}, facts)
    assert any("5.00%" in f.issue for f in findings), (
        f"hallucinated 5.00% must be flagged. got: {[f.issue for f in findings]}"
    )


def test_extract_facts_dict_from_user_prompt():
    """Helper must parse out the facts JSON the writer's prompt embeds
    after the 'Now produce commentary' marker."""
    from src.ai_agent.llm.auditor import _extract_facts_dict_from_user
    user = (
        "Below is one or more example slot outputs in the exact style and schema we want:\n"
        '[{"slot_id": "example"}]\n'
        "\n"
        "Now produce commentary for the following facts. Use the same style.\n"
        '{"section_id": "A", "latest_month": "2026-05", "nrr": 0.013}'
    )
    facts = _extract_facts_dict_from_user(user)
    assert facts.get("nrr") == 0.013
    assert facts.get("section_id") == "A"


def test_p1_2_possible_reason_schema_roundtrip_and_strict_mode():
    """PossibleReason + CommentarySlot.possible_reasons must serialize
    to JSON cleanly AND pass OpenAI strict-mode conversion."""
    from src.ai_agent.llm.schemas import (
        CommentarySlot, PossibleReason, SectionCommentary,
    )
    from openai.lib._pydantic import to_strict_json_schema
    slot = CommentarySlot(
        slot_id="slice_vs_band",
        headline="VS3 550-639 risk expansion plausibly lifts board_rate.",
        body=("Body content placeholder for the possible-reason test. " * 4).strip(),
        possible_reasons=[PossibleReason(
            event_id="PAF-2026-03-prescreen-risk-exp",
            predicted_direction="+",
            predicted_metric="board_rate",
            reasoning="risk expansion into subprime → +volume, +boards, and board_rate often rises since subprime accepts more readily than prime.",
            observed_alignment="matches",
        )],
    )
    parsed = CommentarySlot.model_validate_json(slot.model_dump_json())
    assert len(parsed.possible_reasons) == 1
    assert parsed.possible_reasons[0].observed_alignment == "matches"
    # Strict-mode JSON schema must NOT raise
    schema = to_strict_json_schema(SectionCommentary)
    defs = schema["$defs"]
    assert "PossibleReason" in defs


@pytest.mark.skip(reason=(
    "analyst-blank branch: template no longer renders tag-possible chips — "
    "form fields replace all LLM commentary including PossibleReason badges. "
    "See branch agent / tag llm-stable-v1 for the LLM-on rendering."
))
def test_p1_2_renderer_emits_amber_possible_chip_with_alignment_border():
    """End-to-end render must produce a tag-possible chip with the right
    alignment class so the border-color encodes matches/contradicts."""
    from src.ai_agent.facts import ReportPackage
    from src.ai_agent.llm.schemas import CommentarySlot, PossibleReason
    from src.ai_agent.paf.schemas import PAFEvent
    from src.ai_agent.report.renderer import render_html

    pkg = _pkg_for_llm_tests()
    pkg.paf_events = [PAFEvent(
        event_id="PAF-2026-03-prescreen-risk-exp", event_type="test",
        description="risk expansion into VS3 550-639 prospects",
        effective_month="2026-03",
    )]
    pkg.commentary = {
        "slice_vs_band": CommentarySlot(
            slot_id="slice_vs_band",
            headline="VS3 550-639 share grew; board_rate held up.",
            body=("Body content placeholder for the chip render test. " * 3).strip(),
            possible_reasons=[PossibleReason(
                event_id="PAF-2026-03-prescreen-risk-exp",
                predicted_direction="+",
                predicted_metric="board_rate",
                reasoning="subprime accepts more readily, lifting board_rate",
                observed_alignment="contradicts",
            )],
        ),
    }
    html = render_html(pkg)
    assert "tag-possible" in html
    assert "aln-contradicts" in html, "alignment must drive a CSS class on the chip"
    assert "PAF-2026-03-prescreen-risk-exp: +board_rate" in html, \
        "chip must show id + direction + metric inline"
    # Tooltip carries the reasoning
    assert "subprime accepts more readily" in html


def test_p1_2_deterministic_lint_flags_hallucinated_possible_reason_event_id():
    """Same hallucination rule as paf_citations — if possible_reasons
    references an event_id NOT in pkg.paf_events, it's an error."""
    from src.ai_agent.llm.auditor import _lint_paf_citations
    from src.ai_agent.llm.schemas import CommentarySlot, PossibleReason
    from src.ai_agent.paf.schemas import PAFEvent

    commentary = {
        "slice_vs_band": CommentarySlot(
            slot_id="slice_vs_band",
            headline="Headline placeholder for the inference test case.",
            body=("Body content placeholder for inference test. " * 4).strip(),
            possible_reasons=[PossibleReason(
                event_id="PAF-2026-03-MADE-UP",   # not in paf_events
                predicted_direction="+",
                predicted_metric="board_rate",
                reasoning="reasoning placeholder for the hallucination test case",
                observed_alignment="matches",
            )],
        ),
    }
    paf_events = [PAFEvent(
        event_id="PAF-2026-03-real", event_type="test",
        description="placeholder real event for the hallucination test",
        effective_month="2026-03",
    )]
    findings = _lint_paf_citations(["slice_vs_band"], commentary, paf_events)
    assert len(findings) == 1
    assert "MADE-UP" in findings[0].issue
    assert findings[0].severity == "error"


def test_p1_slot_patch_schema_strict_mode():
    """SlotPatch + AuditReport must serialize to a valid OpenAI strict-
    mode JSON schema. If this breaks, every audit call would 400."""
    from src.ai_agent.llm.auditor import SlotPatch, AuditReport
    from openai.lib._pydantic import to_strict_json_schema
    # Should not raise
    schema = to_strict_json_schema(AuditReport)
    defs = schema["$defs"]
    assert "SlotPatch" in defs, "SlotPatch must be a named def"
    assert "AuditIssue" in defs
    # Both lists must be on AuditReport's properties
    props = schema["properties"]
    assert "patches" in props and "issues" in props


def test_p1_audit_commentary_applies_patch_replaces_slot():
    """When auditor emits a SlotPatch, the slot in pkg.commentary must
    be REPLACED with the patched content before audit_commentary returns."""
    from src.ai_agent.llm.auditor import (
        audit_commentary, AuditReport, SlotPatch, AuditIssue,
    )
    from src.ai_agent.llm.schemas import CommentarySlot
    pkg = _pkg_for_llm_tests()
    pkg.paf_events = []
    # Seed every expected slot with placeholder content. We'll patch one.
    from src.ai_agent.llm.prompts import get_section_builders
    pkg.commentary = {}
    for sid, builder in get_section_builders(pkg):
        _, _, slot_ids = builder(pkg, {})
        for s in slot_ids:
            pkg.commentary[s] = CommentarySlot(
                slot_id=s,
                headline=f"Original headline for {s} placeholder text.",
                body=("Original body content for placeholder " * 4).strip(),
            )

    class PatchOnlyClient:
        """For every section, emit a patch on section_a_summary and
        section_b_summary (whichever this builder owns). Issues = []."""
        def generate_structured(self, *, system, user, schema):
            patches = []
            if "section_a_summary" in user:
                patches.append(SlotPatch(
                    slot_id="section_a_summary",
                    headline="Patched headline for section_a_summary placeholder.",
                    body=("Patched body content for placeholder " * 4).strip(),
                    material_movers=["NEW mover"],
                    noise_flags=[],
                    paf_citations=[],
                    fix_reason="Replaced placeholder with patched content for the test.",
                ))
            return AuditReport(section_id="X", issues=[], patches=patches)

    findings = audit_commentary(pkg, pkg.commentary, PatchOnlyClient())
    # Patched slot must have new content
    patched = pkg.commentary["section_a_summary"]
    assert patched.headline.startswith("Patched headline"), \
        "audit_commentary did not apply the patch in-place"
    assert patched.material_movers == ["NEW mover"]
    # Other slots untouched
    other = pkg.commentary["overall_combo"]
    assert other.headline.startswith("Original")
    # No issues recorded since patches superseded
    for letter, issues in findings.items():
        for iss in issues:
            assert "Patched" not in iss.issue, \
                "patched slot should not also appear as an issue"


def test_p1_audit_commentary_keeps_issues_for_unpatched_defects():
    """Auditor may emit BOTH patches AND issues in one report (different
    slots, different defects). Issues must surface in findings."""
    from src.ai_agent.llm.auditor import (
        audit_commentary, AuditReport, AuditIssue, SlotPatch,
    )
    from src.ai_agent.llm.schemas import CommentarySlot
    pkg = _pkg_for_llm_tests()
    pkg.paf_events = []
    pkg.commentary = {}
    from src.ai_agent.llm.prompts import get_section_builders
    for sid, builder in get_section_builders(pkg):
        _, _, slot_ids = builder(pkg, {})
        for s in slot_ids:
            pkg.commentary[s] = CommentarySlot(
                slot_id=s,
                headline=f"Original headline for {s} placeholder text.",
                body=("Original body content for placeholder " * 4).strip(),
            )

    class MixedClient:
        def generate_structured(self, *, system, user, schema):
            # Single section's audit returns 1 patch and 1 issue
            if "section_a" in user:
                return AuditReport(
                    section_id="A",
                    patches=[SlotPatch(
                        slot_id="section_a_summary",
                        headline="Patched headline section_a_summary text here.",
                        body=("Patched body for testing patch " * 4).strip(),
                        fix_reason="Mechanical fix applied to section_a_summary.",
                    )],
                    issues=[AuditIssue(
                        severity="warning",
                        issue="Citation for overall_combo is ambiguous — analyst decision needed.",
                        affected_slot="overall_combo",
                        suggestion="Consider removing the citation.",
                    )],
                )
            return AuditReport(section_id="X", issues=[], patches=[])

    findings = audit_commentary(pkg, pkg.commentary, MixedClient())
    # Patch applied
    assert pkg.commentary["section_a_summary"].headline.startswith("Patched")
    # Issue surfaced
    a_issues = findings.get("A", [])
    assert any(i.severity == "warning" and "ambiguous" in i.issue for i in a_issues)


def test_p1_audit_commentary_ignores_patch_for_unknown_slot():
    """If the auditor invents a slot_id that doesn't exist, the patch
    is dropped (logged warning) — must NEVER add a fake slot to commentary."""
    from src.ai_agent.llm.auditor import audit_commentary, AuditReport, SlotPatch
    from src.ai_agent.llm.schemas import CommentarySlot
    pkg = _pkg_for_llm_tests()
    pkg.paf_events = []
    pkg.commentary = {"section_a_summary": CommentarySlot(
        slot_id="section_a_summary",
        headline="Original headline placeholder text here.",
        body=("Original body content " * 5).strip(),
    )}

    class FakeSlotClient:
        def generate_structured(self, *, system, user, schema):
            return AuditReport(
                section_id="A",
                patches=[SlotPatch(
                    slot_id="totally_made_up_slot_id",
                    headline="Should be ignored placeholder text.",
                    body=("Ignored body content " * 4).strip(),
                    fix_reason="Targeting a slot that does not exist.",
                )],
                issues=[],
            )

    n_before = len(pkg.commentary)
    audit_commentary(pkg, pkg.commentary, FakeSlotClient())
    assert "totally_made_up_slot_id" not in pkg.commentary, \
        "fake slot must NOT be added to commentary"
    assert len(pkg.commentary) == n_before


def test_report_cache_key_stable_for_same_inputs(tmp_path):
    """Same cfg + month + mart + PAF + code → same key. This is the
    whole contract — if it ever flakes, the cache is broken."""
    from src.ai_agent.report.cache import compute_cache_key
    cfg = {
        "ai_agent": {"llm": {"provider": "openai", "model": "gpt-4o", "enabled": True},
                     "paf": {"enabled": True, "cache_dir": str(tmp_path / "paf")},
                     "big_mac": {"x": 1}, "chart_lookback_months": 15,
                     "slice_dims": ["a"], "combinations": {"top_k": 5}},
        "dashboard": {"title": "T"},
        "mart": {"maturity_threshold_months": 3},
    }
    k1 = compute_cache_key(cfg, "2026-03", mart_dir=tmp_path / "mart",
                           paf_cache_dir=tmp_path / "paf")
    k2 = compute_cache_key(cfg, "2026-03", mart_dir=tmp_path / "mart",
                           paf_cache_dir=tmp_path / "paf")
    assert k1 == k2, "key must be deterministic"
    assert len(k1) == 16


def test_report_cache_key_changes_when_target_month_changes(tmp_path):
    from src.ai_agent.report.cache import compute_cache_key
    cfg = {"ai_agent": {"llm": {"enabled": True}}}
    k1 = compute_cache_key(cfg, "2026-03", mart_dir=tmp_path, paf_cache_dir=tmp_path)
    k2 = compute_cache_key(cfg, "2026-04", mart_dir=tmp_path, paf_cache_dir=tmp_path)
    assert k1 != k2


def test_report_cache_key_changes_when_cfg_subset_changes(tmp_path):
    """Any of the cacheable cfg keys flips → key flips."""
    from src.ai_agent.report.cache import compute_cache_key
    base = {"ai_agent": {"llm": {"provider": "openai", "enabled": True}}}
    k1 = compute_cache_key(base, "2026-03", mart_dir=tmp_path, paf_cache_dir=tmp_path)
    flipped = {"ai_agent": {"llm": {"provider": "gemini", "enabled": True}}}
    k2 = compute_cache_key(flipped, "2026-03", mart_dir=tmp_path, paf_cache_dir=tmp_path)
    assert k1 != k2, "provider change should invalidate cache"


def test_report_cache_key_changes_when_mart_partition_modified(tmp_path):
    """Touching a mart partition file (SAS re-ran the month) → key flips."""
    from src.ai_agent.report.cache import compute_cache_key
    mart = tmp_path / "mart"
    partition = mart / "campaign_month=2026-03"
    partition.mkdir(parents=True)
    pq = partition / "rollup.parquet"
    pq.write_bytes(b"v1-data")
    cfg = {"ai_agent": {"llm": {"enabled": True}}}
    k1 = compute_cache_key(cfg, "2026-03", mart_dir=mart, paf_cache_dir=tmp_path)
    # Modify the partition (simulate SAS re-run with newer mtime + size)
    import time, os
    time.sleep(1.1)
    pq.write_bytes(b"v2-data-which-is-different-bytes")
    k2 = compute_cache_key(cfg, "2026-03", mart_dir=mart, paf_cache_dir=tmp_path)
    assert k1 != k2, "modified mart partition should invalidate cache"


def test_report_cache_save_and_load_roundtrip(tmp_path):
    """Write HTML to cache → look it up → get the same bytes back."""
    from src.ai_agent.report.cache import save_cached_html, try_load_cached_html
    cfg = {"ai_agent": {"report_cache": {"paths": [str(tmp_path / "primary")]}}}
    html = "<html><body><h1>cached!</h1></body></html>"
    written = save_cached_html(cfg, "abc123", html,
                               manifest={"target_month": "2026-03"})
    assert len(written) == 1
    hit = try_load_cached_html(cfg, "abc123")
    assert hit is not None
    loaded_html, loaded_path = hit
    assert loaded_html == html
    assert loaded_path == tmp_path / "primary" / "abc123.html"
    # Manifest sidecar exists too
    assert (tmp_path / "primary" / "abc123.json").exists()


def test_report_cache_load_miss_returns_none(tmp_path):
    from src.ai_agent.report.cache import try_load_cached_html
    cfg = {"ai_agent": {"report_cache": {"paths": [str(tmp_path)]}}}
    assert try_load_cached_html(cfg, "does-not-exist") is None


def test_report_cache_save_to_multiple_paths(tmp_path):
    """Primary + secondary backup writes both; load tries primary first."""
    from src.ai_agent.report.cache import save_cached_html, try_load_cached_html
    primary = tmp_path / "primary"
    secondary = tmp_path / "backup"
    cfg = {"ai_agent": {"report_cache": {"paths": [str(primary), str(secondary)]}}}
    save_cached_html(cfg, "k1", "<html>x</html>", manifest={})
    assert (primary / "k1.html").exists()
    assert (secondary / "k1.html").exists(), "secondary backup missing"

    # Delete primary; load should still hit secondary on its second try.
    (primary / "k1.html").unlink()
    hit = try_load_cached_html(cfg, "k1")
    assert hit is not None and hit[1].parent == secondary


def test_report_cache_secondary_path_failure_does_not_break_save(tmp_path):
    """When secondary path can't be written to (e.g. company share is
    offline), primary save still succeeds and load still works."""
    from src.ai_agent.report.cache import save_cached_html
    primary = tmp_path / "primary"
    bad_secondary = "/this/path/cannot/possibly/exist/and/be/writable"
    cfg = {"ai_agent": {"report_cache": {"paths": [str(primary), bad_secondary]}}}
    written = save_cached_html(cfg, "k", "<html/>", manifest={})
    # Primary wrote OK, secondary failed gracefully.
    assert primary in written


def test_paf_dim_filter_normalizes_annual_fee_whitespace():
    """The mart writes '$75 / $99' (with spaces); older PAF caches and
    some PAF wordings use '$75/$99' (no spaces). Matcher MUST treat
    these as equal — otherwise annual_fee dim silently never joins."""
    from src.ai_agent.paf.matcher import dim_filter_matches, _normalize_categorical
    from src.ai_agent.paf.schemas import DimFilter

    # Helper directly
    assert _normalize_categorical("$75 / $99") == _normalize_categorical("$75/$99")
    assert _normalize_categorical("$0 / $0") == _normalize_categorical("$0/$0")
    assert _normalize_categorical("$0/$75/$95") == "$0/$75/$95"   # triplet preserved

    # PAF filter wrote no-space form; mart row has with-space form
    f = DimFilter(dim_name="annual_fee", values=["$75/$99"])
    assert dim_filter_matches(f, "$75 / $99"), "should match the mart format"
    assert dim_filter_matches(f, "$75/$99"), "exact same form still matches"

    # Reverse: PAF has the with-space form, mart has either
    f2 = DimFilter(dim_name="annual_fee", values=["$95 / $95"])
    assert dim_filter_matches(f2, "$95/$95")
    assert dim_filter_matches(f2, "$95 / $95")

    # Mismatch still rejected — normalization only ignores '/'-whitespace
    f3 = DimFilter(dim_name="annual_fee", values=["$75/$99"])
    assert not dim_filter_matches(f3, "$95 / $95")


def test_paf_dim_filter_matches_range_and_categorical_and_flag():
    from src.ai_agent.paf.matcher import dim_filter_matches
    from src.ai_agent.paf.schemas import DimFilter

    # vs_band uses range overlap
    f = DimFilter(dim_name="vs_band", values=["660-730"])
    assert dim_filter_matches(f, "640-700")
    assert dim_filter_matches(f, "701-730")
    assert not dim_filter_matches(f, "530-549")

    # annual_fee uses string equality (no spurious overlap semantics)
    f = DimFilter(dim_name="annual_fee", values=["$75/$99"])
    assert dim_filter_matches(f, "$75/$99")
    assert not dim_filter_matches(f, "$95/$95")

    # flag column — mart int 1 must match scope ['1']
    f = DimFilter(dim_name="prclosure_flag", values=["1"])
    assert dim_filter_matches(f, 1), "int 1 from mart must match str '1'"
    assert dim_filter_matches(f, "1")
    assert not dim_filter_matches(f, 0)

    # None mover_value never matches (mart row didn't have that dim)
    assert not dim_filter_matches(f, None)


# ----- scope_matches_mover: AND across filters -----


def test_paf_scope_matches_is_strict_AND_across_filters():
    from src.ai_agent.paf.matcher import scope_matches_mover
    scope = _make_scope(
        label="Charge-Offs 640-730 $75/$99",
        prchargeoff_flag=["1"],
        vs_band=["640-730"],
        annual_fee=["$75/$99"],
    )
    # All three match → True
    mover = {"prchargeoff_flag": 1, "vs_band": "640-700", "annual_fee": "$75/$99"}
    assert scope_matches_mover(scope, mover)
    # vs_band overlaps with mart bucket on upper end
    mover2 = {"prchargeoff_flag": 1, "vs_band": "701-730", "annual_fee": "$75/$99"}
    assert scope_matches_mover(scope, mover2)
    # annual_fee mismatch → whole scope fails (AND)
    mover3 = {"prchargeoff_flag": 1, "vs_band": "640-700", "annual_fee": "$95/$95"}
    assert not scope_matches_mover(scope, mover3)
    # flag mismatch → fails
    mover4 = {"prchargeoff_flag": 0, "vs_band": "640-700", "annual_fee": "$75/$99"}
    assert not scope_matches_mover(scope, mover4)
    # Missing dim → fails (we cannot prove the scope applies)
    mover5 = {"prchargeoff_flag": 1, "annual_fee": "$75/$99"}  # vs_band missing
    assert not scope_matches_mover(scope, mover5)


# ----- event_matches_mover: OR across scopes + external -----


def test_paf_event_matches_OR_across_scopes_external_matches_all():
    from src.ai_agent.paf.matcher import event_matches_mover
    # External event (no scopes) — applies report-wide.
    ev_external = _make_event(event_id="PAF-2026-03-usps")
    matched, scope = event_matches_mover(ev_external, {"vs_band": "550-600"})
    assert matched and scope is None

    # Two scopes; mover matches the SECOND only.
    ev_multi = _make_event(
        event_id="PAF-2026-03-multi",
        scopes=[
            _make_scope("VS3 530-549 $75/$99",
                        vs_band=["530-549"], annual_fee=["$75/$99"]),
            _make_scope("VS3 701-730 $95/$95",
                        vs_band=["701-730"], annual_fee=["$95/$95"]),
        ],
    )
    mover = {"vs_band": "701-730", "annual_fee": "$95/$95"}
    matched, scope = event_matches_mover(ev_multi, mover)
    assert matched
    assert scope.label == "VS3 701-730 $95/$95", "wrong scope reported"

    # Mover satisfies NEITHER scope → no match.
    mover_no = {"vs_band": "640-700", "annual_fee": "$0/$0"}
    matched, scope = event_matches_mover(ev_multi, mover_no)
    assert not matched and scope is None


def test_paf_match_movers_preserves_input_order():
    """Citation order in commentary depends on stable iteration — never
    reorder events behind the writer's back."""
    from src.ai_agent.paf.matcher import match_movers
    events = [
        _make_event("PAF-A", scopes=[_make_scope("seg-A", vs_band=["550-600"])]),
        _make_event("PAF-B", scopes=[]),  # external — matches everything
        _make_event("PAF-C", scopes=[_make_scope("seg-C", vs_band=["550-600"])]),
    ]
    out = match_movers(events, {"vs_band": "550-600"})
    assert [e.event_id for e, _ in out] == ["PAF-A", "PAF-B", "PAF-C"]


# ----- out-of-vocab linter -----


def test_paf_lint_vocab_drift_flags_unbacked_paf_values():
    """Real-world case: PAF says vs_band '660-730' but mart only has
    standard buckets that include it. ranges_overlap is true so this
    is IN-vocab. Whereas '831-900' would be OOV."""
    from src.ai_agent.paf.matcher import lint_vocab_drift

    events = [
        _make_event("PAF-in-vocab", scopes=[
            _make_scope("std", vs_band=["660-730"], annual_fee=["$75/$99"]),
        ]),
        _make_event("PAF-new-band", scopes=[
            _make_scope("new", vs_band=["831-900"], annual_fee=["$75/$99"]),
        ]),
        _make_event("PAF-new-fee", scopes=[
            _make_scope("ec",  annual_fee=["$39/$39"]),
        ]),
    ]
    mart_vocab = {
        "vs_band":    {"530-549", "550-600", "601-639", "640-700", "701-730", "731-830"},
        "annual_fee": {"$0/$0", "$75/$75", "$75/$99", "$95/$95"},
    }

    report = lint_vocab_drift(events, mart_vocab)
    drift = report["unique_drift_values"]

    # 660-730 IS reachable via mart's 640-700 + 701-730 — not OOV.
    assert "660-730" not in drift.get("vs_band", [])
    # 831-900 is brand-new — should flag.
    assert "831-900" in drift.get("vs_band", []), "new band must surface"
    # $39/$39 not in mart vocab — should flag.
    assert "$39/$39" in drift.get("annual_fee", []), "new annual_fee must surface"
    # Events-with-drift count = the two flagged events (not the in-vocab one).
    assert report["events_with_drift"] == 2


def test_stage3c_paf_events_threaded_into_every_section_payload():
    """Every per-section builder must include `paf_events_in_window` in
    its prompt payload — otherwise the writer can't cite them and the
    new _BASE_SYSTEM causal-language rule is unusable."""
    from src.ai_agent.llm.prompts import get_section_builders
    from src.ai_agent.paf.schemas import PAFEvent
    pkg = _pkg_for_llm_tests()
    pkg.paf_events = [PAFEvent(
        event_id="PAF-2026-03-test-event",
        event_type="test",
        description="Sentinel PAF event for prompt-threading test.",
        affected_segments=[],
        affected_scopes=[],
        effective_month="2026-03",
    )]

    for sid, builder in get_section_builders(pkg):
        _, user, _ = builder(pkg, {})
        assert "paf_events_in_window" in user, \
            f"section {sid} did not include paf_events_in_window"
        assert "PAF-2026-03-test-event" in user, \
            f"section {sid} did not pass the event_id through"


def test_stage3c_paf_events_empty_when_paf_disabled():
    """No PAFs loaded → paf_events stays empty list → prompt still
    contains the key with [] so the writer's instruction stays
    consistent (key always present, list possibly empty)."""
    from src.ai_agent.llm.prompts import section_a
    pkg = _pkg_for_llm_tests()
    # don't populate pkg.paf_events; default factory leaves it []
    _, user, _ = section_a(pkg, {})
    assert "paf_events_in_window" in user
    assert '"paf_events_in_window": []' in user


def test_stage3c_base_system_rule2_requires_citation_for_causal_language():
    """Verify the prompt rule actually changed — old text is gone, new
    citation-gated rule is in."""
    from src.ai_agent.llm.prompts import _BASE_SYSTEM
    assert "paf_citations" in _BASE_SYSTEM, \
        "rule #2 must mention paf_citations"
    assert "paf_events_in_window" in _BASE_SYSTEM, \
        "rule #2 must reference the payload key"
    # The old absolute-prohibition phrasing should be gone.
    assert "NO causal language" not in _BASE_SYSTEM, \
        "old rule still present — extractor will refuse all causality"


def test_stage3c_commentary_slot_accepts_paf_citations():
    """Schema must round-trip slots with and without paf_citations."""
    from src.ai_agent.llm.schemas import CommentarySlot
    # default empty
    s1 = CommentarySlot(slot_id="x", headline="Headline placeholder",
                        body="B" * 40)
    assert s1.paf_citations == []
    # populated
    s2 = CommentarySlot(slot_id="y", headline="Headline placeholder",
                        body="B" * 40, paf_citations=["PAF-2026-03-foo"])
    parsed = CommentarySlot.model_validate_json(s2.model_dump_json())
    assert parsed.paf_citations == ["PAF-2026-03-foo"]


@pytest.mark.skip(reason=(
    "analyst-blank branch: template does not render the LLM-emitted "
    "paf_citation chips — analyst types PAF citations into a form input "
    "instead. PAF appendix anchors still render. See branch agent / tag "
    "llm-stable-v1 for the chip-linking test."
))
def test_stage3c_renderer_shows_citation_chip_and_footnote_anchor():
    """End-to-end render: a slot with paf_citations must produce a chip
    link, and the appendix must contain an anchor that matches."""
    from src.ai_agent.facts import ReportPackage
    from src.ai_agent.llm.schemas import CommentarySlot
    from src.ai_agent.paf.schemas import PAFEvent
    from src.ai_agent.report.renderer import render_html

    pkg = _pkg_for_llm_tests()
    pkg.commentary = {
        "section_a_summary": CommentarySlot(
            slot_id="section_a_summary",
            headline="NRR rose 25 bps MoM due to the credit-line test rollout.",
            body="Body " * 12,
            paf_citations=["PAF-2026-03-credit-line-test"],
        ),
    }
    pkg.paf_events = [PAFEvent(
        event_id="PAF-2026-03-credit-line-test",
        event_type="rollout",
        description="Credit-line expansion in Experian Prospecting 550-639.",
        affected_segments=["Experian Prospecting 550-639"],
        affected_scopes=[],
        effective_month="2026-03",
        expected_direction="+",
    )]
    html = render_html(pkg)
    # Citation chip is a link to the appendix anchor
    assert 'href="#paf-PAF-2026-03-credit-line-test"' in html, \
        "citation chip should link to appendix anchor"
    assert 'tag-citation' in html, "citation chip class missing"
    # Appendix carries the matching anchor + full description
    assert 'id="paf-PAF-2026-03-credit-line-test"' in html
    assert "Credit-line expansion in Experian Prospecting 550-639" in html


def test_stage3c_orchestrator_load_paf_picks_correct_pdf_by_month(monkeypatch, tmp_path):
    """orchestrator._load_paf_events must find the PDF whose filename
    month matches target_month, ignoring siblings — stub the extractor
    so test doesn't need real PDF bytes."""
    from src.ai_agent import orchestrator
    from src.ai_agent.paf.schemas import PAFEvent

    # Three fake PDFs by filename only — content doesn't matter because
    # we stub the actual extraction.
    for fname in ["03'26 DM P&L Forecast Official.pdf",
                  "04'26 DM P&L Forecast Official.pdf",
                  "05'26 DM P&L Forecast Official.pdf"]:
        (tmp_path / fname).write_bytes(b"%PDF-1.4 stub")

    seen_pdfs: list[str] = []

    def fake_load_or_extract(pdf_path, month, client, cache_dir=None):
        seen_pdfs.append(pdf_path.name)
        return [PAFEvent(
            event_id=f"PAF-{month}-stub", event_type="test",
            description="placeholder for the pdf-picker test",
            effective_month=month,
        )]

    monkeypatch.setattr(orchestrator, "paf_load_or_extract", fake_load_or_extract)

    class NeverCalledClient:
        def generate_structured(self, **_):
            raise AssertionError("real LLM should not be called when stubbed")

    paf_cfg = {"enabled": True, "pdf_dir": str(tmp_path),
               "cache_dir": str(tmp_path / "_cache")}
    events = orchestrator._load_paf_events(paf_cfg, "2026-03", NeverCalledClient())
    assert len(events) == 1
    assert events[0].event_id == "PAF-2026-03-stub"
    # Must have processed exactly the one matching PDF, not its siblings
    assert seen_pdfs == ["03'26 DM P&L Forecast Official.pdf"]


def test_stage3d_lint_flags_causal_phrase_without_citation():
    """Hard violation: slot body contains 'due to' but paf_citations is
    empty. Deterministic lint must catch this even when the LLM auditor
    is unavailable."""
    from src.ai_agent.llm.auditor import _lint_paf_citations
    from src.ai_agent.llm.schemas import CommentarySlot

    commentary = {
        "section_a_summary": CommentarySlot(
            slot_id="section_a_summary",
            headline="NRR fell 12 bps MoM due to seasonal volume cuts.",
            body="Body body body body body body body body body body.",
            # paf_citations intentionally empty — but body uses 'due to'
        ),
    }
    findings = _lint_paf_citations(
        expected_slot_ids=["section_a_summary"],
        commentary=commentary,
        paf_events=[],          # no PAF context available
    )
    assert len(findings) == 1
    assert findings[0].severity == "error"
    assert "due to" in findings[0].issue.lower()
    assert findings[0].affected_slot == "section_a_summary"


def test_stage3d_lint_flags_hallucinated_event_id():
    """Hard violation: slot cites an event_id that's NOT in pkg.paf_events.
    This is a model hallucination — the auditor must always catch it."""
    from src.ai_agent.llm.auditor import _lint_paf_citations
    from src.ai_agent.llm.schemas import CommentarySlot
    from src.ai_agent.paf.schemas import PAFEvent

    commentary = {
        "section_a_summary": CommentarySlot(
            slot_id="section_a_summary",
            headline="NRR moved alongside test rollouts this month.",
            body="Body body body body body body body body body body.",
            paf_citations=["PAF-2026-03-real", "PAF-2026-03-FAKE-MADE-UP"],
        ),
    }
    paf_events = [PAFEvent(
        event_id="PAF-2026-03-real", event_type="test",
        description="The real one that exists for sure.",
        effective_month="2026-03",
    )]
    findings = _lint_paf_citations(["section_a_summary"], commentary, paf_events)
    assert len(findings) == 1, "exactly one hallucination should be flagged"
    assert findings[0].severity == "error"
    assert "PAF-2026-03-FAKE-MADE-UP" in findings[0].issue
    assert "hallucinated" in findings[0].issue.lower()


def test_stage3d_lint_passes_when_citation_backs_causal_phrase():
    """Happy path: causal phrase + valid paf_citation = no lint finding."""
    from src.ai_agent.llm.auditor import _lint_paf_citations
    from src.ai_agent.llm.schemas import CommentarySlot
    from src.ai_agent.paf.schemas import PAFEvent

    commentary = {
        "slice_annual_fee": CommentarySlot(
            slot_id="slice_annual_fee",
            headline="$95/$95 share grew 4.5 pp driven by the credit-line test rollout.",
            body="Body body body body body body body body body body.",
            paf_citations=["PAF-2026-03-credit-line-rollout"],
        ),
    }
    paf_events = [PAFEvent(
        event_id="PAF-2026-03-credit-line-rollout", event_type="rollout",
        description="Real PAF event backing the citation, for the test.",
        effective_month="2026-03",
    )]
    findings = _lint_paf_citations(["slice_annual_fee"], commentary, paf_events)
    assert findings == []


def test_stage3d_lint_ignores_fallback_slots():
    """Fallback notices ('Commentary unavailable — ...') must NOT be
    audited — they're the failure mode, not real content."""
    from src.ai_agent.llm.auditor import _lint_paf_citations
    from src.ai_agent.llm.writer import _fallback_slot
    commentary = {
        "section_a_summary": _fallback_slot(
            "section_a_summary",
            "Environment variable OPENAI_API_KEY is not set.",
        ),
    }
    findings = _lint_paf_citations(["section_a_summary"], commentary, [])
    assert findings == []


def test_stage3d_lint_catches_synonyms_too():
    """The regex covers common causal synonyms beyond the obvious four."""
    from src.ai_agent.llm.auditor import _lint_paf_citations
    from src.ai_agent.llm.schemas import CommentarySlot

    cases = [
        "The lift came thanks to expanded prospect pool.",
        "NRR rose owing to the new model rollout.",
        "Volume decreased on account of seasonal pull-back.",
        "The miss is attributable to weak Q1 demand.",
        "The shortfall stems from creative test losses.",
        "Volume gains resulted from the prescreen expansion.",
    ]
    for body in cases:
        commentary = {"slot_x": CommentarySlot(
            slot_id="slot_x",
            headline="Headline placeholder for synonym test case.",
            body=body + " " * 40,
        )}
        findings = _lint_paf_citations(["slot_x"], commentary, [])
        assert len(findings) == 1, f"failed to flag: {body!r}"


def test_stage3d_lint_runs_inside_audit_commentary_path():
    """End-to-end deterministic safety net for causal language.

    With the deterministic causal-phrase rewriter in front of
    `_lint_paf_citations`, the contract is now: after audit_commentary
    runs, no slot retains a closed-set causal phrase ('due to', etc.)
    in headline or body unless `paf_citations` is non-empty. The lint
    only fires for synonyms the rewriter doesn't cover — its safety
    net is now a thinner shell on top of the rewriter."""
    from src.ai_agent.llm.auditor import audit_commentary, AuditReport
    from src.ai_agent.llm.schemas import CommentarySlot
    pkg = _pkg_for_llm_tests()
    pkg.paf_events = []  # no PAF context
    pkg.commentary = {}

    # Put one causal-phrase-without-citation slot under EVERY section.
    from src.ai_agent.llm.prompts import get_section_builders
    for sid, builder in get_section_builders(pkg):
        _, _, slot_ids = builder(pkg, {})
        for s in slot_ids:
            pkg.commentary[s] = CommentarySlot(
                slot_id=s,
                headline=f"Stub headline for slot {s} that mentions due to here.",
                body=("Body content body content " * 5).strip(),
            )

    class EmptyAuditClient:
        """Returns no LLM-detected issues — we want to assert the
        DETERMINISTIC pipeline (rewriter + lint) handles the violations
        on its own."""
        def generate_structured(self, *, system, user, schema):
            return AuditReport(section_id="stub", issues=[])

    audit_commentary(pkg, pkg.commentary, EmptyAuditClient())
    # The rewriter must have rewritten every 'due to' it found, leaving
    # the slot bodies clean of unbacked causal language.
    for slot in pkg.commentary.values():
        assert "due to" not in slot.headline.lower(), (
            f"slot {slot.slot_id} still has 'due to' in headline: {slot.headline!r}"
        )
        assert "due to" not in slot.body.lower(), (
            f"slot {slot.slot_id} still has 'due to' in body"
        )
        # And the descriptive replacement must be present in any slot
        # that the rewriter touched (we seeded 'due to' into every slot
        # so every slot should now read 'coincides with').
        assert "coincides with" in slot.headline.lower(), (
            f"slot {slot.slot_id} headline missing rewrite: {slot.headline!r}"
        )


def test_stage3d_auditor_prompt_rule_4_no_longer_blanket_forbids_causal():
    """The old absolute-prohibition wording must be gone; rule #4 now
    references PAF citations + rule #7 exists."""
    from src.ai_agent.llm.auditor import _AUDIT_SYSTEM
    assert "no PAF event integration yet" not in _AUDIT_SYSTEM, \
        "stale rule from pre-Stage-3 era still present"
    assert "paf_citations" in _AUDIT_SYSTEM, "rule #4 must reference paf_citations"
    assert "PAF CITATION RELEVANCE" in _AUDIT_SYSTEM, "rule #7 missing"


def test_stage3_resolve_pdf_dir_template_substitutes_month_tokens():
    """pdf_path_template with {YYYY}/{MM}/{YY} placeholders must resolve
    correctly for each month — that's the company's production folder
    layout (\\\\fnbm.corp\\...\\PAF\\{YYYY}\\{MM}'{YY}\\Print)."""
    from src.ai_agent.orchestrator import _resolve_paf_pdf_dir
    template = ("/share/Risk/Portfolio Growth/Personal Folders/Lucas Lin/"
                "Direct Mail/PAF/{YYYY}/{MM}'{YY}/Print")
    cases = {
        "2026-05": "/share/Risk/Portfolio Growth/Personal Folders/Lucas Lin/Direct Mail/PAF/2026/05'26/Print",
        "2026-03": "/share/Risk/Portfolio Growth/Personal Folders/Lucas Lin/Direct Mail/PAF/2026/03'26/Print",
        "2025-07": "/share/Risk/Portfolio Growth/Personal Folders/Lucas Lin/Direct Mail/PAF/2025/07'25/Print",
    }
    for month, expected in cases.items():
        resolved = _resolve_paf_pdf_dir({"pdf_path_template": template}, month)
        assert str(resolved) == expected, f"{month}: got {resolved}"


def test_stage3_resolve_pdf_dir_template_wins_over_flat_dir():
    """When both pdf_path_template and pdf_dir are set, template wins —
    the company-share path is the authoritative one in prod."""
    from src.ai_agent.orchestrator import _resolve_paf_pdf_dir
    cfg = {
        "pdf_dir": "/dev/fixtures",                          # dev fallback
        "pdf_path_template": "/share/PAF/{YYYY}/{MM}'{YY}",  # prod
    }
    out = _resolve_paf_pdf_dir(cfg, "2026-05")
    assert str(out) == "/share/PAF/2026/05'26"


def test_stage3_resolve_pdf_dir_rejects_malformed_month():
    """Bad month format must return None, never a misrouted path."""
    from src.ai_agent.orchestrator import _resolve_paf_pdf_dir
    cfg = {"pdf_path_template": "/share/PAF/{YYYY}/{MM}'{YY}"}
    for bad in [None, "", "2026", "2026-5", "May 2026", "26-05"]:
        assert _resolve_paf_pdf_dir(cfg, bad) is None, f"should reject {bad!r}"


def test_stage3_load_paf_handles_organized_folder_structure(monkeypatch, tmp_path):
    """End-to-end: organized PAF/YYYY/MM'YY/Print structure with a single
    PDF inside the leaf folder. _load_paf_events must navigate into the
    leaf, find the PDF, and stub-extract."""
    from src.ai_agent import orchestrator
    from src.ai_agent.paf.schemas import PAFEvent

    # Build the production-like layout under tmp_path.
    base = tmp_path / "Risk" / "PAF"
    (base / "2026" / "05'26" / "Print").mkdir(parents=True)
    pdf_path = base / "2026" / "05'26" / "Print" / "05'26 DM P&L Forecast Official.pdf"
    pdf_path.write_bytes(b"%PDF-1.4 stub")
    # Sibling months also exist — must NOT be picked
    (base / "2026" / "04'26" / "Print").mkdir(parents=True)
    (base / "2026" / "04'26" / "Print" / "04'26 DM P&L Forecast Official.pdf"
     ).write_bytes(b"%PDF-1.4 stub-april")

    extracted_from: list[str] = []
    def fake_extract(pdf_p, month, client, cache_dir=None):
        extracted_from.append(str(pdf_p))
        return [PAFEvent(
            event_id=f"PAF-{month}-stub",
            event_type="test",
            description="stub event for organized path test",
            effective_month=month,
        )]
    monkeypatch.setattr(orchestrator, "paf_load_or_extract", fake_extract)

    cfg = {
        "enabled": True,
        "pdf_path_template": str(base / "{YYYY}" / "{MM}'{YY}" / "Print"),
        "cache_dir": str(tmp_path / "_cache"),
    }
    events = orchestrator._load_paf_events(cfg, "2026-05", client=object())
    assert len(events) == 1
    assert events[0].event_id == "PAF-2026-05-stub"
    # Confirm we navigated into 05'26, NOT 04'26
    assert "05'26" in extracted_from[0]
    assert "04'26" not in extracted_from[0]


def test_stage3_load_paf_uses_organized_fallback_when_pdf_renamed(monkeypatch, tmp_path):
    """If the leaf folder has ONE pdf whose name doesn't match MM'YY
    (e.g. analyst dropped 'Revised - 05_26 PAF.pdf'), the organized-path
    mode should still pick it up since the folder itself scoped the month."""
    from src.ai_agent import orchestrator
    from src.ai_agent.paf.schemas import PAFEvent

    leaf = tmp_path / "PAF" / "2026" / "05'26" / "Print"
    leaf.mkdir(parents=True)
    weird_pdf = leaf / "Revised - May 2026 Sign-off Official.pdf"  # no MM'YY prefix
    weird_pdf.write_bytes(b"%PDF-1.4 stub")

    def fake_extract(pdf_p, month, client, cache_dir=None):
        return [PAFEvent(event_id=f"PAF-{month}-x", event_type="test",
                          description="placeholder for the renamed PDF test",
                          effective_month=month)]
    monkeypatch.setattr(orchestrator, "paf_load_or_extract", fake_extract)

    cfg = {
        "enabled": True,
        "pdf_path_template": str(tmp_path / "PAF" / "{YYYY}" / "{MM}'{YY}" / "Print"),
        "cache_dir": str(tmp_path / "_cache"),
    }
    events = orchestrator._load_paf_events(cfg, "2026-05", client=object())
    assert len(events) == 1, "should fall back to the sole PDF in the leaf"


def test_stage3_load_paf_returns_empty_when_leaf_dir_missing(tmp_path):
    """When the resolved leaf directory doesn't exist on disk (e.g. PAF
    not yet published for the month, or VPN disconnected on Windows),
    we log and return [] gracefully."""
    from src.ai_agent.orchestrator import _load_paf_events
    cfg = {
        "enabled": True,
        "pdf_path_template": str(tmp_path / "{YYYY}" / "{MM}'{YY}" / "Print"),
        "cache_dir": str(tmp_path / "_cache"),
    }
    class FailIfCalled:
        def generate_structured(self, **_):
            raise AssertionError("must not invoke LLM when leaf dir missing")
    events = _load_paf_events(cfg, "2026-05", FailIfCalled())
    assert events == []


def test_stage3c_orchestrator_load_paf_returns_empty_when_no_pdf_matches(tmp_path):
    """No PDF for the target month → empty list, no LLM call."""
    from src.ai_agent.orchestrator import _load_paf_events
    (tmp_path / "07'25 DM P&L Forecast Official.pdf").write_bytes(b"%PDF-1.4")
    class FailIfCalled:
        def generate_structured(self, **_):
            raise AssertionError("should not invoke LLM when no matching PDF")
    paf_cfg = {"enabled": True, "pdf_dir": str(tmp_path),
               "cache_dir": str(tmp_path / "_cache")}
    events = _load_paf_events(paf_cfg, "2026-03", FailIfCalled())
    assert events == []


def test_p0a_annual_fee_normalizer_adds_spaces_around_slash():
    """The post-write normalizer must fix '$95/$95' to '$95 / $95'
    (mart-truth format) across headline, body, and chip text — and
    must NOT touch the Continuous-Learning triplet '$0/$75/$95'."""
    from src.ai_agent.llm.auditor import _apply_annual_fee_normalize
    from src.ai_agent.llm.schemas import CommentarySlot
    commentary = {
        "slot_x": CommentarySlot(
            slot_id="slot_x",
            headline="$95/$95 leads with +4.5 pp share.",
            body=("Mix story: $95/$95 share rose, $0/$0 share fell, "
                  "and the Continuous-Learning $0/$75/$95 cohort moved alongside. "
                  "Filler filler filler filler filler filler filler filler."),
            material_movers=["$95/$95 +4.5 pp", "$0/$0 -1.2 pp"],
        ),
    }
    total = _apply_annual_fee_normalize(["slot_x"], commentary)
    assert total >= 2, "headline + body $X/$X should have been normalized"
    out = commentary["slot_x"]
    assert "$95 / $95" in out.headline
    assert "$95 / $95" in out.body
    assert "$0 / $0" in out.body
    # triplet preserved verbatim
    assert "$0/$75/$95" in out.body
    # chips normalized too
    assert any(m == "$95 / $95 +4.5 pp" for m in out.material_movers)
    assert any(m == "$0 / $0 -1.2 pp" for m in out.material_movers)


def test_p0c_causal_rewriter_replaces_phrases_when_paf_citations_empty():
    """When paf_citations is empty, every closed-set causal phrase in
    headline + body must be rewritten to descriptive language."""
    from src.ai_agent.llm.auditor import _apply_causal_rewrite
    from src.ai_agent.llm.schemas import CommentarySlot
    commentary = {
        "slot_x": CommentarySlot(
            slot_id="slot_x",
            headline="NRR rose due to the credit-line test.",
            body=("Driven by the risk expansion, board_rate rose. "
                  "Because of the test, volume held. Caused by the cutoff change, share moved. "
                  "Filler filler filler filler filler filler."),
            paf_citations=[],
        ),
    }
    rewritten = _apply_causal_rewrite(["slot_x"], commentary)
    assert rewritten == ["slot_x"]
    out = commentary["slot_x"]
    assert "due to" not in out.headline.lower()
    assert "coincides with" in out.headline.lower()
    assert "due to" not in out.body.lower()
    assert "driven by" not in out.body.lower()
    assert "because of" not in out.body.lower()
    assert "caused by" not in out.body.lower()


def test_p0c_causal_rewriter_skips_slot_with_paf_citations():
    """When paf_citations is non-empty, the slot's causal language is
    backed by a real PAF event — rewriter must leave it alone."""
    from src.ai_agent.llm.auditor import _apply_causal_rewrite
    from src.ai_agent.llm.schemas import CommentarySlot
    commentary = {
        "slot_x": CommentarySlot(
            slot_id="slot_x",
            headline="NRR rose due to the credit-line test.",
            body="Body body body body body body body body body body.",
            paf_citations=["PAF-2026-04-test"],
        ),
    }
    rewritten = _apply_causal_rewrite(["slot_x"], commentary)
    assert rewritten == []
    assert "due to" in commentary["slot_x"].headline.lower()


def test_p0c_causal_rewriter_preserves_sentence_start_case():
    """'Due to ...' at sentence start → 'Coincides with ...' (capital C),
    'NRR ... due to ...' mid-sentence → lowercase 'coincides with'."""
    from src.ai_agent.llm.auditor import _rewrite_causal_text
    new, reps = _rewrite_causal_text("Due to the test, NRR rose.")
    assert new.startswith("Coincides with"), new
    new2, _ = _rewrite_causal_text("NRR rose due to the test.")
    assert "coincides with" in new2 and "Coincides with" not in new2


def test_p0b_writer_prompt_requires_possible_reasons_when_paf_present():
    """Rule #9 must explicitly require possible_reasons when paf events
    are present, not just 'be insightful'. Conservative empty output is
    now framed as a writer failure."""
    from src.ai_agent.llm.prompts import _BASE_SYSTEM
    assert "REQUIRED whenever" in _BASE_SYSTEM, \
        "rule #9 must move past 'be insightful' to a hard requirement"
    assert "Conservative output" in _BASE_SYSTEM, \
        "rule #9 must name conservative empty output as a failure"


def test_p0b_writer_prompt_few_shot_includes_populated_possible_reasons():
    """The slice_dim few-shot example must include a populated
    possible_reasons block so the model has a concrete template."""
    from src.ai_agent.llm.prompts import EXAMPLES
    slice_dim = EXAMPLES["slice_dim"]
    assert "possible_reasons" in slice_dim, "slice_dim example missing possible_reasons"
    assert len(slice_dim["possible_reasons"]) >= 2, \
        "slice_dim should model multiple reasons so the writer mirrors the density"
    # At least one example uses 'contradicts' so the model knows that's allowed.
    alignments = {pr["observed_alignment"] for pr in slice_dim["possible_reasons"]}
    assert "contradicts" in alignments, \
        "few-shot must model 'contradicts' so the writer doesn't suppress it"


def test_tldr_returns_none_when_facts_empty():
    """No latest_month → nothing to summarize → None (template hides panel)."""
    from src.ai_agent.tldr import extract
    from src.ai_agent.facts import ReportFacts
    pkg = _pkg_for_llm_tests()
    pkg.facts = ReportFacts(generated_at="", latest_month="", months_in_scope=[],
                            maturity={}, overall_trend=[], product_trend=[])
    assert extract(pkg) is None


def test_tldr_headline_includes_mom_and_yoy_when_both_present():
    """When overall_mom AND overall_yoy carry NRR deltas, the headline
    bullet must cite BOTH and label the consistency."""
    from src.ai_agent.tldr import extract
    from src.ai_agent.facts import Movement
    pkg = _pkg_for_llm_tests()
    pkg.mom_yoy.overall_mom = [Movement(
        dim="overall", dim_value=None, metric="nrr", period="MoM",
        current_month="2026-05", prior_month="2026-04",
        current_value=0.0135, prior_value=0.013,
        delta_abs=0.0005, delta_bps=5.0, delta_pct=None, direction="up",
    )]
    pkg.mom_yoy.overall_yoy = [Movement(
        dim="overall", dim_value=None, metric="nrr", period="YoY",
        current_month="2026-05", prior_month="2025-05",
        current_value=0.0135, prior_value=0.012,
        delta_abs=0.0015, delta_bps=15.0, delta_pct=None, direction="up",
    )]
    tl = extract(pkg)
    assert tl is not None
    assert "MoM" in tl.headline
    assert "YoY" in tl.headline
    assert "consistent multi-month trend" in tl.headline.lower()
    assert tl.headline_class == "good"


def test_tldr_headline_flags_disagreement_when_mom_and_yoy_diverge():
    """MoM +X and YoY -Y → 'single-month signal' framing + warn sentiment."""
    from src.ai_agent.tldr import extract
    from src.ai_agent.facts import Movement
    pkg = _pkg_for_llm_tests()
    pkg.mom_yoy.overall_mom = [Movement(
        dim="overall", dim_value=None, metric="nrr", period="MoM",
        current_month="2026-05", prior_month="2026-04",
        current_value=0.0135, prior_value=0.0130,
        delta_abs=0.0005, delta_bps=5.0, delta_pct=None, direction="up",
    )]
    pkg.mom_yoy.overall_yoy = [Movement(
        dim="overall", dim_value=None, metric="nrr", period="YoY",
        current_month="2026-05", prior_month="2025-05",
        current_value=0.0135, prior_value=0.0145,
        delta_abs=-0.0010, delta_bps=-10.0, delta_pct=None, direction="down",
    )]
    tl = extract(pkg)
    assert "single-month signal" in tl.headline.lower()
    assert tl.headline_class == "warn"


def test_tldr_concern_pulls_top_action_item():
    """The concern bullet must surface the first item from `pkg.action_items`
    (which `action_items.extract` already sorts by priority)."""
    from src.ai_agent.tldr import extract
    from src.ai_agent.action_items import ActionItem
    pkg = _pkg_for_llm_tests()
    pkg.action_items = [
        ActionItem(priority="high", category="investigate",
                   title="Investigate contradiction in slice_X",
                   detail="PAF predicted +rate; observed -rate.",
                   source="slice_X"),
        ActionItem(priority="medium", category="ops",
                   title="XPM decile mart missing", detail="...", source="model.calibration"),
    ]
    tl = extract(pkg)
    assert tl is not None
    assert "Investigate contradiction in slice_X" in tl.concern
    # high → bad
    assert tl.concern_class == "bad"


def test_tldr_concern_says_clean_when_no_action_items():
    """Empty action_items → 'Clean run' message, good sentiment."""
    from src.ai_agent.tldr import extract
    pkg = _pkg_for_llm_tests()
    pkg.action_items = []
    tl = extract(pkg)
    assert tl is not None
    assert "clean run" in tl.concern.lower()
    assert tl.concern_class == "good"


def test_tldr_mover_prefers_combo_over_mix_on_tie():
    """Combos are more specific than single-dim mix shifts. When both have
    similar magnitude, prefer the combo so the bullet is more actionable."""
    from src.ai_agent.tldr import extract
    from src.ai_agent.facts import (ComboMovement, MixShiftRow,
                                     TopCombinationAnalysis)
    pkg = _pkg_for_llm_tests()
    pkg.mix.top_shifts = [MixShiftRow(
        dim="annual_fee", dim_value="$95 / $95",
        current_month="2026-05", prior_month="2026-04",
        current_share=0.30, prior_share=0.25,
        delta_share_pp=5.0, direction="up",
    )]
    pkg.combinations = TopCombinationAnalysis(
        latest_month="2026-05", prior_month="2026-04",
        min_volume=5000, pairs_evaluated=["foo"],
        top_gainers=[ComboMovement(
            dim_pair="annual_fee × vs_band",
            dim_values={"annual_fee": "$95 / $95", "vs_band": "550-600"},
            current_month="2026-05", prior_month="2026-04",
            current_nrr=0.012, prior_nrr=0.005,
            delta_bps=700.0,                 # huge, well above the mix shift
            current_volume=10000, direction="up",
        )],
    )
    tl = extract(pkg)
    assert "Top combo mover" in tl.mover or "combo" in tl.mover.lower()
    assert tl.mover_class == "good"


def test_action_items_extracts_contradicts_as_high_priority_investigate():
    """A PossibleReason marked observed_alignment='contradicts' is the
    highest-value follow-up the report can surface — `extract` must
    emit it as priority='high', category='investigate'."""
    from src.ai_agent.action_items import extract
    from src.ai_agent.llm.schemas import CommentarySlot, PossibleReason
    pkg = _pkg_for_llm_tests()
    pkg.commentary = {
        "slice_annual_fee": CommentarySlot(
            slot_id="slice_annual_fee",
            headline="Mix shift",
            body="Body filler filler filler filler filler filler filler.",
            possible_reasons=[PossibleReason(
                event_id="PAF-2026-05-prescreen-risk-expansion",
                predicted_direction="+",
                predicted_metric="board_rate",
                reasoning="Risk expansion should lift board_rate per "
                          "domain heuristic.",
                observed_alignment="contradicts",
            )],
        ),
    }
    items = extract(pkg)
    assert items, "contradiction must surface as an action item"
    assert items[0].priority == "high"
    assert items[0].category == "investigate"
    assert "PAF-2026-05-prescreen-risk-expansion" in items[0].detail
    assert items[0].source == "slice_annual_fee"


def test_action_items_extracts_fallback_slots():
    """A fallback slot ('Commentary unavailable — ...') means the LLM
    failed for that slot — extract must surface a high-priority ops item."""
    from src.ai_agent.action_items import extract
    from src.ai_agent.llm.writer import _fallback_slot
    pkg = _pkg_for_llm_tests()
    pkg.commentary = {
        "section_a_summary": _fallback_slot(
            "section_a_summary",
            "Network error: Connection timed out",
        ),
    }
    items = extract(pkg)
    assert any(a.priority == "high" and a.category == "ops"
               and "section_a_summary" in a.source for a in items)


def test_action_items_extracts_xpm_calibration_gap():
    """Section F latest-month XPM available=False → ops item asking
    for SAS rebuild."""
    from src.ai_agent.action_items import extract
    from src.ai_agent.facts import CalibrationPoint
    pkg = _pkg_for_llm_tests()
    pkg.model.latest_month = "2026-05"
    pkg.model.calibration_trend = [
        CalibrationPoint(campaign_month="2026-05", model="TRM",
                         ae_ratio=0.85, available=True),
        CalibrationPoint(campaign_month="2026-05", model="XPM",
                         ae_ratio=None, available=False),
    ]
    items = extract(pkg)
    assert any("XPM" in a.title and a.category == "ops" for a in items)


def test_action_items_extracts_partial_maturity():
    """Latest month partial → low-priority re-run reminder."""
    from src.ai_agent.action_items import extract
    from src.ai_agent.facts import MaturityInfo
    pkg = _pkg_for_llm_tests()
    pkg.facts.maturity = dict(pkg.facts.maturity)
    pkg.facts.maturity[pkg.facts.latest_month] = MaturityInfo(
        pkg.facts.latest_month, "partial", False,
    )
    items = extract(pkg)
    assert any(a.category == "data_quality" and "Re-run" in a.title
               for a in items)


def test_action_items_extracts_vocab_fix_noise_flag():
    """`commentary_cleanup` may tag a slot with 'Vocab fix: ...'; that
    auto-correction needs analyst spot-check (medium-priority audit item)."""
    from src.ai_agent.action_items import extract
    from src.ai_agent.llm.schemas import CommentarySlot
    pkg = _pkg_for_llm_tests()
    pkg.commentary = {
        "section_d_summary": CommentarySlot(
            slot_id="section_d_summary",
            headline="Section D headline placeholder text",
            body="Body filler filler filler filler filler filler.",
            noise_flags=["Vocab fix: '531-830' → '731-830' (typo, "
                         "original not in mart)"],
        ),
    }
    items = extract(pkg)
    assert any(a.priority == "medium" and a.category == "audit"
               and "auto-correction" in a.title.lower() for a in items)


def test_action_items_returns_empty_when_nothing_actionable():
    """Clean report with no contradictions, no fallbacks, no missing
    models, full maturity → empty list, no template section rendered."""
    from src.ai_agent.action_items import extract
    from src.ai_agent.facts import MaturityInfo
    pkg = _pkg_for_llm_tests()
    pkg.commentary = {}
    pkg.facts.maturity = dict(pkg.facts.maturity)
    pkg.facts.maturity[pkg.facts.latest_month] = MaturityInfo(
        pkg.facts.latest_month, "full", True,
    )
    pkg.model.calibration_trend = []
    items = extract(pkg)
    assert items == []


def test_p4_reproducibility_helpers_safe_outside_git():
    """`_git_sha` and `_git_is_dirty` must never raise. Outside a git
    repo (or with git missing) they return None / False — the template
    renders nothing instead of crashing report generation."""
    from src.ai_agent.orchestrator import _git_sha, _git_is_dirty
    sha = _git_sha()
    assert sha is None or (isinstance(sha, str) and len(sha) >= 7)
    assert isinstance(_git_is_dirty(), bool)


def test_p4_reproducibility_fields_present_in_built_snapshot():
    """The config_snapshot dict built by the orchestrator must carry
    `git_sha`, `git_dirty`, `llm_model`, `audit_enabled`,
    `global_audit_enabled` — that's the contract the template renders.

    Re-uses the orchestrator's snapshot-building expression directly so
    we don't need to spin up the full pipeline."""
    from src.ai_agent.orchestrator import _git_sha, _git_is_dirty
    ai_cfg = {"llm": {"model": "gpt-4o",
                      "audit_enabled": False,
                      "global_audit_enabled": False,
                      "provider": "openai"}}
    # Mirror the dict literal used inside `build_report_package`
    snap = {
        "llm_provider": (ai_cfg.get("llm") or {}).get("provider"),
        "git_sha": _git_sha(),
        "git_dirty": _git_is_dirty(),
        "llm_model": (ai_cfg.get("llm") or {}).get("model"),
        "audit_enabled": (ai_cfg.get("llm") or {}).get("audit_enabled", True),
        "global_audit_enabled": (ai_cfg.get("llm") or {}).get("global_audit_enabled", True),
    }
    for key in ("git_sha", "git_dirty", "llm_model",
                "audit_enabled", "global_audit_enabled"):
        assert key in snap, f"config_snapshot missing {key}"
    assert snap["llm_model"] == "gpt-4o"
    assert snap["audit_enabled"] is False


def test_cleanup_runs_independently_of_audit_enabled():
    """`apply_post_write_cleanup` must work without ANY auditor call —
    it's the safety net for when audit_enabled=False (the 2026-06-17
    rollback state). Calling it on a dict with a 'due to' phrase + an
    unspaced fee must rewrite both."""
    from src.ai_agent import commentary_cleanup
    from src.ai_agent.llm.schemas import CommentarySlot
    pkg = _pkg_for_llm_tests()
    pkg.commentary = {
        "slot_x": CommentarySlot(
            slot_id="slot_x",
            headline="Share $95/$95 fell due to the test.",
            body=("Body filler filler filler filler. $0/$0 mover also "
                  "moved. " * 4),
        ),
    }
    commentary_cleanup.apply_post_write_cleanup(pkg)
    out = pkg.commentary["slot_x"]
    assert "due to" not in out.headline.lower(), out.headline
    assert "$95 / $95" in out.headline
    assert "$0 / $0" in out.body


def test_cleanup_mart_vocab_rewrites_typo_distance_one():
    """High-confidence single-character typo ('531-830' for '731-830')
    auto-rewrites and tags the slot with a noise_flag describing the fix."""
    from src.ai_agent.commentary_cleanup import _apply_mart_vocab_check
    from src.ai_agent.llm.schemas import CommentarySlot
    commentary = {
        "section_d_summary": CommentarySlot(
            slot_id="section_d_summary",
            headline="The lead MoM drop is at 531-830 x Retargeting.",
            body=("Body filler body filler body filler body filler "
                  "body filler body filler."),
        ),
    }
    mart_vocab = {"vs_band": {"530-549", "550-600", "601-639",
                              "640-700", "701-730", "731-830"}}
    touched = _apply_mart_vocab_check(["section_d_summary"], commentary, mart_vocab)
    assert touched == 1
    out = commentary["section_d_summary"]
    # Hallucinated value was auto-corrected to the nearest closed-set member
    assert "731-830" in out.headline
    assert "531-830" not in out.headline
    # And the noise_flag tells the analyst what we did
    assert any("Vocab fix" in f and "531-830" in f and "731-830" in f
               for f in out.noise_flags)


def test_cleanup_mart_vocab_flags_without_rewriting_low_confidence():
    """Low confidence (distance >1 from any vocab member): leave the
    text alone, but ADD a noise_flag so the reader spots the issue."""
    from src.ai_agent.commentary_cleanup import _apply_mart_vocab_check
    from src.ai_agent.llm.schemas import CommentarySlot
    commentary = {
        "section_d_summary": CommentarySlot(
            slot_id="section_d_summary",
            headline="Some outright nonsense band 100-200 here.",
            body="Body filler body filler body filler body filler body.",
        ),
    }
    mart_vocab = {"vs_band": {"530-549", "550-600", "601-639",
                              "640-700", "701-730", "731-830"}}
    touched = _apply_mart_vocab_check(["section_d_summary"], commentary, mart_vocab)
    assert touched == 1
    out = commentary["section_d_summary"]
    # Headline body untouched — we don't risk fabricating a correction
    assert "100-200" in out.headline
    # But a flag is up
    assert any("Vocab check" in f and "100-200" in f for f in out.noise_flags)


def test_cleanup_dim_pair_flags_symmetric_bare_attribution():
    """The manager-reported pattern: 'vs_band x times_mailed 13 showing a
    +19.49 bps gain' — both dims bare, '13' floats unattached. Cleanup
    must tag the slot with an Incomplete-combo-attribution noise_flag."""
    from src.ai_agent.commentary_cleanup import _apply_dim_pair_completeness_check
    from src.ai_agent.llm.schemas import CommentarySlot
    commentary = {
        "section_d_summary": CommentarySlot(
            slot_id="section_d_summary",
            headline="Section D headline placeholder text",
            body=("Top mover: vs_band x times_mailed_12mo_cnt 13 showing a "
                  "+19.49 bps gain. Filler filler filler filler filler."),
        ),
    }
    touched = _apply_dim_pair_completeness_check(
        ["section_d_summary"], commentary,
        ["vs_band", "times_mailed_12mo_cnt", "annual_fee", "Prospect_type"],
    )
    assert touched == 1
    out = commentary["section_d_summary"]
    assert any("Incomplete combo attribution" in f
               and "vs_band" in f and "times_mailed_12mo_cnt" in f
               for f in out.noise_flags), out.noise_flags


def test_cleanup_dim_pair_flags_asymmetric_attribution():
    """One side bare, one side with value → still incomplete."""
    from src.ai_agent.commentary_cleanup import _apply_dim_pair_completeness_check
    from src.ai_agent.llm.schemas import CommentarySlot
    commentary = {
        "slot_x": CommentarySlot(
            slot_id="slot_x",
            headline="Top combo: vs_band=701-730 × times_mailed_12mo_cnt leads.",
            body="Body filler body filler body filler body filler body filler.",
        ),
    }
    touched = _apply_dim_pair_completeness_check(
        ["slot_x"], commentary,
        ["vs_band", "times_mailed_12mo_cnt"],
    )
    assert touched == 1
    out = commentary["slot_x"]
    assert any("Incomplete combo attribution" in f for f in out.noise_flags)


def test_cleanup_dim_pair_passes_complete_attribution():
    """Both dims have `=value` → fully traceable, no flag."""
    from src.ai_agent.commentary_cleanup import _apply_dim_pair_completeness_check
    from src.ai_agent.llm.schemas import CommentarySlot
    commentary = {
        "slot_x": CommentarySlot(
            slot_id="slot_x",
            headline=("Top mover: vs_band=731-830 × Prospect_type=Retargeting "
                      "-44 bps NRR."),
            body=("Section D body filler filler filler filler filler filler "
                  "filler filler."),
        ),
    }
    touched = _apply_dim_pair_completeness_check(
        ["slot_x"], commentary,
        ["vs_band", "Prospect_type", "times_mailed_12mo_cnt"],
    )
    assert touched == 0
    assert commentary["slot_x"].noise_flags == []


def test_cleanup_dim_pair_dedupes_repeats():
    """Same bare combo cited 4 times in the body → ONE flag, not four."""
    from src.ai_agent.commentary_cleanup import _apply_dim_pair_completeness_check
    from src.ai_agent.llm.schemas import CommentarySlot
    commentary = {
        "slot_x": CommentarySlot(
            slot_id="slot_x",
            headline="vs_band × times_mailed_12mo_cnt is the leader",
            body=("vs_band × times_mailed_12mo_cnt at +33 bps, "
                  "vs_band × times_mailed_12mo_cnt at +29 bps, "
                  "vs_band × times_mailed_12mo_cnt repeated again. "
                  "Filler filler filler filler."),
        ),
    }
    touched = _apply_dim_pair_completeness_check(
        ["slot_x"], commentary, ["vs_band", "times_mailed_12mo_cnt"],
    )
    assert touched == 1
    n_flags = sum(1 for f in commentary["slot_x"].noise_flags
                  if "Incomplete combo attribution" in f)
    assert n_flags == 1, f"expected 1 dedupe flag, got {n_flags}"


def test_action_items_surfaces_incomplete_attribution():
    """An 'Incomplete combo attribution:' noise_flag → medium-priority
    audit action item titled 'Fill in combo attribution in {slot}'."""
    from src.ai_agent.action_items import extract
    from src.ai_agent.llm.schemas import CommentarySlot
    pkg = _pkg_for_llm_tests()
    pkg.commentary = {
        "section_d_summary": CommentarySlot(
            slot_id="section_d_summary",
            headline="Top mover headline placeholder text",
            body="Body filler filler filler filler filler filler filler.",
            noise_flags=["Incomplete combo attribution: 'vs_band=? × "
                         "times_mailed_12mo_cnt=?' — missing dim value"],
        ),
    }
    items = extract(pkg)
    assert any(a.priority == "medium" and a.category == "audit"
               and "Fill in combo attribution" in a.title
               for a in items)


def test_base_system_carries_combo_completeness_rule_10():
    """The prompt itself must teach the writer to emit full `dim=value`
    pairs for combos — defense-in-depth alongside the deterministic linter."""
    from src.ai_agent.llm.prompts import _BASE_SYSTEM
    assert "COMBO ATTRIBUTION COMPLETENESS" in _BASE_SYSTEM
    assert "vs_band=731-830" in _BASE_SYSTEM
    assert "unspecified" in _BASE_SYSTEM


def test_cleanup_mart_vocab_leaves_valid_values_alone():
    """Valid mart values must NOT be flagged or rewritten."""
    from src.ai_agent.commentary_cleanup import _apply_mart_vocab_check
    from src.ai_agent.llm.schemas import CommentarySlot
    commentary = {
        "slot_x": CommentarySlot(
            slot_id="slot_x",
            headline="vs_band 731-830 is the loser at -44 bps.",
            body="And 530-549 leads gainers at +33 bps. Filler filler filler.",
        ),
    }
    mart_vocab = {"vs_band": {"530-549", "731-830"}}
    touched = _apply_mart_vocab_check(["slot_x"], commentary, mart_vocab)
    assert touched == 0
    assert commentary["slot_x"].noise_flags == []


def test_cleanup_build_mart_vocab_pulls_unique_dim_values():
    """build_mart_vocab must read pkg.facts.segment_trend and produce
    {dim → unique str values} for each dim."""
    from src.ai_agent.commentary_cleanup import build_mart_vocab
    pkg = _pkg_for_llm_tests()
    vocab = build_mart_vocab(pkg)
    # Fixture has a vs_band dim with at least one value
    assert isinstance(vocab, dict)
    assert all(isinstance(v, set) for v in vocab.values())


def test_fig_to_base64_times_out_on_hung_render(monkeypatch):
    """A hung kaleido render must NOT freeze the pipeline. We monkey-patch
    `fig.to_image` to sleep past the timeout and confirm `fig_to_base64`
    returns None within the timeout window instead of waiting forever.

    Matches the 2026-06-17 incident where chart 11 of 12 deadlocked
    kaleido and the pipeline silently hung for 16 minutes."""
    import time as _time
    from src.ai_agent.report import chart_builder

    class _SlowFig:
        def to_image(self, *_, **__):
            _time.sleep(60)             # would block 60s without timeout
            return b"never-returned"

    # Tighten the per-chart timeout so the test runs in seconds, not 30s.
    monkeypatch.setattr(chart_builder, "_CHART_RENDER_TIMEOUT", 1)

    t0 = _time.monotonic()
    result = chart_builder.fig_to_base64(_SlowFig(), name="hung_chart_test")
    elapsed = _time.monotonic() - t0

    assert result is None, "hung render must produce a None placeholder, not block"
    # 1s timeout + small overhead; must NOT be anywhere near the 60s sleep
    assert elapsed < 5, f"timeout did not fire: took {elapsed:.1f}s"


def test_fig_to_base64_propagates_name_on_failure(caplog):
    """The name passed to fig_to_base64 must show up in logs so the next
    failed run pinpoints WHICH chart died."""
    import logging
    from src.ai_agent.report import chart_builder

    class _BrokenFig:
        def to_image(self, *_, **__):
            raise RuntimeError("simulated kaleido crash")

    caplog.set_level(logging.WARNING)
    out = chart_builder.fig_to_base64(_BrokenFig(), name="slice_demo_x")
    assert out is None
    assert any("slice_demo_x" in rec.message for rec in caplog.records)


def test_plotly_safe_escapes_dollar_in_annual_fee():
    """Plotly/Kaleido treats `$X$Y` as MathJax math mode and renders
    only the formula fragment ('0/' instead of '$0 / $0'). The escape
    helper must replace every `$` with the HTML entity `&#36;` so
    Plotly displays the dollar without triggering MathJax."""
    from src.ai_agent.report.chart_builder import _plotly_safe
    assert _plotly_safe("$0 / $0") == "&#36;0 / &#36;0"
    assert _plotly_safe("$95 / $95") == "&#36;95 / &#36;95"
    assert _plotly_safe("Other") == "Other"          # no-op for non-$ text
    assert _plotly_safe(None) == ""                  # safe on None
    assert _plotly_safe(530) == "530"                # int/numeric tolerated


def test_combo_label_escapes_dollars_in_dim_values():
    """`_combo_label` builds the top_combo_movers y-axis labels. Any
    dim_value containing `$` must be escaped so the bar's row label
    shows the full 'annual_fee=$0 / $0 × ...' string instead of
    Plotly's mangled 'annual_fee= 0/...'."""
    from src.ai_agent.report.chart_builder import _combo_label
    class _M:
        dim_values = {"annual_fee": "$0 / $0", "times_mailed_12mo_cnt": 9}
    label = _combo_label(_M())
    assert "&#36;0 / &#36;0" in label
    assert "annual_fee" in label
    assert "times_mailed_12mo_cnt=9" in label


def test_self_contradictory_scope_filter_catches_actual_findings():
    """The filter must catch the exact wording the global auditor emitted
    in production runs — 'different timeframe', 'different cohort',
    'its own scope' — even though the model parrots the SCOPE WINDOW
    rule and then violates it."""
    from src.ai_agent.llm.auditor import _is_self_contradictory_scope_finding, AuditIssue
    cases_drop = [
        # Real example from 20260617T104136:
        "Cross-section conflict: NRR +2.39 bps MoM contradicts 'NRR +40 bps' over a different timeframe in section_a_summary.",
        "Big Mac highlights 601-639 uptick but Section D omits this — different cohort scope.",
        "section_a and section_d cite NRR with separate scope assumptions.",
        "Different windows are at play here.",
        "Conflict between A and F across different time windows.",
        "Each section uses its own cohort, no real conflict.",
    ]
    for txt in cases_drop:
        iss = AuditIssue(severity="error", issue=txt, affected_slot="", suggestion="")
        assert _is_self_contradictory_scope_finding(iss), \
            f"filter must drop: {txt!r}"

    cases_keep = [
        "Section A NRR +25 bps but Section F NRR -5 bps over the same MoM window.",
        "Section B and Section D both report mix shifts without a unified discussion.",
        "Stylistic redundancy across sections.",
        "Section A's headline NRR conflicts with overall_mom facts.",
    ]
    for txt in cases_keep:
        iss = AuditIssue(severity="error", issue=txt, affected_slot="", suggestion="")
        assert not _is_self_contradictory_scope_finding(iss), \
            f"filter must keep: {txt!r}"


def test_audit_global_drops_self_contradictory_finding(monkeypatch):
    """End-to-end: when the global auditor LLM returns a self-contradictory
    'different timeframe' conflict, audit_global must drop it before
    the renderer sees it."""
    from src.ai_agent.llm.auditor import audit_global, AuditIssue, GlobalAuditReport
    pkg = _pkg_for_llm_tests()
    pkg.commentary = {
        "section_a_summary": __import__("src.ai_agent.llm.schemas",
            fromlist=["CommentarySlot"]).CommentarySlot(
            slot_id="section_a_summary",
            headline="Section A NRR moved",
            body="Body content " * 5,
        ),
    }

    class StubClient:
        def generate_structured(self, *, system, user, schema):
            # Return one self-contradictory conflict + one real warning.
            return GlobalAuditReport(issues=[
                AuditIssue(
                    severity="error",
                    issue=("Cross-section conflict between overall_combo and "
                           "section_a_summary: NRR +2.39 bps MoM contradicts "
                           "40 bps over a different timeframe."),
                    affected_slot="",
                    suggestion="",
                ),
                AuditIssue(
                    severity="warning",
                    issue="Real redundancy across Section B and Section D mix shifts.",
                    affected_slot="",
                    suggestion="",
                ),
            ])

    kept = audit_global(pkg, pkg.commentary, {}, StubClient())
    # The self-contradictory one was dropped; only the real warning remains.
    assert len(kept) == 1
    assert kept[0].severity == "warning"
    assert "redundancy" in kept[0].issue.lower()


def test_p0_clean_audit_text_normalizes_and_rewrites():
    """LLM-authored audit text ('Section B highlights $95/$95 due to
    discontinuation') must come out normalized + descriptive: spaced
    fees, no causal phrase."""
    from src.ai_agent.llm.auditor import _clean_audit_text
    inp = ("Narrative gap: Section B summary highlights $95/$95 as the "
           "dominant mix driver due to the discontinuation of the test, "
           "driven by the cutoff change in $75/$99.")
    out = _clean_audit_text(inp)
    assert "$95 / $95" in out
    assert "$75 / $99" in out
    assert "$95/$95" not in out
    assert "$75/$99" not in out
    assert "due to" not in out.lower()
    assert "driven by" not in out.lower()
    # The triplet is preserved if present
    tri = _clean_audit_text("Continuous-Learning $0/$75/$95 cohort holds.")
    assert "$0/$75/$95" in tri


def test_p0_clean_audit_text_handles_empty():
    """Empty strings must not crash and must come back unchanged."""
    from src.ai_agent.llm.auditor import _clean_audit_text
    assert _clean_audit_text("") == ""
    assert _clean_audit_text(None) is None


def test_p0_clean_audit_issue_returns_normalized_copy():
    """`_clean_audit_issue` runs both rewriter + normalizer on `issue`
    and `suggestion` fields and returns a new AuditIssue."""
    from src.ai_agent.llm.auditor import _clean_audit_issue, AuditIssue
    iss = AuditIssue(
        severity="warning",
        issue="Section B highlights $95/$95 due to the test",
        affected_slot="section_b_summary",
        suggestion="Prefix body with 'XPM unavailable' due to availability gap",
    )
    out = _clean_audit_issue(iss)
    assert "$95 / $95" in out.issue
    assert "due to" not in out.issue.lower()
    assert "due to" not in out.suggestion.lower()
    assert "coincides with" in out.suggestion.lower()


def test_p1d_topic_scope_rule_in_global_auditor_prompt():
    """Global auditor must NOT demand cross-section topic coverage —
    Section F is calibration, not NRR; flagging F for missing NRR is
    the actual false positive in the last run."""
    from src.ai_agent.llm.auditor import _GLOBAL_AUDIT_SYSTEM
    assert "TOPIC SCOPE" in _GLOBAL_AUDIT_SYSTEM, \
        "TOPIC SCOPE rule missing from global auditor prompt"
    # The remits must be named so the model knows what each section is FOR
    for tag in ["Section A", "Section F", "Section D"]:
        assert tag in _GLOBAL_AUDIT_SYSTEM, f"section remit list missing {tag}"
    # The exact false positive that triggered this fix is named
    assert "NRR" in _GLOBAL_AUDIT_SYSTEM and "calibration" in _GLOBAL_AUDIT_SYSTEM, \
        "Section F is-not-NRR clarification missing"


def test_p1d_global_auditor_prompt_has_scope_window_rule():
    """Global auditor must explicitly explain that different scopes
    (overall vs combo vs cohort) are NOT cross-section conflicts —
    the #1 false-positive in the last run."""
    from src.ai_agent.llm.auditor import _GLOBAL_AUDIT_SYSTEM
    assert "SCOPE WINDOW" in _GLOBAL_AUDIT_SYSTEM, \
        "scope-window rule missing from global auditor prompt"
    assert "overall NRR" in _GLOBAL_AUDIT_SYSTEM \
            or "overall vs a single-combo" in _GLOBAL_AUDIT_SYSTEM, \
        "scope rule must give the overall-vs-combo example by name"
    assert "all three to match" in _GLOBAL_AUDIT_SYSTEM.lower(), \
        "scope rule must require metric+scope+window all to match"


def test_paf_lint_vocab_drift_skips_dims_not_in_mart_vocab():
    """If caller didn't include a dim in mart_vocab (e.g. flag columns
    that don't need vocab checks), the linter just skips it rather
    than flagging every flag value as drift."""
    from src.ai_agent.paf.matcher import lint_vocab_drift
    events = [_make_event("PAF-with-flag", scopes=[
        _make_scope("seg", prclosure_flag=["1"], vs_band=["550-600"]),
    ])]
    mart_vocab = {"vs_band": {"550-600"}}  # no prclosure_flag entry
    report = lint_vocab_drift(events, mart_vocab)
    assert report["out_of_vocab"] == []
    assert report["events_with_drift"] == 0


# ----------------------------------------------------------------- helpers


def _is_empty_trend(rows) -> bool:
    return not rows or all(r.volume in (None, 0) for r in rows)
