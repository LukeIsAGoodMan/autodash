"""Prediction-model registry — single source of truth.

To add a new prediction model (e.g. a future XPM07, MLM, or any other
expected-response scorer), edit just THIS file plus add the matching
fields to `KPIRow` in `facts.py`. Everything else — calibration chart
colours, action-items, model_compare iteration, calibration trend
construction — auto-picks up the new model from the `MODELS` list.

Recipe to add a new model (full checklist also in HANDOFF.md):

  1. Open `src/ai_agent/facts.py`. In `class KPIRow` add two `float | None`
     fields: `expected_rr_<your_model_lower>` and `ae_<your_model_lower>`.
     Convention: snake_case lowercased model name.

  2. Open THIS file (`src/ai_agent/models.py`). Append one `ModelDef(...)`
     entry to `MODELS` with: short uppercase `name`, a hex `chart_color`,
     the two KPIRow field names you just added, and the mart column name
     SAS emits for expected responses. Set `is_always_available=False`
     if the mart can legitimately have months where this model has no
     data (uses the `has_<model>` flag on `ReportFacts`).

  3. That's it. Re-run tests. The calibration chart will pick up your
     model's line. action_items will check it for missing-data follow-ups.
     model_compare will build a CalibrationPoint per month.

To REMOVE a model: comment out its `ModelDef(...)` entry, OR delete it
plus the matching KPIRow fields. Nothing else needs to be touched.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from .facts import ReportFacts


@dataclass(frozen=True)
class ModelDef:
    """Registered prediction model.

    Fields:
      name: short uppercase id used in chart legends, action items,
            CalibrationPoint.model. Keep ASCII letters/digits only.
      chart_color: hex color string (#1a4d8c) for the calibration line.
      expected_rr_field: KPIRow attribute name carrying this model's
            expected response rate per month.
      ae_field: KPIRow attribute name carrying this model's A/E ratio
            per month.
      mart_expected_rr_col: which mart column SAS writes the model's
            expected_responses sum into. Used by snapshot_builder if
            it's reading directly. `None` means "computed downstream".
      mart_ae_col: which mart column carries `actual_vs_expected` for
            this model (used by model_compare to build the calibration
            trend). Convention is `actual_vs_expected_<name lowercased>`.
            `None` means model has no calibration line in Section F.
      is_always_available: when False, snapshot_builder + downstream
            checks consult `ReportFacts.has_<name_lower>` to decide
            whether this model has data for a given month.
      available_predicate: optional callable
            `(facts: ReportFacts, month: str) -> bool` for a custom
            availability rule when the simple `is_always_available`
            switch isn't enough. Defaults to `None` and the simple
            switch is used. Most models don't need this.
    """
    name: str
    chart_color: str
    expected_rr_field: str
    ae_field: str
    mart_expected_rr_col: Optional[str] = None
    mart_ae_col: Optional[str] = None
    is_always_available: bool = True
    available_predicate: Optional[Callable[["ReportFacts", str], bool]] = None


# ===========================================================================
# Registered models. Order here determines chart legend order and the
# order action_items checks them in. Keep TRM first (it's the production
# headline model in this codebase).
# ===========================================================================
MODELS: list[ModelDef] = [
    ModelDef(
        name="TRM",
        chart_color="#1a4d8c",
        expected_rr_field="expected_rr_trm",
        ae_field="ae_trm",
        mart_expected_rr_col="expected_responses",
        mart_ae_col="actual_vs_expected_trm",
        is_always_available=True,
    ),
    ModelDef(
        name="XPM",
        chart_color="#b3434a",
        expected_rr_field="expected_rr_xpm",
        ae_field="ae_xpm",
        mart_expected_rr_col="expected_responses_xpm",
        mart_ae_col="actual_vs_expected_xpm",
        # XPM is NOT always available — SAS sometimes doesn't run the XPM
        # scorer for a month, in which case ReportFacts.has_xpm is False.
        is_always_available=False,
    ),
    # --- ADD NEW MODELS BELOW THIS LINE ----------------------------------
    # ModelDef(
    #     name="MLM",
    #     chart_color="#2e7a52",
    #     expected_rr_field="expected_rr_mlm",
    #     ae_field="ae_mlm",
    #     mart_expected_rr_col="expected_responses_mlm",
    #     mart_ae_col="actual_vs_expected_mlm",
    #     is_always_available=False,
    # ),
]


# ===========================================================================
# Lookups. Imported wherever code needs to walk the registry — chart_builder,
# action_items, model_compare. Prefer these helpers over the bare MODELS
# list so refactors stay simple.
# ===========================================================================

def get_model(name: str) -> ModelDef | None:
    """Find a registered model by name. Case-sensitive (names are uppercase).
    Returns None when the name isn't registered."""
    for m in MODELS:
        if m.name == name:
            return m
    return None


def model_names() -> list[str]:
    """All registered model names in registration order. Use as the canonical
    iterable for code that walks every model."""
    return [m.name for m in MODELS]


def is_available(model: ModelDef, facts: "ReportFacts", month: str) -> bool:
    """Decide whether `model` has data for `month` according to its rule.

    Resolution order:
      1. Custom predicate, if set.
      2. `is_always_available=True` short-circuits to True.
      3. Otherwise check `facts.has_<name_lower>` flag if it exists,
         falling back to True when no such flag is present (assume
         available unless the facts shape says otherwise).
    """
    if model.available_predicate is not None:
        return bool(model.available_predicate(facts, month))
    if model.is_always_available:
        return True
    flag_attr = f"has_{model.name.lower()}"
    return bool(getattr(facts, flag_attr, True))
