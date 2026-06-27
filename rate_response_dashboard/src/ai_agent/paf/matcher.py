"""PAF event ↔ mart-mover matcher (Stage 3b, deterministic, no LLM).

The extractor (Stage 3a) keeps PAF wording verbatim — `vs_band='660-730'`
stays `'660-730'`, even when the SAS rollup mart only buckets into
'640-700' and '701-730'. The matcher is the layer that reconciles
this vocabulary gap at attribution time:

  • For range-valued dims (vs_band, times_mailed_12mo_cnt): a PAF
    value matches a mart value when their numeric ranges OVERLAP.
    E.g. PAF '660-730' overlaps mart '640-700' (common: 660-700) and
    mart '701-730' (common: 701-730). PAF '731+' overlaps '731-830'.

  • For categorical dims (annual_fee, Prospect_type, scorecard, flags):
    string equality. The mart's value must appear in the scope's
    `values` list.

  • A SCOPE matches a mover iff EVERY dim_filter in the scope matches
    (AND). An EVENT matches a mover iff ANY of its scopes match (OR).
    External events (no scopes) match every mover — they apply to the
    whole report.

The matcher never raises. Malformed range strings fall back to string
equality so bad data degrades gracefully rather than producing tracebacks.
"""
from __future__ import annotations

import logging
import re
from typing import Iterable

from .schemas import DimFilter, PAFEvent, SegmentScope


log = logging.getLogger(__name__)


# Dims whose values are numeric ranges (overlap semantics).
# Add to this set when new range-valued dims appear in the mart.
_RANGE_DIMS = {"vs_band", "times_mailed_12mo_cnt"}

# Sentinel for open-ended upper bound ("731+", ">=550"). Large enough to
# subsume any real credit-score / count value the business would mail.
_UPPER_INF = 99_999


# ============================================================================
# Range parsing
# ============================================================================


_RANGE_RE = re.compile(
    r"""^\s*
        (?:
            (?P<low>\d+)\s*[-–—]\s*(?P<high>\d+)           # 550-600 (any dash)
          | (?P<plus>\d+)\s*\+                              # 731+
          | (?P<lte_op><=)\s*(?P<lte>\d+)                   # <=600
          | (?P<gte_op>>=)\s*(?P<gte>\d+)                   # >=550
          | (?P<single>\d+)                                 # bare integer
        )
        \s*$""",
    re.VERBOSE,
)


def parse_range(s: str) -> tuple[int, int] | None:
    """Parse a range string into (low, high) inclusive. Returns None on
    anything we don't recognize; callers fall back to string equality.

    Accepts:
      '550-600' / '550–600' / '550—600'   → (550, 600)
      '731+'                              → (731, _UPPER_INF)
      '<=600'                             → (0, 600)
      '>=550'                             → (550, _UPPER_INF)
      '601'                               → (601, 601)
    Rejects (returns None):
      'VS3', 'TM0-1' (with letter prefix), 'foo', empty, None
    """
    if not isinstance(s, str) or not s.strip():
        return None
    m = _RANGE_RE.match(s)
    if not m:
        return None
    if m.group("low") is not None:
        return (int(m.group("low")), int(m.group("high")))
    if m.group("plus") is not None:
        return (int(m.group("plus")), _UPPER_INF)
    if m.group("lte") is not None:
        return (0, int(m.group("lte")))
    if m.group("gte") is not None:
        return (int(m.group("gte")), _UPPER_INF)
    if m.group("single") is not None:
        n = int(m.group("single"))
        return (n, n)
    return None


def ranges_overlap(a: str, b: str) -> bool:
    """True iff the two range strings share at least one integer point.

    Falls back to string equality when either side fails to parse — so a
    PAF value like 'TM0-1' that the extractor passed through verbatim
    will still match a mart value of 'TM0-1' even though we can't
    range-parse it.
    """
    pa, pb = parse_range(a), parse_range(b)
    if pa is None or pb is None:
        return a == b
    a_lo, a_hi = pa
    b_lo, b_hi = pb
    return a_lo <= b_hi and b_lo <= a_hi


# ============================================================================
# Filter / scope / event matching
# ============================================================================


def _normalize_categorical(s: str) -> str:
    """Normalize a categorical dim value before comparison.

    Strips whitespace around '/' so '$75 / $99' (the real mart format)
    matches '$75/$99' (the older PAF cache format) and vice versa. PAF
    extractor cache files written before the prompt normalization may
    contain the no-space form; we don't want them silently un-joinable.
    Idempotent — re-normalizing a normalized string yields the same.
    """
    if not isinstance(s, str):
        return s
    # Collapse ' / ' or '/ ' or ' /' all to a bare '/'
    return re.sub(r"\s*/\s*", "/", s)


def dim_filter_matches(f: DimFilter, mover_value) -> bool:
    """True iff `mover_value` satisfies one of the values in `f`.

    Range dims (vs_band, times_mailed_12mo_cnt) use numeric overlap.
    Categorical dims (annual_fee, Prospect_type, scorecard) use string
    equality after _normalize_categorical (strips '/' whitespace).
    Flag columns use string equality after str() coercion — so int 1
    in the mart matches '1' in the filter."""
    if mover_value is None:
        return False
    mover_str = str(mover_value)
    if f.dim_name in _RANGE_DIMS:
        return any(ranges_overlap(v, mover_str) for v in f.values)
    # Categorical match — normalize both sides so '$75 / $99' ≡ '$75/$99'
    mover_norm = _normalize_categorical(mover_str)
    return any(_normalize_categorical(v) == mover_norm for v in f.values)


def scope_matches_mover(scope: SegmentScope, mover: dict) -> bool:
    """True iff EVERY dim_filter in the scope matches the mover. An
    empty `dim_filters` list (shouldn't happen — schema enforces >=1)
    is treated as no-match so empty scopes can't false-positive."""
    if not scope.dim_filters:
        return False
    for f in scope.dim_filters:
        if not dim_filter_matches(f, mover.get(f.dim_name)):
            return False
    return True


def event_matches_mover(event: PAFEvent, mover: dict) -> tuple[bool, SegmentScope | None]:
    """True/which-scope. External events (no scopes) match every mover
    (report-wide applicability) and return (True, None)."""
    if not event.affected_scopes:
        return True, None
    for scope in event.affected_scopes:
        if scope_matches_mover(scope, mover):
            return True, scope
    return False, None


def match_movers(
    events: Iterable[PAFEvent], mover: dict,
) -> list[tuple[PAFEvent, SegmentScope | None]]:
    """Return every PAFEvent that the given mover satisfies, paired with
    the matching scope (or None for report-wide externals).

    `mover` is a flat dict of {dim_name: dim_value}. Caller is responsible
    for assembling it from a mart row — pass only the dim keys the PAF
    schema recognizes; extras are ignored.

    Order of returned tuples follows the order in `events` so the
    commentary writer's citation order is stable."""
    out: list[tuple[PAFEvent, SegmentScope | None]] = []
    for ev in events:
        matched, scope = event_matches_mover(ev, mover)
        if matched:
            out.append((ev, scope))
    return out


# ============================================================================
# Out-of-vocab linter — surface mart/PAF vocabulary drift
# ============================================================================


def lint_vocab_drift(
    events: Iterable[PAFEvent],
    mart_vocab: dict[str, set[str]],
) -> dict:
    """Find PAF values whose dim/value the mart can't see.

    For each scope filter, check whether ANY mart value for that dim
    is reachable from the PAF value:
      • range dim (vs_band, times_mailed_12mo_cnt): use range overlap
      • categorical dim: use string equality

    A PAF value with zero mart hits goes into the out-of-vocab list.

    `mart_vocab` is {dim_name → set of unique mart values for that dim}.
    Caller builds it from the rollup mart (e.g. via
    `df['vs_band'].unique().to_list()`).

    Returns:
      {
        'out_of_vocab': [
          {event_id, scope_label, dim_name, paf_value},  ...
        ],
        'events_with_drift': N,
        'unique_drift_values': {dim_name: [paf_value, ...]},
      }
    """
    findings: list[dict] = []
    drift_per_dim: dict[str, set[str]] = {}

    for ev in events:
        for scope in ev.affected_scopes:
            for f in scope.dim_filters:
                if f.dim_name not in mart_vocab:
                    # mart doesn't have this dim at all — skip rather than
                    # flood the report (likely a flag column the lint
                    # caller intentionally omitted)
                    continue
                mart_values = mart_vocab[f.dim_name]
                for paf_v in f.values:
                    if _value_has_mart_hit(f.dim_name, paf_v, mart_values):
                        continue
                    findings.append({
                        "event_id": ev.event_id,
                        "scope_label": scope.label,
                        "dim_name": f.dim_name,
                        "paf_value": paf_v,
                    })
                    drift_per_dim.setdefault(f.dim_name, set()).add(paf_v)

    return {
        "out_of_vocab": findings,
        "events_with_drift": len({x["event_id"] for x in findings}),
        "unique_drift_values": {k: sorted(v) for k, v in drift_per_dim.items()},
    }


def _value_has_mart_hit(dim_name: str, paf_v: str, mart_values: set[str]) -> bool:
    """True iff at least one mart value would match this PAF value."""
    if dim_name in _RANGE_DIMS:
        return any(ranges_overlap(paf_v, mv) for mv in mart_values)
    return paf_v in mart_values
