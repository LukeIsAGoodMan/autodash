"""PAF (Performance Action File) PDF integration.

The PAF is the analyst-maintained monthly campaign approval form (PDF).
Its narrative sections explicitly call out tests, rollouts, selection
changes, and policy changes that drive month-over-month movement —
exactly the causal evidence the commentary writer needs to escape its
"no causal language" constraint.

Stage 3 pipeline:
  reader.py     PDF on disk    → raw text
  extractor.py  text + month   → list[PAFEvent]   (LLM call)
  cache.py     (hash, results) → reuse instead of re-extracting
  loader.py     target_month   → cached events for that month
  matcher.py    movers + events→ which events explain which movers
  schemas.py    PAFEvent shape

Stage 3a (this slice): reader + extractor + cache + tests + filename
parser. Downstream wiring (matcher, prompt integration, audit rules)
lands in Stage 3b / 3c / 3d.
"""
