"""Report section registry — single source of truth for what shows up
in the rendered HTML and in what order.

To ADD a new section to the report (e.g. a "G. Mailing efficiency" block):

  1. Create a new Jinja template at
     `src/ai_agent/report/templates/sections/section_g.html.j2`. Look
     at the existing per-section templates as a reference — each one
     wraps itself in `<section> ... </section>` and owns its own `<h2>`
     header and visibility check.

  2. Open THIS file and append one `Section(...)` entry to the
     `SECTIONS` list at the position you want it rendered (the order
     here IS the order on the page).

  3. If the new section needs a chart, also:
     a. add a builder function to `src/ai_agent/report/chart_builder.py`
        following the pattern of e.g. `calibration_trend`,
     b. register the chart in `src/ai_agent/orchestrator.py` inside
        the `_build_charts` `fixed` list — that wires the base64 PNG
        into `pkg.charts['<key>']` which your template can read via
        the `chart('<key>')` macro.

To REMOVE a section: comment out (or delete) its `Section(...)` entry
in `SECTIONS`. The template file and any chart wiring can be left in
place; they simply won't be invoked.

To REORDER sections: move entries up/down inside `SECTIONS`. The order
of entries IS the rendered order.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Section:
    """One renderable block in the report.

    `id` is a short slug used in logs and tests (never rendered).
    `template` is the relative path under `src/ai_agent/report/templates/`
    pointing at this section's Jinja file. The file owns its own
    `<section>...</section>` wrapper, `<h2>` title, and any
    `{% if pkg.... %}` visibility guard."""
    id: str
    template: str


# ===========================================================================
# Registered sections. Order here = render order on the page.
# ===========================================================================
SECTIONS: list[Section] = [
    Section(id="tldr",          template="sections/tldr.html.j2"),
    Section(id="action_items",  template="sections/action_items.html.j2"),
    Section(id="data_quality",  template="sections/data_quality.html.j2"),
    Section(id="A",             template="sections/section_a.html.j2"),
    Section(id="B",             template="sections/section_b.html.j2"),
    Section(id="C",             template="sections/section_c.html.j2"),
    Section(id="D",             template="sections/section_d.html.j2"),
    Section(id="E",             template="sections/section_e.html.j2"),
    Section(id="F",             template="sections/section_f.html.j2"),
    Section(id="appendix",      template="sections/appendix.html.j2"),
    # --- ADD NEW SECTIONS BELOW THIS LINE -----------------------------------
]
