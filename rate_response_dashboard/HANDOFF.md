# Rate Response Dashboard — Analyst Edition Handoff

This branch (`analyst-blank`) is the version you take over. It's the same
report as the LLM version but every AI-written commentary slot has been
replaced with a plain **Observation** textarea the analyst fills in.

The full LLM pipeline still exists elsewhere:
- Branch `agent` — the working LLM-on branch.
- Tag `llm-stable-v1` — the frozen "known good" LLM state at handoff.

Nothing in the LLM code path runs on this branch (`ai_agent.llm.enabled:
false` in `config/config.yaml`). All charts, tables, action items,
executive TL;DR, and reproducibility metadata are pure Python — no
network calls, no API keys required.

---

## 1. First-time setup

```bash
# Clone (or `git checkout analyst-blank` in your existing clone)
cd rate_response_dashboard

# Python 3.11+ recommended. Create a venv:
python -m venv .venv
source .venv/bin/activate      # macOS/Linux
# .venv\Scripts\activate       # Windows PowerShell

pip install -r requirements.txt

# Sanity check — this should print "151 passed, 5 skipped":
python -m pytest tests/test_ai_agent.py -q
```

---

## 2. Where things live (map before you dig)

```
src/ai_agent/
  models.py                   ← prediction-model registry (TRM, XPM, ...)
  report/
    sections.py               ← section registry (which blocks appear + order)
    templates/
      report.html.j2          ← main shell: <head>, macros, header, footer
      sections/
        tldr.html.j2          ← Executive TL;DR block
        action_items.html.j2  ← Action items checklist
        data_quality.html.j2  ← Data quality & maturity summary
        section_a.html.j2     ← A. Headline KPIs & overall trend
        section_b.html.j2     ← B. Slice analyses
        section_c.html.j2     ← C. Big Mac cohort drill-down
        section_d.html.j2     ← D. Top combination movers (MoM + YoY)
        section_e.html.j2     ← E. Model catch (per registered model)
        section_f.html.j2     ← F. Calibration (per registered model)
        appendix.html.j2      ← Appendix (PAF table, config snapshot)
    chart_builder.py          ← Plotly figures → base64 PNGs
    renderer.py               ← passes pkg + sections + models into template
  action_items.py             ← deterministic follow-up extractor
  tldr.py                     ← deterministic 3-bullet executive summary
  orchestrator.py             ← top-level: mart → ReportPackage
  facts.py                    ← dataclasses (ReportFacts, KPIRow, ...)
  ...
config/config.yaml            ← runtime config (paths, thresholds, LLM=off)
tests/test_ai_agent.py        ← the test suite
```

Whenever you're not sure "where does this thing live", `grep -rn <keyword>
src/` almost always finds it in 1 second. The tree is small (~15 Python
files).

---

## 3. How to run the report

The report is produced when the dashboard's **AI Report** tab kicks it
off (`dashboard/callbacks_ai.py` → `orchestrator.build_report_package`
→ `report.renderer.render_html`).

Standalone quick check from a Python REPL:

```python
from src.ai_agent import orchestrator
from src.ai_agent.report.renderer import render_html
import yaml
with open("config/config.yaml") as f:
    cfg = yaml.safe_load(f)
pkg = orchestrator.build_report_package(cfg, target_month="2026-05")
html = render_html(pkg)
open("/tmp/preview.html", "w").write(html)
```

Open `/tmp/preview.html` in a browser. Every Observation textarea is
editable; charts render as embedded PNGs.

---

## 4. **How to add a section (block) to the report**

Say you want a new section **G. Mailing efficiency**.

### Step 1 — create the section template

Copy an existing simple section as your starting point:

```bash
cp src/ai_agent/report/templates/sections/section_c.html.j2 \
   src/ai_agent/report/templates/sections/section_g.html.j2
```

Edit `sections/section_g.html.j2`:

```jinja
{# G. Mailing efficiency — how expensive was each responder this month #}
<section>
  <h2>G. Mailing efficiency</h2>
  {{ audit_banner('G') }}
  {{ section_summary('section_g_summary') }}
  <p>Your prose or table goes here.</p>

  {# If you built a new chart for this section, refer to it by key: #}
  {{ chart('mailing_efficiency') }}

  {# Tables: just plain HTML tables, or loop over pkg.<something> #}
</section>
```

Rules of thumb:
- Wrap the whole thing in `<section> ... </section>`.
- The heading is `<h2>` — matches the other sections' style.
- `audit_banner('G')` shows LLM audit banners in the LLM version; on
  this branch it's always empty and renders nothing.
- `section_summary('section_g_summary')` renders the analyst Observation
  textarea. The slot id `section_g_summary` is just a unique name — pick
  anything, it becomes the textarea's `name` attribute.
- `chart('mailing_efficiency')` looks up an entry in `pkg.charts` and
  renders it. If you don't have a chart, just skip this call.

### Step 2 — register the section

Open `src/ai_agent/report/sections.py`. Add ONE entry to `SECTIONS`,
in the position you want the section to appear:

```python
SECTIONS: list[Section] = [
    Section(id="tldr",         template="sections/tldr.html.j2"),
    Section(id="action_items", template="sections/action_items.html.j2"),
    Section(id="data_quality", template="sections/data_quality.html.j2"),
    Section(id="A",            template="sections/section_a.html.j2"),
    Section(id="B",            template="sections/section_b.html.j2"),
    Section(id="C",            template="sections/section_c.html.j2"),
    Section(id="D",            template="sections/section_d.html.j2"),
    Section(id="E",            template="sections/section_e.html.j2"),
    Section(id="F",            template="sections/section_f.html.j2"),
    Section(id="G",            template="sections/section_g.html.j2"),  # <-- NEW
    Section(id="appendix",     template="sections/appendix.html.j2"),
]
```

That's it. The main template iterates over `SECTIONS`, includes each
one in order. Reordering is drag-and-drop within the list.

### Step 3 (only if you added a chart) — register the chart

Open `src/ai_agent/orchestrator.py`, find the `fixed` list inside
`_build_charts` (around line 200). Add your chart key + a lambda that
builds the base64 PNG:

```python
fixed = [
    ...
    ("top_combo_movers_yoy", lambda: chart_builder.top_combo_movers_yoy_chart(combos)),
    ("mailing_efficiency",   lambda: chart_builder.mailing_efficiency_chart(pkg)),  # <-- NEW
]
```

Then add a `mailing_efficiency_chart(...)` function to
`src/ai_agent/report/chart_builder.py` — pattern-match one of the
existing chart functions.

### Step 4 — run the tests

```bash
python -m pytest tests/test_ai_agent.py -q
```

`test_sections_registry_files_resolve` will fail if you registered a
section pointing at a template that doesn't exist yet — that's the
early warning to protect against typos.

### How to REMOVE a section

Delete the entry from `SECTIONS`. The template file can stay in
`sections/` (it just won't be invoked) or be deleted. Nothing else needs
to change.

### How to REORDER sections

Move entries up/down in the `SECTIONS` list. Order in the list = order
on the page.

---

## 5. **How to add a new prediction model (XPM07, MLM, ...)**

The registry pattern lets you add a model by editing exactly **2 files**:

### Step 1 — add the KPIRow fields

Open `src/ai_agent/facts.py`. In `class KPIRow` (around line 40), add
two `float | None` fields with the naming convention
`expected_rr_<lower>` and `ae_<lower>`:

```python
class KPIRow:
    ...
    expected_rr_trm: float | None
    expected_rr_xpm: float | None
    expected_rr_mlm: float | None    # <-- NEW
    ae_trm: float | None
    ae_xpm: float | None
    ae_mlm: float | None             # <-- NEW
```

(Note: `snapshot_builder.py` reads these fields from the mart. If your
mart doesn't yet have the columns SAS emits, you'll get `None` — which
is expected until SAS ships the data.)

### Step 2 — add the ModelDef

Open `src/ai_agent/models.py`. Append ONE `ModelDef(...)` entry to
`MODELS`:

```python
MODELS: list[ModelDef] = [
    ModelDef(name="TRM", chart_color="#1a4d8c",
             expected_rr_field="expected_rr_trm", ae_field="ae_trm",
             mart_expected_rr_col="expected_responses",
             mart_ae_col="actual_vs_expected_trm",
             is_always_available=True),
    ModelDef(name="XPM", chart_color="#b3434a",
             expected_rr_field="expected_rr_xpm", ae_field="ae_xpm",
             mart_expected_rr_col="expected_responses_xpm",
             mart_ae_col="actual_vs_expected_xpm",
             is_always_available=False),
    ModelDef(name="MLM", chart_color="#2e7a52",                      # <-- NEW
             expected_rr_field="expected_rr_mlm", ae_field="ae_mlm",
             mart_expected_rr_col="expected_responses_mlm",
             mart_ae_col="actual_vs_expected_mlm",
             is_always_available=False),
]
```

### Step 3 — done. Run tests.

```bash
python -m pytest tests/test_ai_agent.py -q
```

Everything downstream reads from `MODELS`:
- `chart_builder.calibration_trend` — adds an MLM line to Section F chart
- `action_items._from_calibration_gaps` — checks MLM latest-month
  availability and files a `MLM decile mart missing for <month>` action
  item when SAS hasn't shipped it
- `model_compare._calibration_trend` — builds a CalibrationPoint per
  month for MLM using `mart_ae_col`
- `model_catch.compute` — computes MLM verdicts alongside TRM/XPM
- Section E template — auto-adds an "MLM verdicts:" chip row and two
  columns (`MLM expected Δ`, `MLM`) to the per-mover table
- Section F template — the calibration chart line for MLM is auto-added

### How to REMOVE a model

Comment out (or delete) its `ModelDef(...)` entry in `MODELS`. The
KPIRow fields can stay unused (they're just `None`) or be deleted.

### `is_always_available=False` — what does this control?

Some models don't run every month (SAS may skip a month for XPM). When
`False`, the code checks `maturity[month].has_<name lowercased>` (e.g.
`has_xpm`) before treating the mart column as valid. When `True`, the
model is assumed to have data every month.

If your model has a more complex availability rule (e.g. "only for
months after 2026-01"), set `available_predicate=lambda facts, month:
month >= '2026-01'` on the ModelDef.

---

## 6. Config snapshot (`config/config.yaml`)

The important knobs a non-technical maintainer might want to tweak:

| Key | What it does |
|---|---|
| `ai_agent.llm.enabled` | Must be `false` on this branch. |
| `ai_agent.big_mac` | Filter rule defining the "untouched baseline" cohort in Section C. |
| `ai_agent.combinations.min_combo_volume` | Volume floor for Section D's mover ranking (drops noisy small cells). |
| `ai_agent.combinations.top_k` | How many gainers/losers per direction to show in Section D. |
| `ai_agent.chart_lookback_months` | How many months of history to include in the slice charts (Section B). |
| `dashboard.small_cell_threshold` | Row-count floor for other tables. |
| `mart.maturity_threshold_months` | Months from now considered "still maturing". |

---

## 7. Committing your changes

Standard workflow:

```bash
# See what you changed
git status
git diff

# Stage the specific files (avoid `git add .` — safer to name each)
git add src/ai_agent/models.py
git add src/ai_agent/report/sections.py
git add src/ai_agent/report/templates/sections/section_g.html.j2

# Commit with a short message
git commit -m "add Section G: mailing efficiency"

# Push
git push
```

If tests fail after your change:
1. Read the failure — it usually points at the exact line.
2. `sections.py` registry: `test_sections_registry_files_resolve` checks
   every entry points at a real file.
3. `models.py` registry: `test_models_registry_well_formed` catches
   naming-convention slips (lowercase field names, hex color, etc.).
4. Model_catch: `test_model_catch_summary_buckets_each_row` verifies
   every registered model has a full verdict-count bucket.

---

## 8. Where to find things when you're stuck

- **All test names**: `python -m pytest tests/test_ai_agent.py --collect-only`
- **What a helper does**: search the code — `grep -rn 'def <helper_name>' src/`
- **The rendered HTML output**: run the standalone snippet in Section 3;
  open the output in a browser.
- **Chart failed to render**: check the log; `fig_to_base64` swallows
  render errors and logs a warning with the chart's `name`.
- **Section didn't appear**: verify the `Section(...)` entry in
  `sections.py` and that the template file at that path exists.
- **Model didn't appear in Section E/F**: check `models.MODELS` — must
  be TRM-style all-caps name, hex color, KPIRow field names present.

---

## 9. Contact points

- Original architecture / LLM branch: see `git log --oneline agent`.
- Frozen "known-good LLM state": `git show llm-stable-v1`.
- Memory (this project's rolling notes): `~/.claude/projects/-Users-hq-dev-claudecode/memory/rate_response_dashboard_state.md`.

Good luck — the shape is deliberately small and boring. If something
feels magic, it probably isn't; grep will find it.
