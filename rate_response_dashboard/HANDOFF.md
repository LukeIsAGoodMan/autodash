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

## 3. Architecture walkthrough — who calls whom

This section is the "read this ONCE" tour. It shows how a click on a
button or a dropdown change turns into pixels on the screen. Every path
is short — the project is deliberately small.

### 3.1 Two independent things live in this repo

There are two products layered on the same mart. They don't share
runtime code paths — they just share the data on disk:

```
                     data/mart/rate_response_rollup/          ← parquet mart (built by SAS → src/build_mart.py)
                              │
              ┌───────────────┴────────────────┐
              │                                │
      DASHBOARD (interactive)            REPORT (one-shot HTML)
      dashboard/app.py                   src/ai_agent/orchestrator.py
              │                                │
      6 tabs (Executive, Pivot, ...)     10 sections (TL;DR ... Appendix)
```

- **Dashboard** is the day-to-day Dash app you serve from a browser.
  Every panel is a callback that re-runs on filter changes.
- **AI Report** is triggered from ONE tab of the dashboard ("AI Report")
  but produces a **self-contained HTML file** the analyst types
  observations into and emails around. Its call chain never touches
  the other dashboard tabs.

You will spend 95% of your time in one or the other — not both. If
you're editing charts on the Pivot tab, you're in `dashboard/` and
`src/metrics.py`. If you're editing the report structure, you're in
`src/ai_agent/` and `src/ai_agent/report/`.

### 3.2 Startup: what happens when you run the app

```
python -m dashboard.app
      │
      ▼
dashboard/app.py::create_app(cfg)      cfg = src/utils.py::load_config()  (reads config/config.yaml)
      │
      ├── register_callbacks(app, cfg)      dashboard/callbacks.py     ← Executive, Pivot, Model, DQ, Export
      ├── register_ai_callbacks(app, cfg)   dashboard/callbacks_ai.py  ← AI Report tab
      └── app.layout = build_layout(cfg)    dashboard/layout.py        ← static tree of Div/Card/Tab
```

`build_layout` returns a big `html.Div(...)` tree. Every element that a
callback later populates has an `id="..."` here — that's how callbacks
find the box to write into.

### 3.3 Dashboard: how a filter change lights up a panel

Every dashboard panel follows the same 4-step choreography:

```
    (user)                     (Dash)                            (your code)
1. Change a dropdown  ─►  Dash detects Input change  ─►  Runs @callback with the new value
                                     │
                                     ▼
                            src/build_mart.read_mart()      ← reads parquet mart (lru_cached)
                                     │
                                     ▼
                            src/metrics.filter_by(...)      ← apply the filter values
                                     │
                                     ▼
                            src/metrics.aggregate_by(...)   ← ONLY place that does sum/sum rates
                                     │
                                     ▼
                            build a table / Plotly figure   ← in the callback
                                     │
                                     ▼
                            return (rows, columns, figure)  ← Dash writes to the id'd containers
```

**The load-bearing rule** is on line 5: rates ALWAYS come from
`sum(numerator) / sum(denominator)`. Never average a rate column. That
rule lives in `src/metrics.py` — every dashboard callback and every
report analysis module goes through `aggregate_by` because of this.

### 3.4 Pivot View specifically — end-to-end

The Pivot View is the tab a user opens most. It lets them pick a row
dim (annual_fee, vs_band, ...), a metric (NRR, board rate, response
rate, expected_rr_trm, ...), a suppression threshold, a color mode,
and 10 filters, and it produces a table + a combo chart.

Files involved:

```
dashboard/layout.py::tab_pivot()          ← declares the tab (dropdowns, table, chart)
dashboard/callbacks.py::_pivot_update     ← the @callback wired to every pivot-* Input
src/build_mart.py::read_mart              ← parquet loader (cached)
src/metrics.py::aggregate_by, filter_by   ← the rate math + filter apply
```

Step-by-step when the user changes any pivot input (row dim, metric,
suppress, filter, ...):

1. **`tab_pivot()`** (in `dashboard/layout.py`) placed these ids on the page:
   `pivot-row-dim`, `pivot-metric`, `pivot-suppress`, `pivot-format`,
   `pivot-color-mode`, `pivot-f-months`, `pivot-f-month-from`,
   `pivot-f-month-to`, `pivot-f-vs`, `pivot-f-scorecard`,
   `pivot-f-prospect`, `pivot-f-rm`, `pivot-f-trm`, `pivot-f-fee`,
   `pivot-f-mailed`.
   Every one is an `Input` on the `_pivot_update` callback.

2. **Dash detects the change** and calls
   **`dashboard/callbacks.py::_pivot_update(row_dim, metric, suppress,
   fmt, color_mode, months, m_from, m_to, vs, sc, prosp, rm, trm, fee,
   mailed)`**.

3. The callback:
   - Loads the mart with `read_mart(cfg["paths"]["mart_dir"])` (lru-
     cached — first call takes ~1s, subsequent calls are instant).
   - Applies each filter via `metrics.filter_by(df, ...)` — a small
     helper that just runs `df.filter(pl.col(...))` for each non-empty
     filter argument.
   - Aggregates by the chosen row dim with `metrics.aggregate_by(df,
     group_dims=[row_dim, "campaign_month"])`. This is the ONLY place
     rates get computed. Adds an "Overall" row (aggregated across all
     values of `row_dim`) so the reader sees per-value AND total.
   - Pivots into wide form and formats each cell per `fmt` and
     `color_mode` (produces `style_data_conditional` for
     `dash_table.DataTable`).
   - Builds a Plotly `Figure` for the combo chart on the same data:
     stacked-bar volume by `row_dim` × line for `metric`. Bars use
     `dashboard.plotly_template.OMNI_PALETTE`.
   - Returns `(data, columns, style_data_conditional, figure,
     range_label)`. Dash writes them into `pivot-table` and
     `pivot-combo-chart`.

**Where to change what:**
- New pivot metric → add to `PCT_METRICS` / `RATIO_METRICS` sets at
  the top of `dashboard/callbacks.py` so formatting picks it up; add
  a `dcc.Dropdown` option in `tab_pivot()`.
- New pivot filter → add another `dcc.Input` / `dcc.Dropdown` in
  `tab_pivot()` with `id="pivot-f-<name>"`, add another `Input` to
  `_pivot_update`, add another `filter_by` call in the body.
- Combo chart looks off → the figure is built inline near the end of
  `_pivot_update`; no external chart module for the dashboard side.

### 3.5 AI Report: click "Generate" → HTML in the iframe

This is the harder chain and the one you'll edit most for the analyst
edition. Skim it, then trace it once with `grep` when you're doing
real work.

```
(user clicks "Generate report")
              │
              ▼
dashboard/callbacks_ai.py::_generate_or_force            ← @callback with Input=ai-generate-btn.n_clicks
              │
              │   target_month = value of ai-month-select
              ▼
src/ai_agent/orchestrator.py::build_report_package(cfg, target_month)
              │
              ├─► src/build_mart.py::read_mart                 ← parquet mart
              ├─► src/ingest_decile.py::read_decile_port_mart  ← portfolio decile mart (may be None)
              ├─► src/ingest_decile.py::read_decile_sc_mart    ← reserved
              ├─► snapshot_builder.load_maturity(cfg)          ← reads the maturity JSON
              │
              ▼
snapshot_builder.build(rollup_df, maturity, cfg)               ← the ONLY module in ai_agent/ that reads the mart
              │
              ▼
        ReportFacts  (dataclass: overall_trend, product_trend, segment_trend, ...)
              │
              ├─► mom_yoy.compute(facts)               → MoMYoYAnalysis (overall_mom, overall_yoy, product_yoy, biggest_movers)
              ├─► mix_analysis.compute(facts)          → MixAnalysis (top_shifts, by_dim)
              ├─► slice_trends.compute(facts, ...)     → SliceTrendBundle (per-dim monthly rows)
              ├─► big_mac.compute(facts, big_mac_cfg)  → BigMacAnalysis (cohort trend, drill, biggest drop/gain)
              ├─► combinations.compute(rollup_df, cfg) → TopCombinationAnalysis (MoM + YoY top gainers/losers)
              ├─► model_catch.compute(facts, mm)       → ModelCatchAnalysis (per-mover verdicts by model)
              └─► model_compare.compute(rollup_df,
                              decile_port, facts)      → ModelComparison (headline rank-order + calibration trend)
              │
              ▼
orchestrator._build_charts(...)                                ← builds ONE base64 PNG per chart key
              │   uses src/ai_agent/report/chart_builder.py    ← 6 fixed + N slice charts
              ▼
        pkg = ReportPackage(facts, mom_yoy, mix, slice_trends, big_mac,
                            combinations, model_catch, model,
                            config_snapshot, charts, commentary={}, ...)
              │
              ▼
   (LLM stage — SKIPPED on this branch because llm.enabled=false)
              │
              ▼
action_items.extract(pkg)   → ordered list of ActionItem (contradicts / fallbacks / calibration gaps / etc.)
tldr.extract(pkg)           → 3-bullet exec summary
              │
              ▼
src/ai_agent/report/renderer.py::render_html(pkg)
              │
              │   pulls sections=SECTIONS and models=MODELS from the registries
              │
              ▼
Jinja2 renders src/ai_agent/report/templates/report.html.j2
              │
              │   The main template body is a loop:
              │       {% for sec in sections %}
              │           {% include sec.template %}     ← per-section file: sections/section_a.html.j2, etc.
              │       {% endfor %}
              │
              │   Per-section templates call the shared macros defined
              │   in the main template:
              │       {{ audit_banner('A') }}   ← empty on this branch (LLM off)
              │       {{ section_summary(...)}} ← renders the analyst Observation <textarea>
              │       {{ chart('overall_combo') }} ← <img src=data:image/png;base64,...>
              │
              ▼
        HTML string (~2 MB with charts inlined as base64)
              │
              ▼
dashboard/callbacks_ai.py writes it into <iframe srcDoc=...>
+ also saves a copy to reports/<timestamp>/report.html
```

**When something is wrong on the report side, ask "which layer?":**

| Symptom | Which layer | File to open |
|---|---|---|
| KPI number is wrong | Analysis layer | The `compute()` in the matching analysis module (mom_yoy, mix_analysis, big_mac, etc.) |
| Rate math is wrong across the whole app | Metrics layer | `src/metrics.py::aggregate_by` — the ONE rate-computation rule |
| Chart looks off / doesn't render | Chart layer | `src/ai_agent/report/chart_builder.py` — one function per chart |
| Wrong text / missing block | Template layer | `src/ai_agent/report/templates/sections/<sec>.html.j2` |
| A section shouldn't be there | Registry | `src/ai_agent/report/sections.py` (SECTIONS list) |
| A model column is missing | Registry | `src/ai_agent/models.py` (MODELS list) + KPIRow fields |
| Follow-up items are wrong | Extractor | `src/ai_agent/action_items.py` |
| Exec bullet is wrong | Extractor | `src/ai_agent/tldr.py` |

### 3.6 Per-module purpose (30-second read each)

**Data plumbing (mart → in-memory):**

| File | Job |
|---|---|
| `src/build_mart.py` | Read/write the partitioned parquet mart. `read_mart()` returns a Polars DataFrame; `list_partition_months()` enumerates available months. |
| `src/ingest_decile.py` | Read the portfolio + scorecard decile marts (used by `model_compare`). Returns `None` when the mart doesn't exist for a month. |
| `src/ingest_rollups.py` | Ingest raw SAS-side rollups → parquet partitions. Only used by the offline ingest job, not at dashboard runtime. |
| `src/metrics.py` | The rate math. `aggregate_by(df, group_dims)` — the ONE place that computes rates. `filter_by(df, ...)` — applies Dash's filter dropdowns. |
| `src/sas_runner.py` | Optional bridge to run SAS macros from Python (used by the offline ingest job on Windows). Not exercised at dashboard runtime. |
| `src/utils.py` | `load_config()` reads `config/config.yaml`. `setup_logging()`. |
| `src/validation.py` | Called after `ingest_rollups` writes a temp parquet — decides atomic-swap vs delete. Never runs at dashboard/report runtime. |

**Analysis modules (ReportFacts → derived facts):**

| File | Job |
|---|---|
| `src/ai_agent/snapshot_builder.py` | ONLY module in `ai_agent/` that reads the mart. Outputs `ReportFacts` (overall trend, product trend, per-dim segment trend, Big Mac cohort trend). Every downstream analysis module operates on this. |
| `src/ai_agent/facts.py` | Every dataclass in the report system (`ReportFacts`, `KPIRow`, `Movement`, `MixShiftRow`, `BigMacAnalysis`, `ComboMovement`, `TopCombinationAnalysis`, `ModelCatchRow`, `ModelCatchAnalysis`, `CalibrationPoint`, `ModelScore`, `ModelComparison`, `ReportPackage`). No logic — just the data shapes. |
| `src/ai_agent/mom_yoy.py` | Computes MoM + YoY deltas for overall + per-product + biggest per-segment movers. Consumed by TL;DR, Section A, and `model_catch`. |
| `src/ai_agent/mix_analysis.py` | Volume-share shifts per dim over MoM. Consumed by Section B mix table. |
| `src/ai_agent/slice_trends.py` | Per-dim monthly KPI slices, trimmed to `chart_lookback_months`. Consumed by Section B slice charts. |
| `src/ai_agent/big_mac.py` | Big Mac cohort drill-down (untouched baseline). Consumed by Section C. |
| `src/ai_agent/combinations.py` | Top 2-way combination movers (MoM + YoY). Consumed by Section D. |
| `src/ai_agent/model_catch.py` | For each big MoM mover, does each registered model's expected NRR track the actual? Consumed by Section E. Iterates `models.MODELS`. |
| `src/ai_agent/model_compare.py` | Headline rank-order + per-model calibration trend from the decile mart. Consumed by Section F. Iterates `models.MODELS`. |
| `src/ai_agent/models.py` | **Prediction-model registry.** Everyone above who touches model-specific fields iterates over `MODELS` here. |

**Post-analysis / narrative (report-side only):**

| File | Job |
|---|---|
| `src/ai_agent/action_items.py` | Deterministic follow-up list. Reads `pkg.commentary` + `pkg.facts` + `pkg.model.calibration_trend` and produces `ActionItem` entries. |
| `src/ai_agent/tldr.py` | 3-bullet exec summary. Reads `pkg.mom_yoy`, `pkg.mix.top_shifts`, `pkg.combinations`, `pkg.action_items`. |
| `src/ai_agent/commentary_cleanup.py` | Post-write cleanup of LLM commentary (causal-phrase rewrite, `$X/$Y` → `$X / $Y`, mart-vocab linter, dim-pair completeness). Runs when LLM is enabled; **no-op on this branch** because `pkg.commentary` is empty. |
| `src/ai_agent/orchestrator.py` | The top-level `build_report_package(cfg, target_month)` function that calls every module above in order. |

**Rendering:**

| File | Job |
|---|---|
| `src/ai_agent/report/chart_builder.py` | One function per chart. Each returns a base64-encoded PNG string. Wrapped in a 30s per-chart timeout so a stuck Kaleido browser can't hang the pipeline. |
| `src/ai_agent/report/renderer.py` | Turns `ReportPackage` → HTML string. Loads the Jinja env, passes `pkg` + `sections=SECTIONS` + `models=MODELS` into the template context. Also registers filters (`pct`, `bps`, `intk`, `ratio`, `direction_class`, `maturity_class`). |
| `src/ai_agent/report/sections.py` | **Section registry.** Order here = render order on the page. |
| `src/ai_agent/report/templates/report.html.j2` | Main template shell: `<head>` (CSS), macros (`chart`, `section_summary`, `audit_banner`, `analyst_form`), header, `{% for sec in sections %}` loop, footer. |
| `src/ai_agent/report/templates/sections/*.html.j2` | Per-section body. Each owns its own `<section>` wrapper, `<h2>`, and calls the shared macros. |
| `src/ai_agent/report/cache.py` | Content-hash + config-hash keyed HTML cache. Skip the pipeline if inputs haven't changed. |

**Dashboard-side (`dashboard/`):**

| File | Job |
|---|---|
| `dashboard/app.py` | `create_app(cfg)` — wires layout + all callbacks, returns the Dash instance. |
| `dashboard/layout.py` | `build_layout(cfg)` — the entire static HTML tree. Every id referenced in a callback is defined here. `tab_pivot()`, `tab_ai_report()`, etc. |
| `dashboard/tab_ai_report.py` | The AI Report tab's layout (extracted because it's independent of the other tabs). |
| `dashboard/callbacks.py` | Every callback for Executive / Pivot / Model / DQ / Export tabs. Reads the mart via `read_mart` and aggregates via `metrics.aggregate_by`. |
| `dashboard/callbacks_ai.py` | Callbacks for the AI Report tab. On Generate click, calls `orchestrator.build_report_package` then `renderer.render_html`, writes the string into the iframe, saves a copy to `reports/<timestamp>/`. |
| `dashboard/plotly_template.py` | `omni_light` Plotly template + palette. Registered as default at import time. |
| `dashboard/assets/*.css` | Dashboard-side CSS. Reference from HTML class names. (The AI Report is self-contained HTML so it has its own inline CSS in `report.html.j2`.) |

**LLM code (dead on this branch — kept green in case anyone re-enables):**

| File | Job |
|---|---|
| `src/ai_agent/llm/*` | OpenAI/Gemini clients, prompt builders, structured-output schemas, commentary writer, auditor. Never invoked when `llm.enabled=false`. |
| `src/ai_agent/paf/*` | PAF PDF reader + extractor + matcher + cache. Never invoked when `paf.enabled=false` (which follows from `llm.enabled=false`). |

### 3.7 How to trace an issue quickly

For every "why does X happen" question, the answer is one of:

1. **`grep -rn "something related to X" src/` and `dashboard/`** — the
   code is 4.5K LOC. Grep finds it in ~1 second.
2. **`python -m pytest tests/test_ai_agent.py -k <keyword> -v`** —
   isolate a test that's near the code path.
3. **Read the module docstring at the top of the file** — every module
   has a 5-line "what this does" block.
4. **Follow the type through the dataclasses in `src/ai_agent/facts.py`**
   — every field has a comment; the shape tells you what the module
   produces.

If you get stuck, `git log --oneline agent` on the sibling branch has
the full LLM-on history with detailed commit messages that often
explain the "why" of a design decision.

---

## 4. How to run the report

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

## 5. **How to add a section (block) to the report**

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

## 6. **How to add a new prediction model (XPM07, MLM, ...)**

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

## 7. Config snapshot (`config/config.yaml`)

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

## 8. Committing your changes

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

## 9. Where to find things when you're stuck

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

## 10. Contact points

- Original architecture / LLM branch: see `git log --oneline agent`.
- Frozen "known-good LLM state": `git show llm-stable-v1`.
- Memory (this project's rolling notes): `~/.claude/projects/-Users-hq-dev-claudecode/memory/rate_response_dashboard_state.md`.

Good luck — the shape is deliberately small and boring. If something
feels magic, it probably isn't; grep will find it.
