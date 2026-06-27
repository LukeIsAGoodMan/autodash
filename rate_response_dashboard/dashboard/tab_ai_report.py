"""AI Report Generator tab.

Stage 1: a single button triggers the deterministic pipeline
(snapshot_builder → mom_yoy → model_compare → HTML render). The HTML is
displayed inline via an Iframe whose srcDoc is set by the callback.
The generated artifact is also saved under ./reports/<timestamp>/ so
analysts can re-open or attach to email.

When Stage 2+ adds LLM stages, this tab grows a progress tracker; for now
it's just one button and one preview pane — keep the surface small until
the LLM dependency lands.
"""
from __future__ import annotations

import dash_bootstrap_components as dbc
from dash import dcc, html


def tab_ai_report() -> dbc.Tab:
    # Month picker — populated from the mart on tab activation. Default
    # value defers to the populating callback so the layout stays static.
    # Maturity chip warns when the chosen month is partial / unknown.
    month_picker = html.Div([
        html.Label("Analyze month:", htmlFor="ai-month-select",
                   style={"fontSize": "12.5px", "color": "#5a6573",
                          "marginRight": "8px"}),
        dcc.Dropdown(
            id="ai-month-select",
            options=[],         # filled by populate-options callback on tab activation
            value=None,         # filled to latest available month by same callback
            clearable=False,
            style={"width": "160px"},
        ),
        html.Span(id="ai-month-maturity", style={"marginLeft": "10px"}),
    ], style={"display": "flex", "alignItems": "center", "marginBottom": "6px"})

    controls = html.Div([
        month_picker,
        html.Div([
            dbc.Button("Generate report", id="ai-generate-btn",
                       color="primary", className="me-2"),
            # Force regenerate — bypass the report cache. Same backend
            # as Generate but sets force=True so the LLM pipeline reruns
            # even when the cache key already exists. Red to signal cost.
            dbc.Button("Force regenerate", id="ai-force-btn",
                       color="danger", outline=True, className="me-2",
                       title=("Bypass cache and rerun the full pipeline. "
                              "Use when you've edited prompts / config / "
                              "PAF and want a fresh report. Costs $0.50+ "
                              "and 3-7 min.")),
            dbc.Button("Open in new tab", id="ai-open-btn",
                       color="secondary", outline=True, disabled=True),
            html.Span(id="ai-status", className="chart-meta",
                      style={"marginLeft": "12px", "color": "#5a6573"}),
        ], style={"display": "flex", "alignItems": "center"}),
        html.Div(
            "Stage 1 — deterministic pipeline (no LLM). "
            "Reads the existing rollup + decile marts and emits an HTML report.",
            className="chart-meta",
            style={"marginTop": "6px", "color": "#5a6573"},
        ),
    ], className="controls-bar")

    # Wrap the iframe in dcc.Loading so the user sees a clear "in progress"
    # signal while the deterministic pipeline + LLM calls are running.
    # The overlay vanishes automatically when the callback returns srcDoc.
    preview = dbc.Card(
        dbc.CardBody([
            html.H6("Report preview"),
            dcc.Loading(
                id="ai-report-loading",
                type="default",         # animated circle overlay
                color="#1f77b4",
                children=html.Iframe(
                    id="ai-report-iframe",
                    srcDoc=(
                        "<div style='font-family:Segoe UI;padding:24px;color:#5a6573'>"
                        "Click <strong>Generate report</strong> to build the latest report."
                        "</div>"
                    ),
                    style={"width": "100%", "height": "1200px",
                           "border": "1px solid #e1e4e8"},
                ),
            ),
        ]),
        className="mb-3",
    )

    # Hidden store keeps the last generated HTML around so a second click on
    # "Open in new tab" can pop a window without regenerating.
    return dbc.Tab(
        label="AI Report",
        tab_id="tab-ai-report",
        children=html.Div([
            controls,
            preview,
            dcc.Store(id="ai-last-report-path"),
        ], style={"padding": "12px"}),
    )
