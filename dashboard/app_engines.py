"""
Model-engine testing panel: same interface, different simulation engines
(compartmental vs ABM, Python on the server vs JavaScript in the browser).

Data flow (all engines produce the same `sim_results` structure):

  inputs ──build_request (browser)──> sim_request ─┬─ run_server_simulations (Python) ─┐
                                                   └─ engines.run_browser (JavaScript) ─┴─> sim_results
  sim_results ──app_main_tab.update_summary (Python)──> scenario_summary (main tab)
  sim_results ──display_sim_results, app.update_cost_results──> details tab, timing
  spaghetti figure ──engines.end_to_end (browser)──> end-to-end time
"""
from dash import html, dcc, callback, clientside_callback, ClientsideFunction, \
    Output, Input, State
from dash.exceptions import PreventUpdate
import dash_bootstrap_components as dbc

from app_styles import BASE_FONT_FAMILY_STR, BASE_FONT_STYLE, SELECTOR_NOTE_STYLE, \
    SELECTOR_LABEL_STYLE
from app_selectors import COST_DROPDOWN_STYLE, COST_DROPDOWN_CLASS
from model_engines import ENGINES, DEFAULT_ENGINE, ABM_STRUCTURES, ABM_PERIODS, R0_DAYS, \
    ABM_SCHOOL_BETA_MULTIPLIER, ABM_QUARANTINE, ABM_SETTINGS_DEFAULT, SCENARIO_GROUPS_ABM, \
    run_server_engine
from app_text import capitalize, strategy_label
from app_main_tab import summary_key

N_REPS_OPTIONS = [100, 500, 1000, 2000, 5000, 10000]
N_CURVES = 20

LABEL_STYLE = {"font-family": BASE_FONT_FAMILY_STR, "font-size": "13pt",
               "margin-bottom": "0.2em", "margin-top": "0.8em", "font-weight": "600"}
SUBLABEL_STYLE = {"font-family": BASE_FONT_FAMILY_STR, "font-size": "12pt", "textAlign": "left",
                  "margin-bottom": "0.2em", "margin-top": "0.7em", "font-weight": "600"}


def engine_config(seed: int) -> dict:
    """Static data passed to the browser (single source of truth: model_engines)."""
    return {
        "seed": seed,
        "n_curves": N_CURVES,
        "browser_engines": [k for k, v in ENGINES.items() if v[2] == "browser"],
        "engine_model": {k: v[1] for k, v in ENGINES.items()},
        "abm_structures": ABM_STRUCTURES,
        "abm_periods": ABM_PERIODS,
        "abm_school_beta": ABM_SCHOOL_BETA_MULTIPLIER,
        "r0_days": R0_DAYS,
        "abm_quarantine": ABM_QUARANTINE,
        "abm_settings_default": ABM_SETTINGS_DEFAULT,
        "scenario_groups": SCENARIO_GROUPS_ABM,
    }


def engine_stores(seed: int) -> list:
    return [
        dcc.Store(id="engine_config", data=engine_config(seed)),
        dcc.Store(id="sim_request", data=None),
        dcc.Store(id="sim_results", data=None),
        # small copies made in the browser, so that server callbacks that need
        # little do not upload the results (ui.timing_info, ui.details_gate)
        dcc.Store(id="sim_timing", data=None),
        dcc.Store(id="details_trigger", data=None), dcc.Store(id="details_gate"),
        dcc.Store(id="explorer_trigger", data=None), dcc.Store(id="explorer_gate"),
        dcc.Store(id="scenario_summary", data=None),
    ]


def engine_testing_accordion() -> html.Div:
    d = ABM_SETTINGS_DEFAULT
    body = dbc.Col([
        html.Div("Model engine", style=LABEL_STYLE),
        dcc.Dropdown(id="engine_selector", value=DEFAULT_ENGINE, clearable=False,
                     options=[{"label": v[0], "value": k} for k, v in ENGINES.items()],
                     style={"textAlign": "left", "font-size": "11pt"}),
        html.Div("Simulations per scenario", style=LABEL_STYLE),
        dcc.Dropdown(id="n_reps_selector", value=1000, clearable=False,
                     options=N_REPS_OPTIONS, style={"textAlign": "left"}),
        html.Div("ABM settings (ignored by compartmental engines)", style=LABEL_STYLE),
        html.H3("Well-mixed school + exponential periods = same model as the compartmental one.",
                style={**SELECTOR_NOTE_STYLE, "margin-top": "0.2em"}),
        html.Div("1. School structure (choose one)", style={**SUBLABEL_STYLE}),
        dcc.RadioItems(id="abm_structure", value=d["structure"], inline=False,
                       options=[{"label": " Well-mixed school (anyone can infect anyone)",
                                 "value": "well_mixed"},
                                {"label": " Classes / grades / school: 50% of contacts in class, "
                                          "20% in grade, 30% school-wide (β calibrated)",
                                 "value": "school"}],
                       style={"textAlign": "left"}),
        html.Div("2. Incubation and infectious periods (choose one)", style={**SUBLABEL_STYLE}),
        dcc.RadioItems(id="abm_periods", value=d["periods"], inline=False,
                       options=[{"label": " Exponential periods (compartmental: 5 infectious days, "
                                          "isolation implicit)", "value": "exponential"},
                                {"label": " Measles natural history: incubation 10.5 d (5–18), "
                                          "infectious 8 d (6–10), rash at mid-point",
                                 "value": "natural_history"}],
                       style={"textAlign": "left"}),
        html.Div("3. Interventions", style={**SUBLABEL_STYLE}),
        dcc.Checklist(id="abm_isolation", value=["on"] if d["isolation"] else [],
                      options=[{"label": " Isolate cases 1 day after rash onset", "value": "on"}],
                      style={"textAlign": "left"}),
        dbc.Button("Re-run (same inputs)", id="rerun_button", n_clicks=0, size="sm",
                   color="secondary", className="mt-3"),
    ])
    return html.Div(dbc.Accordion(
        [dbc.AccordionItem(body, title="Model Engine (testing) ▾", item_id="engine",
                           style={"textAlign": "center"})],
        flush=True, always_open=True, active_item=[]))      # collapsed by default


def quarantine_length_input() -> html.Div:
    """Quarantine length, with the disease and transmission assumptions of the main tab."""
    return html.Div([
        html.H4("Quarantine length (days)", style={**SELECTOR_LABEL_STYLE, "margin-top": "0.8em"}),
        html.H3("How long unvaccinated students stay home after a case is found.",
                style={**SELECTOR_NOTE_STYLE, "line-height": "1.2"}),
        dcc.Input(id="quarantine_length", type="number", value=ABM_SETTINGS_DEFAULT["quarantine_days"],
                  min=1, max=60, step=1, debounce=True,
                  style={**BASE_FONT_STYLE, "textAlign": "center", "width": "7ch"}),
    ], className="d-flex flex-column align-items-center")


def pep_input(label_style: dict, input_style: dict) -> list:
    """Inputs for vaccination after exposure (PEP), in the settings of the
    details tab. They are simulation inputs: changing them re-runs the PEP
    scenarios only."""
    d = ABM_SETTINGS_DEFAULT
    center = "d-flex justify-content-center"
    dropdown = dict(clearable=False, searchable=False, className=COST_DROPDOWN_CLASS,
                    style=COST_DROPDOWN_STYLE)
    return [
        html.H3("Also called post-exposure prophylaxis (PEP). Each time a case is found, unvaccinated "
                "students who are not known to be sick are offered an MMR dose right away. Each "
                "student accepts or refuses once. The dose either protects fully and at once, or "
                "not at all. Doses given to students who are already infected do not protect them.",
                style={**SELECTOR_NOTE_STYLE, "line-height": "1.3", "margin-top": "0.4em"}),
        html.Div("Students offered a dose", style=label_style),
        html.Div(dcc.Dropdown(id="pep_scope", value=d["pep_scope"],
                              options=[{"label": "Classmates of the case", "value": "class"},
                                       {"label": "Grade of the case", "value": "grade"},
                                       {"label": "Whole school", "value": "school"}], **dropdown),
                 className=center),
        html.Div("Students who accept (%)", style=label_style),
        html.Div(dcc.Input(id="pep_uptake", type="number", value=round(100 * d["pep_uptake"]),
                           min=0, max=100, step=1, debounce=True, style=input_style),
                 className=center),
        html.Div("Effectiveness of the dose (%)", style=label_style),
        html.Div(dcc.Input(id="pep_effectiveness", type="number",
                           value=round(100 * d["pep_effectiveness"]),
                           min=0, max=100, step=1, debounce=True, style=input_style),
                 className=center),
        html.Div("Combined with a quarantine of", style=label_style),
        html.Div(dcc.Dropdown(id="abm_quarantine", value=d["quarantine"],
                              options=[{"label": "Nobody", "value": "none"},
                                       {"label": "Classmates", "value": "class"},
                                       {"label": "Grade", "value": "grade"},
                                       {"label": "Whole school", "value": "school"}], **dropdown),
                 className=center),
        dcc.Checklist(id="pep_skip_quarantine", value=["on"] if d["pep_skip_quarantine"] else [],
                      options=[{"label": " Students who accept skip quarantine", "value": "on"}],
                      inputStyle={"margin-right": "0.3em"},
                      style={**label_style, "margin-top": "0.8em"}),
    ]


def timing_section() -> html.Div:
    """Simulation timing, collapsed by default."""
    body = html.Div([
        html.Div(id="timing_summary"),
        html.Div(id="timing_end_to_end", style={"font-weight": "600", "margin-top": "0.4em"}),
    ], style={"font-family": BASE_FONT_FAMILY_STR, "font-size": "12pt", "textAlign": "left"})
    return html.Div(dbc.Accordion(
        [dbc.AccordionItem(body, title="Simulation time ▾", item_id="timing")],
        flush=True, always_open=True, active_item=[]),
        className="mt-2", style={"background-color": "#f4f8fb"})


# Callbacks
###########

clientside_callback(
    ClientsideFunction(namespace="engines", function_name="build_request"),
    Output("sim_request", "data"),
    [Input("rerun_button", "n_clicks"),
     Input("dashboard_params", "data"),
     Input("inputs_are_valid", "data"),
     Input("engine_selector", "value"),
     Input("abm_structure", "value"),
     Input("abm_periods", "value"),
     Input("abm_isolation", "value"),
     Input("abm_quarantine", "value"),
     Input("quarantine_length", "value"),
     Input("pep_scope", "value"),
     Input("pep_uptake", "value"),
     Input("pep_effectiveness", "value"),
     Input("pep_skip_quarantine", "value"),
     Input("n_reps_selector", "value"),
     # comparison rates, set by app_main_tab.manage_comparison_rates
     Input("grid_rates", "data"),
     State("engine_config", "data")],
)

@callback(Output("abm_isolation", "options"), Input("abm_periods", "value"))
def isolation_option(periods):
    """With exponential periods isolation is already part of the 5-day
    infectious period (compartmental model), so the option does not apply."""
    disabled = periods == "exponential"
    label = " Isolate cases 1 day after rash onset" + \
        (" (natural history only)" if disabled else "")
    return [{"label": label, "value": "on", "disabled": disabled}]


clientside_callback(
    ClientsideFunction(namespace="engines", function_name="run_browser"),
    Output("sim_results", "data", allow_duplicate=True),
    [Input("sim_request", "data"), State("engine_config", "data")],
    prevent_initial_call=True,
)

clientside_callback(
    ClientsideFunction(namespace="engines", function_name="end_to_end"),
    Output("timing_end_to_end", "children"),
    [Input("spaghetti_plot", "figure"), State("sim_results", "data")],
    prevent_initial_call=True,
)


# Scenario fields the browser and the callbacks that receive the results do
# not use: the outbreak curves are drawn from the server's scenario cache
# (simulate_request_scenario). Leaving them out halves the results sent to
# the browser, and sent back by the callbacks that use them.
NOT_SENT_TO_BROWSER = ("curves", "curves_are_ma7", "curve_new_total", "first_detect_day",
                       "last_detect_day")


def browser_results(result: dict) -> dict:
    return {**result, "scenarios": [{k: v for k, v in s.items() if k not in NOT_SENT_TO_BROWSER}
                                    for s in result["scenarios"]]}


@callback(Output("sim_results", "data"), Input("sim_request", "data"))
def run_server_simulations(req):
    if req is None or (req["valid"] and req["is_browser"]):
        raise PreventUpdate
    if not req["valid"]:
        return {"valid": False, "request_id": req.get("request_id")}
    p = req["params"]
    result = run_server_engine(req["engine"], p, req["vax_rates_pct"], req["abm_settings"],
                               req["n_reps"], req["n_curves"], req["seed"], rerun=req.get("rerun", 0))
    result = browser_results(result)
    result.update(valid=True, request_id=req.get("request_id"), I0=p["I0"][0], threshold=int(p["threshold_values"][0]),
                  population=int(p["population"][0]),
                  quarantine_scope=req["abm_settings"]["quarantine"])
    return result


def scenario_key(s: dict) -> str:
    """Identifies a scenario of the grid by its response (None for
    compartmental) and vaccination rate."""
    return summary_key(s.get("group"), s["vax_rate_pct"])


def scenario_name(s: dict, pep_quarantine: str | None) -> str:
    return f"{s['vax_rate_pct']:g}% vaccinated, {strategy_label(s.get('group'), pep_quarantine).lower()}"


def school_scenario(scenarios: list[dict], strategy: str | None) -> dict:
    """The school's current situation: its rate and the selected response
    (compartmental engines: the only scenario at that rate)."""
    current = [s for s in scenarios if s["rate_index"] == 0]
    return next((s for s in current if s.get("group") == strategy), current[0])


clientside_callback(ClientsideFunction(namespace="ui", function_name="timing_info"),
                    Output("sim_timing", "data"), Input("sim_results", "data"))


@callback(Output("timing_summary", "children"), Input("sim_timing", "data"))
def display_timing(res):
    if not res or not res.get("valid"):
        return ""
    return timing_table(res)


def timing_table(res) -> html.Div:
    t = res["timing"]
    label, _, where = ENGINES[res["engine"]]
    rows = []
    if t.get("curves_ms") is not None:
        rows.append(("Outbreak curves (20 simulations per scenario, separate model)", t["curves_ms"]))
    reused = t.get("reused") or [False] * len(t["scenario_ms"])
    q = res.get("quarantine_scope")
    for s, ms, hit in zip(res["scenarios"], t["scenario_ms"], reused):
        rows.append((capitalize(scenario_name(s, q)) + (" — reused (inputs unchanged)" if hit else ""), ms))
    if where == "server":
        threads = f"{t['threads']} thread{'s' if t['threads'] > 1 else ''} on the server"
    else:
        threads = f"{t['threads']} Web Worker{'s' if t['threads'] > 1 else ''}" \
            if res["engine"] == "abm_js_workers" else "main browser thread"
    note = " — includes starting the workers (first run)" if t.get("workers_started") else ""
    return html.Div([
        html.Div(f"Engine: {label}", style={"font-weight": "600"}),
        html.Div(f"{t['n_reps']} simulations per scenario, {threads}", style={"font-size": "11pt"}),
        dbc.Table([html.Tbody(
            [html.Tr([html.Td(name), html.Td(f"{ms:,.0f} ms", style={"text-align": "right",
                                                                       "color": "#999" if "reused" in name else None})])
             for name, ms in rows] +
            # total of all scenarios (reused ones count with their original
            # time), then what this update actually simulated
            [html.Tr([html.Td(html.B("Total simulation time" + note)),
                      html.Td(html.B(f"{sum(ms for _, ms in rows):,.0f} ms"),
                              style={"text-align": "right"})])] +
            ([html.Tr([html.Td("Simulated in this update (other scenarios reused)"),
                       html.Td(f"{t['total_ms']:,.0f} ms", style={"text-align": "right"})])]
             if any(reused) else [])
        )], size="sm", className="mb-0 mt-1", style={"max-width": "40em"}),
    ])
