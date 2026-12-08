"""
Model-engine testing panel: same interface, different simulation engines
(compartmental vs ABM, Python on the server vs JavaScript in the browser).

Data flow (all engines produce the same `sim_results` structure):

  inputs ──build_request (browser)──> sim_request ─┬─ run_server_simulations (Python) ─┐
                                                   └─ engines.run_browser (JavaScript) ─┴─> sim_results
  sim_results ──display_sim_results (Python)──> figure, statistics, cost stores, timing
  spaghetti figure ──engines.end_to_end (browser)──> end-to-end time
"""
import numpy as np
from dash import html, dcc, callback, clientside_callback, ClientsideFunction, \
    Output, Input, State
from dash.exceptions import PreventUpdate
import dash_bootstrap_components as dbc

import measles_single_population as msp
from app_styles import BASE_FONT_FAMILY_STR, BASE_FONT_STYLE, SELECTOR_NOTE_STYLE, \
    SELECTOR_LABEL_STYLE
from app_computation_functions import dashboard_results_fig, \
    EMPTY_SPAGHETTI_PLOT_INFECTED_MA, dashboard_exceedance_prob_str, \
    dashboard_percentiles_str
from app_selectors import counterfactual_rate_inputs, COST_DROPDOWN_STYLE, COST_DROPDOWN_CLASS
from model_engines import ENGINES, DEFAULT_ENGINE, ABM_STRUCTURES, ABM_PERIODS, \
    ABM_SCHOOL_BETA_MULTIPLIER, ABM_QUARANTINE, ABM_SETTINGS_DEFAULT, SCENARIO_GROUPS_ABM, \
    group_label, run_server_engine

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
        "abm_quarantine": ABM_QUARANTINE,
        "abm_settings_default": ABM_SETTINGS_DEFAULT,
        "scenario_groups": SCENARIO_GROUPS_ABM,
    }


def engine_stores(seed: int) -> list:
    return [
        dcc.Store(id="engine_config", data=engine_config(seed)),
        dcc.Store(id="sim_request", data=None),
        dcc.Store(id="sim_results", data=None),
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


def quarantine_input() -> html.Div:
    """Quarantine selector and quarantine length, shown with the model inputs
    (school enrollment, vaccination rate...). Only the agent-based engines
    simulate quarantine."""
    d = ABM_SETTINGS_DEFAULT
    num_style = {**BASE_FONT_STYLE, "textAlign": "center", "width": "7ch"}
    return html.Div([
        html.H4("Quarantine of unvaccinated students", style={**SELECTOR_LABEL_STYLE}),
        html.H3("Students stay home after a case is isolated.",
                style={**SELECTOR_NOTE_STYLE}),
        dcc.Dropdown(id="abm_quarantine", value=d["quarantine"], clearable=False,
                     searchable=False,
                     options=[{"label": "No quarantine", "value": "none"},
                              {"label": "Classmates", "value": "class"},
                              {"label": "Grade", "value": "grade"},
                              {"label": "Whole school", "value": "school"}],
                     style={**BASE_FONT_STYLE, "width": "14em", "textAlign": "left"}),
        html.H4("Quarantine length (days)",
                style={**SELECTOR_LABEL_STYLE, "margin-top": "0.8em"}),
        dcc.Input(id="quarantine_length", type="number", value=d["quarantine_days"],
                  min=1, max=60, step=1, debounce=True, style=num_style),
    ], className="d-flex flex-column align-items-center")


def pep_input(label_style: dict, input_style: dict) -> list:
    """Post-exposure vaccination (PEP) inputs, shown in the Cost Parameters
    under the PEP heading (styles of the cost parameter inputs). They are
    simulation inputs: changing them re-runs the PEP scenarios."""
    d = ABM_SETTINGS_DEFAULT
    center = "d-flex justify-content-center"
    return [
        html.H3("Separate scenario group. Each time a case is "
                "detected, unvaccinated students in the selected scope who are not known "
                "to be sick and have not been offered PEP yet are offered an MMR dose, "
                "immediately. Each student accepts or refuses once (uptake); refusers are "
                "not offered PEP again. Protection is all or nothing and instantaneous: a "
                "recipient not yet infected becomes immune at once with probability equal "
                "to the effectiveness, and is otherwise not protected at all. Recipients "
                "already infected are not protected, but their dose is counted. The "
                "selected quarantine still applies to the other students.",
                style={**SELECTOR_NOTE_STYLE, "line-height": "1.2", "margin-top": "0.4em"}),
        html.Div("Students offered PEP", style=label_style),
        html.Div(dcc.Dropdown(id="pep_scope", value=d["pep_scope"], clearable=False,
                              searchable=False,
                              options=[{"label": "Classmates of the case", "value": "class"},
                                       {"label": "Grade of the case", "value": "grade"},
                                       {"label": "Whole school", "value": "school"}],
                              className=COST_DROPDOWN_CLASS, style=COST_DROPDOWN_STYLE),
                 className=center),
        html.Div("PEP uptake (%)", style=label_style),
        html.Div(dcc.Input(id="pep_uptake", type="number", value=100 * d["pep_uptake"],
                           min=0, max=100, step=1, debounce=True, style=input_style),
                 className=center),
        html.Div("PEP effectiveness (%)", style=label_style),
        html.Div(dcc.Input(id="pep_effectiveness", type="number",
                           value=100 * d["pep_effectiveness"],
                           min=0, max=100, step=1, debounce=True, style=input_style),
                 className=center),
        dcc.Checklist(id="pep_skip_quarantine", value=["on"] if d["pep_skip_quarantine"] else [],
                      options=[{"label": " PEP recipients skip quarantine", "value": "on"}],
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
     Input("n_reps_selector", "value")] +
    [Input(inp.id, "value") for inp in counterfactual_rate_inputs] +
    [State("engine_config", "data")],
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


@callback(Output("sim_results", "data"), Input("sim_request", "data"))
def run_server_simulations(req):
    if req is None or (req["valid"] and req["is_browser"]):
        raise PreventUpdate
    if not req["valid"]:
        return {"valid": False}
    p = req["params"]
    result = run_server_engine(req["engine"], p, req["vax_rates_pct"], req["abm_settings"],
                               req["n_reps"], req["n_curves"], req["seed"], rerun=req.get("rerun", 0))
    result.update(valid=True, I0=p["I0"][0], threshold=int(p["threshold_values"][0]),
                  population=int(p["population"][0]),
                  quarantine_scope=req["abm_settings"]["quarantine"])
    return result


def scenario_key(s: dict) -> str:
    """Identifies a scenario of the grid: group (None for compartmental) and
    rate index (0 = current rate)."""
    return f"{s.get('group')}|{s['rate_index']}"


def scenario_name(s: dict, base_quarantine: str | None, is_base=False) -> str:
    rate = f"{s['vax_rate_pct']:g}% vaccinated"
    kind = "current" if s["rate_index"] == 0 else "counterfactual"
    return f"{rate}, {group_label(s.get('group'), base_quarantine).lower()}" + \
        (" (base scenario)" if is_base else f" ({kind} rate)")


@callback(
    [Output("scenario_view", "options"),
     Output("scenario_view", "value")],
    Input("sim_results", "data"),
    State("scenario_view", "value"),
)
def update_scenario_view_options(res, current):
    """Options of the "scenario displayed" dropdown (view only: the main
    selectors still define the base scenario). Keeps the current choice when
    it still exists."""
    if not res or not res.get("valid"):
        return [], "base"
    q = res.get("quarantine_scope")
    scen = res["scenarios"]
    options = [{"label": "Base: " + scenario_name(scen[0], q, is_base=True), "value": "base"}]
    options += [{"label": scenario_name(s, q), "value": scenario_key(s)} for s in scen[1:]]
    values = {o["value"] for o in options}
    return options, current if current in values else "base"


def find_scenario(res: dict, view: str | None) -> tuple[dict, bool]:
    """(scenario, is_base) for a "scenario displayed" value."""
    scen = res["scenarios"]
    if view and view != "base":
        for s in scen[1:]:
            if scenario_key(s) == view:
                return s, False
    return scen[0], True


@callback(
    [Output("spaghetti_plot", "figure"),
     Output("prob_threshold_plus_new_str", "children"),
     Output("cases_expected_over_threshold_str", "children"),
     Output("cases_expected_over_threshold_vaccinated_str", "children"),
     Output("outbreak_title", "children"),
     Output("cases_condition", "children"),
     Output("scenario_view_label", "children"),
     Output("scenario_view_label", "style")],
    [Input("sim_results", "data"),
     Input("scenario_view", "value")],
)
def display_sim_results(res, view):
    """Same statistics and figure as the production dashboard, whatever the
    engine, for the scenario chosen in "scenario displayed" (base by default)."""
    if not res or not res.get("valid"):
        return EMPTY_SPAGHETTI_PLOT_INFECTED_MA, "", "", "", "", "", "", {"display": "none"}

    I0, threshold = res["I0"], res["threshold"]
    sc, is_base = find_scenario(res, view)
    unvax, vax = np.asarray(sc["new_unvax"]), np.asarray(sc["new_vax"])
    total = unvax + vax
    over = total >= threshold

    prob_str = dashboard_exceedance_prob_str(over.mean())
    if not over.any():
        unvax_str, vax_str = f"Fewer than {threshold} new infections", ""
    else:
        u_lb, u_ub = np.percentile(unvax[over], [2.5, 97.5])
        v_lb, v_ub = np.percentile(vax[over], [2.5, 97.5])
        unvax_str = "Unvaccinated cases: " + dashboard_percentiles_str(I0, u_lb, u_ub)
        vax_str = "Vaccinated cases: " + dashboard_percentiles_str(0, v_lb, v_ub)

    curves = np.asarray(sc["curves"], dtype=float)
    if not sc["curves_are_ma7"]:
        curves = msp.calculate_np_moving_average(curves, 7)
    n_curves, n_days = curves.shape
    df_spaghetti = msp.transform_matrix_to_long_df(
        curves.T, colnames=list(range(n_curves)), id_col="day", var_name="simulation_idx",
        id_values=np.arange(1, n_days + 1), value_name="result")
    ix_median = int(np.argmin(np.abs(np.asarray(sc["curve_new_total"]) - np.median(total))))
    fig = dashboard_results_fig(df_spaghetti=df_spaghetti, index_sim_closest_median=ix_median,
                                nb_curves_displayed=N_CURVES, curve_selection_seed=12345)

    label_style = {"text-align": "center", "font-family": BASE_FONT_FAMILY_STR,
                   "font-size": "15pt", "padding": "0.3em 0.6em", "border-radius": "6px",
                   "margin-top": "0.5em"}
    if is_base:
        label = ["Showing: ", html.B(scenario_name(sc, res.get("quarantine_scope"), is_base=True))]
        style = {**label_style, "background-color": "#f4f8fb"}
    else:
        label = ["Showing an alternative scenario: ",
                 html.B(scenario_name(sc, res.get("quarantine_scope"))),
                 ". The model inputs on the left still describe the base scenario."]
        style = {**label_style, "background-color": "#fff3e0", "border": "1px solid #bf5700"}

    return fig, prob_str, unvax_str, vax_str, \
        f"Chance of exceeding {threshold} new infections", \
        f"*if exceeds {threshold} new infections*", label, style


@callback(Output("timing_summary", "children"), Input("sim_results", "data"))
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
    for i, (s, ms, hit) in enumerate(zip(res["scenarios"], t["scenario_ms"], reused)):
        name = scenario_name(s, q, is_base=(i == 0))
        rows.append((name[0].upper() + name[1:] + (" — reused (inputs unchanged)" if hit else ""), ms))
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
