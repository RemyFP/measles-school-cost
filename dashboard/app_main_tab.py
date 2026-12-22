"""
Main tab ("Your school"): headline numbers, summary table, the two comparison
graphs and the outbreak curves.

Data flow:
  sim_results + cost settings --build_summary--> scenario_summary (small store:
  averages and ranges of every simulated scenario) --> everything on this tab.

The menus inside a graph's title only change that graph. When a graph has a
vaccination rate that is not in the main grid, its scenarios are simulated (or
found in the server cache) by model_engines.simulate_request_scenario, and stay
out of the details tab.

The bars are HTML/CSS so that the vaccination rate boxes line up with them
(Plotly cannot hold inputs on an axis).
"""
import numpy as np
import dash
from dash import html, dcc, callback, clientside_callback, ClientsideFunction, \
    Output, Input, State
import dash_bootstrap_components as dbc

from app_computation_functions import EMPTY_SPAGHETTI_PLOT_INFECTED_MA, dashboard_exceedance_prob_str, \
    scenario_curves_fig
from app_selectors import comparison_rate_inputs, vaccination_rate_selector
from app_text import rate_too_high, pep_description, OUTCOMES, MONEY_OUTCOMES, STRATEGIES, DEFAULT_STRATEGY, capitalize, \
    strategy_label, round_rate, rate_text, range_text, rounded_average, rounded_bound, bar_value
from cost_model import COST_PARAM_SPECS, COST_DEFAULTS, MAX_COUNTERFACTUALS, \
    suggested_comparison_rates, summarize_scenario
from model_engines import simulate_request_scenario, SCENARIO_GROUPS_ABM

RATE_SLOTS = list(range(1, MAX_COUNTERFACTUALS + 1))
RATE_TYPING_PAUSE = 0.6    # seconds without typing before a rate box updates its graph
RATE_INPUT_IDS = [inp.id for inp in comparison_rate_inputs]
COST_INPUT_IDS = {key: f"cost_{key}" for key in COST_PARAM_SPECS}

TABLE_ROWS = [("hospitalizations", "Hospitalizations"),
              ("total_school_days_missed", "School days missed by students"),
              ("total_caregiver_work_days_lost", "Workdays missed by caregivers"),
              ("cost_total", "Estimated economic impact")]


# Summary of the simulated scenarios
####################################

def cost_params_from_inputs(values) -> dict:
    """Empty or out-of-range inputs fall back to the configured default."""
    return {key: COST_DEFAULTS[key] if value is None else float(value)
            for key, value in zip(COST_INPUT_IDS, values)}


def sim_info(s: dict) -> dict | None:
    """Simulated quarantine / PEP information for the cost model."""
    if s.get("quarantine_days") is None:      # compartmental: not modelled
        return None
    return {"quarantine_days": s["quarantine_days"], "n_quarantined": s["n_quarantined"],
            "n_pep_doses": s.get("n_pep_doses")}


def summary_key(group: str | None, rate: float) -> str:
    return f"{group}|{rate:g}"


def outbreak_size_ranges(s: dict, I0: int, threshold: int):
    """95% ranges of unvaccinated (with the initial cases) and vaccinated
    cases among simulations with at least `threshold` new cases, or None."""
    unvax, vax = np.asarray(s["new_unvax"]), np.asarray(s["new_vax"])
    over = unvax + vax >= threshold
    if not over.any():
        return None
    u, v = (np.percentile(x[over], [2.5, 97.5]) for x in (unvax, vax))
    return [int(I0 + u[0]), int(I0 + u[1])], [int(v[0]), int(v[1])]


def scenario_item(s: dict, I0: int, threshold: int, cost_params: dict) -> dict:
    m = summarize_scenario(s["new_unvax"], s["new_vax"], I0, threshold, cost_params,
                           quarantine=sim_info(s))
    return {"mean": {k: m[f"mean_{k}"] for k in OUTCOMES},
            "range": {k: m[f"range_{k}"] for k in OUTCOMES},
            "prob": m["prob_outbreak"],
            "size": outbreak_size_ranges(s, I0, threshold)}


def build_summary(res: dict | None, cost_params: dict) -> dict:
    if not res or not res.get("valid"):
        return {"valid": False, "request_id": (res or {}).get("request_id")}
    scen = res["scenarios"]
    return {
        "valid": True, "request_id": res.get("request_id"),
        "I0": res["I0"], "threshold": res["threshold"], "population": res["population"],
        "pep_quarantine": res.get("quarantine_scope"), "cost_params": cost_params,
        "responses_modelled": scen[0]["group"] is not None,
        "current_rate": next(s["vax_rate_pct"] for s in scen if s["rate_index"] == 0),
        "items": {summary_key(s["group"], s["vax_rate_pct"]):
                  scenario_item(s, res["I0"], res["threshold"], cost_params) for s in scen}}


def find_item(summary: dict, group: str, rate: float) -> dict | None:
    group = group if summary["responses_modelled"] else None
    return summary["items"].get(summary_key(group, rate))


@callback(Output("scenario_summary", "data"),
          [Input("sim_results", "data")] + [Input(i, "value") for i in COST_INPUT_IDS.values()])
def update_summary(res, *cost_values):
    return build_summary(res, cost_params_from_inputs(cost_values))


# Old numbers are dimmed until the summary of the latest request is there
clientside_callback(
    ClientsideFunction(namespace="ui", function_name="updating"),
    Output("main_results", "className"),
    Input("sim_request", "data"), Input("scenario_summary", "data"))


# Layout
########

def _label(text, control):
    """Control with a label for screen readers."""
    return html.Label([html.Span(text, className="visually-hidden"), control], className="inline-control")


def select(id, value, options, text):
    return _label(text, dbc.Select(id=id, value=value, className="title-select",
                                   options=[{"label": v, "value": k} for k, v in options.items()]))


def rate_input(id, value, text):
    return html.Span([_label(text, dcc.Input(id=id, type="number", value=value, min=0, max=100,
                                             step="any", debounce=RATE_TYPING_PAUSE, className="rate-input")), "%"],
                     className="text-nowrap")


def strategy_options():
    return {k: v.lower() for k, v in STRATEGIES.items()}


def differs_tag(id):
    """"This graph shows ..." + Reset button, hidden while the graph matches
    the school settings."""
    return html.Div([html.Span(id=f"{id}_text"),
                     html.Button("Reset", id=f"{id}_reset", className="link-button", n_clicks=0)],
                    id=id, className="differs-tag", style={"display": "none"}, role="status")


def choices_section():
    """The school's vaccination rate (kept equal to the one of the settings
    panel, ui.sync_rate) and outbreak response, right above the results they
    give, so that they stay in view while the graphs below are changed."""
    return html.Div([
        html.Div(["With ", rate_input("top_vax_rate", vaccination_rate_selector.value, "Vaccination rate of your school (%)"),
                 " of students vaccinated and this outbreak response: ",
                 select("strategy_selector", DEFAULT_STRATEGY, strategy_options(), "Outbreak response")],
                 className="choices"),
        html.P("Quarantine applies to unvaccinated students. Sick students always stay home.",
               className="caption"),
        html.P(id="pep_note_top", className="caption"),
    ])


def headline_section():
    return html.Div([
        html.Div([html.Div("Chance of an outbreak", className="card-title"),
                  html.Div(id="outbreak_definition", className="caption"),
                  html.Div(id="prob_outbreak", className="headline")]),
        html.Div([html.Div("Likely outbreak size, if one happens", className="card-title"),
                  html.Div("Range covering 95% of these outbreaks, including students infected at "
                           "the start", className="caption"),
                  html.Div(id="outbreak_size", className="headline")]),
    ], className="headline-cards")


def table_section():
    return html.Section([
        html.H2("Average outcomes with measles cases in your school"),
        html.P(id="table_caption", className="caption"),
        html.Div(id="summary_table"),
        html.P(["Two students missing one day each count as two school days. ",
                # new browser tab with the same settings (href: ui.calculation_link), so that
                # this page keeps its position
                html.A("See how this was calculated", id="see_calculation", href="?tab=details#calculation",
                       target="_blank", rel="noopener", className="link-button",
                       title="Opens in a new tab")], className="caption"),
    ])


def _bar_row(prefix, k, label, extra=None):
    return html.Div([
        html.Div(label, className="bar-label"),
        html.Div(html.Div(id=f"{prefix}_bar_{k}", className="bar", style={"width": "0%"}),
                 className="bar-track", **{"aria-hidden": "true"}),
        html.Div(id=f"{prefix}_value_{k}", className="bar-value"),
        *(extra or []),
    ], id=f"{prefix}_row_{k}", className="bar-row")


def rates_graph_section():
    rows = [_bar_row("g1", 0, html.Span(id="g1_current_rate"))]
    for k, inp in zip(RATE_SLOTS, comparison_rate_inputs):
        rows.append(_bar_row("g1", k, [
            html.Span([_label("Comparison vaccination rate (%)", inp), "%"], className="text-nowrap"),
            html.Button("×", id=f"g1_remove_{k}", className="remove-rate", n_clicks=0,
                        title="Remove this rate", **{"aria-label": "Remove this vaccination rate"}),
        ]))
    return html.Section([
        html.H2(["Average ", select("g1_outcome", "total_school_days_missed", OUTCOMES, "Outcome"),
                 " with the same outbreak response ",
                 select("g1_strategy", DEFAULT_STRATEGY, strategy_options(), "Outbreak response")],
                className="graph-title"),
        differs_tag("g1_tag"),
        html.Div("Vaccination rate", className="axis-title"),
        html.Div(rows, className="bars"),
        html.Button("+ Add a vaccination rate", id="g1_add", className="link-button", n_clicks=0),
    ], className="avoid-break")


def strategies_graph_section():
    rows = [_bar_row("g2", g, [html.Span(id=f"g2_label_{g}")],
                     [html.Div(id=f"g2_cases_{g}", className="bar-cases")])
            for g in SCENARIO_GROUPS_ABM]
    return html.Section([
        html.H2(["Average ", select("g2_outcome", "cost_total", OUTCOMES, "Outcome"),
                 " at a vaccination rate of ", rate_input("g2_rate", 85, "Vaccination rate (%)")],
                className="graph-title"),
        differs_tag("g2_tag"),
        html.Div([html.Div("Outbreak response", className="bar-label"), html.Div(className="bar-track"),
                  html.Div(className="bar-value"), html.Div("Average cases", className="bar-cases")],
                 className="bar-row axis-title"),
        html.Div(rows, className="bars"),
        html.P(id="g2_message", className="field-message"),
        html.P("Quarantine can greatly reduce cases, but it also keeps healthy students home, so "
               "compare both columns. In every option, including no intervention, sick students stay "
               "home.", className="caption"),
        html.P(id="g2_pep_note", className="caption"),
    ], className="avoid-break")


GRAPH_OPTIONS = {"1": "Option 1", "2": "Option 2"}
GRAPH_OPTIONS_INTRO = "Two ways of showing the comparisons, for feedback:"
GRAPH_OPTIONS_NOTE = ("For feedback: Option 1 uses the outbreak response chosen above. Option 2 shows every "
                      "response and marks the chosen one.")


O2_RATE_IDS = [f"o2_rate_{k}" for k in RATE_SLOTS]   # Option 2's copies of the comparison rates
O2_FIRST = SCENARIO_GROUPS_ABM[0]                   # response whose rates can be edited in Option 2
O2_ROWS = [0] + RATE_SLOTS                          # 0: the school's rate


def _o2_cell(side, g, k):
    return html.Div([html.Div(html.Div(id=f"o2_bar_{side}_{g}_{k}", className="bar", style={"width": "0%"}),
                              className="bar-track", **{"aria-hidden": "true"}),
                     html.Div(id=f"o2_value_{side}_{g}_{k}", className="bar-value")], className="nested-cell")


def _o2_label(g, k):
    if k == 0 or g != O2_FIRST:
        return html.Div(id=f"o2_label_{g}_{k}", className="nested-rate")
    inp = comparison_rate_inputs[k - 1]
    return html.Div([
        html.Span([_label("Comparison vaccination rate (%)",
                          dcc.Input(id=f"o2_rate_{k}", type="number", value=inp.value, min=0, max=100,
                                    step="any", debounce=RATE_TYPING_PAUSE, className="rate-input")), "%"],
                  className="text-nowrap"),
        html.Button("×", id=f"o2_remove_{k}", className="remove-rate", n_clicks=0, title="Remove this rate",
                    **{"aria-label": "Remove this vaccination rate"})], className="nested-rate")


def _o2_block(g):
    rows = [html.Div(id=f"o2_group_{g}", className="nested-group")]
    for k in O2_ROWS:
        rows.append(html.Div([_o2_label(g, k), _o2_cell("a", g, k), _o2_cell("b", g, k)],
                             id=f"o2_row_{g}_{k}", className="nested-row"))
    if g == O2_FIRST:
        rows.append(html.Div(html.Button("+ Add a vaccination rate", id="o2_add", className="link-button",
                                         n_clicks=0), id="o2_add_row", className="nested-add"))
    return html.Div(rows, id=f"o2_block_{g}", className="nested-block")


def combined_graph_section():
    """Option 2: two outcomes side by side, bars grouped by outbreak response,
    one bar per vaccination rate (the school's and the comparison rates). The
    comparison rates are edited in the first response's rows; they are the
    same as Option 1's (manage_comparison_rates keeps both in step)."""
    return html.Section([
        html.H2(["Average ", select("o2_outcome_a", "total_school_days_missed", OUTCOMES, "First outcome"),
                 " and average ", select("o2_outcome_b", "cost_total", OUTCOMES, "Second outcome"),
                 " by outbreak response and vaccination rate"], className="graph-title"),
        html.Div([html.Div("Outbreak response, then vaccination rate", className="nested-head nested-axis"),
                  html.Div(id="o2_head_a", className="nested-head"),
                  html.Div(id="o2_head_b", className="nested-head"),
                  *[_o2_block(g) for g in SCENARIO_GROUPS_ABM]], className="nested-bars"),
        html.P(id="o2_message", className="field-message"),
        html.P(f"Change the vaccination rates in the first group ({STRATEGIES[O2_FIRST].lower()}): the "
               "other groups follow. They are the same rates as in Option 1.", className="caption"),
        html.P("Quarantine can greatly reduce cases, but it also keeps healthy students home. In every "
               "option, including no intervention, sick students stay home.", className="caption"),
        html.P(id="o2_pep_note", className="caption"),
    ], className="avoid-break")


def graph_options_section():
    """The comparison graphs in two layouts (subtabs), to collect feedback."""
    return html.Section([
        html.Div([html.Span(GRAPH_OPTIONS_INTRO, className="option-intro"),
                  dbc.RadioItems(id="graph_option", value="1", inline=True, className="option-tabs",
                                 options=[{"label": v, "value": k} for k, v in GRAPH_OPTIONS.items()],
                                 inputClassName="btn-check", labelClassName="option-tab",
                                 labelCheckedClassName="active")],
                 className="option-switch no-print"),
        html.P(GRAPH_OPTIONS_NOTE, className="caption no-print"),
        html.Div([rates_graph_section(), strategies_graph_section()], id="option_1", className="graph-option"),
        html.Div(combined_graph_section(), id="option_2", className="graph-option d-none"),
    ], className="graph-options")


def curves_section():
    return html.Section([
        html.H2(["How outbreaks could unfold at a vaccination rate of ",
                 rate_input("ts_rate", 85, "Vaccination rate (%)"), " with ",
                 select("ts_strategy", DEFAULT_STRATEGY, strategy_options(), "Outbreak response")],
                className="graph-title"),
        differs_tag("ts_tag"),
        html.P(CURVES_CAPTION, className="caption"),
        html.P(id="ts_message", className="field-message"),
        dcc.Graph(id="spaghetti_plot", figure=EMPTY_SPAGHETTI_PLOT_INFECTED_MA, responsive=True,
                  style={"height": "420px"}),
    ], className="no-print")


CURVES_CAPTION = ("Each line is one of 20 simulated outbreaks (7-day averages of the number of infected "
                  "students). Of the 20, the blue line is the one closest to the typical (median) "
                  "outbreak size across all simulations.")


def notes_section():
    return html.Section([
        html.H2("About these numbers"),
        html.Ul([
            html.Li("The economic impact is not a bill to the school. It adds up the value of missed "
                    "school days, caregivers' missed work and medical care."),
            html.Li("Only spread among this school's students is included. Cases in families and the "
                    "community, deaths and long-term illness are not."),
            html.Li("Public health response costs, such as contact tracing, are also not included "
                    "unless added in the details tab."),
        ]),
        html.P(["Model, assumptions and data sources are in ",
                html.Button("Details & assumptions", id="see_details", className="link-button",
                            n_clicks=0), ". About vaccination: ",
                html.A("CDC's MMR vaccination page", target="_blank",
                       href="https://www.cdc.gov/vaccines/vpd/mmr/public/index.html"), "."],
               className="no-print"),
    ], className="notes avoid-break")


def main_results():
    return html.Div([
        html.Div("Updating", className="updating-label", role="status"),
        html.H1("What a measles outbreak could mean for your school", className="print-only"),
        html.Section([html.H2("What could happen in your school"), choices_section(), headline_section()],
                     className="avoid-break"),
        table_section(), graph_options_section(),
        curves_section(), notes_section()], id="main_results")


# What "vaccination after exposure" assumes (its settings are in the details tab)
@callback(
    [Output("pep_note_top", "children"), Output("g2_pep_note", "children"), Output("o2_pep_note", "children")],
    [Input("strategy_selector", "value"), Input("abm_quarantine", "value"), Input("pep_scope", "value"),
     Input("pep_uptake", "value"), Input("pep_effectiveness", "value"), Input("pep_skip_quarantine", "value")])
def describe_pep(strategy, quarantine, scope, uptake, effectiveness, skip):
    text = pep_description(quarantine, scope, uptake, effectiveness, bool(skip))
    return text if strategy == "pep" else "", text, text


# Headline numbers and table
############################

def times_measles_enters(I0: int) -> str:
    return "each time measles enters the school" + \
        ("" if I0 == 1 else f" with {I0} infected students at the start")


@callback(
    [Output("outbreak_definition", "children"), Output("prob_outbreak", "children"),
     Output("outbreak_size", "children"), Output("table_caption", "children"),
     Output("summary_table", "children")],
    Input("scenario_summary", "data"), Input("strategy_selector", "value"))
def update_headline_and_table(summary, strategy):
    if not summary or not summary["valid"]:
        return "", "—", "—", "Check the school settings to see results.", summary_table(None)
    item = find_item(summary, strategy, summary["current_rate"])
    threshold = summary["threshold"]
    if item["size"] is None:
        size = f"Fewer than {threshold} new cases"
    else:
        (u0, u1), (v0, v1) = item["size"]
        size = [html.Span([range_text(u0, u1) + " ", html.Small("unvaccinated")], className="text-nowrap"), " ",
                html.Span([range_text(v0, v1) + " ", html.Small("vaccinated")], className="text-nowrap")]
    caption = f"On average, {times_measles_enters(summary['I0'])}, including times when it does not spread."
    return f"{threshold} or more new cases", \
        dashboard_exceedance_prob_str(item["prob"]).replace("\\", ""), size, caption, summary_table(item)


def summary_table(item: dict | None) -> html.Table:
    rows = []
    for key, name in TABLE_ROWS:
        money = key in MONEY_OUTCOMES
        if item is None:
            mean, rng = "—", "—"
        else:
            lo, hi = item["range"][key]
            mean = rounded_average(item["mean"][key], money)
            rng = f"{rounded_bound(lo, money)} to {rounded_bound(hi, money)}"
        rows.append(html.Tr([html.Th(name, scope="row"), html.Td(html.B(mean)), html.Td(rng)]))
    head = html.Tr([html.Td(""), html.Th("Average", scope="col"), html.Th("Could range from", scope="col")])
    return html.Table([html.Thead(head), html.Tbody(rows)], className="summary-table")


# Comparison vaccination rates (first graph)
############################################
# rate_rows: {"shown": [bool] * n, "edited": [bool] * n}. Rates that the user
# did not edit follow the school's rate; edited, added and removed ones stay.

EXTRA_RATES = [95.0, 90.0, 80.0, 98.0, 70.0, 92.0, 75.0, 60.0]


def added_rate(current, rates: list) -> float:
    """Default of a new comparison rate: halfway between the highest rate shown
    and 100%, or between 100% and the second highest when 100% is shown."""
    used = {round_rate(r) for r in [current, *rates] if r is not None and 0 <= r <= 100}
    below = sorted(r for r in used if r < 100)
    if below:
        rate = round_rate((below[-1] + 100) / 2)
        if rate not in used:
            return rate
    return next(r for r in EXTRA_RATES if r not in used)


def next_rates(trigger: str | None, current, values: list, rows: dict) -> tuple[list, dict]:
    """New comparison rates and rows after an event (id of the component)."""
    values, shown, edited = list(values), list(rows["shown"]), list(rows["edited"])
    if trigger == "vax_rate_selector":
        if current is not None and 0 <= current <= 100:
            for i, rate in enumerate(suggested_comparison_rates(current)):
                if shown[i] and not edited[i]:
                    values[i] = rate
    elif trigger == "g1_add":
        if False in shown:
            i = shown.index(False)
            values[i] = added_rate(current, [v for v, s in zip(values, shown) if s])
            shown[i] = edited[i] = True
    elif trigger and trigger.startswith("g1_remove_"):
        i = int(trigger.rsplit("_", 1)[1]) - 1
        values[i], shown[i], edited[i] = None, False, True
    elif trigger in RATE_INPUT_IDS:
        edited[RATE_INPUT_IDS.index(trigger)] = True
    return values, {"shown": shown, "edited": edited}


def quick_items(trigger, values: list, rows: dict, req, summary, strategies: list[str]) -> dict:
    """Scenarios of a comparison rate the user just added or entered, for the
    graph it was entered in (graph 1: its response; Option 2: every response),
    simulated alone so the graph updates before the full grid (with the
    details tab) is run. {summary key: item}, or {} if not needed."""
    if not (trigger == "g1_add" or trigger in RATE_INPUT_IDS):
        return {}
    if not (req and req.get("valid") and not req.get("is_browser") and summary and summary.get("valid")):
        return {}
    if not summary["responses_modelled"]:
        strategies = strategies[:1]
    rates = [v for v, s in zip(values, rows["shown"]) if s]
    out = {}
    for rate, _ in rate_row_states(summary["current_rate"], rates, [True] * len(rates),
                                   summary["population"], summary["I0"]):
        for strategy in strategies:
            group = strategy if summary["responses_modelled"] else None
            if rate is not None and find_item(summary, strategy, rate) is None:
                out[summary_key(group, rate)] = scenario_item(
                    simulate_request_scenario(req, group, rate), summary["I0"], summary["threshold"],
                    summary["cost_params"])
    return out


def as_graph1_trigger(trigger):
    """Option 2's rate controls do what graph 1's do."""
    if trigger == "o2_add":
        return "g1_add"
    if trigger and trigger.startswith("o2_remove_"):
        return "g1_remove_" + trigger.rsplit("_", 1)[1]
    if trigger in O2_RATE_IDS:
        return RATE_INPUT_IDS[O2_RATE_IDS.index(trigger)]
    return trigger


@callback(
    [Output(i, "value") for i in RATE_INPUT_IDS + O2_RATE_IDS] +
    [Output("rate_rows", "data"), Output("grid_rates", "data"), Output("grid_pending", "data"),
     Output("g1_quick", "data")],
    [Input("vax_rate_selector", "value"), Input("g1_add", "n_clicks")] +
    [Input(f"g1_remove_{k}", "n_clicks") for k in RATE_SLOTS] +
    [Input(i, "value") for i in RATE_INPUT_IDS] +
    [Input("o2_add", "n_clicks")] + [Input(f"o2_remove_{k}", "n_clicks") for k in RATE_SLOTS] +
    [Input(i, "value") for i in O2_RATE_IDS] +
    [State("rate_rows", "data"), State("grid_rates", "data"), State("grid_pending", "data"),
     State("sim_request", "data"), State("scenario_summary", "data"), State("g1_strategy", "value")],
    prevent_initial_call=True)
def manage_comparison_rates(current, n_add, *args):
    """Comparison rates of graph 1, and the rates of the full grid of
    simulations (grid_rates, read by app_engines.build_request).

    When the school's rate changes, grid_rates is set here, so that the grid
    is run once, with the new comparison rates. When a comparison rate is
    added or entered, its graph 1 scenario is simulated alone (quick_items)
    and the new rates go to grid_pending: the browser copies them to
    grid_rates once graph 1 is drawn (ui.release_grid). Setting grid_rates
    here would make Dash hold graph 1 until the whole grid is done."""
    n = len(RATE_SLOTS)
    values = list(args[n:2 * n])
    o2_values = list(args[3 * n + 1:4 * n + 1])
    rows, grid, pending, req, summary, strategy = args[4 * n + 1:]
    raw = dash.ctx.triggered_id
    trigger = as_graph1_trigger(raw)
    if raw in O2_RATE_IDS:                  # rate entered in Option 2
        k = O2_RATE_IDS.index(raw)
        values[k] = o2_values[k]
    new_values, new_rows = next_rates(trigger, current, values, rows)
    strategies = SCENARIO_GROUPS_ABM if raw is not None and raw.startswith("o2_") else [strategy]
    quick = quick_items(trigger, new_values, new_rows, req, summary, strategies)
    new_grid = [v if s else None for v, s in zip(new_values, new_rows["shown"])]
    g1_values = list(args[n:2 * n])
    # each set of boxes only gets the values that differ (not the box being typed in)
    return [v if v != old else dash.no_update for v, old in zip(new_values, g1_values)] + \
        [v if v != old else dash.no_update for v, old in zip(new_values, o2_values)] + \
        [new_rows, new_grid if trigger == "vax_rate_selector" and new_grid != grid else dash.no_update,
         new_grid if new_grid != pending else dash.no_update,
         {"request_id": (summary or {}).get("request_id"), "items": quick} if quick else dash.no_update]


def rate_row_states(current: float, values: list, shown: list, population=None,
                    I0=None) -> list[tuple[float | None, str]]:
    """(rate to display or None, message) for each comparison slot. With the
    school's enrollment and initial cases, rates that leave too few
    unvaccinated students are rejected (as for the school's own rate)."""
    out, seen = [], {round_rate(current)}
    for v, s in zip(values, shown):
        if not s:
            out.append((None, ""))
        elif v is None or not 0 <= v <= 100:
            out.append((None, "Enter a rate from 0 to 100"))
        elif rate_too_high(round_rate(v), population, I0):
            out.append((None, rate_too_high(round_rate(v), population, I0)))
        elif round_rate(v) in seen:
            out.append((None, "This rate is already shown"))
        else:
            seen.add(round_rate(v))
            out.append((round_rate(v), ""))
    return out


def bar_widths(values: list[float | None]) -> list[dict]:
    top = max([v for v in values if v is not None], default=0)
    return [{"width": f"{100 * v / top:.1f}%" if v and top > 0 else "0%"} for v in values]


def _tag(text: str | None):
    return (text or "", {} if text else {"display": "none"})


def differs_text(shown: str, where: str = "the choices above for your school") -> str:
    return f"The graph shows: {shown}, which is different from {where}. "


@callback(
    [Output("g1_current_rate", "children"), Output("g1_tag_text", "children"),
     Output("g1_tag", "style"), Output("g1_add", "style")] +
    [Output(f"g1_row_{k}", "style") for k in RATE_SLOTS] +
    [Output(f"g1_bar_{k}", "style") for k in [0] + RATE_SLOTS] +
    [Output(f"g1_value_{k}", "children") for k in [0] + RATE_SLOTS],
    [Input("scenario_summary", "data"), Input("g1_outcome", "value"), Input("g1_strategy", "value"),
     Input("strategy_selector", "value"), Input("rate_rows", "data"), Input("g1_quick", "data")] +
    [Input(i, "value") for i in RATE_INPUT_IDS])
def update_rates_graph(summary, outcome, strategy, school_strategy, rows, quick, *values):
    shown = rows["shown"]
    row_styles = [{} if s else {"display": "none"} for s in shown]
    add_style = {"display": "none"} if all(shown) else {}
    differs = strategy != school_strategy
    tag = _tag(differs_text(STRATEGIES[strategy].lower()) if differs else None)
    n = len(RATE_SLOTS) + 1
    if not summary or not summary["valid"]:
        return [_school_rate_label("—", differs), *tag, add_style, *row_styles, *bar_widths([None] * n),
                *["—"] * n]
    current, money = summary["current_rate"], outcome in MONEY_OUTCOMES
    states = [(current, "")] + rate_row_states(current, values, shown, summary["population"],
                                                 summary["I0"])
    # scenarios simulated alone (quick_items) until the grid with them is there
    extra = quick["items"] if quick and quick["request_id"] == summary["request_id"] else {}
    group = strategy if summary["responses_modelled"] else None
    items = [find_item(summary, strategy, r) or extra.get(summary_key(group, r)) if r is not None else None
             for r, _ in states]
    means = [i["mean"][outcome] if i else None for i in items]
    texts = [html.Span(msg, className="field-message") if msg else
             bar_value(m, money) if m is not None else "Updating" if r is not None else ""
             for (r, msg), m in zip(states, means)]
    return [_school_rate_label(rate_text(current), differs), *tag, add_style, *row_styles, *bar_widths(means),
            *texts]


def _school_rate_label(rate: str, differs: bool):
    """The school's rate in graph 1, marked as the school's only while the
    graph shows the school's outbreak response."""
    return [html.B(rate), "" if differs else " Your school"]


def _o2_outputs() -> list[tuple[str, str]]:
    out = [("o2_head_a", "children"), ("o2_head_b", "children"), ("o2_message", "children"),
           ("o2_add_row", "style")]
    for g in SCENARIO_GROUPS_ABM:
        out += [(f"o2_group_{g}", "children"), (f"o2_block_{g}", "style"), (f"o2_row_{g}_0", "className")]
        for k in O2_ROWS:
            if k:
                out.append((f"o2_row_{g}_{k}", "style"))
            if k == 0 or g != O2_FIRST:
                out.append((f"o2_label_{g}_{k}", "children"))
            out += [(f"o2_{part}_{side}_{g}_{k}", prop) for part, prop in (("bar", "style"), ("value", "children"))
                    for side in "ab"]
    return out


O2_OUTPUTS = _o2_outputs()


def combined_graph(summary, outcomes: list[str], school_strategy: str, rows: dict, values: list,
                   extra: dict) -> dict:
    """{(id, property): value} of Option 2. Bars are scaled per outcome."""
    shown = rows["shown"]
    out = {key: "" for key in O2_OUTPUTS}
    out.update({(f"o2_row_{g}_{k}", "style"): {} if shown[k - 1] else {"display": "none"}
                for g in SCENARIO_GROUPS_ABM for k in RATE_SLOTS})
    out[("o2_add_row", "style")] = {"display": "none"} if all(shown) else {}
    out[("o2_head_a", "children")], out[("o2_head_b", "children")] = (capitalize(OUTCOMES[o]) for o in outcomes)
    valid = bool(summary and summary["valid"])
    modelled = valid and summary["responses_modelled"]
    current = summary["current_rate"] if valid else None
    pep_q = summary.get("pep_quarantine") if valid else None
    states = [(current, "")] + (rate_row_states(current, values, shown, summary["population"], summary["I0"])
                                 if valid else [(None, "")] * len(RATE_SLOTS))
    cells = {}
    for g in SCENARIO_GROUPS_ABM:
        hidden = valid and not modelled and g != O2_FIRST
        out[(f"o2_block_{g}", "style")] = {"display": "none"} if hidden else {}
        out[(f"o2_group_{g}", "children")] = strategy_label(g if modelled or not valid else None, pep_q)
        own = g == school_strategy or (valid and not modelled)
        out[(f"o2_row_{g}_0", "className")] = "nested-row highlighted" if own else "nested-row"
        out[(f"o2_label_{g}_0", "children")] = [html.B(rate_text(current) if valid else "—"),
                                                 html.Span(" Your school", className="your-school") if own else ""]
        for k, (r, msg) in zip(O2_ROWS, states):
            if k and g != O2_FIRST:
                out[(f"o2_label_{g}_{k}", "children")] = rate_text(r) if r is not None else ""
                if r is None and shown[k - 1]:          # invalid rate: only its box (first group) is shown
                    out[(f"o2_row_{g}_{k}", "style")] = {"display": "none"}
            item = None
            if valid and r is not None:
                item = find_item(summary, g, r) or extra.get(summary_key(g if modelled else None, r))
            cells[(g, k)] = (item, r, msg)
    for side, o in zip("ab", outcomes):
        keys = list(cells)
        means = [cells[key][0]["mean"][o] if cells[key][0] else None for key in keys]
        for (g, k), m, w in zip(keys, means, bar_widths(means)):
            item, r, msg = cells[(g, k)]
            out[(f"o2_bar_{side}_{g}_{k}", "style")] = w
            out[(f"o2_value_{side}_{g}_{k}", "children")] = (
                html.Span(msg, className="field-message") if msg and side == "a" else
                bar_value(m, o in MONEY_OUTCOMES) if m is not None else
                "Updating" if r is not None and valid else "" if msg or not valid and k else "—")
    if valid and not modelled:
        out[("o2_message", "children")] = \
            "The selected model does not simulate outbreak responses, so they cannot be compared."
    return out


@callback(
    [Output(i, p) for i, p in O2_OUTPUTS],
    [Input("scenario_summary", "data"), Input("o2_outcome_a", "value"), Input("o2_outcome_b", "value"),
     Input("strategy_selector", "value"), Input("rate_rows", "data"), Input("g1_quick", "data")] +
    [Input(i, "value") for i in RATE_INPUT_IDS])
def update_combined_graph(summary, outcome_a, outcome_b, school_strategy, rows, quick, *values):
    extra = quick["items"] if summary and quick and quick["request_id"] == summary.get("request_id") else {}
    out = combined_graph(summary, [outcome_a, outcome_b], school_strategy, rows, list(values), extra)
    return [out[key] for key in O2_OUTPUTS]


# Graphs with their own vaccination rate and response
#####################################################

@callback(Output("g1_strategy", "value"),
          Input("strategy_selector", "value"), Input("g1_tag_reset", "n_clicks"),
          prevent_initial_call=True)
def reset_rates_graph(strategy, _):
    return strategy


def school_rate(vax_rate):
    """The school's rate as simulated (same rounding as build_request)."""
    return round_rate(100 * (0.01 * float(vax_rate)))


@callback(Output("g2_rate", "value"),
          Input("vax_rate_selector", "value"), Input("g2_tag_reset", "n_clicks"),
          prevent_initial_call=True)
def reset_strategies_graph(vax_rate, _):
    return dash.no_update if vax_rate is None else school_rate(vax_rate)


def reset_scenario_view(vax_rate, strategy):
    """A change of the school's rate (or response) only resets that menu."""
    trigger = dash.ctx.triggered_id
    rate = dash.no_update if vax_rate is None or trigger == "strategy_selector" else school_rate(vax_rate)
    return rate, dash.no_update if trigger == "vax_rate_selector" else strategy


# the outbreak curves (main tab) and the scenario explorer (details tab) follow the school
for _prefix, _tag_id in (("ts", "ts_tag"), ("explorer", "explorer_tag")):
    callback(Output(f"{_prefix}_rate", "value"), Output(f"{_prefix}_strategy", "value"),
             Input("vax_rate_selector", "value"), Input("strategy_selector", "value"),
             Input(f"{_tag_id}_reset", "n_clicks"), prevent_initial_call=True)(
        lambda vax_rate, strategy, _: reset_scenario_view(vax_rate, strategy))
reset_curves_graph = reset_scenario_view


def _valid_rate(x) -> bool:
    return x is not None and 0 <= x <= 100


RATE_MESSAGE = "Enter a vaccination rate from 0 to 100."


@callback(
    [Output("g2_tag_text", "children"), Output("g2_tag", "style"), Output("g2_message", "children")] +
    [Output(f"g2_label_{g}", "children") for g in SCENARIO_GROUPS_ABM] +
    [Output(f"g2_row_{g}", "className") for g in SCENARIO_GROUPS_ABM] +
    [Output(f"g2_bar_{g}", "style") for g in SCENARIO_GROUPS_ABM] +
    [Output(f"g2_value_{g}", "children") for g in SCENARIO_GROUPS_ABM] +
    [Output(f"g2_cases_{g}", "children") for g in SCENARIO_GROUPS_ABM],
    [Input("scenario_summary", "data"), Input("g2_outcome", "value"), Input("g2_rate", "value"),
     Input("strategy_selector", "value")],
    [State("sim_request", "data"), State("vax_rate_selector", "value")])
def update_strategies_graph(summary, outcome, rate, strategy, req, vax_rate):
    groups = SCENARIO_GROUPS_ABM
    valid = bool(summary and summary["valid"])
    pep_q = summary.get("pep_quarantine") if valid else None
    differs = _valid_rate(rate) and _valid_rate(vax_rate) and round_rate(rate) != school_rate(vax_rate)
    labels = [[html.B(strategy_label(g, pep_q)), "" if differs else " Your school"] if g == strategy
              else strategy_label(g, pep_q) for g in groups]
    classes = ["bar-row highlighted" if g == strategy else "bar-row" for g in groups]
    tag = _tag(differs_text(f"{rate_text(round_rate(rate))} vaccinated") if differs else None)
    message = ""
    items = [None] * len(groups)
    if not _valid_rate(rate):
        message = RATE_MESSAGE
    elif valid and rate_too_high(round_rate(rate), summary["population"], summary["I0"]):
        message = rate_too_high(round_rate(rate), summary["population"], summary["I0"]) + "."
    elif valid:
        rate = round_rate(rate)
        if summary["responses_modelled"]:
            items = [find_item(summary, g, rate) or
                     scenario_item(simulate_request_scenario(req, g, rate), summary["I0"],
                                   summary["threshold"], summary["cost_params"]) for g in groups]
        else:
            message = "The selected model does not simulate outbreak responses, so they cannot be compared."
    money = outcome in MONEY_OUTCOMES
    means = [i["mean"][outcome] if i else None for i in items]
    return [*tag, message, *labels, *classes, *bar_widths(means),
            *[bar_value(m, money) if m is not None else "—" for m in means],
            *[bar_value(i["mean"]["cases"]) if i else "—" for i in items]]


def scenario_view(summary, rate, strategy, req, vax_rate, school_strategy,
                  where="the choices above for your school"):
    """(scenario or None, tag text and style, message) of a graph with its own
    vaccination rate and response: the outbreak curves and the scenario explorer."""
    if not _valid_rate(rate):
        return None, *_tag(None), RATE_MESSAGE
    rate = round_rate(rate)
    differs = strategy != school_strategy or (_valid_rate(vax_rate) and rate != school_rate(vax_rate))
    tag = _tag(differs_text(f"{rate_text(rate)} vaccinated, {STRATEGIES[strategy].lower()}", where)
               if differs and _valid_rate(vax_rate) else None)
    if not summary or not summary["valid"] or not req or not req["valid"]:
        return None, *tag, ""
    if rate_too_high(rate, summary["population"], summary["I0"]):
        return None, *tag, rate_too_high(rate, summary["population"], summary["I0"]) + "."
    return simulate_request_scenario(req, strategy, rate), *tag, ""


@callback(
    [Output("spaghetti_plot", "figure"), Output("ts_tag_text", "children"), Output("ts_tag", "style"),
     Output("ts_message", "children")],
    [Input("scenario_summary", "data"), Input("ts_rate", "value"), Input("ts_strategy", "value")],
    [State("sim_request", "data"), State("vax_rate_selector", "value"),
     State("strategy_selector", "value")])
def update_curves_graph(summary, rate, strategy, req, vax_rate, school_strategy):
    sc, *rest = scenario_view(summary, rate, strategy, req, vax_rate, school_strategy)
    return (scenario_curves_fig(sc) if sc else EMPTY_SPAGHETTI_PLOT_INFECTED_MA), *rest


@callback(
    [Output("explorer_plot", "figure"), Output("explorer_prob", "children"),
     Output("explorer_size", "children"), Output("explorer_prob_title", "children"),
     Output("explorer_size_title", "children"), Output("explorer_tag_text", "children"),
     Output("explorer_tag", "style"), Output("explorer_message", "children")],
    [Input("explorer_trigger", "data"), State("scenario_summary", "data"), State("explorer_rate", "value"),
     State("explorer_strategy", "value"), State("sim_request", "data"), State("vax_rate_selector", "value"),
     State("strategy_selector", "value")], prevent_initial_call=True)
def explorer_callback(trigger, *args):
    return update_scenario_explorer(*args)


# computed only while the details tab is shown (ui.explorer_gate)
clientside_callback(
    ClientsideFunction(namespace="ui", function_name="explorer_gate"),
    Output("explorer_gate", "data"),
    Input("scenario_summary", "data"), Input("tabs", "active_tab"), Input("explorer_rate", "value"),
    Input("explorer_strategy", "value"))


def update_scenario_explorer(summary, rate, strategy, req, vax_rate, school_strategy):
    """Scenario explorer of the details tab: statistics and curves of any
    vaccination rate and response."""
    sc, *rest = scenario_view(summary, rate, strategy, req, vax_rate, school_strategy,
                              "your school's settings (top of the page)")
    if sc is None:
        return EMPTY_SPAGHETTI_PLOT_INFECTED_MA, "—", "—", "", "", *rest
    I0, threshold = summary["I0"], summary["threshold"]
    total = np.asarray(sc["new_unvax"]) + np.asarray(sc["new_vax"])
    prob = dashboard_exceedance_prob_str((total >= threshold).mean()).replace("\\", "")
    size = outbreak_size_ranges(sc, I0, threshold)
    size_text = f"Fewer than {threshold} new cases" if size is None else \
        f"{range_text(*size[0])} unvaccinated, {range_text(*size[1])} vaccinated"
    return scenario_curves_fig(sc), prob, size_text, f"Chance of {threshold} or more new cases", \
        f"Likely outbreak size, if {threshold} or more new cases (95% range)", *rest


def capitalized_outcomes() -> dict:
    return {k: capitalize(v) for k, v in OUTCOMES.items()}
