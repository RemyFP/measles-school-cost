#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@author: rfp437

>(^_^)> ~~~~
"""

# TODO: streamline the single population / multiple population stuff?
#   Some confusing stuff... e.g. remembering that some parameters are actually
#   a LIST (but of 1 element, for 1 subpopulation)

from dash import Dash, html, dcc, callback, clientside_callback, ClientsideFunction, \
    Output, Input, State
import pandas as pd
import numpy as np
import copy
import re
import dash_bootstrap_components as dbc
import measles_single_population as msp
import subprocess

from app_static_graphics import navbar, bottom_credits
from app_dynamic_graphics import school_settings_panel, details_settings_panel, details_results
from app_computation_functions import cost_results_table, cost_bar_fig, scenario_box_fig, \
    EMPTY_COST_BAR_FIG, EMPTY_BOX_FIG
from app_selectors import SELECTOR_DEFAULTS, comparison_rate_inputs
from app_main_tab import O2_RATE_IDS, main_results, cost_params_from_inputs, sim_info, school_rate, \
    COST_INPUT_IDS, RATE_SLOTS
from app_text import OUTCOMES, STRATEGIES, capitalize, strategy_label, rate_text, round_rate, \
    vaccinated_count
from app_share import share_config, link_ids, parse_link, link_tab, apply_values, components_by_id, \
    RATE_IDS
from app_prerender import prerender, prepare_default
from cost_model import COST_DEFAULTS, ADULT_CASE_RATIO, N_COUNTERFACTUALS, \
    summarize_scenario, compute_outbreak_costs, school_day_value, \
    caregiver_shares, school_type_from_grade
import dash

# Model-engine testing panel (compartmental vs ABM, Python vs JavaScript) and
# simulation callbacks
from app_engines import engine_stores, engine_testing_accordion, timing_section, \
    quarantine_length_input, pep_input, scenario_key, school_scenario
from model_engines import warm_up, SCENARIO_GROUPS_ABM, ABM_SETTINGS_DEFAULT

# Show the "Model Engine (testing)" and "Simulation time" panels
SHOW_TESTING_PANELS = False

DASHBOARD_CONFIG = {
    'num_simulations_graph': 20,
    'num_simulations_results': 1000,
    'simulation_seed': 147125098488,
    'spaghetti_curve_selection_seed': 12345,
}
STATE_DATA_SUBFOLDER = 'state_data/'

msp.DEFAULT_MSP_PARAMS["simulation_seed"] = DASHBOARD_CONFIG["simulation_seed"]

# TODO -- again, this can be streamlined... but here is
#   the initial stab at generalizing the code to multiple states...
#   We can also cache the dataframe subsets...
# TODO -- maybe... put state-to-CSV mapping in JSON file?

state_name_to_two_letter_code = {
    "Connecticut": "CT",
    "Maryland": "MD",
    "New Mexico": "NM",
    "New York": "NY",
    "North Carolina": "NC",
    "Pennsylvania": "PA",
    "Texas": "TX",
    "Alabama": "AL",
    "Arizona": "AZ", 
    "California": "CA", 
    "Colorado": "CO",
    "Iowa": "IA", 
    "Massachusetts": "MA",  
    "Michigan": "MI",
    "Minnesota": "MN", 
    "Oregon": "OR", 
    "Washington": "WA",
    "Idaho": "ID",
    "Indiana": "IN",
    "Kansas": "KS",
    "Kentucky": "KY",
    "Louisiana": "LA",
    "Maine": "ME",
    "Wisconsin": "WI",
}

df_sort_grades = pd.DataFrame({
    "Grade": [
        "Kindergarten", "1st Grade", "2nd Grade", "3rd Grade", "4th Grade",
        "5th Grade", "6th Grade", "7th Grade", "8th Grade", "9th Grade",
        "10th Grade", "11th Grade", "12th Grade"],
    "grade_sort_order": list(range(13))
})


state_to_df_map = {
    state_name: pd.read_csv(STATE_DATA_SUBFOLDER + state_code + '_MMR_vax_rate.csv')
    for state_name, state_code in state_name_to_two_letter_code.items()
}

# Formatting of state dataframes
for state_name, df in state_to_df_map.items():
    df['County'] = df['County'].str.title()
    df['School District or Name'] = df['School District or Name'].str.title()
    df['School District or Name'] = df['School District or Name'].str\
        .replace('\r', ' ', regex=True)\
        .replace('\n', ' ', regex=True)
    df['School District or Name'] = df['School District or Name'].str.\
        replace('  ', ' ')
    df['School District or Name'] = df['School District or Name'].str\
        .replace('Isd', 'ISD')\
        .replace('Csd', 'CSD')

def get_county_subset_df(state_str, county_str) -> pd.DataFrame:
    state_subset_df = state_to_df_map[state_str]
    county_subset_df = state_subset_df[state_subset_df["County"] == county_str]

    return county_subset_df


# Generalizing state/county/school selection for different states
#   After state selection, county selection options should update
#   After county selection, school selection options should update


@callback(
    [Output('dashboard_params', 'data')],
    [State('dashboard_params', 'data'),
     Input('school_size_selector', 'value'),
     Input('vax_rate_selector', 'value'),
     Input('I0_selector', 'value'),
     Input('R0_selector', 'value'),
     Input('latent_period_selector', 'value'),
     Input('infectious_period_selector', 'value'),
     Input('threshold_selector', 'value'),
     Input('vaccine_efficacy_selector', 'value'),
     Input('vaccinated_infectiousness_selector', 'value'),
     Input('n_grades_selector', 'value'),
     Input('class_size_selector', 'value'),
     Input('mixing_class_selector', 'value'),
     Input('mixing_grade_selector', 'value'),
     Input('mixing_school_selector', 'value')]
)
def create_params_from_selectors(params_dict,
                                 school_size,
                                 vax_rate_percent,
                                 I0,
                                 R0,
                                 latent_period,
                                 infectious_period,
                                 outbreak_threshold,
                                 vaccine_efficacy,
                                 vaccinated_infectiousness,
                                 n_grades=None,
                                 class_size=None,
                                 mixing_class=None,
                                 mixing_grade=None,
                                 mixing_school=None):
    school_size = school_size if school_size is not None else SELECTOR_DEFAULTS['school_size']
    vax_rate_percent = vax_rate_percent if vax_rate_percent is not None else SELECTOR_DEFAULTS['vax_rate']
    I0 = I0 if I0 is not None else SELECTOR_DEFAULTS['I0']
    R0 = R0 if R0 is not None else SELECTOR_DEFAULTS['R0']
    latent_period = latent_period if latent_period is not None else SELECTOR_DEFAULTS['latent_period']
    infectious_period = infectious_period if infectious_period is not None else SELECTOR_DEFAULTS[
        'infectious_period']
    outbreak_threshold = outbreak_threshold if outbreak_threshold is not None else SELECTOR_DEFAULTS[
        'outbreak_threshold']
    vaccine_efficacy = vaccine_efficacy if vaccine_efficacy is not None else SELECTOR_DEFAULTS[
        'vaccine_efficacy_selector']
    vaccinated_infectiousness = vaccinated_infectiousness if vaccinated_infectiousness is not None else \
        SELECTOR_DEFAULTS[
            'vaccinated_infectiousness_selector']

    # counts that are not whole numbers are kept as entered, so that
    # check_inputs_validity rejects them instead of rounding them silently
    params_dict['population'] = [_whole(school_size)]
    params_dict['vax_prop'] = [0.01 * float(vax_rate_percent)]
    params_dict['I0'] = [_whole(I0)]
    params_dict['R0'] = float(R0)
    params_dict['incubation_period'] = float(latent_period)
    params_dict['infectious_period'] = float(infectious_period)
    params_dict['threshold_values'] = [int(outbreak_threshold)]
    params_dict['vaccine_efficacy'] = float(0.01 * vaccine_efficacy)
    params_dict['relative_infectiousness_vaccinated'] = float(1 - 0.01 * vaccinated_infectiousness)
    # School structure (agent-based model only). Mixing weights are kept as
    # entered (checked in check_inputs_validity), missing values -> defaults.
    params_dict['n_grades'] = n_grades if n_grades is not None else SELECTOR_DEFAULTS['n_grades']
    params_dict['class_size'] = class_size if class_size is not None else SELECTOR_DEFAULTS['class_size']
    params_dict['mixing_weights_pct'] = [
        w if w is not None else d for w, d in
        zip((mixing_class, mixing_grade, mixing_school), SELECTOR_DEFAULTS['mixing_weights_pct'])]

    # Bug I got stuck on for awhile -- dcc.State can certainly handle dictionaries
    # HOWEVER -- callbacks always expect the return type to be a list or tuple
    #   if there are multiple values -- so we wrap the dictionary in a list,
    #   but we do not have to modify anything else -- dash just knows how to
    #   parse this output :)
    return [params_dict]


def _whole(x):
    x = float(x)
    return int(x) if x.is_integer() else x


@callback(
    [Output('inputs_are_valid', 'data'),
     Output('warning_str', 'children')],
    [Input('dashboard_params', 'data')]
)
def check_inputs_validity(params_dict: dict) -> str:
    """
    IMPORTANT: vax_proportion must be between [0,1] --

    TODO: fix inconsistencies with variable naming for vax percent --
        I can see this being a cause of a bug/misunderstanding in the future
        -- sometimes it's in percent form (so like an int, like 95)
        and sometimes it's in decimal form
    """
    # Assuming single population -- again, single population / multiple population stuff
    #   is confusing here -- and the hardcoding could accidentally lead to mistakes in future

    population, I0 = params_dict["population"][0], params_dict["I0"][0]
    if not 0 <= params_dict["vax_prop"][0] <= 1:
        warning_str = "Invalid inputs: vaccination rate must be between 0-100%."
        return False, warning_str
    elif not (isinstance(I0, int) and isinstance(population, int) and I0 >= 1 and population >= 1):
        warning_str = "Invalid inputs: school enrollment and students infected " \
                      "at the start must be whole numbers of at least 1. Please adjust."
        return False, warning_str
    # same count of vaccinated students as the simulations (app_text.vaccinated_count)
    n_unvax = population - vaccinated_count(population, round_rate(100 * params_dict["vax_prop"][0]))
    if n_unvax == 0:
        return False, ("Every student is vaccinated at this rate. The simulation starts with an infected "
                       "unvaccinated student, so it cannot run. Enter a slightly lower vaccination rate "
                       "to see what could happen.")
    elif I0 > n_unvax:
        warning_str = "Invalid inputs: The number of students infected at the start " \
                      "cannot exceed the number of unvaccinated students. Please adjust."
        return False, warning_str
    elif not _school_structure_ok(params_dict):
        return False, ("Invalid inputs: number of grades and class size must be positive whole "
                       "numbers, and the mixing weights whole numbers that sum to 100%. "
                       "Please adjust (Disease and transmission assumptions).")
    else:
        return True, ""


def _is_int(x, lo, hi):
    return isinstance(x, (int, float)) and float(x).is_integer() and lo <= x <= hi


def _school_structure_ok(params_dict: dict) -> bool:
    w = params_dict.get("mixing_weights_pct", SELECTOR_DEFAULTS["mixing_weights_pct"])
    return (_is_int(params_dict.get("n_grades", 1), 1, 13)
            and _is_int(params_dict.get("class_size", 1), 1, 100)
            and all(_is_int(x, 0, 100) for x in w) and sum(w) == 100)


@callback(Output('mixing_weights_sum', 'children'), Output('mixing_weights_sum', 'style'),
          Input('mixing_class_selector', 'value'), Input('mixing_grade_selector', 'value'),
          Input('mixing_school_selector', 'value'), State('mixing_weights_sum', 'style'))
def show_mixing_weights_sum(w_class, w_grade, w_school, style):
    w = [w_class, w_grade, w_school]
    ok = all(_is_int(x, 0, 100) for x in w) and sum(w) == 100
    total = sum(x for x in w if isinstance(x, (int, float)))
    text = f"Sum: {total:g}%" + ("" if ok else " — must be whole numbers summing to 100%")
    return text, {**(style or {}), "color": "inherit" if ok else "red",
                  "font-weight": "400" if ok else "600"}


# Settings filled in automatically
##################################
# These do not run when the page is created (prevent_initial_call), so that
# they do not overwrite the values restored from a shared link (app_share.py).

@callback(Output('cost_school_day_value', 'value'), Input('state_selector', 'value'),
          prevent_initial_call=True)
def set_school_day_value(state):
    """Value of a missed school day: per-pupil spending of the selected state,
    US average when none is selected (users can then edit it)."""
    return school_day_value(state)


def _split_school_label(school_with_age_str: str) -> tuple[str, str]:
    """'Name (Age Group)' -> ('Name', 'Age Group'); 'Name' -> ('Name', '')."""
    if school_with_age_str.endswith(")") and " (" in school_with_age_str:
        school, age_group = school_with_age_str.rsplit(" (", 1)
        return school, age_group[:-1]
    return school_with_age_str, ""


@callback(Output('cost_school_type', 'value'), Input('school_selector', 'value'),
          prevent_initial_call=True)
def set_school_type(school_with_age_str):
    """School type for the caregiver costs: from the grade of the selected
    school's data, unchanged when no school is selected (users can then
    change it)."""
    if not school_with_age_str:
        return dash.no_update
    return school_type_from_grade(_split_school_label(school_with_age_str)[1])


@callback([Output('cost_caregiver_work_loss_prob', 'value'),
           Output('cost_quarantine_caregiver_work_loss_prob', 'value')],
          Input('cost_school_type', 'value'), prevent_initial_call=True)
def set_caregiver_shares(school_type):
    """Caregivers staying home per case / per quarantined student for the
    school type (users can then edit them)."""
    shares = caregiver_shares(school_type)
    return shares["caregiver_work_loss_prob"], shares["quarantine_caregiver_work_loss_prob"]


# Details tab: costs
####################

def _column_label(s, pep_q, is_school=False):
    return ("Your school now: " if is_school else "") + f"{s['vax_rate_pct']:g}% vaccinated\n" + \
        strategy_label(s.get("group"), pep_q)


def _approx(x: float) -> str:
    """Rounded for a statement in words."""
    if x < 10:
        return f"{x:.0f}"
    step = 5 if x < 100 else 10 if x < 1000 else 100
    return f"{step * round(x / step):,.0f}"


def adult_cases_note(base_summary: dict, threshold: int) -> html.Div:
    lo, hi = ADULT_CASE_RATIO
    rng = base_summary["cases_range_if_outbreak"]
    intro = ("Rough indication of spread outside the school (not simulated, not in the costs): "
             f"in US measles cases reported since 2025, there were about {lo:g}–{hi:g} adult "
             "cases (aged 20+) for every case aged 5–19 (CDC, preliminary data). ")
    if rng is None:
        text = intro + (f"In your school now, outbreaks rarely reach {threshold} new "
                        "cases, so there would be few adult cases.")
    else:
        text = intro + (f"If an outbreak reaches {threshold} new cases (likely "
                        f"{rng[0]:,.0f}–{rng[1]:,.0f} school cases in your school now), this "
                        f"would correspond to roughly {_approx(rng[0] * lo)}–{_approx(rng[1] * hi)} "
                        "adult cases in the community.")
    return html.Div(text, style={"margin-top": "0.4em"})


# The Details tab is only computed while it is shown (ui.details_gate sets
# details_trigger): results, school response and cost settings are sent then.
clientside_callback(
    ClientsideFunction(namespace="ui", function_name="details_gate"),
    Output("details_gate", "data"),
    [Input("sim_results", "data"), Input("tabs", "active_tab"), Input("strategy_selector", "value")] +
    [Input(input_id, "value") for input_id in COST_INPUT_IDS.values()])

DETAILS_OUTPUTS = [Output('cost_table', 'children'),
                   Output('cost_notes', 'children'),
                   Output('cost_bar_chart', 'figure'),
                   Output('cost_box_chart', 'figure'),
                   Output('outcome_box_chart', 'figure'),
                   Output('cost_cols_shown', 'options'),
                   Output('cost_cols_shown', 'value'),
                   Output('cost_cols_added', 'options'),
                   Output('cost_cols_added', 'value')]


@callback(
    DETAILS_OUTPUTS,
    [Input('details_trigger', 'data'),
     Input('cost_cols_shown', 'value'),
     Input('cost_cols_added', 'value'),
     Input('outcome_selector', 'value'),
     State('sim_results', 'data'),
     State('strategy_selector', 'value')] +
    [State(input_id, 'value') for input_id in COST_INPUT_IDS.values()] +
    [State('cost_cols_shown', 'options')],
    prevent_initial_call=True,
)
def update_details_results(trigger, shown, added, outcome, res, strategy, *args):
    """Details tab, when it is opened or its inputs change. Only what changed
    is rebuilt: the columns change only the table, the outcome only its box
    plot."""
    if not trigger:                                 # the tab has not been opened yet
        raise dash.exceptions.PreventUpdate
    tid = dash.ctx.triggered_id
    if tid == "outcome_selector":
        part = "outcome"
    elif tid in ("cost_cols_shown", "cost_cols_added"):
        part = "table"
    else:
        part = "all"
    return update_cost_results(res, shown, added, outcome, strategy, *args,
                               reset=part == "all" and trigger.get("reset", False), part=part)


def update_cost_results(res, shown, added, outcome, strategy, *args, reset=None, part="all"):
    """Arithmetic only (no simulation): changing a cost parameter, the shown
    columns or the outcome is instant.

    reset: choose the default columns again (new results or response; by
    default, from the callback trigger). part: "all", "table" (columns
    changed: the figures are unchanged) or "outcome" (only its box plot).

    Table columns: the school's current situation (always), then by default
    the comparison vaccination rates (same response) and, for the ABM engines,
    the other responses at the current rate.
    Each default column can be hidden; any other simulated scenario can be
    added. Figures: every simulated scenario."""
    *cost_values, prev_options = args
    if not res or not res.get("valid"):
        return "", "", EMPTY_COST_BAR_FIG, EMPTY_BOX_FIG, EMPTY_BOX_FIG, [], [], [], []

    cost_params = cost_params_from_inputs(cost_values)
    I0, threshold = res["I0"], res["threshold"]
    scen = res["scenarios"]
    base = school_scenario(scen, strategy)
    others = [s for s in scen if s is not base]
    pep_q = res.get("quarantine_scope") if base.get("group") is not None else None
    by_key = {scenario_key(s): s for s in others}

    default_keys = [scenario_key(s) for s in others
                    if (s.get("group") == base.get("group") and s["rate_index"] > 0)
                    or (s.get("group") != base.get("group") and s["rate_index"] == 0)]
    shown_options = [{"label": " " + _column_label(by_key[k], pep_q).replace("\n", ", "), "value": k}
                     for k in default_keys]
    added_options = [{"label": _column_label(s, pep_q).replace("\n", ", "), "value": k}
                     for k, s in by_key.items() if k not in default_keys]
    if reset is None:
        reset = dash.ctx.triggered_id in (None, 'sim_results', 'strategy_selector')
    if part == "outcome":
        outcome_fig = _outcome_box(res, scen, base, pep_q, I0, cost_params, outcome)
        return [dash.no_update] * 4 + [outcome_fig] + [dash.no_update] * 4
    if reset:
        # new results: keep hiding the columns the user hid, show new defaults
        hidden = {o["value"] for o in (prev_options or [])} - set(shown or [])
        shown = [k for k in default_keys if k not in hidden]
        added = [k for k in (added or []) if k in by_key and k not in default_keys]
    shown, added = shown or [], added or []

    columns = [(base, _column_label(base, pep_q, is_school=True))] + \
        [(by_key[k], _column_label(by_key[k], pep_q)) for k in default_keys if k in shown] + \
        [(by_key[k], _column_label(by_key[k], pep_q)) for k in added if k in by_key]
    summaries = [summarize_scenario(s["new_unvax"], s["new_vax"], I0, threshold,
                                    cost_params, quarantine=sim_info(s))
                 for s, _ in columns]
    table = cost_results_table(summaries, [lbl for _, lbl in columns], threshold)

    if base.get("quarantine_days") is not None:
        model_note = ("Quarantine and vaccination after exposure are simulated, so they also "
                      "reduce spread. Doses after exposure are only given in those scenarios.")
    else:
        model_note = ("The compartmental model does not simulate quarantine or vaccination after "
                      "exposure. Use an agent-based engine to compare them.")
    if part == "table":
        no = dash.no_update
        return table, no, no, no, no, shown_options, no, added_options, no
    notes = [html.Div(model_note),
             adult_cases_note(summaries[0], threshold)]

    fig_scen, groups, rates, rate_idx, per_sim = _figure_scenarios(scen, base, pep_q, I0, cost_params)
    fig_summaries = [{f"mean_{k}": float(np.mean(v)) for k, v in o.items()} for o in per_sim]
    bar = cost_bar_fig(fig_summaries, groups, rates)
    cost_box = scenario_box_fig([o["cost_total"] for o in per_sim], groups, rates, rate_idx,
                                "Total cost ($)", money=True)
    outcome = outcome or "cases"
    outcome_box = scenario_box_fig([o[outcome] for o in per_sim], groups, rates, rate_idx,
                                   capitalize(OUTCOMES[outcome]))

    return table, notes, bar, cost_box, outcome_box, shown_options, shown, added_options, added


def _figure_scenarios(scen, base, pep_q, I0, cost_params):
    """Figures: every scenario, ordered by group then vaccination rate, with
    the costs of each simulation."""
    order = SCENARIO_GROUPS_ABM if base.get("group") is not None else [None]
    fig_scen = sorted(scen, key=lambda s: (order.index(s.get("group")), s["rate_index"]))
    groups = [strategy_label(s.get("group"), pep_q) for s in fig_scen]
    rates = [f"{s['vax_rate_pct']:g}%" for s in fig_scen]
    rate_idx = [s["rate_index"] for s in fig_scen]
    per_sim = [compute_outbreak_costs(s["new_unvax"], s["new_vax"], I0, cost_params,
                                      quarantine=sim_info(s)) for s in fig_scen]
    return fig_scen, groups, rates, rate_idx, per_sim


def _outcome_box(res, scen, base, pep_q, I0, cost_params, outcome):
    _, groups, rates, rate_idx, per_sim = _figure_scenarios(scen, base, pep_q, I0, cost_params)
    outcome = outcome or "cases"
    return scenario_box_fig([o[outcome] for o in per_sim], groups, rates, rate_idx,
                            capitalize(OUTCOMES[outcome]))


# School lookup: nothing is selected until the user chooses
#########################################################

def county_options(state: str) -> list[str]:
    return sorted(state_to_df_map[state]["County"].dropna().unique())


def school_options(state: str, county: str) -> list[str]:
    df = get_county_subset_df(state, county)
    df_sort = pd.merge(
        df, df_sort_grades,
        left_on='Age Group', right_on='Grade', how='left')
    df_sort = df_sort.sort_values(by=['School District or Name', 'grade_sort_order'])
    return [
        f"{name} ({age_group})" if pd.notna(age_group) and age_group != "" else f"{name}"
        for name, age_group in zip(df_sort["School District or Name"], df_sort["Age Group"])
    ]


def reported_vax_rate(state: str, county: str, school_with_age_str: str) -> float:
    """MMR vaccination rate (%) in the data for a school option."""
    df = get_county_subset_df(state, county)
    school, age_group = _split_school_label(school_with_age_str)
    ages = df['Age Group'].fillna("")
    # names that themselves end with parentheses, without an age group
    match = ((df['School District or Name'] == school) & (ages == age_group)) | \
        ((df['School District or Name'] == school_with_age_str) & (ages == ""))
    return float(df.loc[match, 'MMR Vaccination Rate'].values[0])


@callback(
    [Output("county_selector", "options"),
     Output("county_selector", "value")],
    [Input("state_selector", "value")],
    prevent_initial_call=True
)
def update_county_selector(state):
    return (county_options(state) if state else []), None


@callback(
    [Output('school_selector', 'options'),
     Output('school_selector', 'value')],
    [State('state_selector', 'value'),
     Input('county_selector', 'value')],
    prevent_initial_call=True
)
def update_school_selector(state, county):
    return (school_options(state, county) if state and county else []), None


@callback(
    [Output('vax_rate_selector', 'value')],
    [State('state_selector', 'value'),
     State('county_selector', 'value'),
     Input('school_selector', 'value')],
    prevent_initial_call=True
)
def get_school_vax_rate(state_str,
                        county_str,
                        school_with_age_str) -> float:
    if not school_with_age_str:
        return [dash.no_update]
    return [reported_vax_rate(state_str, county_str, school_with_age_str)]


DISTRICT_PATTERN = re.compile(r"\b(ISD|CSD|USD|District)\b", re.IGNORECASE)


def is_district(state: str, school: str) -> bool:
    """Rates of the Kansas data and of names such as "... ISD" are district averages."""
    return state == "Kansas" or bool(DISTRICT_PATTERN.search(school))


@callback(
    [Output("school_strip_text", "children"), Output("lookup_note", "children")],
    [Input("state_selector", "value"), Input("county_selector", "value"),
     Input("school_selector", "value"), Input("school_size_selector", "value"),
     Input("vax_rate_selector", "value"), Input("strategy_selector", "value")])
def describe_school(state, county, school, size, vax_rate, strategy):
    """School line above both tabs, and note under the lookup."""
    size = SELECTOR_DEFAULTS["school_size"] if size is None else size
    vax_rate = SELECTOR_DEFAULTS["vax_rate"] if vax_rate is None else vax_rate
    note, name, rate_note = "", "Your school", ""
    if state and county and school and school in school_options(state, county):
        name = school
        reported = reported_vax_rate(state, county, school)
        if abs(reported - vax_rate) > 1e-6:
            rate_note = f" (reported: {rate_text(school_rate(reported))})"
        note = [html.Div("This rate is a district average. Individual schools may be higher or lower.")
                if is_district(state, school) else None,
                html.Div(html.B("Check the enrollment below: it is not filled in automatically."))]
    text = f": {size:,} students, {rate_text(school_rate(vax_rate))} vaccinated{rate_note}, " \
           f"{STRATEGIES[strategy].lower()}"
    return [html.B(name), text], note


# Custom settings: notice above the results, with a reset button
################################################################

EPIDEMIC_DEFAULTS = {
    "R0_selector": SELECTOR_DEFAULTS["R0"], "latent_period_selector": SELECTOR_DEFAULTS["latent_period"],
    "infectious_period_selector": SELECTOR_DEFAULTS["infectious_period"],
    "threshold_selector": SELECTOR_DEFAULTS["outbreak_threshold"],
    "vaccine_efficacy_selector": SELECTOR_DEFAULTS["vaccine_efficacy_selector"],
    "vaccinated_infectiousness_selector": SELECTOR_DEFAULTS["vaccinated_infectiousness_selector"],
    "quarantine_length": ABM_SETTINGS_DEFAULT["quarantine_days"],
    "n_grades_selector": SELECTOR_DEFAULTS["n_grades"], "class_size_selector": SELECTOR_DEFAULTS["class_size"],
    **{f"mixing_{k}_selector": w for k, w in zip(("class", "grade", "school"),
                                                 SELECTOR_DEFAULTS["mixing_weights_pct"])},
}
PEP_DEFAULTS = {
    "abm_quarantine": ABM_SETTINGS_DEFAULT["quarantine"], "pep_scope": ABM_SETTINGS_DEFAULT["pep_scope"],
    "pep_uptake": round(100 * ABM_SETTINGS_DEFAULT["pep_uptake"]),
    "pep_effectiveness": round(100 * ABM_SETTINGS_DEFAULT["pep_effectiveness"]),
    "pep_skip_quarantine": ["on"] if ABM_SETTINGS_DEFAULT["pep_skip_quarantine"] else [],
}
CUSTOM_IDS = list(EPIDEMIC_DEFAULTS) + list(PEP_DEFAULTS) + list(COST_INPUT_IDS.values())


def default_settings(state, school_type) -> list:
    """Defaults of CUSTOM_IDS, for this state and school type."""
    costs = {**COST_DEFAULTS, "school_day_value": school_day_value(state), **caregiver_shares(school_type)}
    return [*EPIDEMIC_DEFAULTS.values(), *PEP_DEFAULTS.values(), *[costs[k] for k in COST_INPUT_IDS]]


@callback([Output("custom_settings", "style"), Output("custom_settings_text", "children")],
          [Input("state_selector", "value"), Input("cost_school_type", "value")] +
          [Input(i, "value") for i in CUSTOM_IDS])
def show_custom_settings(state, school_type, *values):
    changed = [v is not None and v != d for v, d in zip(values, default_settings(state, school_type))]
    n_epi, n_pep = len(EPIDEMIC_DEFAULTS), len(PEP_DEFAULTS)
    names = [name for name, flags in (("disease and transmission", changed[:n_epi]),
                                      ("vaccination after exposure", changed[n_epi:n_epi + n_pep]),
                                      ("cost", changed[n_epi + n_pep:])) if any(flags)]
    return {} if names else {"display": "none"}, f"Using custom settings: {', '.join(names)}. "


@callback([Output(i, "value", allow_duplicate=True) for i in CUSTOM_IDS],
          Input("custom_settings_reset", "n_clicks"),
          [State("state_selector", "value"), State("cost_school_type", "value")],
          prevent_initial_call=True)
def reset_custom_settings(n, state, school_type):
    if not n:
        raise dash.exceptions.PreventUpdate
    return default_settings(state, school_type)


result = subprocess.run("git symbolic-ref -q --short HEAD || git describe --tags --exact-match",
                        shell=True, capture_output=True)
version = result.stdout.decode("utf-8").strip() if result.stdout else "Unknown"

app = Dash(
    prevent_initial_callbacks='initial_duplicate',
    # gzip / brotli responses (flask-compress): plotly.min.js 4.5 MB -> about 1.3 MB
    compress=True)
server = app.server  # Do we need this?
app.title = f"epiENGAGE Measles Outbreak Simulator v-{version}"

# Google Analytics removed in this test copy (would report to the production property)


def school_bar():
    """School, response and buttons: above both tabs."""
    return html.Div([
        html.Div(id="school_strip_text", className="school-strip-text"),
        html.Div([
            html.Button("Edit school", id="edit_school", className="strip-button phone-only", n_clicks=0,
                        **{"aria-expanded": "false", "aria-controls": "settings_body"}),
            html.Button("Copy link", id="copy_link", className="strip-button", n_clicks=0,
                        title="Copy a link to this page with your settings"),
            html.Button("Print summary", id="print_summary", className="strip-button", n_clicks=0,
                        title="Print one page, or save it as a PDF"),
            html.Span(id="copy_status", role="status", className="caption"),
        ], className="strip-buttons no-print"),
    ], className="school-strip")


def page_content():
    """The whole page with the default values. The testing panels are kept in
    the layout for their callbacks, but hidden (SHOW_TESTING_PANELS)."""
    hidden = None if SHOW_TESTING_PANELS else {"display": "none"}
    return html.Div([
        dcc.Store(id="inputs_are_valid", data=True),
        dcc.Store(id="dashboard_params", data=copy.deepcopy(msp.DEFAULT_MSP_PARAMS)),
        dcc.Store(id="rate_rows", data={"shown": [k <= N_COUNTERFACTUALS for k in RATE_SLOTS],
                                        "edited": [False] * len(RATE_SLOTS)}),
        dcc.Store(id="share_config"), dcc.Store(id="share_url"),
        # comparison rates of the full grid of simulations (see manage_comparison_rates)
        dcc.Store(id="grid_rates", data=[inp.value for inp in comparison_rate_inputs]),
        dcc.Store(id="grid_pending", data=[inp.value for inp in comparison_rate_inputs]),
        dcc.Store(id="g1_quick"), dcc.Store(id="grid_release"),
        *engine_stores(DASHBOARD_CONFIG["simulation_seed"]),

        school_bar(),
        html.Div([html.Span(id="custom_settings_text"),
                  html.Button("Reset to defaults", id="custom_settings_reset",
                              className="link-button no-print", n_clicks=0)],
                 id="custom_settings", className="differs-tag", style={"display": "none"}),

        html.Div(dbc.Row([
            dbc.Col(school_settings_panel(
                quarantine_length_input(),
                html.Div(engine_testing_accordion(), style=hidden)), lg=4, xl=3),
            dbc.Col([html.Div(timing_section(), style=hidden), main_results()], lg=8, xl=9),
        ]), id="main_tab"),

        html.Div(dbc.Row([
            dbc.Col(details_settings_panel({"Vaccination after exposure": pep_input}), lg=4, xl=3),
            dbc.Col(details_results(), lg=8, xl=9),
        ]), id="details_tab", className="d-none"),

        html.Div(["Printed on ", html.Span(id="print_date"), ". To open this page with the same settings: ",
                  html.Span(id="print_url")], className="print-only print-footer"),
    ])


PAGE = page_content()
PAGE_RATES = [inp.value for inp in comparison_rate_inputs]
next(c for c in PAGE.children if getattr(c, "id", None) == "share_config").data = share_config(PAGE)

app.layout = dbc.Container([
    dcc.Location(id="url", refresh=False),
    dbc.Row([navbar]),
    html.Div(id="page", className="page"),
    bottom_credits(),
], fluid=True, className="app-container")
app.validation_layout = html.Div([app.layout, PAGE])


def page_for_link(search):
    """The page, with the settings of a shared link if there are any, and its
    results when they are already simulated (app_prerender)."""
    values = parse_link(search, county_options, school_options)
    rates = [values.get(i, {}).get("value", default) for i, default in zip(RATE_IDS, PAGE_RATES)]
    values["grid_rates"], values["grid_pending"] = {"data": rates}, {"data": list(rates)}
    values.update({o2: {"value": rate} for o2, rate in zip(O2_RATE_IDS, rates)})   # Option 2's copies
    if "vax_rate_selector" in values:          # the box above the results (ui.sync_rate)
        values["top_vax_rate"] = {"value": values["vax_rate_selector"]["value"]}
    if values.get("state_selector"):
        values["lookup_accordion"] = {"active_item": "lookup"}
    if link_tab(search) == "details":          # "See how this was calculated" (ui.open_link_tab)
        values["main_tab"], values["details_tab"] = {"className": "d-none"}, {"className": ""}
    page = apply_values(PAGE, values)
    prerender(components_by_id(page), INPUT_CALLBACKS)
    return page


# Callbacks that turn the inputs into the simulation parameters, run before
# the request is built (app_prerender.page_request)
INPUT_CALLBACKS = [create_params_from_selectors, check_inputs_validity]
print(f"Default page: {prepare_default(components_by_id(copy.deepcopy(PAGE)), INPUT_CALLBACKS)} "
      "saved scenarios loaded")
DEFAULT_PAGE = page_for_link("")


@callback(Output("page", "children"), Input("url", "search"))
def create_page(search):
    return DEFAULT_PAGE if not (search or "").lstrip("?") else page_for_link(search)


# Interface callbacks that run in the browser (assets/ui_callbacks.js)
def _ui(name, *args, **kwargs):
    clientside_callback(ClientsideFunction(namespace="ui", function_name=name), *args, **kwargs)


_ui("show_tab", [Output("main_tab", "className"), Output("details_tab", "className"),
                 Output("print_summary", "children"), Output("print_summary", "title")],
    Input("tabs", "active_tab"))
_ui("sync_rate", [Output("vax_rate_selector", "value", allow_duplicate=True), Output("top_vax_rate", "value")],
    Input("vax_rate_selector", "value"), Input("top_vax_rate", "value"), prevent_initial_call=True)
_ui("show_option", [Output("option_1", "className"), Output("option_2", "className")],
    Input("graph_option", "value"))
# after graph 1 is drawn with a new comparison rate, run the full grid (manage_comparison_rates)
_ui("release_grid", Output("grid_release", "data"), Input("g1_add", "style"),
    State("grid_pending", "data"), State("grid_rates", "data"), prevent_initial_call=True)
_ui("go_to_details", Output("tabs", "active_tab"), Input("see_details", "n_clicks"), prevent_initial_call=True)
_ui("calculation_link", Output("see_calculation", "href"), Input("share_url", "data"))
_ui("threshold_text", [Output(f"threshold_text_{i}", "children") for i in (1, 2, 3)],
    Input("threshold_selector", "value"))
_ui("open_link_tab", Output("tabs", "active_tab", allow_duplicate=True), Input("url", "search"),
    prevent_initial_call="initial_duplicate")
_ui("toggle_settings", [Output("settings_body", "className"), Output("edit_school", "children"),
                        Output("edit_school", "aria-expanded")],
    Input("edit_school", "n_clicks"), prevent_initial_call=True)
_ui("build_link", [Output("share_url", "data"), Output("print_url", "children")],
    [Input(i, "value") for i in link_ids()] + [State("share_config", "data")])
_ui("copy_link", Output("copy_status", "children"), Input("copy_link", "n_clicks"),
    State("share_url", "data"), prevent_initial_call=True)
_ui("download_csv", Output("download_csv_status", "children"), Input("download_csv", "n_clicks"),
    prevent_initial_call=True)
_ui("print_summary", Output("print_date", "children"), Input("print_summary", "n_clicks"),
    prevent_initial_call=True)

print(f"Numba kernels loaded/compiled in {warm_up():.1f} s")

if __name__ == '__main__':
    app.run(debug=False, host='0.0.0.0')
