#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@author: rfp437

>(^_^)> ~~~~
"""

# TODO: streamline the single population / multiple population stuff?
#   Some confusing stuff... e.g. remembering that some parameters are actually
#   a LIST (but of 1 element, for 1 subpopulation)

from dash import Dash, html, dcc, callback, Output, Input, State  # Patch
import plotly.express as px
import pandas as pd
import numpy as np
import copy
import dash_bootstrap_components as dbc
import measles_single_population as msp
import measles_efficiency
import subprocess

from randomgen import PCG64

from app_static_graphics import navbar, bottom_info_section, \
    bottom_credits, school_outbreak_projections_header
from app_dynamic_graphics import results_header, spaghetti_plot_section, \
    dashboard_input_panel, cost_results_section, scenario_view_section, OUTCOME_OPTIONS
from app_computation_functions import cost_results_table, cost_bar_fig, scenario_box_fig, \
    EMPTY_COST_BAR_FIG, EMPTY_BOX_FIG
from app_selectors import SELECTOR_DEFAULTS, counterfactual_rate_inputs
from cost_model import COST_PARAM_SPECS, COST_DEFAULTS, ADULT_CASE_RATIO, \
    counterfactual_vax_rates, summarize_scenario, compute_outbreak_costs, school_day_value, \
    caregiver_shares, school_type_from_grade, DEFAULT_SCHOOL_TYPE
import dash

# Model-engine testing panel (compartmental vs ABM, Python vs JavaScript).
# The simulation callbacks (formerly update_graph and
# run_counterfactual_simulations) live in app_engines.py.
from app_engines import engine_stores, engine_testing_accordion, timing_section, \
    quarantine_input, pep_input
from model_engines import warm_up, group_label, SCENARIO_GROUPS_ABM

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

    params_dict['population'] = [int(school_size)]
    params_dict['vax_prop'] = [0.01 * float(vax_rate_percent)]
    params_dict['I0'] = [int(I0)]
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

    if not 0 <= params_dict["vax_prop"][0] <= 1:
        warning_str = "Invalid inputs: vaccination rate must be between 0-100%."
        return False, warning_str
    elif params_dict["I0"][0] < 0 or params_dict["population"][0] < 0:
        warning_str = "Invalid inputs: school enrollment and students initially " \
                      "infected must be positive whole numbers. Please adjust."
        return False, warning_str
    elif params_dict["I0"][0] > int((1 - params_dict["vax_prop"][0]) * params_dict["population"][0]):
        warning_str = "Invalid inputs: The number of initially infected students " \
                      "cannot exceed the number of unvaccinated students. Please adjust."
        return False, warning_str
    elif not _school_structure_ok(params_dict):
        return False, ("Invalid inputs: number of grades and class size must be positive whole "
                       "numbers, and the mixing weights whole numbers that sum to 100%. "
                       "Please adjust (Epidemic Parameters).")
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


# Counterfactual vaccination scenarios and costs
################################################

COUNTERFACTUAL_INPUT_IDS = [inp.id for inp in counterfactual_rate_inputs]
COST_INPUT_IDS = {key: f"cost_{key}" for key in COST_PARAM_SPECS}


@callback(
    [Output(input_id, 'value') for input_id in COUNTERFACTUAL_INPUT_IDS],
    [Input('vax_rate_selector', 'value')],
)
def reset_counterfactual_rates(vax_rate_pct):
    """When the baseline vaccination rate changes, reset the counterfactual
    rates to 1/3, 2/3 ... of the way to 100% (users can then edit them)."""
    if vax_rate_pct is None or not 0 <= vax_rate_pct <= 100:
        return [dash.no_update] * len(COUNTERFACTUAL_INPUT_IDS)
    return counterfactual_vax_rates(vax_rate_pct, len(COUNTERFACTUAL_INPUT_IDS))


@callback(Output('cost_school_day_value', 'value'), Input('state_selector', 'value'))
def set_school_day_value(state):
    """Value of a lost school day: per-pupil spending of the selected state,
    US average when none is selected (users can then edit it)."""
    return school_day_value(state)


def _split_school_label(school_with_age_str: str) -> tuple[str, str]:
    """'Name (Age Group)' -> ('Name', 'Age Group'); 'Name' -> ('Name', '')."""
    if school_with_age_str.endswith(")") and " (" in school_with_age_str:
        school, age_group = school_with_age_str.rsplit(" (", 1)
        return school, age_group[:-1]
    return school_with_age_str, ""


@callback(Output('cost_school_type', 'value'), Input('school_selector', 'value'))
def set_school_type(school_with_age_str):
    """School type for the caregiver costs: from the grade of the selected
    school's data, K-12 average when no school is selected (users can then
    change it)."""
    if not school_with_age_str:
        return DEFAULT_SCHOOL_TYPE
    return school_type_from_grade(_split_school_label(school_with_age_str)[1])


@callback([Output('cost_caregiver_work_loss_prob', 'value'),
           Output('cost_quarantine_caregiver_work_loss_prob', 'value')],
          Input('cost_school_type', 'value'))
def set_caregiver_shares(school_type):
    """Caregivers staying home per case / per quarantined student for the
    school type (users can then edit them)."""
    shares = caregiver_shares(school_type)
    return shares["caregiver_work_loss_prob"], shares["quarantine_caregiver_work_loss_prob"]


SHORT_GROUP_LABELS = {"none": "No quarantine", "class": "Classmates quarantined",
                      "grade": "Grade quarantined", "school": "Whole school quarantined"}


def _short_group(group, base_q):
    if group is None:
        return "No quarantine (not modelled)"
    if group == "pep":
        return "PEP" if base_q in (None, "none") else f"PEP + {SHORT_GROUP_LABELS[base_q].lower()}"
    return SHORT_GROUP_LABELS[group]


def _scenario_key(s):
    return f"{s.get('group')}|{s['rate_index']}"


def _column_label(s, base_q, is_base=False):
    return f"{s['vax_rate_pct']:g}% vaccinated" + (" (base)" if is_base else "") + \
        "\n" + group_label(s.get("group"), base_q)


def _sim_info(s):
    """Simulated quarantine / PEP information for the cost model."""
    if s.get("quarantine_days") is None:      # compartmental: not modelled
        return None
    return {"quarantine_days": s["quarantine_days"], "n_quarantined": s["n_quarantined"],
            "n_pep_doses": s.get("n_pep_doses")}


def _approx(x: float) -> str:
    """Rounded for a statement in words."""
    if x < 10:
        return f"{x:.0f}"
    step = 5 if x < 100 else 10 if x < 1000 else 100
    return f"{step * round(x / step):,.0f}"


def adult_cases_note(base_summary: dict, threshold: int) -> html.Div:
    lo, hi = ADULT_CASE_RATIO
    rng = base_summary["cases_range_if_outbreak"]
    intro = ("Rough indication of spread outside the school (not modelled, not costed): "
             f"in US measles cases reported since 2025, there were about {lo:g}–{hi:g} adult "
             "cases (aged 20+) for every case aged 5–19 (CDC, preliminary data). ")
    if rng is None:
        text = intro + (f"In the base scenario, outbreaks rarely exceed {threshold} new "
                        "infections, so few adult cases would be expected.")
    else:
        text = intro + (f"If an outbreak exceeds {threshold} new infections (likely "
                        f"{rng[0]:,.0f}–{rng[1]:,.0f} school cases in the base scenario), this "
                        f"would correspond to roughly {_approx(rng[0] * lo)}–{_approx(rng[1] * hi)} "
                        "adult cases in the community.")
    return html.Div(text, style={"margin-top": "0.4em"})


@callback(
    [Output('cost_table', 'children'),
     Output('cost_notes', 'children'),
     Output('cost_bar_chart', 'figure'),
     Output('cost_box_chart', 'figure'),
     Output('outcome_box_chart', 'figure'),
     Output('cost_cols_shown', 'options'),
     Output('cost_cols_shown', 'value'),
     Output('cost_cols_added', 'options'),
     Output('cost_cols_added', 'value')],
    [Input('sim_results', 'data'),
     Input('cost_cols_shown', 'value'),
     Input('cost_cols_added', 'value'),
     Input('outcome_selector', 'value')] +
    [Input(input_id, 'value') for input_id in COST_INPUT_IDS.values()] +
    [State('cost_cols_shown', 'options')],
)
def update_cost_results(res, shown, added, outcome, *args):
    """Arithmetic only (no simulation): changing a cost parameter, the shown
    columns or the outcome is instant.

    Table columns: the base scenario (always), then by default the
    counterfactual vaccination rates (same quarantine) and, for the ABM
    engines, the other quarantine approaches and PEP at the current rate.
    Each default column can be hidden; any other simulated scenario can be
    added. Figures: every simulated scenario."""
    *cost_values, prev_options = args
    if not res or not res.get("valid"):
        return "", "", EMPTY_COST_BAR_FIG, EMPTY_BOX_FIG, EMPTY_BOX_FIG, [], [], [], []

    # Empty or out-of-range inputs fall back to the configured default
    cost_params = {
        key: COST_DEFAULTS[key] if value is None else float(value)
        for key, value in zip(COST_INPUT_IDS, cost_values)
    }
    I0, threshold = res["I0"], res["threshold"]
    scen = res["scenarios"]
    base, others = scen[0], scen[1:]
    base_q = res.get("quarantine_scope") if base.get("group") is not None else None
    by_key = {_scenario_key(s): s for s in others}

    default_keys = [_scenario_key(s) for s in others
                    if (s.get("group") == base.get("group") and s["rate_index"] > 0)
                    or (s.get("group") != base.get("group") and s["rate_index"] == 0)]
    shown_options = [{"label": " " + _column_label(by_key[k], base_q).replace("\n", ", "), "value": k}
                     for k in default_keys]
    added_options = [{"label": _column_label(s, base_q).replace("\n", ", "), "value": k}
                     for k, s in by_key.items() if k not in default_keys]
    if dash.ctx.triggered_id in (None, 'sim_results'):
        # new results: keep hiding the columns the user hid, show new defaults
        hidden = {o["value"] for o in (prev_options or [])} - set(shown or [])
        shown = [k for k in default_keys if k not in hidden]
        added = [k for k in (added or []) if k in by_key and k not in default_keys]
    shown, added = shown or [], added or []

    columns = [(base, _column_label(base, base_q, is_base=True))] + \
        [(by_key[k], _column_label(by_key[k], base_q)) for k in default_keys if k in shown] + \
        [(by_key[k], _column_label(by_key[k], base_q)) for k in added if k in by_key]
    summaries = [summarize_scenario(s["new_unvax"], s["new_vax"], I0, threshold,
                                    cost_params, quarantine=_sim_info(s))
                 for s, _ in columns]
    table = cost_results_table(summaries, [lbl for _, lbl in columns], threshold)

    if base.get("quarantine_days") is not None:
        model_note = ("Quarantine and post-exposure vaccination (PEP) are simulated and also "
                      "reduce transmission. “No quarantine” has no quarantine costs; PEP doses "
                      "are only given in the PEP scenarios.")
    else:
        model_note = ("No quarantine or PEP: the compartmental model does not simulate them. "
                      "Use an agent-based engine to compare quarantine options and PEP.")
    notes = [html.Div(model_note, style={"font-style": "italic"}),
             adult_cases_note(summaries[0], threshold)]

    # Figures: every scenario, ordered by group then vaccination rate
    order = SCENARIO_GROUPS_ABM if base.get("group") is not None else [None]
    fig_scen = sorted(scen, key=lambda s: (order.index(s.get("group")), s["rate_index"]))
    groups = [_short_group(s.get("group"), base_q) for s in fig_scen]
    rates = [f"{s['vax_rate_pct']:g}%" for s in fig_scen]
    rate_idx = [s["rate_index"] for s in fig_scen]
    per_sim = [compute_outbreak_costs(s["new_unvax"], s["new_vax"], I0, cost_params,
                                      quarantine=_sim_info(s)) for s in fig_scen]
    fig_summaries = [{f"mean_{k}": float(np.mean(v)) for k, v in o.items()} for o in per_sim]
    bar = cost_bar_fig(fig_summaries, groups, rates)
    cost_box = scenario_box_fig([o["cost_total"] for o in per_sim], groups, rates, rate_idx,
                                "Total cost per introduction ($)", money=True)
    outcome = outcome or "cases"
    outcome_label = next(o["label"] for o in OUTCOME_OPTIONS if o["value"] == outcome)
    outcome_box = scenario_box_fig([o[outcome] for o in per_sim], groups, rates, rate_idx,
                                   f"{outcome_label} per introduction")

    return table, notes, bar, cost_box, outcome_box, shown_options, shown, added_options, added


@callback(
    [Output("county_selector", "options"),
     Output("county_selector", "value")],
    [Input("state_selector", "value")],
    prevent_initial_call=True
)
def update_county_selector(state):
    new_county_options = sorted(state_to_df_map[state]["County"].unique())
    default_county_displayed = new_county_options[0]

    return new_county_options, default_county_displayed


@callback(
    [Output('school_selector', 'options'),
     Output('school_selector', 'value')],
    [State('state_selector', 'value'),
     Input('county_selector', 'value')],
    prevent_initial_call=True
)
def update_school_selector(state, county):
    df = get_county_subset_df(state, county)
    df_sort = pd.merge(
        df, df_sort_grades,
        left_on='Age Group', right_on='Grade', how='left')
    df_sort.sort_values(
        by=['School District or Name', 'grade_sort_order'], 
        ascending=[True, True], inplace=True)
    new_school_options = [
        f"{name} ({age_group})" if pd.notna(age_group) and age_group != "" else f"{name}"
        for name, age_group in zip(df_sort["School District or Name"], df_sort["Age Group"])
    ]
    # new_school_options = sorted(
    #     f"{name} ({age_group})" if pd.notna(age_group) and age_group != "" else f"{name}"
    #     for name, age_group in zip(df["School District or Name"], df["Age Group"])
    # )
    default_school_displayed = new_school_options[0]

    return new_school_options, default_school_displayed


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
    if school_with_age_str:

        county_subset_df = get_county_subset_df(state_str, county_str)

        # Handle cases where age_group is present or ""
        school, age_group = _split_school_label(school_with_age_str)

        # Filter DataFrame based on the presence or absence of age_group
        df_school = county_subset_df.loc[
            (county_subset_df['School District or Name'] == school) &
            ((county_subset_df['Age Group'] == age_group) | (
                    pd.isna(county_subset_df['Age Group']) & (age_group == "")))
            ]

        school_vax_rate_pct = df_school['MMR Vaccination Rate'].values[0]

        return [school_vax_rate_pct]

    else:

        return [SELECTOR_DEFAULTS["vax_rate"]]


result = subprocess.run("git symbolic-ref -q --short HEAD || git describe --tags --exact-match",
                        shell=True, capture_output=True)
version = result.stdout.decode("utf-8").strip() if result.stdout else "Unknown"

app = Dash(
    prevent_initial_callbacks='initial_duplicate')
server = app.server  # Do we need this?
app.title = f"epiENGAGE Measles Outbreak Simulator v-{version}"

# Google Analytics removed in this test copy (would report to the production property)

app.layout = dbc.Container(
    [
        dcc.Store(id="inputs_are_valid", data=True),
        dcc.Store(id="dashboard_params", data=copy.deepcopy(msp.DEFAULT_MSP_PARAMS)),
        *engine_stores(DASHBOARD_CONFIG["simulation_seed"]),

        dbc.Row([navbar], className="my-2"),
        html.Br(),
        html.Br(),

        # Main Layout with Left and Right Sections
        dbc.Row([
            # Left section
            html.Br(),

            # The model engine (testing) and simulation time panels are kept in
            # the layout for their callbacks, but hidden (SHOW_TESTING_PANELS):
            # the dashboard runs with their defaults.
            dashboard_input_panel(testing_accordion=html.Div(
                                      engine_testing_accordion(),
                                      style=None if SHOW_TESTING_PANELS else {"display": "none"}),
                                  quarantine_input=quarantine_input(),
                                  cost_group_extras={"Post-exposure vaccination (PEP)": pep_input}),

            dbc.Col([
                html.Div(timing_section(),
                         style=None if SHOW_TESTING_PANELS else {"display": "none"}),

                html.Br(),

                school_outbreak_projections_header(),

                scenario_view_section(),

                html.Br(),

                results_header(),

                html.Br(),

                spaghetti_plot_section(),

                # Costs and counterfactual vaccination scenarios, directly below
                # the curves (a separate row started below the tall input panel)
                cost_results_section()], className="col-xl-9")
        ]),

        html.Br(),

        bottom_info_section(),

        bottom_credits()
    ], fluid=True, style={"min-height": "100vh", "display": "flex", "flex-direction": "column"})

print(f"Numba kernels loaded/compiled in {warm_up():.1f} s")

if __name__ == '__main__':
    app.run(debug=False, host='0.0.0.0')
