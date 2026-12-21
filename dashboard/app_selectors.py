from dash import Dash, html, dcc, callback, Output, Input, State  # Patch
import dash_bootstrap_components as dbc
import pandas as pd

from app_styles import BASE_FONT_STYLE, \
    SELECTOR_DISPLAY_STYLE, DROPDOWN_BASE_CONFIG, SELECTOR_TOOLTIP_STYLE, \
    NO_WRAP_FULL_WIDTH

# IMPORTANT NOTE: if we change the "min" to 0 or 1 for `I0_selector` and `school_size_selector`,
#   (or similarly change corresponding "min"/"max" for `vax_rate_selector`)
#   then negative values make the box RED -- but the warning doesn't trigger!
#   It's interesting... the warning only triggers when inputs are received --
#   setting the minimum doesn't allow input reception -- soooo we do NOT set the minimum
#   in the selectors, and we trigger the (external) error message instead!

states_list = ( # needs to be in alphabetical order
    "Alabama", "Arizona", "California", "Colorado", "Connecticut",
    "Idaho", "Indiana", "Iowa", 
    "Kansas", "Kentucky", "Louisiana", "Maine",
    "Massachusetts", "Maryland", "Michigan",
    "Minnesota", "New Mexico", "New York",
    "North Carolina", "Oregon", "Pennsylvania", "Texas",
    "Washington", "Wisconsin"
    )

SELECTOR_DEFAULTS =\
    {"county_selector_default": "",
     "state_selector_default": "",
     "school_selector_default": "",
     "county_options_default": [],
     "school_options_default": [],
     "school_size": 500,
     "vax_rate": 85,
     "I0": 1,
     "R0": 15.0,
     "latent_period": 10.5,
     "infectious_period": 5.0,
     "outbreak_threshold": 10,
     "vaccine_efficacy_selector": 99.7,
     "vaccinated_infectiousness_selector": 95,
     # school structure (agent-based model only)
     "n_grades": 6,
     "class_size": 22,
     "mixing_weights_pct": [50, 20, 30],      # class, grade, whole school
     }

school_size_selector = dcc.Input(
    id='school_size_selector',
    type='number',
    placeholder='School enrollment (number of students)',
    value=SELECTOR_DEFAULTS["school_size"],
    debounce=False,
    style={**SELECTOR_DISPLAY_STYLE, **BASE_FONT_STYLE}
)

I0_selector = dcc.Input(
    id='I0_selector',
    type='number',
    placeholder='Number of students initially infected',
    value=SELECTOR_DEFAULTS["I0"],
    debounce=False,
    style={**SELECTOR_DISPLAY_STYLE, 'margin-left': 'auto', **BASE_FONT_STYLE}
)

vaccination_rate_selector = dcc.Input(
    id='vax_rate_selector',
    type='number',
    placeholder='Vaccination rate (%)',
    value=SELECTOR_DEFAULTS["vax_rate"],
    style={**SELECTOR_DISPLAY_STYLE, **BASE_FONT_STYLE,
           'width': '7ch'}
)

state_selector = html.Div(
    [
        dbc.Label("State"),
        dcc.Dropdown(
            id="state_selector",
            options=states_list,
            value=None,
            placeholder="Choose a state",
            **DROPDOWN_BASE_CONFIG
        ),
    ], className="mb-2",
    style={**BASE_FONT_STYLE}
)

county_selector = html.Div(
    [
        dbc.Label("County", html_for="county_selector"),
        dcc.Dropdown(
            id="county_selector",
            options=SELECTOR_DEFAULTS["county_options_default"],
            value=None,
            placeholder="Choose a county",
            **DROPDOWN_BASE_CONFIG,
            style={**NO_WRAP_FULL_WIDTH},

        ),
    ], className="mb-2 m-0",
    style={**BASE_FONT_STYLE, 'whiteSpace': 'nowrap', 'overflow': 'visible'}
)

school_selector = html.Div(
    [
        dbc.Label("School or district", html_for="school_selector",
                  style={**BASE_FONT_STYLE}),
        dcc.Dropdown(
            id="school_selector",
            options=SELECTOR_DEFAULTS["school_options_default"],
            value=None,
            placeholder="Choose a school",
            **DROPDOWN_BASE_CONFIG,
            style=NO_WRAP_FULL_WIDTH,
        ),
    ], className="mb-2",
    style={**BASE_FONT_STYLE, 'whiteSpace': 'normal', 'width': '100%'}
)

R0_selector = dcc.Slider(
    id='R0_selector',
    min=12,
    max=18,
    step=0.1,
    value=SELECTOR_DEFAULTS["R0"],
    included=False,
    marks={12: {'label': '12', 'style': {**BASE_FONT_STYLE}},
           15: {'label': '15', 'style': {**BASE_FONT_STYLE, 'fontWeight': 'bold'}},
           18: {'label': '18', 'style': {**BASE_FONT_STYLE}}
           },
    tooltip={**SELECTOR_TOOLTIP_STYLE},

)

latent_period_selector = dcc.Slider(
    id='latent_period_selector',
    min=7,
    max=12,
    step=0.1,
    value=SELECTOR_DEFAULTS["latent_period"],
    included=False,
    marks={7: {'label': '7', 'style': {**BASE_FONT_STYLE}},
           10.5: {'label': '10.5', 'style': {**BASE_FONT_STYLE, 'fontWeight': 'bold'}},
           12: {'label': '12', 'style': {**BASE_FONT_STYLE}},
           },
    tooltip={**SELECTOR_TOOLTIP_STYLE},
)

infectious_period_selector = dcc.Slider(
    id='infectious_period_selector',
    min=4,
    max=8,
    step=0.1,
    value=SELECTOR_DEFAULTS["infectious_period"],
    included=False,
    marks={4: {'label': '4', 'style': {**BASE_FONT_STYLE}},
           5: {'label': '5', 'style': {**BASE_FONT_STYLE, 'fontWeight': 'bold'}},
           8: {'label': '8', 'style': {**BASE_FONT_STYLE}}
           },
    tooltip={**SELECTOR_TOOLTIP_STYLE},
)

threshold_selector = dcc.Slider(
    id='threshold_selector',
    min=3,
    max=25,
    step=1,
    value=SELECTOR_DEFAULTS["outbreak_threshold"],
    included=False,
    marks={3: {'label': '3', 'style': {**BASE_FONT_STYLE}},
           10: {'label': '10', 'style': {**BASE_FONT_STYLE, 'fontWeight': 'bold'}},
           25: {'label': '25', 'style': {**BASE_FONT_STYLE}}
           },
    tooltip={**SELECTOR_TOOLTIP_STYLE},
)

vaccine_efficacy_selector = dcc.Slider(
    id='vaccine_efficacy_selector',
    min=99,
    max=100,
    step=0.1,
    value=SELECTOR_DEFAULTS["vaccine_efficacy_selector"],
    included=False,
    marks={
        99: {'label': '99', 'style': {**BASE_FONT_STYLE}},
        99.7: {'label': '99.7', 'style': {**BASE_FONT_STYLE, 'fontWeight': 'bold'}},
        100: {'label': '100', 'style': {**BASE_FONT_STYLE}},
        },
    tooltip={**SELECTOR_TOOLTIP_STYLE},
)

vaccinated_infectiousness_selector = dcc.Slider(
    id='vaccinated_infectiousness_selector',
    min=75,
    max=100,
    step=1,
    value=SELECTOR_DEFAULTS["vaccinated_infectiousness_selector"],
    included=False,
    marks={
        75: {'label': '75', 'style': {**BASE_FONT_STYLE}},
        95: {'label': '95', 'style': {**BASE_FONT_STYLE, 'fontWeight': 'bold'}},
        100: {'label': '100', 'style': {**BASE_FONT_STYLE}},
        },
    tooltip={**SELECTOR_TOOLTIP_STYLE},
)

# Cost model inputs
###################
# Generated from cost_parameters.toml (see cost_model.py): one numeric input
# per [parameters.<key>] table, with id "cost_<key>".
from cost_model import COST_PARAM_SPECS, MAX_COUNTERFACTUALS, suggested_comparison_rates

COST_INPUT_STYLE = {**BASE_FONT_STYLE, 'textAlign': 'center', 'width': '10ch'}
# Dropdowns among the cost parameters: same font, alignment and border as the
# number inputs (rest of the look in assets/styles.css, class cost-dropdown)
# (font set here too, so that the width in ch is measured at the inputs' font size)
COST_DROPDOWN_STYLE = {**BASE_FONT_STYLE, 'width': '23ch', 'textAlign': 'center'}
COST_DROPDOWN_CLASS = "cost-dropdown"

cost_param_inputs = {
    key: dcc.Input(
        id=f"cost_{key}",
        type='number',
        value=spec["value"],
        min=spec["min"],
        max=spec["max"],
        step=spec["step"],
        debounce=True,
        style=COST_INPUT_STYLE,
    )
    for key, spec in COST_PARAM_SPECS.items()
}

# Comparison vaccination rates, on the vertical axis of the first graph of the
# main tab. Fixed number of inputs; unused ones are empty and hidden.
_first_rates = suggested_comparison_rates(SELECTOR_DEFAULTS["vax_rate"])
comparison_rate_inputs = [
    dcc.Input(
        id=f"counterfactual_vax_rate_{k}",
        type='number',
        value=_first_rates[k - 1] if k <= len(_first_rates) else None,
        min=0,
        max=100,
        step="any",
        debounce=0.6,     # seconds without typing before the graph updates
        className="rate-input",
    )
    for k in range(1, MAX_COUNTERFACTUALS + 1)
]


# School structure (agent-based model only)
###########################################
SCHOOL_STRUCTURE_INPUT_STYLE = {**BASE_FONT_STYLE, 'textAlign': 'center', 'width': '7ch'}

n_grades_selector = dcc.Input(id='n_grades_selector', type='number', min=1, max=13, step=1,
                              value=SELECTOR_DEFAULTS["n_grades"], debounce=True,
                              style=SCHOOL_STRUCTURE_INPUT_STYLE)

class_size_selector = dcc.Input(id='class_size_selector', type='number', min=1, max=100, step=1,
                                value=SELECTOR_DEFAULTS["class_size"], debounce=True,
                                style=SCHOOL_STRUCTURE_INPUT_STYLE)

# integer percentages (class, grade, whole school) that must sum to 100
mixing_weight_selectors = [
    dcc.Input(id=f'mixing_{level}_selector', type='number', min=0, max=100, step=1,
              value=w, debounce=True, style=SCHOOL_STRUCTURE_INPUT_STYLE)
    for level, w in zip(("class", "grade", "school"), SELECTOR_DEFAULTS["mixing_weights_pct"])
]
