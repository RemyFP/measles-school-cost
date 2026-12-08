# These functions/components CHANGE based on callbacks
#   -- contains results from simulations based on user inputs

from dash import Dash, html, dcc, callback, Output, Input, State
import dash_bootstrap_components as dbc
from cost_model import N_COUNTERFACTUALS

from app_static_graphics import \
    vaccination_rate_label, school_size_label, I0_label, R0_label, \
    latent_period_label, infectious_period_label, threshold_selector_label, \
    vaccine_efficacy_selector_label, vaccinated_infectiousness_selector_label
from app_styles import BASE_FONT_FAMILY_STR, RESULTS_HEADER_STYLE, SELECTOR_LABEL_STYLE, \
    SELECTOR_NOTE_STYLE
from app_computation_functions import EMPTY_SPAGHETTI_PLOT_INFECTED_MA
from app_selectors import school_size_selector, \
    I0_selector, vaccination_rate_selector, state_selector, \
    county_selector, school_selector, R0_selector, latent_period_selector, \
    infectious_period_selector, threshold_selector, \
    vaccine_efficacy_selector, vaccinated_infectiousness_selector, \
    cost_param_inputs, counterfactual_rate_inputs, COST_INPUT_STYLE, \
    COST_DROPDOWN_STYLE, COST_DROPDOWN_CLASS, \
    n_grades_selector, class_size_selector, mixing_weight_selectors
from app_computation_functions import EMPTY_COST_BAR_FIG, EMPTY_BOX_FIG
from cost_model import COST_PARAM_SPECS, SCHOOL_TYPES, DEFAULT_SCHOOL_TYPE, CAREGIVER_RULES


def results_header():
    return dbc.Row(
        [
            # Chance of an Outbreak
            dbc.Col(
                dbc.Card(
                    dbc.CardBody(
                        [
                            html.Div(
                                [
                                    dcc.Markdown(id='outbreak_title',
                                                 children='Chance of exceeding 10 new infections',
                                                 style={**RESULTS_HEADER_STYLE, 'fontWeight': '500'}
                                                 ),
                                    dcc.Markdown(id='blank_space_for_alignment_with_next_col',
                                                 children="*if exceeds 10 new infections*",
                                                 style={'font-size': '14pt', "visibility": "hidden", "margin": "none"}),
                                    dcc.Markdown(id='prob_threshold_plus_new_str',
                                                 style={**RESULTS_HEADER_STYLE, 'color': '#bf5700',
                                                        "font-size": "22pt", "font-weight": "800", 'margin-top': '0.5em'}
                                                 ),
                                ],
                                style={
                                    'textAlign': 'center',
                                    'fontFamily': BASE_FONT_FAMILY_STR,
                                    'fontSize': '18pt',
                                    'border': 'none'
                                }
                            )
                        ]
                    ),
                    style={'border': 'none'}
                ),
            ),

            # Expected Outbreak Size
            dbc.Col(
                dbc.Card(
                    dbc.CardBody(
                        [
                            html.Div(
                                [
                                    dcc.Markdown(id='cases',
                                                 children='Likely outbreak size',
                                                 style={'color': '#black', 'fontWeight': '500',
                                                        'font-size': '20pt', 'margin': 'none'}
                                                 ),
                                    dcc.Markdown(id='cases_condition',
                                                 children="*if exceeds 10 new infections*",
                                                 style={'font-size': '14pt', "margin": "none"}),
                                    dcc.Markdown(id='cases_expected_over_threshold_str',
                                                 style={'color': '#bf5700', 'fontWeight': '800',
                                                        'font-size': '22pt', 'margin-top': '0.5em'}
                                                 ),
                                    dcc.Markdown(id='cases_expected_over_threshold_vaccinated_str',
                                                 style={'color': '#bf5700', 'fontWeight': '800',
                                                        'font-size': '22pt', 'margin-top': '0.5em'}
                                                 ),
                                ],
                                style={
                                    'textAlign': 'center',
                                    'fontFamily': BASE_FONT_FAMILY_STR,
                                    'fontSize': '18pt',
                                    'border': 'none'
                                }
                            )
                        ]
                    ),
                    style={'border': 'none'}
                ),
                style={'borderLeft': '3px solid #bf5700'}
            ),
        ],
    )


def spaghetti_plot_section():
    return dbc.Row([
        dbc.Col(
            dbc.Card(
                dbc.CardBody([
                    html.H3("This graph shows 20 plausible school outbreak curves.",
                            style={"text-align": "center", "margin-top": "1em", "margin-bottom": "1em",
                                   "margin-left": "1.8em",
                                   "font-family": BASE_FONT_FAMILY_STR,
                                   "font-size": "14pt", "font-weight": "400", "font-style": "italic"}),
                    dcc.Graph(id="spaghetti_plot", figure=EMPTY_SPAGHETTI_PLOT_INFECTED_MA),
                ]),
                style={'border': 'none', 'padding': '0'},
            ),
        ),
    ], style={"border-top": "2px solid black", "border-left": "1em", "padding": "none",
              "width": "100%", "margin-top": "1em"})


def school_structure_inputs() -> html.Div:
    """Number of grades, class size and mixing weights of the agent-based
    model, at the bottom of the epidemic parameters."""
    small = {"font-family": BASE_FONT_FAMILY_STR, "font-size": "13pt", "margin-bottom": "0.2em"}
    weights = html.Div([
        html.Div([html.Div(lbl, style=small), inp],
                 className="d-flex flex-column align-items-center", style={"margin": "0 0.5em"})
        for lbl, inp in zip(("Class", "Grade", "School"), mixing_weight_selectors)
    ], className="d-flex justify-content-center")
    return html.Div([
        html.H4("School structure", style={**SELECTOR_LABEL_STYLE, "margin-top": "0.6em",
                                           "font-weight": "600"}),
        html.H4("Number of grades", style={**SELECTOR_LABEL_STYLE, "margin-top": "0.6em"}),
        html.H3("Students are split equally across grades.", style={**SELECTOR_NOTE_STYLE}),
        n_grades_selector,
        html.H4("Class size (students)", style={**SELECTOR_LABEL_STYLE, "margin-top": "0.8em"}),
        html.H3("Each grade is split into classes of about this size.",
                style={**SELECTOR_NOTE_STYLE}),
        class_size_selector,
        html.H4("Mixing weights (%)", style={**SELECTOR_LABEL_STYLE, "margin-top": "0.8em"}),
        html.H3("Share of each student's infection risk coming from infectious students "
                "in their class, their grade and the whole school (spread evenly within "
                "each group). Whole numbers that must sum to 100%.",
                style={**SELECTOR_NOTE_STYLE, "line-height": "1.2"}),
        weights,
        html.Div(id="mixing_weights_sum", style={"font-family": BASE_FONT_FAMILY_STR,
                                                 "font-size": "12pt", "margin-top": "0.3em"}),
        html.H3("The transmission rate is scaled so that the default weights reproduce "
                "the R0 above; other weights change how clustered spread is and can change "
                "the effective R0.",
                style={**SELECTOR_NOTE_STYLE, "line-height": "1.2", "margin-top": "0.4em"}),
    ], className="d-flex flex-column align-items-center")


# Define the accordion separately
epi_params_accordion = html.Div(
    dbc.Accordion(
        [
            dbc.AccordionItem(
                dbc.Col(
                    [
                        html.Br(),
                        dbc.Col(html.Div(R0_label), className="mb-2"),
                        dbc.Col(html.Div(R0_selector), className="mb-2"),
                        dbc.Col(html.Div(latent_period_label), className="mb-2"),
                        dbc.Col(html.Div(latent_period_selector), className="mb-2"),
                        dbc.Col(html.Div(infectious_period_label), className="mb-2"),
                        dbc.Col(html.Div(infectious_period_selector), className="mb-2"),
                        dbc.Col(html.Div(threshold_selector_label), className="mb-2"),
                        dbc.Col(html.Div(threshold_selector), className="mb-2"),
                        dbc.Col(html.Div(vaccine_efficacy_selector_label), className="mb-2"),
                        dbc.Col(html.Div(vaccine_efficacy_selector), className="mb-2"),
                        dbc.Col(html.Div(vaccinated_infectiousness_selector_label), className="mb-2"),
                        dbc.Col(html.Div(vaccinated_infectiousness_selector), className="mb-2"),
                        dbc.Col(school_structure_inputs(), className="mb-2"),
                    ]
                ),
                title="Change Parameters ▾",
                style={"textAlign": "center"}  # Add this line to center the text
            ),
        ],
        flush=True,
        always_open=False,  # Ensures sections can be toggled independently
        active_item=[],  # Empty list means all sections are closed by default
    )
)

def school_type_input(label_style: dict, input_style: dict) -> list:
    """School type dropdown, shown under the Caregivers heading: sets the
    caregiver shares below (age rules of Pike et al.)."""
    r = CAREGIVER_RULES
    return [
        html.H3(f"A caregiver stays home with each sick student aged "
                f"{r['isolation_max_age']} or younger, and one caregiver per "
                f"{r['quarantine_children_per_caregiver']} quarantined students aged "
                f"{r['quarantine_max_age']} or younger (siblings share a caregiver). "
                "The school type sets the shares below; it follows the grade of the "
                "selected school (K-12 average otherwise).",
                style={**SELECTOR_NOTE_STYLE, "line-height": "1.2", "margin-top": "0.4em"}),
        html.Div("School type", style=label_style),
        html.Div(dcc.Dropdown(id="cost_school_type", value=DEFAULT_SCHOOL_TYPE, clearable=False,
                              searchable=False,
                              options=[{"label": spec["label"], "value": key}
                                       for key, spec in SCHOOL_TYPES.items()],
                              className=COST_DROPDOWN_CLASS, style=COST_DROPDOWN_STYLE),
                 className="d-flex justify-content-center"),
    ]


def cost_params_accordion(group_extras=None) -> html.Div:
    """Dropdown with all cost parameters (generated from cost_parameters.toml).
    group_extras: optional {group name: function(label_style, input_style) ->
    list of components} placed right below that group's heading."""
    group_extras = {"Caregivers": school_type_input, **(group_extras or {})}
    label_style = {"font-family": BASE_FONT_FAMILY_STR, "font-size": "13pt",
                   "margin-bottom": "0.2em", "margin-top": "0.6em"}
    group_style = {"font-family": BASE_FONT_FAMILY_STR, "font-size": "15pt",
                   "font-weight": "600", "margin-top": "1.2em"}

    children = [
        html.Br(),
        html.H3("Some default values are still placeholders pending literature review.",
                style={**SELECTOR_NOTE_STYLE}),
        html.H3("The value of a lost school day follows the state selected in the "
                "School/District Lookup (US average otherwise).",
                style={**SELECTOR_NOTE_STYLE}),
    ]
    current_group = None
    for key, spec in COST_PARAM_SPECS.items():
        if spec["group"] != current_group:
            current_group = spec["group"]
            children.append(html.Div(current_group, style=group_style))
            if current_group in group_extras:
                children += group_extras[current_group](label_style, COST_INPUT_STYLE)
        children.append(html.Div(spec["label"], style=label_style))
        children.append(html.Div(cost_param_inputs[key],
                                 className="d-flex justify-content-center"))

    return html.Div(
        dbc.Accordion(
            [dbc.AccordionItem(dbc.Col(children), title="Cost Parameters ▾",
                               style={"textAlign": "center"})],
            flush=True,
            always_open=False,
            active_item=[],
        )
    )


def counterfactual_rates_input() -> html.Div:
    """Counterfactual vaccination rates, shown under the vaccination rate."""
    return html.Div([
        html.H4("Counterfactual vaccination rates (%)", style={**SELECTOR_LABEL_STYLE}),
        html.H3("Default: 1/3 and 2/3 of the way from the current rate to 100%.",
                style={**SELECTOR_NOTE_STYLE}),
        html.Div([html.Div(inp, style={"margin": "0 0.5em"}) for inp in counterfactual_rate_inputs],
                 className="d-flex justify-content-center"),
    ], className="d-flex flex-column align-items-center")


def scenario_view_section() -> html.Div:
    """Choice of the scenario shown in the outbreak curves and the metrics
    above them (view only: does not change the model inputs)."""
    return html.Div([
        html.Div([
            html.Span("Scenario displayed:", style={"font-weight": "600", "margin-right": "0.6em"}),
            dcc.Dropdown(id="scenario_view", value="base", options=[], clearable=False,
                         searchable=False, style={"min-width": "36em", "text-align": "left"}),
        ], className="d-flex justify-content-center align-items-center flex-wrap"),
        html.Div(id="scenario_view_label", style={"display": "none"}),
    ], style={"font-family": BASE_FONT_FAMILY_STR, "font-size": "13pt", "margin-top": "0.5em"})


NOT_INCLUDED_NOTE = html.Div([
    html.Div("Not included", style={"font-weight": "600", "margin-top": "0.8em"}),
    html.Ul([
        html.Li("Spread to students' households (very likely for measles)."),
        html.Li("Spread to the wider community, including reintroductions into the school."),
        html.Li("The additional cases, days lost, outpatient visits and hospitalizations that "
                "follow from that spread. More cases in the school lead to more spread outside "
                "it, so these totals are a lower bound."),
        html.Li("Deaths and long-term disability."),
        html.Li("Public health response costs (contact tracing, clinics), unless entered in the "
                "Cost Parameters, and immune globulin for contacts who cannot be vaccinated."),
    ], style={"margin-bottom": "0.3em"}),
    html.Div([html.Span("Value of a lost school day: ", style={"font-weight": "600"}),
              "current spending per pupil (US Census Bureau, Annual Survey of School System "
              "Finances, fiscal year 2024) divided by a 180-day school year, for the selected "
              "state (US average if none). Spending, rather than revenue, measures the resources "
              "used to provide a school day; they are spent but wasted when a student is absent "
              "(lost instruction). Revenue is a transfer, not a resource cost."]),
    html.Div([html.Span("Post-exposure vaccination (PEP): ", style={"font-weight": "600"}),
              "doses are valued halfway between the CDC Vaccines for Children price (~$27) "
              "and the private-sector price (~$99), excluding administration. In the model, "
              "PEP is given immediately when a case is detected, and its protection is all "
              "or nothing and instantaneous: a recipient not yet infected becomes immune at "
              "once with probability equal to the PEP effectiveness, and is otherwise not "
              "protected at all. Each student accepts or refuses PEP only once."],
             style={"margin-top": "0.3em"}),
], style={"font-size": "11pt", "text-align": "left"})

OUTCOME_OPTIONS = [
    {"label": "Cases", "value": "cases"},
    {"label": "Outpatient visits", "value": "outpatient_visits"},
    {"label": "Hospitalizations", "value": "hospitalizations"},
    {"label": "Student school days missed", "value": "total_school_days_missed"},
    {"label": "Caregiver work days lost", "value": "total_caregiver_work_days_lost"},
]


def _subheading(text):
    return html.H4(text, style={"text-align": "center", "margin-top": "1.2em",
                                "font-family": BASE_FONT_FAMILY_STR, "font-size": "16pt",
                                "font-weight": "500"})


ALL_SIMS_CAPTION = ("Each box shows all simulated introductions, including those that do not "
                    "spread (often zero). Box: 25th–75th percentiles, line: median, "
                    "dashed line: mean.")


def cost_results_section():
    note = {**SELECTOR_NOTE_STYLE, "margin-bottom": "0.6em", "line-height": "1.3"}
    label_style = {"font-weight": "600", "margin-right": "0.8em"}
    return dbc.Row([
        dbc.Col(
            dbc.Card(
                dbc.CardBody([
                    html.H3("Outbreak burden, costs, and the impact of higher vaccination",
                            style={"text-align": "center", "margin-top": "1em",
                                   "font-family": BASE_FONT_FAMILY_STR,
                                   "font-size": "20pt", "font-weight": "500"}),
                    html.Div([html.B("Scope: "),
                              "spread is modelled only among the students of this school, and "
                              "costs cover only cases and quarantined students of this school "
                              "(see “Not included” at the end of this section)."],
                             style={"font-family": BASE_FONT_FAMILY_STR, "font-size": "13pt",
                                    "background-color": "#f4f8fb", "padding": "0.4em 0.8em",
                                    "border-radius": "6px", "margin": "0.6em 0"}),
                    _subheading("Expected cost per introduction, by component"),
                    dcc.Graph(id="cost_bar_chart", figure=EMPTY_COST_BAR_FIG),
                    _subheading("Total cost per introduction"),
                    html.H3(ALL_SIMS_CAPTION, style=note),
                    dcc.Graph(id="cost_box_chart", figure=EMPTY_BOX_FIG),
                    _subheading("Other outcomes per introduction"),
                    html.Div([html.Span("Outcome:", style=label_style),
                              dcc.Dropdown(id="outcome_selector", value="cases",
                                           options=OUTCOME_OPTIONS, clearable=False,
                                           searchable=False, style={"min-width": "18em"})],
                             className="d-flex justify-content-center align-items-center",
                             style={"font-family": BASE_FONT_FAMILY_STR, "font-size": "13pt"}),
                    html.H3(ALL_SIMS_CAPTION, style={**note, "margin-top": "0.4em"}),
                    dcc.Graph(id="outcome_box_chart", figure=EMPTY_BOX_FIG),

                    _subheading("Outcomes and costs by scenario"),
                    html.H3("Expected values are averaged over all simulated introductions, "
                            "including those that do not lead to an outbreak. "
                            "In parentheses: 95% range over all simulated introductions. "
                            "Rows ending in “if exceeds …” are 95% ranges among simulations "
                            "exceeding the outbreak threshold.", style=note),
                    html.Div([
                        html.Div([html.Span("Columns shown (the base scenario is always shown):",
                                            style=label_style),
                                  dcc.Checklist(id="cost_cols_shown", options=[], value=[],
                                                inline=True, inputStyle={"margin-right": "0.3em"},
                                                labelStyle={"margin-right": "1.2em"})]),
                        html.Div([html.Span("Add scenarios:", style=label_style),
                                  dcc.Dropdown(id="cost_cols_added", options=[], value=[],
                                               multi=True, placeholder="Other scenarios already "
                                               "simulated…", style={"min-width": "30em"})],
                                 className="d-flex align-items-center flex-wrap mt-2"),
                    ], style={"font-family": BASE_FONT_FAMILY_STR, "font-size": "12pt",
                              "text-align": "left", "margin-bottom": "0.8em"}),
                    html.Div(id="cost_table"),
                    html.Div(id="cost_notes", style={"font-size": "11pt", "text-align": "left"}),
                    NOT_INCLUDED_NOTE,
                ]),
                style={'border': 'none', 'padding': '0'},
            ),
        ),
    ], style={"border-top": "2px solid black", "width": "100%", "margin-top": "1em"})


# Define the accordion separately
school_district_accordion = dbc.Accordion(
    [
        dbc.AccordionItem(
            html.Div(
                [
                    html.H3("ISD rates are district averages.", style={**SELECTOR_NOTE_STYLE}),
                    html.H3("Rates at individual schools may be higher or lower.", style={**SELECTOR_NOTE_STYLE}),
                    html.H3("School enrollment doesn't change automatically.",
                            style={**SELECTOR_NOTE_STYLE, "font-weight": "bold"}),
                    html.H3("Please update the value manually.", style={**SELECTOR_NOTE_STYLE, "font-weight": "bold"}),
                    dbc.Col(html.Div(state_selector), className="mb-2 p-0"),
                    dbc.Col(html.Div(county_selector), className="mb-2 p-0"),
                    dbc.Col(html.Div(school_selector), className="mb-2 p-0"),
                ]
            ),
            title="School/District Lookup ▾ ",
            style={"font-size": "18pt", "width": "100%", "margin": "none"},
            className="m-0"
        ),
    ],
    flush=True,
    always_open=False,  # Ensures sections can be toggled independently
    active_item=[],  # Empty list means all sections are closed by default
)


def input_panel_builder(school_size_header: html.H4,
                        school_size_input: dcc.Input,
                        I0_header: html.H4,
                        I0_input: dcc.Input,
                        vaccination_rate_header: html.H4,
                        vaccination_rate_input: dcc.Input,
                        top_accordion: dbc.Accordion,
                        bottom_accordion: dbc.Accordion,
                        cost_accordion=None,
                        testing_accordion=None,
                        quarantine_input=None) -> dbc.Col:
    return dbc.Col(
        dbc.Card(
            dbc.CardBody(
                [
                    *([] if testing_accordion is None else
                      [testing_accordion] if _is_hidden(testing_accordion) else [
                        dbc.Row(dbc.Col(testing_accordion, style={"width": "100%"}),
                                style={"border": "2px solid #0099cc", "border-radius": "6px",
                                       "margin": "0 0.2em 1em 0.2em"}),
                    ]),
                    html.H3("Model Inputs", style={"margin-left": "0.2em", "margin-top": "0.5em",
                                                   "font-family": BASE_FONT_FAMILY_STR,
                                                   "font-size": "24pt", "font-weight": "500",
                                                   "textAlign": "center"}, className="mt-2"),
                    dbc.Row([
                        dbc.Col([
                            html.Div(id='warning_str',
                                     style={"color": "red", "font-size": "12", "text-align": "center"},
                                     className="d-flex flex-column align-items-center")
                        ])
                    ]),
                    html.Br(),
                    dbc.Row([
                        dbc.Col([
                            html.Div(school_size_header),
                            html.Div(school_size_input),
                        ], className="d-flex flex-column align-items-center"),
                    ], className="d-flex flex-column align-items-center mb-2"),

                    dbc.Row([
                        dbc.Col([
                            html.Div(I0_header),
                            html.Div(I0_input)
                        ], className="d-flex flex-column align-items-center"),
                    ], className="d-flex flex-column align-items-center mb-2"),

                    dbc.Row([
                        dbc.Col(html.Div(vaccination_rate_header),
                                className="d-flex flex-column align-items-center"),
                    ]),

                    dbc.Row([
                        dbc.Col([
                            html.H3("Enter value or select from Lookup.", style={**SELECTOR_NOTE_STYLE})
                        ]),
                    ]),

                    dbc.Row([
                        dbc.Col([
                            html.Div(vaccination_rate_input), html.Div(" OR ", style={"font-size": "16pt",
                                                                                      "margin-top": "0.5em",
                                                                                      "margin-bottom": "0.5em"}),
                            html.Div(top_accordion, style={"width": "100%", "textAlign": "center"}),
                        ], className="d-flex flex-column align-items-center"),
                    ], style={} if quarantine_input is not None
                       else {"border-bottom": "2px solid black", "margin-right": "0.2em"}),

                    dbc.Row(dbc.Col(counterfactual_rates_input(), className="mt-3"),
                            className="d-flex flex-column align-items-center"),

                    *([] if quarantine_input is None else [
                        dbc.Row(dbc.Col(quarantine_input, className="mt-3 mb-3"),
                                style={"border-bottom": "2px solid black", "margin-right": "0.2em"}),
                    ]),

                    html.Br(),
                    html.H3("Epidemic Parameters", style={"margin-left": "0.2em", "margin-top": "0.5em",
                                                          "font-family": BASE_FONT_FAMILY_STR,
                                                          "font-size": "24pt", "font-weight": "500",
                                                          "textAlign": "center"}),
                    html.Br(),
                    dbc.Row(dbc.Col(html.I(
                        "Caution – Default values reflect published estimates. Significant changes may result in inaccurate projections."),
                        className="mb-2 align-items-center",
                        style={"font-size": "14pt", "textAlign": "center"})),

                    dbc.Row([
                        # same gap above the separator line as after the quarantine input
                        dbc.Col(bottom_accordion, style={"width": "100%", "textAlign": "center",
                                                         "margin-bottom": "8px"}),
                    ], style={} if cost_accordion is None
                       else {"border-bottom": "2px solid black", "margin-right": "0.2em"}),

                    *([] if cost_accordion is None else [
                        html.Br(),
                        html.H3("Cost Parameters", style={"margin-left": "0.2em", "margin-top": "0.5em",
                                                          "font-family": BASE_FONT_FAMILY_STR,
                                                          "font-size": "24pt", "font-weight": "500",
                                                          "textAlign": "center"}),
                        dbc.Row([
                            dbc.Col(cost_accordion, className="mb-2",
                                    style={"width": "100%", "textAlign": "center"}),
                        ]),
                    ]),
                ]
            ),
            style={'border': 'none'}
        ),
        width=3, xs=12, sm=12, md=12, lg=12, xl=3,
        style={"border-right": "2px solid black", "padding": "10px"},
    )


def _is_hidden(component) -> bool:
    return (getattr(component, "style", None) or {}).get("display") == "none"


def dashboard_input_panel(testing_accordion=None, quarantine_input=None, cost_group_extras=None):
    return input_panel_builder(school_size_header=school_size_label,
                               school_size_input=school_size_selector,
                               I0_header=I0_label,
                               I0_input=I0_selector,
                               vaccination_rate_header=vaccination_rate_label,
                               vaccination_rate_input=vaccination_rate_selector,
                               top_accordion=school_district_accordion,
                               bottom_accordion=epi_params_accordion,
                               cost_accordion=cost_params_accordion(cost_group_extras),
                               testing_accordion=testing_accordion,
                               quarantine_input=quarantine_input)
