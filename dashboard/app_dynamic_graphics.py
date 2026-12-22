# Layout of the settings panels and of the details tab
#   (the results of the main tab are in app_main_tab.py)

from dash import html, dcc
import dash_bootstrap_components as dbc

from app_static_graphics import \
    vaccination_rate_label, school_size_label, I0_label, R0_label, \
    latent_period_label, infectious_period_label, threshold_selector_label, \
    vaccine_efficacy_selector_label, vaccinated_infectiousness_selector_label, methods_section
from app_styles import BASE_FONT_FAMILY_STR, SELECTOR_LABEL_STYLE, \
    SELECTOR_NOTE_STYLE
from app_selectors import school_size_selector, \
    I0_selector, vaccination_rate_selector, state_selector, \
    county_selector, school_selector, R0_selector, latent_period_selector, \
    infectious_period_selector, threshold_selector, \
    vaccine_efficacy_selector, vaccinated_infectiousness_selector, \
    cost_param_inputs, COST_INPUT_STYLE, \
    n_grades_selector, class_size_selector, mixing_weight_selectors
from app_computation_functions import EMPTY_COST_BAR_FIG, EMPTY_BOX_FIG, \
    EMPTY_SPAGHETTI_PLOT_INFECTED_MA
from app_main_tab import CURVES_CAPTION, capitalized_outcomes, rate_input, select, differs_tag, \
    strategy_options
from app_text import DEFAULT_STRATEGY
from cost_model import COST_PARAM_SPECS, SCHOOL_TYPES, DEFAULT_SCHOOL_TYPE, CAREGIVER_RULES


# Main tab: school settings
###########################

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
        html.H4("Where students catch measles (mixing weights, %)", style={**SELECTOR_LABEL_STYLE, "margin-top": "0.8em"}),
        html.H3("Share of each student's risk that comes from their class, their grade and "
                "the whole school. Whole numbers that must sum to 100%.",
                style={**SELECTOR_NOTE_STYLE, "line-height": "1.2"}),
        weights,
        html.Div(id="mixing_weights_sum", style={"font-family": BASE_FONT_FAMILY_STR,
                                                 "font-size": "12pt", "margin-top": "0.3em"}),
        html.H3("The default shares reproduce the R0 above. Other shares change how "
                "clustered the spread is, and can change the effective R0.",
                style={**SELECTOR_NOTE_STYLE, "line-height": "1.2", "margin-top": "0.4em"}),
    ], className="d-flex flex-column align-items-center")



def epidemic_settings(quarantine_length) -> html.Div:
    """Closed menu with the disease and transmission assumptions."""
    pairs = [(R0_label, R0_selector), (latent_period_label, latent_period_selector),
             (infectious_period_label, infectious_period_selector),
             (threshold_selector_label, threshold_selector),
             (vaccine_efficacy_selector_label, vaccine_efficacy_selector),
             (vaccinated_infectiousness_selector_label, vaccinated_infectiousness_selector)]
    children = [html.P("The default values come from published estimates. Large changes can make the "
                       "results inaccurate.", className="caption mt-2")]
    for label, selector in pairs:
        children += [html.Div(label, className="mb-2"), html.Div(selector, className="mb-2")]
    children += [quarantine_length, school_structure_inputs()]
    return html.Div(dbc.Accordion(
        [dbc.AccordionItem(html.Div(children), title="Disease and transmission assumptions ▾",
                           style={"textAlign": "center"})],
        flush=True, always_open=False, active_item=[]))


def _field(label, control, note=None):
    return html.Div([label, control, html.Div(note, className="caption") if note else None],
                    className="field")


def school_settings_panel(quarantine_length, testing_accordion=None) -> html.Div:
    """Left panel of the main tab. On phones it is closed behind the "Edit
    school" button (assets/styles.css)."""
    return html.Div(html.Div([
        testing_accordion,
        html.H2("School settings"),
        html.Div(id="warning_str", className="field-message", role="alert"),
        dbc.Accordion([dbc.AccordionItem(
            html.Div([html.P("Choose a school to fill in its reported vaccination rate and school type.",
                             className="caption"),
                      state_selector, county_selector, school_selector,
                      html.Div(id="lookup_note", className="caption")], className="field"),
            title="School/District Lookup ▾", item_id="lookup")],
            id="lookup_accordion", flush=True, always_open=False, active_item=None,
            className="lookup-accordion"),
        _field(vaccination_rate_label, vaccination_rate_selector,
               "Percent of students vaccinated with MMR. Filled in when you choose a school, or enter it."),
        _field(html.H4("School type", style=SELECTOR_LABEL_STYLE),
               dcc.Dropdown(id="cost_school_type", value=DEFAULT_SCHOOL_TYPE, clearable=False,
                            searchable=False,
                            options=[{"label": spec["label"], "value": key}
                                     for key, spec in SCHOOL_TYPES.items()]),
               "Used to estimate how many caregivers stay home."),
        _field(school_size_label, school_size_selector),
        _field(I0_label, I0_selector),
        html.Div(epidemic_settings(quarantine_length), className="settings-section"),
    ], id="settings_body", className="settings-body"), className="settings-panel no-print")


# Details tab
#############

PUBLIC_HEALTH_NOTE = ("Public health response costs, such as contact tracing, are not included. One study "
                      "estimated about $11,000 per case, excluding vaccination activities. You can add a "
                      "cost per case in the cost settings.")


def cost_settings(group_extras=None) -> html.Div:
    """All cost parameters (generated from cost_parameters.toml).
    group_extras: optional {group name: function(label_style, input_style) ->
    list of components} placed right below that group's heading."""
    r = CAREGIVER_RULES

    def caregivers_note(label_style, input_style):
        return [html.P(f"A caregiver stays home with each sick student aged {r['isolation_max_age']} or "
                       f"younger, and one caregiver per {r['quarantine_children_per_caregiver']} "
                       f"quarantined students aged {r['quarantine_max_age']} or younger (siblings share a "
                       "caregiver). The school type on the main tab sets the two values below.",
                       className="caption")]

    extras = {"Caregivers": caregivers_note,
              "Public health response (optional)": lambda *_: [html.P(PUBLIC_HEALTH_NOTE, className="caption")],
              **(group_extras or {})}
    label_style = {"font-family": BASE_FONT_FAMILY_STR, "font-size": "12pt",
                   "margin-bottom": "0.2em", "margin-top": "0.6em"}
    children = [html.P("The value of a missed school day follows the state chosen on the main tab (US "
                       "average otherwise).", className="caption")]
    current_group = None
    for key, spec in COST_PARAM_SPECS.items():
        if spec["group"] != current_group:
            current_group = spec["group"]
            children.append(html.H3(current_group, className="settings-group"))
            if current_group in extras:
                children += extras[current_group](label_style, COST_INPUT_STYLE)
        children.append(html.Label([html.Div(spec["label"], style=label_style), cost_param_inputs[key]],
                                   className="d-block"))
    return html.Div(children, className="text-center")


def details_settings_panel(cost_group_extras=None) -> html.Div:
    return html.Div([html.H2("Cost settings"), cost_settings(cost_group_extras)],
                    className="settings-panel no-print")


NOT_INCLUDED = html.Section([
    html.H2("What is not included"),
    html.Ul([
        html.Li("Spread to students' households (very likely for measles)."),
        html.Li("Spread to the wider community, including new cases brought back into the school."),
        html.Li("The additional cases, missed days, doctor visits and hospitalizations that follow from "
                "that spread. More cases in the school lead to more spread outside it, so these totals "
                "leave out part of an outbreak's burden."),
        html.Li("Deaths and long-term disability."),
        html.Li("Public health response costs (contact tracing, clinics), unless entered in the cost "
                "settings, and immune globulin for contacts who cannot be vaccinated."),
    ]),
])

CALCULATION = html.Section([
    html.H2("How averages and costs are calculated"),
    html.Ul([
        html.Li("Each scenario is simulated 1000 times. Averages include simulations in which measles "
                "does not spread."),
        html.Li([html.B("School days missed: "), "days that sick students stay home (6.9 school days "
                 "per case: 9.6 calendar days away from school or work, Thorrington et al. 2014, as used "
                 "by Pike et al.), plus school days missed by quarantined students. Quarantine is counted "
                 "in calendar days and converted to school days (5 out of 7). A quarantined student who "
                 "becomes a case is counted as sick, not quarantined, from the day they are detected, so "
                 "no day is counted twice."]),
        html.Li([html.B("Caregiver workdays missed: "), "those school days multiplied by the share of "
                 "students who need a caregiver at home, which depends on the school type. Following "
                 "Pike et al., a sick student aged 14 or younger needs one caregiver, and quarantined "
                 "children aged 9 or younger need one caregiver for every 3 children (siblings share a "
                 "caregiver). For middle schools, the quarantine share is set to 0.125, halfway between "
                 "elementary and high schools, because many 11 to 14 year olds are not left home alone "
                 "for weeks (team decision)."]),
        html.Li([html.B("Value of a caregiver's missed workday: "), "$280: earnings, fringe benefits "
                 "and the value of household work for adults of parent age (Kim 2023, as in Pike et al. "
                 "2026), in 2025 dollars. It applies to every caregiver who stays home, employed or not."]),
        html.Li([html.B("Doctor visits: "), "0.8 per case (2025 New Mexico outbreak, Pike et al.), "
                 "at $403 per visit (Pike et al.)."]),
        html.Li([html.B("Hospitalizations: "), "cases multiplied by the chance of hospitalization: 7% "
                 "of unvaccinated cases (team decision based on Public Health Agency of Canada 2025, "
                 "Stein-Zamir et al. 2023 and Zucker et al. 2020), at $34,042 per stay (Pike et al.). "
                 "Vaccination is assumed to protect fully against hospitalization (team assumption); "
                 "the chance for vaccinated cases can be changed in the cost settings."]),
        html.Li([html.B("Value of a missed school day: "),
                 "current spending per pupil (US Census Bureau, Annual Survey of School System "
                 "Finances, fiscal year 2024) divided by a 180-day school year, for the chosen "
                 "state (US average if none). Spending measures the resources used to provide a school "
                 "day, which are wasted when a student is absent. It is not money the school has to pay "
                 "again."]),
        html.Li([html.B("Vaccination after exposure: "),
                 "doses are valued halfway between the CDC Vaccines for Children price (about $27) and "
                 "the private-sector price (about $99), excluding administration. In the model, doses are "
                 "given as soon as a case is found, and either protect fully and at once or not at all."]),
    ]),
], id="calculation")

ALL_SIMS_CAPTION = ("Each box shows all simulations, including those in which measles does not "
                    "spread (often zero). Box: 25th to 75th percentiles. Line: median. "
                    "Dashed line: average.")


def figure_block(children) -> html.Div:
    """A figure with its title and captions: printed on one page."""
    return html.Div(children, className="figure-block")


def scenario_explorer() -> html.Section:
    return html.Section(figure_block([
        html.H2(["Explore a scenario: ", rate_input("explorer_rate", 85, "Vaccination rate (%)"),
                 " vaccinated, ", select("explorer_strategy", DEFAULT_STRATEGY, strategy_options(),
                                         "Outbreak response")],
                className="graph-title", id="details_top"),
        differs_tag("explorer_tag"),
        html.P(id="explorer_message", className="field-message"),
        html.Div([
            html.Div([html.Div(id="explorer_prob_title", className="card-title"),
                      html.Div(id="explorer_prob", className="headline")]),
            html.Div([html.Div(id="explorer_size_title", className="card-title"),
                      html.Div(id="explorer_size", className="headline")]),
        ], className="headline-cards"),
        html.P(CURVES_CAPTION, className="caption"),
        dcc.Graph(id="explorer_plot", figure=EMPTY_SPAGHETTI_PLOT_INFECTED_MA, responsive=True,
                  style={"height": "420px"}),
    ]))


def cost_results_section() -> html.Section:
    return html.Section([
        figure_block([
            html.H2("Costs and other outcomes, for every scenario"),
            html.P("In the graphs below, the percentages under the bars and boxes are vaccination rates: "
                   "your school's and the comparison rates of the first graph on the main tab. They are "
                   "grouped by outbreak response. Costs cover only the students of this school.",
                   className="caption"),
            html.H3("Average cost, by type"),
            html.P(PUBLIC_HEALTH_NOTE, className="note"),
            dcc.Graph(id="cost_bar_chart", figure=EMPTY_COST_BAR_FIG)]),
        figure_block([
            html.H3("Total cost"),
            html.P(ALL_SIMS_CAPTION, className="caption"),
            dcc.Graph(id="cost_box_chart", figure=EMPTY_BOX_FIG)]),
        figure_block([
            html.H3("Other outcomes"),
            html.Div([html.Span("Outcome:", className="me-2 fw-bold"),
                      html.Div(dcc.Dropdown(id="outcome_selector", value="cases", clearable=False,
                                            searchable=False,
                                            options=[{"label": v, "value": k}
                                                     for k, v in capitalized_outcomes().items()
                                                     if k != "cost_total"]), className="wide-dropdown")],
                       className="d-flex align-items-center flex-wrap"),
            html.P(ALL_SIMS_CAPTION, className="caption"),
            dcc.Graph(id="outcome_box_chart", figure=EMPTY_BOX_FIG)]),

        html.H3("Full comparison table"),
        html.P("In parentheses: 95% range over all simulations. Rows that mention new cases are 95% ranges "
               "among the simulations that reach that number.", className="caption"),
        html.Div([
            html.Div([html.Span("Columns shown (your school is always shown):", className="me-2 fw-bold"),
                      dcc.Checklist(id="cost_cols_shown", options=[], value=[], inline=True,
                                    inputStyle={"margin-right": "0.3em"},
                                    labelStyle={"margin-right": "1.2em"})]),
            html.Div([html.Span("Add scenarios:", className="me-2 fw-bold"),
                      html.Div(dcc.Dropdown(id="cost_cols_added", options=[], value=[], multi=True,
                                            placeholder="Other simulated scenarios…"),
                               className="wide-dropdown")],
                     className="d-flex align-items-center flex-wrap mt-2"),
        ], className="mb-3 no-print"),
        html.Div(id="cost_table"),
        html.P([html.Button("Download this table (CSV)", id="download_csv", className="link-button",
                            n_clicks=0, title="Averages and ranges, unrounded, for a spreadsheet"),
                html.Span(id="download_csv_status", role="status", className="ms-2")],
               className="caption no-print"),
        html.Div(id="cost_notes", className="caption"),
    ])


def details_results() -> html.Div:
    return html.Div([html.H1("Details and assumptions: measles in your school", className="print-only"),
                     scenario_explorer(), cost_results_section(), CALCULATION, NOT_INCLUDED,
                     html.Section([html.H2("Model and data sources"), methods_section()])],
                    className="details-results")
