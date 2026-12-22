# These functions/components do NOT change based on callbacks
#   -- these stay STATIC on the webpage

from dash import Dash, html, dcc, callback, Output, Input, State
import dash_bootstrap_components as dbc

from app_styles import SELECTOR_LABEL_STYLE, BASE_FONT_FAMILY_STR, SELECTOR_NOTE_STYLE, \
    BOTTOM_CREDITS_TEXT_STYLE

# Navbar component, with the two page tabs
page_tabs = dbc.Tabs([dbc.Tab(label="Your school", tab_id="main"),
                      dbc.Tab(label="Details & assumptions", tab_id="details")],
                     id="tabs", active_tab="main", className="page-tabs no-print")

navbar = dbc.Navbar(
    dbc.Container(
        [
            html.Div([
                html.Img(
                    src="/assets/epiengage_logo_orange.png",  # Place the image in the "assets" folder
                    height="50",
                    className="header-logo",
                    alt="epiENGAGE",
                ),
                page_tabs,
            ], className="header-left"),
            html.Div("epiENGAGE Measles Outbreak Simulator", className="header-title"),
        ],
        fluid=True,
    ),
    color="#102c41",
    dark=True,
)

# Footer component
footer = dbc.Container(
    html.Div(
        "© 2025 Texas Advanced Computing Center, The University of Texas at Austin, Office of the Vice President for Research.",
        style={
            "textAlign": "center",
            "padding": "10px",
            "backgroundColor": "#282424",
            "color": "white",
            "position": "absolute",
            "bottom": "0",
            "width": "100%"
        },
        id="footer"
    ),
    fluid=True
)

# Labels
########

vaccination_rate_label = html.H4('Vaccination rate (%)', style={**SELECTOR_LABEL_STYLE})

school_size_label = html.H4('School enrollment', style={**SELECTOR_LABEL_STYLE})

I0_label = html.H4('Students infected at the start', style={**SELECTOR_LABEL_STYLE})

R0_label = html.H4(['How contagious measles is (R0)'], style={**SELECTOR_LABEL_STYLE})

latent_period_label = html.H4('Days from infection to becoming contagious (latent period)', style={**SELECTOR_LABEL_STYLE})

infectious_period_label = html.Div([
    html.H4('Contagious days at school before staying home', style={**SELECTOR_LABEL_STYLE}),
    html.H3("Days a sick student spends at school while contagious, before being sent home. "
            "The default, 5, is 1 day after the rash appears. Longer stays mean more spread: "
            "measles stops being contagious after about 8 days.",
            style={**SELECTOR_NOTE_STYLE, "line-height": "1.2"})])

threshold_selector_label = html.H4('New cases that count as an outbreak', style={**SELECTOR_LABEL_STYLE})

vaccine_efficacy_selector_label = html.H4('Vaccine protection against infection (%)', style={**SELECTOR_LABEL_STYLE})

vaccinated_infectiousness_selector_label = html.H4('Vaccine reduction in spread, if infected (%)', style={**SELECTOR_LABEL_STYLE})


# bottom info section
def methods_section():
    return html.Div([
            html.A("MEASLES VACCINATION: ", style={"fontWeight": "bold", "fontSize": "16px"}),
            html.A("Two doses of the MMR vaccine are recommended by doctors as the best way to protect against measles, mumps, and rubella. For additional information about measles vaccines, visit the ["),
            html.A("CDC's MMR vaccination webpage", href="https://www.cdc.gov/vaccines/vpd/mmr/public/index.html",
                   target="_blank", style={"color": "#1b96bf", "textDecoration": "none"}),
            html.A("]."),
            html.Ul("", style={"margin-bottom": "1em"}),
            html.A("MODEL: ", style={"fontWeight": "bold", "fontSize": "16px"}),
            html.A("The dashboard uses a stochastic agent-based model of one school. It follows each enrolled "
                   "student individually, day by day (in steps of 6 hours), and includes random chance, so the "
                   "same school can have very different outbreaks. Unless stated otherwise, the values below "
                   "are the defaults, which can be changed under Disease and transmission assumptions (main tab) and in the cost "
                   "settings (this tab)."),
            html.Ul([
                html.Li([html.B("Who is modelled. "),
                         "Only the students enrolled in the school (the enrollment entered on the main tab). "
                         "Staff, households and the wider community are not modelled (see What is not "
                         "included)."]),
                html.Li([html.B("School structure. "),
                         "Students are split equally across grades (6 by default), and each grade into classes "
                         "of about 22 students. Each student's risk of infection comes from infectious students "
                         "in their class (50% of the risk by default), their grade (20%) and the whole school "
                         "(30%), with contacts spread evenly within each group. Because infections concentrate "
                         "in classrooms, the transmission rate is scaled up slightly (by 1.20) so that, at 85% "
                         "vaccination, outbreaks have the same average size as in a school where everyone "
                         "mixes equally. This factor was set for the default shares (50/20/30) and is not "
                         "recalculated when they are changed."]),
                html.Li([html.B("Course of infection. "),
                         "After infection, a student is infected but not yet contagious for 10.5 days on "
                         "average (5 to 18 days). They are then contagious for about 8 days (6 to 10 days). "
                         "The rash appears halfway through that period. Both durations vary at random from "
                         "student to student. Infected students then recover and are immune."]),
                html.Li([html.B("How contagious measles is. "),
                         "The transmission rate is set so that, in a school where nobody is immune, each case "
                         "infects 15 others on average (R", html.Sub("0"), ") during the 5 days that they "
                         "are contagious at school before staying home. This is an average: some cases infect "
                         "many more students and others none. If the contagious days at school are changed "
                         "(Disease and transmission assumptions), each case infects proportionally more or fewer (about R",
                         html.Sub("0"), " × days ÷ 5), up to about R", html.Sub("0"), " × 8 ÷ 5 when cases "
                         "stay at school until they stop being contagious (about 8 days)."]),
                html.Li([html.B("Vaccination. "),
                         "The vaccination rate is the share of students with MMR vaccination. Vaccinated "
                         "students are chosen at random, and their risk of infection from each contact is "
                         "reduced by 99.7%. A vaccinated student who is infected anyway is 95% less contagious. "
                         "The students infected at the start are unvaccinated."]),
                html.Li([html.B("Isolation of cases. "),
                         "Every case is detected 1 day after their rash appears (about 5 days after becoming "
                         "contagious), and stays home from then on: they no longer infect other students. "
                         "The contagious days at school (Disease and transmission assumptions) move this day earlier or later. This applies under every outbreak response, "
                         "including no intervention."]),
                html.Li([html.B("Quarantine. "),
                         "When a case is detected, unvaccinated students who are not known to have had measles "
                         "are excluded from school: the classmates of the case, the whole grade, or the whole "
                         "school, depending on the response. Quarantine lasts 21 days by default. Quarantine "
                         "removes 90% of a student's school contacts, in both directions. A "
                         "student already in quarantine is not quarantined again; they can be after release. "
                         "A quarantined student who becomes a case stays home sick from the day they are "
                         "detected: from then on, their days at home count as illness, not quarantine. "
                         "Vaccinated students are never quarantined."]),
                html.Li([html.B("Vaccination after exposure. "),
                         "When a case is detected, unvaccinated students in the whole school (by default) who "
                         "are not known to have had measles are offered an MMR dose at once. Each student "
                         "decides once: 50% accept by default. The dose protects 83% of the students who "
                         "were not yet infected, fully and at once, and does not protect students who were "
                         "already infected (doses are still counted). By default, students who accept are not "
                         "quarantined, and this response is combined with no quarantine. Both can be changed in "
                         "the post-exposure vaccination settings."]),
                html.Li([html.B("Simulations. "),
                         "Each scenario (a vaccination rate and an outbreak response) is simulated 1000 times "
                         "over 250 days, starting with the students infected at the start. A simulation stops "
                         "early once nobody is infected. Every scenario starts from the same random number "
                         "sequence, which makes comparisons between scenarios less affected by chance, but "
                         "small differences can still come from chance alone."]),
                html.Li([html.B("From cases to missed days and costs. "),
                         "The model counts cases (vaccinated and unvaccinated) and the days students spend in "
                         "quarantine. Missed school days, caregiver workdays, hospitalizations, doctor visits "
                         "and costs are calculated from those counts, as described in How averages and costs "
                         "are calculated (above)."]),
            ], style={"margin-bottom": "0.5em"}),
            html.A("The default parameters are based on estimates that are widely used by public health agencies: "),
            html.A(["(1) a basic reproduction number (",
                html.I([html.A(["R"])]), html.Sub("0"), ") of 15 ["]),
            html.A("ECDC’s Factsheet about measles", href="https://www.ecdc.europa.eu/en/measles/facts",
                   target="_blank", style={"color": "#1b96bf", "textDecoration": "none"}),
            html.A("], (2) an average latent period of 10.5 days ["),
            html.A("CDC’s Measles Clinical Diagnosis Fact Sheet",
                   href="https://www.cdc.gov/measles/hcp/communication-resources/clinical-diagnosis-fact-sheet.html",
                   target="_blank", style={"color": "#1b96bf", "textDecoration": "none"}),
            html.A("], (3) about 5 contagious days at school before staying home, out of a total contagious period of about 8 days ["),
            html.A("CDC’s Measles Clinical Diagnosis Fact Sheet",
                   href="https://www.cdc.gov/measles/hcp/communication-resources/clinical-diagnosis-fact-sheet.html",
                   target="_blank", style={"color": "#1b96bf", "textDecoration": "none"}),
            html.A("], sick students being assumed to stay home from 1 day after their rash appears), (4) a vaccine efficacy of 99.7% in preventing infection ["),
            html.A("van Boven et al. 2010", href="https://royalsocietypublishing.org/doi/abs/10.1098/rsif.2010.0086",
                   target="_blank", style={"color": "#1b96bf", "textDecoration": "none"}),
            html.A("], and (5) a 95% reduction in infectiousness among vaccinated individuals ["),
            html.A("Tranter et al. 2024", href="https://wwwnc.cdc.gov/eid/article/30/9/24-0150_article",
                    target="_blank", style={"color": "#1b96bf", "textDecoration": "none"}),
            html.A("]. Parameter ranges are based on ["),
            html.A("ECDC’s Factsheet about measles", href="https://www.ecdc.europa.eu/en/measles/facts",
                   target="_blank", style={"color": "#1b96bf", "textDecoration": "none"}),
            html.A("] and ["),
            html.A("Bailey and Alfa-Steinberger 1970", href="https://doi.org/10.1093/biomet/57.1.141", target="_blank",
                   style={"color": "#1b96bf", "textDecoration": "none"}),
            html.A("]. "),
            html.Ul("", style={"margin-bottom": "0.5em"}),
            html.A(
                ["The basic reproduction number is the average number of people a single case will infect, assuming nobody has immunity from vaccination or prior infection. If prior immunity exists due to vaccination, the effective reproduction number at the start of an outbreak will be lower than the basic reproduction number. Individual schools may experience higher or lower ",
                 html.I([html.A(["R"])]), html.Sub("0"), " values depending on classroom structures, daily activities, and other contextual factors."]),
            html.Ul("", style={"margin-bottom": "1em"}),
            html.A("CHANCE AND SIZE OF AN OUTBREAK: ", style={"fontWeight": "bold", "fontSize": "16px"}),
            html.A(["These values come from 1000 simulations that include random chance. The definition of an outbreak, ", html.I([html.Span("10", id="threshold_text_1"), " or more new cases"]), html.A(" (10 by default), can be changed under ")]),
            html.I("Disease and transmission assumptions"),
            html.A("."),
            html.Ul([
                html.Li([html.I("Chance of an outbreak"), html.A([
                    " – The proportion of simulations (out of 1000) in which at least ", html.Span("10", id="threshold_text_2"), " additional students become infected (excluding the initial cases). The default threshold of 10 was chosen to separate outbreaks that keep spreading from cases that quickly fade out."])]),
                html.Li([html.I("Likely outbreak size"),
                         " – Among simulations that reach ", html.Span("10", id="threshold_text_3"), " new cases, the total number of infected students is calculated for both vaccinated and unvaccinated (including the initially infected unvaccinated students). The reported ranges correspond to the middle 95% of these values (i.e., the 2.5th to 97.5th percentile).",
                         html.Br(style={"margin": "0", "padding": "0"})]),
            ], style={"margin-bottom": "1em"}),
            html.A("AVERAGES AND RANGES: ", style={"fontWeight": "bold", "fontSize": "16px"}),
            html.A("Averages are taken over all 1000 simulations, including those in which measles does not spread. Ranges cover the middle 95% of all simulations. Hospitalizations are averages too: 7% of unvaccinated cases by default, and none of the vaccinated cases, because vaccination is assumed to protect fully against hospitalization."),
            html.Ul("", style={"margin-bottom": "1em"}),
            html.A("OUTBREAK CURVES: ", style={"fontWeight": "bold", "fontSize": "16px"}),
            html.A(
                "The 20 curves in the graph correspond to 20 independent simulations. The y-axis values are seven-day moving averages of the total number of people currently infected (both exposed and infectious cases). Of the 20 curves shown, the highlighted one is the simulation whose total outbreak size is closest to the median across all 1000 simulations. Simulation curves differ from each other because the model accounts for inherent randomness and uncertainty present under real-world conditions."),
            html.Ul("", style={"margin-bottom": "1em"}),
            html.A("VACCINE RATES: ", style={"fontWeight": "bold", "fontSize": "16px"}),
            html.A("The School/District lookup menu provides MMR vaccination rates for schools and school districts, based on data reported by individual cities, counties, or states. Unless otherwise noted, these estimates reflect the specific grade level indicated (e.g., kindergarten or 7th grade). The school year that each state's data covers is shown in parentheses, before the data source. Please note that these values may be outdated and may not represent all grade levels within a school. For additional information, please refer to the original sources below."),
            html.Ul([
                html.Li([html.A("Alabama (2023-2024, "),
                         html.A("Provided directly by ADPH)")]),
                html.Li([html.A("Arizona (2025-2026, "),
                         html.A("AZ DHS Immunization Coverage",
                                href="https://www.azdhs.gov/preparedness/epidemiology-disease-control/immunization/index.php#reports-immunization-coverage", target="_blank",
                                style={"color": "#1b96bf", "textDecoration": "none"}),
                         html.A(")")]),
                html.Li([html.A("California (2024-2025, "),
                         html.A("CDPH Immunization",
                                href="https://www.cdph.ca.gov/Programs/CID/DCDC/Pages/Immunization/School/tk-12-reports.aspx", target="_blank",
                                style={"color": "#1b96bf", "textDecoration": "none"}),
                         html.A("). Precautions for student de-identification are applied and based on school enrollment. For schools with:"),
                         html.Ul([
                             html.Li("20–49 enrollees: Values ≥95% reported as 95%; values ≤5% reported as 5%"),
                             html.Li("50–99 enrollees: Values ≥98% reported as 98%; values ≤2% reported as 2%"),
                             html.Li("100 or more enrollees: Values ≥99% reported as 99%; values ≤1% reported as 1%")
                            ], style={"margin-bottom": "0em"}),
                            ]),
                html.Li([html.A("Colorado (2025-2026, "),
                         html.A("CDPHE School and Child Care Immunization",
                                href="https://data-cdphe.opendata.arcgis.com/search?q=school%20and%20child%20care%20immunization%20data%20reporting", target="_blank",
                                style={"color": "#1b96bf", "textDecoration": "none"}),
                         html.A(")")]),
                html.Li([html.A("Connecticut (2025-2026, "),
                         html.A("CTDPH Immunization Rates by School",
                                href="https://data.ct.gov/Health-and-Human-Services/2025-2026-Kindergarten-Immunization-Rates-by-Schoo/iux5-vrzq/about_data", target="_blank",
                                style={"color": "#1b96bf", "textDecoration": "none"}),
                         html.A(")")]),
                html.Li([html.A("Idaho (2023-2024, "),
                         html.A("Provided directly by ID DHW)")]),
                html.Li([html.A("Indiana (2025-2026, "),
                         html.A("IDOH Immunization Division",
                                href="https://hub.mph.in.gov/dataset/immunization-division-s-school-supplemental-dashboard", target="_blank",
                                style={"color": "#1b96bf", "textDecoration": "none"}),
                         html.A(")")]),
                html.Li([html.A("Iowa (2023-2024, "),
                         html.A("Provided directly by Iowa HHS)")]),
                html.Li([html.A("Kansas (2024-2025, "),
                         html.A("KDHE Kindergarten Immunization",
                                href="https://www.kdhe.ks.gov/2016/Kindergarten-Immunization-Data", target="_blank",
                                style={"color": "#1b96bf", "textDecoration": "none"}),
                         html.A(")")]),
                html.Li([html.A("Kentucky (2024-2025, "),
                         html.A("KY EPHT School Immunizations",
                                href="https://healthtracking.ky.gov/Topics/immunizations/Pages/childhood-immunizations.aspx", target="_blank",
                                style={"color": "#1b96bf", "textDecoration": "none"}),
                         html.A(")")]),
                html.Li([html.A("Louisiana (2025-2026, "),
                         html.A("LDH School Immunization",
                                href="https://analytics.la.gov/t/LDH/views/SchoolImmunizationDashboard/Kindergarten?%3Aembed=y&%3AisGuestRedirectFromVizportal=y", target="_blank",
                                style={"color": "#1b96bf", "textDecoration": "none"}),
                         html.A(")")]),
                html.Li([html.A("Maine (2024-2025, "),
                         html.A("MeCDC Immunization",
                                href="https://www.maine.gov/dhhs/mecdc/data-reports/immunization", target="_blank",
                                style={"color": "#1b96bf", "textDecoration": "none"}),
                         html.A(")")]),
                html.Li([html.A("Maryland (2025-2026, "),
                         html.A("MDH Immunization Rates by School",
                                href="https://health.maryland.gov/phpa/OIDEOR/IMMUN/Pages/Kindergarten_Immunization_Rates_by_School.aspx", target="_blank",
                                style={"color": "#1b96bf", "textDecoration": "none"}),
                         html.A(")")]),
                html.Li([html.A("Massachusetts (2025-2026, "),
                         html.A("MA DPH School Immunization",
                                href="https://www.mass.gov/info-details/school-immunizations", target="_blank",
                                style={"color": "#1b96bf", "textDecoration": "none"}),
                         html.A(")")]),
                html.Li([html.A("Michigan (2023-2024, "),
                         html.A("Provided directly by MDHHS)")]),
                html.Li([html.A("Minnesota (2025-2026, "),
                         html.A("MDH School Immunization",
                                href="https://www.health.state.mn.us/people/immunize/stats/school/index.html", target="_blank",
                                style={"color": "#1b96bf", "textDecoration": "none"}),
                         html.A(")")]),
                html.Li([html.A("New Mexico (2023-2024, "),
                         html.A("Provided directly by NM Health)")]),
                html.Li([html.A("New York (2025-2026, "),
                         html.A("NY DOH School Immunization Survey",
                                href="https://health.data.ny.gov/Health/School-Immunization-Survey-Beginning-2019-20-Schoo/btkd-y8bp/about_data", target="_blank",
                                style={"color": "#1b96bf", "textDecoration": "none"}),
                         html.A(")")]),
                html.Li([html.A("North Carolina (2025-2026, "),
                         html.A("NCDHHS Kindergarten Immunization Data Dashboard",
                                href="https://www.dph.ncdhhs.gov/programs/epidemiology/immunization/data/kindergarten-dashboard", target="_blank",
                                style={"color": "#1b96bf", "textDecoration": "none"}),
                         html.A(")")]),
                html.Li([html.A("Oregon (2025-2026, "),
                         html.A("OHA School Immunization Coverage",
                                href="https://www.oregon.gov/oha/PH/PREVENTIONWELLNESS/VACCINESIMMUNIZATION/GETTINGIMMUNIZED/Pages/SchRateMap.aspx", target="_blank",
                                style={"color": "#1b96bf", "textDecoration": "none"}),
                         html.A(")")]),
                html.Li([html.A("Pennsylvania (2025-2026, "),
                         html.A("Pennsylvania DOH School Immunization Rates",
                                href="https://www.pa.gov/agencies/health/programs/immunizations/rates.html", target="_blank",
                                style={"color": "#1b96bf", "textDecoration": "none"}),
                         html.A(")")]),
                html.Li([html.A("Texas (2025-2026, "),
                         html.A("DSHS Annual Report of Immunization Status",
                                href="https://www.dshs.texas.gov/immunizations/data/school/coverage", target="_blank",
                                style={"color": "#1b96bf", "textDecoration": "none"}),
                         html.A(")")]),
                html.Li([html.A("Washington (2025-2026, "),
                         html.A("WA DOH School Immunization",
                                href="https://doh.wa.gov/data-and-statistical-reports/washington-tracking-network-wtn/school-immunization/dashboard", target="_blank",
                                style={"color": "#1b96bf", "textDecoration": "none"}),
                         html.A(")")]),
                html.Li([html.A("Wisconsin (2025-2026, "),
                         html.A("Wisconsin DHS School Immunization Rates",
                                href="https://www.dhs.wisconsin.gov/library/collection/p-01892", target="_blank",
                                style={"color": "#1b96bf", "textDecoration": "none"}),
                         html.A(")")]),
                # html.Li([html.A("New_state ("),
                #          html.A("Source_name",
                #                 href="https_link", target="_blank",
                #                 style={"color": "#1b96bf", "textDecoration": "none"}),
                #          html.A(")")]),
            ], style={"margin-bottom": "1em"}),
            html.Ul("", style={"margin-bottom": "1em"}),
            html.A("ADDITIONAL DETAILS: ", style={"fontWeight": "bold", "fontSize": "16px"}),
            html.A("epiENGAGE Measles Outbreak Simulator - Model Details",
                   href="/assets/epiENGAGE_Measles_Outbreak_Simulator–Model Details-2025.pdf", target="_blank",
                   style={"color": "#1b96bf", "textDecoration": "none"}),
            html.A(" (describes the original epiENGAGE simulator, a compartmental model; this dashboard "
                   "uses the agent-based model described above)."),
            html.Ul("", style={"margin-bottom": "1em"}),
            html.A("For questions, please contact ", style={"fontSize": "16px", "font-style": "italic"}),
            html.A("epiengage@austin.utexas.edu", href="mailto:epiengage@austin.utexas.edu", target="_blank",
                   style={"color": "#1b96bf", "textDecoration": "none", "font-style": "italic"}),
            html.A("."),
            html.Ul("", style={"margin-bottom": "1em"}),
            html.A(
                "This dashboard was developed with support from the CDC’s Center for Forecasting and Outbreak Analytics.",
                style={"fontSize": "16px", "font-style": "italic"}),
        ],
            style={
                "backgroundColor": "#f3f5f6",
                "color": "black",
                "padding": "16px",
                "textAlign": "left",
                "marginBottom": "10px",
                "fontSize": "16px"
            })

def bottom_credits():
    return dbc.Row([
            dbc.Col(html.Div([
                html.P("©2025 ", style={"display": "inline", "font-size": "11px", "color": "#ffffff"}),
                html.A("Texas Advanced Computing Center", href="https://www.tacc.utexas.edu/", target="_blank",
                       style={**BOTTOM_CREDITS_TEXT_STYLE}),
                html.Br(),
                html.A("The University of Texas at Austin, Office of the Vice President for Research",
                       href="https://research.utexas.edu", target="_blank",
                       style={**BOTTOM_CREDITS_TEXT_STYLE}),
            ], style={"textAlign": "center", "padding": "10px"}), width=12)
        ], style={"backgroundColor": "#292929", "marginTop": "auto"}, className="credits")
