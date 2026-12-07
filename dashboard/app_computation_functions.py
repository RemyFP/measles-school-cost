import measles_single_population as msp
import pandas as pd
import numpy as np
import plotly.express as px

from randomgen import PCG64

from app_styles import SPAGHETTI_PLOT_AXIS_CONFIG


def dashboard_exceedance_prob_str(exceedance_prob: int):
    """
    Returns string to populate the written text portion of the dashboard
    corresponding to probability of exceeding X new total infections,
    where X is the chosen outbreak threshold_value
    """

    if exceedance_prob < 0.01:
        exceedance_prob_str = "< 1%"
    # VERY IMPORTANT: HTML NEEDS AN ESCAPE BEFORE >
    # Otherwise literally the whole dashboard breaks, it's crazy
    elif exceedance_prob > 0.99:
        exceedance_prob_str = "\> 99%"
    else:
        exceedance_prob_str = '{:.0%}'.format(exceedance_prob)

    return exceedance_prob_str


def dashboard_percentiles_str(
        init_infected,
        lb_new,
        ub_new):
    """
    THIS INCLUDES INITIAL INFECTED!!!! :)
    """

    lb_total, ub_total = init_infected + lb_new, init_infected + ub_new

    all_cases_cond_percentiles_str = str(int(lb_total)) + ' - ' + str(int(ub_total))

    return all_cases_cond_percentiles_str


def dashboard_spaghetti(df_plot: pd.DataFrame,
                        spaghetti_color_map: dict):
    """
    Returns plotly.graph_objects.Figure
    """

    # Infuriating trying to get an empty lineplot NOT to display negative numbers
    #   -- still does this even with repeated attempts at overriding by adjusting
    #   "range"-related parameters :(
    # To fix... don't show ticks if plot is empty

    if df_plot.empty:
        is_nonempty_df = False
    else:
        is_nonempty_df = True

    fig = px.line(
        df_plot,
        x='day',
        y='result',
        color='simulation_idx',
        color_discrete_map=spaghetti_color_map)

    fig.update_traces(hovertemplate="Day %{x}<br>%{y:.1f} infected<extra></extra>")
    fig.update_traces(line=dict(width=2))  # Reduce line thickness

    fig.update_layout(showlegend=False,
                      plot_bgcolor='white',
                      margin=dict(l=0, r=0, t=0, b=0),
                      xaxis=dict(
                          title="Day",
                          **SPAGHETTI_PLOT_AXIS_CONFIG,
                          linecolor="grey",
                          showticklabels=is_nonempty_df),
                      yaxis=dict(
                          title="Number of infected students",
                          **SPAGHETTI_PLOT_AXIS_CONFIG,
                          linecolor="black",
                          showticklabels=is_nonempty_df
                      ))

    return fig


def dashboard_results_fig(df_spaghetti: pd.DataFrame,
                          index_sim_closest_median: int,
                          nb_curves_displayed: int,
                          curve_selection_seed: int):
    # df_spaghetti must have columns "day", "result", "simulation_idx"

    light_grey = 'rgb(220, 220, 220)'

    color_map = {
        x: light_grey
        for x in df_spaghetti['simulation_idx']
    }
    color_map[index_sim_closest_median] = 'rgb(0, 153, 204)'  # blue

    possible_idx = df_spaghetti['simulation_idx']
    possible_idx = possible_idx[possible_idx != index_sim_closest_median]

    sample_idx = np.random.Generator(PCG64(curve_selection_seed)).choice(possible_idx,
                                                                         nb_curves_displayed,
                                                                         replace=False)

    sim_plot_df = pd.concat([
        df_spaghetti.loc[df_spaghetti['simulation_idx'].isin(sample_idx)],
        df_spaghetti.loc[df_spaghetti['simulation_idx'] == index_sim_closest_median]
    ])

    return dashboard_spaghetti(sim_plot_df, color_map)


# Lauren wanted the default plot to have the same axes as the generated plot
#   from simulations
EMPTY_SPAGHETTI_PLOT_INFECTED_MA = dashboard_spaghetti(
    pd.DataFrame(columns=['day', 'result', 'simulation_idx']), {})


# Cost results
##############
import plotly.graph_objects as go
from dash import html
import dash_bootstrap_components as dbc

from cost_model import COST_CATEGORIES, COST_COMPONENTS, format_money

# Categorical slots in fixed order, one per cost component (validated:
# dataviz validate_palette.js, light mode; identity also given by the legend
# and the cost table).
COST_BAR_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17",
                   "#6a4ce2", "#ec4647"]
# Vaccination rates (current, counterfactual 1, 2) in the box plots: distinct
# categorical hues (first slots of the validated categorical order)
RATE_COLORS = ["#257de0", "#f47230", "#00b894"]


def _prob_str(p: float) -> str:
    # Plain-text version of dashboard_exceedance_prob_str (no markdown escape)
    if p < 0.01:
        return "< 1%"
    if p > 0.99:
        return "> 99%"
    return '{:.0%}'.format(p)


def _range_str(rng, fmt) -> str:
    return "—" if rng is None else f"{fmt(rng[0])} – {fmt(rng[1])}"


def cost_results_table(summaries: list[dict], scenario_labels: list[str],
                       threshold: int) -> html.Div:
    """
    summaries: output of cost_model.summarize_scenario, one per column, the
        first one being the base scenario.
    Rows in three sections (epidemic outcomes, days lost, monetary costs),
    each with one bold line. Expected values are followed by the 95% range
    over all simulations.
    """
    base = summaries[0]
    n0 = lambda x: f"{x:,.0f}"
    n1 = lambda x: f"{x:,.1f}"

    def mr(key, fmt_mean, fmt_range=None):
        """'mean (lb – ub)' for every scenario."""
        fr = fmt_range or fmt_mean
        return [f"{fmt_mean(s[f'mean_{key}'])} ({_range_str(s[f'range_{key}'], fr)})"
                for s in summaries]

    def any_positive(key):
        return any(s[f"mean_{key}"] > 0 for s in summaries)

    # (label, values, style): style in {"", "bold", "subtotal", "indent", "section"}
    rows = [("Epidemic outcomes (students of this school)", None, "section"),
            (f"Chance of exceeding {threshold} new infections",
             [_prob_str(s["prob_outbreak"]) for s in summaries], ""),
            ("Expected cases", mr("cases", n1, n0), "bold"),
            (f"Likely outbreak size if exceeds {threshold} new infections",
             [_range_str(s["cases_range_if_outbreak"], n0) for s in summaries], ""),
            ("Cases averted vs. base", ["—"] + [n1(base["mean_cases"] - s["mean_cases"])
                                                 for s in summaries[1:]], ""),
            ("Expected outpatient visits", mr("outpatient_visits", n1, n0), ""),
            ("Expected hospitalizations", mr("hospitalizations", n1), ""),
            ("Students quarantined", mr("students_quarantined", n0), "")]
    if any_positive("pep_doses"):
        rows.append(("Post-exposure MMR doses given", mr("pep_doses", n0), ""))

    rows += [("Days lost", None, "section"),
             ("Student school days: isolation of cases", mr("school_days_missed", n0), "indent"),
             ("Student school days: quarantine", mr("quarantine_school_days_missed", n0), "indent"),
             ("Total student school days missed", mr("total_school_days_missed", n0), "subtotal"),
             ("Caregiver work days: isolation of cases", mr("caregiver_work_days_lost", n0), "indent"),
             ("Caregiver work days: quarantine", mr("quarantine_caregiver_work_days_lost", n0), "indent"),
             ("Total caregiver work days lost", mr("total_caregiver_work_days_lost", n0), "subtotal"),
             ("All days lost (students + caregivers)", mr("all_days_lost", n0), "bold")]

    rows.append(("Monetary costs (expected per introduction)", None, "section"))
    for cat, (cat_name, comps) in COST_CATEGORIES.items():
        shown = [(k, name) for k, name in comps.items() if any_positive(k)]
        for key, name in shown:
            rows.append((name, mr(key, format_money), "indent"))
        rows.append((f"Subtotal: {cat_name.lower()}", mr(f"cost_{cat}", format_money), "subtotal"))
    rows += [
        ("Expected total cost", mr("cost_total", format_money), "bold"),
        (f"Total cost if exceeds {threshold} new infections",
         [_range_str(s["cost_total_range_if_outbreak"], format_money) for s in summaries], ""),
        ("Cost averted vs. base", ["—"] + [format_money(base["mean_cost_total"] - s["mean_cost_total"])
                                            for s in summaries[1:]], ""),
    ]

    def th(lbl):   # "line 1\nline 2" -> two lines; second line (quarantine) lighter
        first, _, second = lbl.partition("\n")
        return html.Th([first] + ([html.Br(), html.Span(second, style={"fontWeight": "400",
                                                                        "fontSize": "11pt"})]
                                  if second else []), style={"textAlign": "center"})

    row_styles = {"bold": {"fontWeight": "700"},
                  "subtotal": {"fontStyle": "italic", "borderTop": "1px solid #999"},
                  "indent": {}, "": {}}
    body = []
    for name, values, style in rows:
        if style == "section":
            body.append(html.Tr(html.Td(name, colSpan=len(summaries) + 1, style={
                "fontWeight": "600", "fontSize": "14pt", "backgroundColor": "#e8eef3",
                "paddingTop": "0.5em"})))
            continue
        name_cell = html.Td(name, style={"paddingLeft": "1.5em"} if style == "indent" else {})
        body.append(html.Tr([name_cell] + [html.Td(v, style={"textAlign": "center"}) for v in values],
                            style=row_styles[style]))

    header = html.Thead(html.Tr([html.Th("")] + [th(lbl) for lbl in scenario_labels]))
    table = dbc.Table([header, html.Tbody(body)], bordered=False, hover=True, size="sm",
                      className="cost-table",
                      style={"fontSize": "13pt", "fontFamily": "Sans-serif"})
    # Own scroll box (both directions) so the header row stays visible
    # (sticky, see .cost-table in styles.css) while scrolling the table.
    return html.Div(table, className="cost-table-scroll")


def _multicat_x(groups: list[str], rates: list[str]) -> list[list[str]]:
    return [groups, rates]


def cost_bar_fig(summaries: list[dict], groups: list[str], rates: list[str]) -> go.Figure:
    """Stacked bars: expected cost per introduction by component, for every
    scenario (x axis: scenario group, then vaccination rate)."""
    fig = go.Figure()
    rates = [f"{r}<br>vaccination" for r in rates]    # second tick line under the rate
    for (key, name), color in zip(COST_COMPONENTS.items(), COST_BAR_COLORS):
        values = [s[f"mean_{key}"] for s in summaries]
        if any(v > 0 for v in values):
            fig.add_trace(go.Bar(
                name=name, x=_multicat_x(groups, rates), y=values, marker_color=color,
                marker_line=dict(color="white", width=1),
                hovertemplate="%{x}<br>" + name + ": $%{y:,.0f}<extra></extra>"))
    fig.update_layout(barmode="stack", legend=dict(traceorder="normal"))
    fig = _style_scenario_fig(fig, "Expected cost per introduction ($)", money=True,
                              groups=groups)
    return fig.update_xaxes(tickfont=dict(size=11))   # two-line rate labels: keep them apart


def scenario_box_fig(values: list, groups: list[str], rates: list[str], rate_index: list[int],
                     y_title: str, money: bool = False) -> go.Figure:
    """One box per scenario (all simulations), colored by vaccination rate
    (current, counterfactual 1, 2)."""
    fig = go.Figure()
    for k in sorted(set(rate_index)):
        idx = [i for i, r in enumerate(rate_index) if r == k]
        xg, xr, y = [], [], []
        for i in idx:
            v = np.asarray(values[i], dtype=float)
            xg += [groups[i]] * len(v)
            xr += [rates[i]] * len(v)
            y += v.tolist()
        rate = rates[idx[0]]
        name = f"{'Current' if k == 0 else 'Counterfactual'} vaccination rate: {rate}"
        fig.add_trace(go.Box(
            name=name, x=[xg, xr], y=y, marker_color=RATE_COLORS[k % len(RATE_COLORS)],
            boxpoints="outliers", marker=dict(size=4, opacity=0.5), line=dict(width=1.5),
            boxmean=True,
            hovertemplate="%{x}<br>%{y:" + ("$,.0f" if money else ",.1f") + "}<extra></extra>"))
    fig.update_layout(boxmode="overlay")
    return _style_scenario_fig(fig, y_title, money=money, groups=groups)


def _group_bands(groups: list[str]) -> list[dict]:
    """Light background band behind every other scenario group, in place of
    plotly's divider ticks (x positions of a multicategory axis are 0, 1, ...
    in scenario order, which follows the group order)."""
    bounds, start = [], 0
    for i in range(1, len(groups) + 1):
        if i == len(groups) or groups[i] != groups[start]:
            bounds.append((start, i))
            start = i
    return [dict(type="rect", xref="x", yref="paper", x0=a - 0.5, x1=b - 0.5, y0=0, y1=1,
                 fillcolor="#eef2f6", line_width=0, layer="below")
            for k, (a, b) in enumerate(bounds) if k % 2 == 1]


def _style_scenario_fig(fig: go.Figure, y_title: str, money: bool = False,
                        groups: list[str] | None = None) -> go.Figure:
    fig.update_layout(plot_bgcolor="white", height=440,
                      margin=dict(l=0, r=0, t=10, b=0),
                      legend=dict(orientation="h", y=-0.28, font=dict(size=13)),
                      yaxis=dict(title=y_title, tickprefix="$" if money else "",
                                 tickformat=",.0f", gridcolor="rgb(235,235,235)",
                                 rangemode="tozero",
                                 title_font=dict(size=15), tickfont=dict(size=13)),
                      xaxis=dict(tickfont=dict(size=12), showdividers=False),
                      shapes=_group_bands(groups) if groups else [])
    return fig


EMPTY_COST_BAR_FIG = _style_scenario_fig(go.Figure(), "Expected cost per introduction ($)", True)
EMPTY_BOX_FIG = _style_scenario_fig(go.Figure(), "")
