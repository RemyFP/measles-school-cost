import csv
import io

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
        exceedance_prob_str = r"\> 99%"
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
                          title="Days since measles entered the school",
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

    # nb_curves_displayed curves in total, with the highlighted one. Sample
    # among simulations (not among rows of the long dataframe, which picked
    # the same simulation several times and drew fewer curves).
    possible_idx = df_spaghetti['simulation_idx'].unique()
    possible_idx = possible_idx[possible_idx != index_sim_closest_median]
    n_others = min(nb_curves_displayed - 1, len(possible_idx))
    sample_idx = np.random.Generator(PCG64(curve_selection_seed)).choice(possible_idx, n_others,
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


def scenario_curves_fig(sc: dict, n_curves: int = 20) -> "go.Figure":
    """Outbreak curves of one simulated scenario (model_engines), with the
    simulation closest to the median outbreak size highlighted."""
    curves = np.asarray(sc["curves"], dtype=float)
    if not sc["curves_are_ma7"]:
        curves = msp.calculate_np_moving_average(curves, 7)
    df = msp.transform_matrix_to_long_df(
        curves.T, colnames=list(range(len(curves))), id_col="day", var_name="simulation_idx",
        id_values=np.arange(1, curves.shape[1] + 1), value_name="result")
    total = np.asarray(sc["new_unvax"]) + np.asarray(sc["new_vax"])
    ix_median = int(np.argmin(np.abs(np.asarray(sc["curve_new_total"]) - np.median(total))))
    return dashboard_results_fig(df_spaghetti=df, index_sim_closest_median=ix_median,
                                 nb_curves_displayed=n_curves, curve_selection_seed=12345)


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
# Vaccination rates (current, then up to 5 comparison rates) in the box plots:
# first slots of the same categorical order
RATE_COLORS = COST_BAR_COLORS[:6]


def _prob_str(p: float) -> str:
    # Plain-text version of dashboard_exceedance_prob_str (no markdown escape)
    if p < 0.01:
        return "< 1%"
    if p > 0.99:
        return "> 99%"
    return '{:.0%}'.format(p)


def _range_str(rng, fmt) -> str:
    return "—" if rng is None else f"{fmt(rng[0])} – {fmt(rng[1])}"


def cost_table_rows(summaries: list[dict], threshold: int) -> list[tuple]:
    """Rows of the comparison table: (label, style, texts, raw, money).
    style in {"", "bold", "subtotal", "indent", "section"} (section: heading,
    no values). texts: one displayed value per scenario. raw: one (average,
    low, high) per scenario, unrounded (None where it does not apply), for the
    CSV download."""
    base = summaries[0]
    n0 = lambda x: f"{x:,.0f}"
    n1 = lambda x: f"{x:,.1f}"
    none3 = (None, None, None)

    def mr(label, key, fmt_mean, fmt_range=None, style="", money=False):
        """'mean (lb – ub)' for every scenario."""
        fr = fmt_range or fmt_mean
        return (label, style,
                [f"{fmt_mean(s[f'mean_{key}'])} ({_range_str(s[f'range_{key}'], fr)})" for s in summaries],
                [(s[f"mean_{key}"], *(s[f"range_{key}"] or (None, None))) for s in summaries], money)

    def range_only(label, key, fmt, money=False):
        return (label, "", [_range_str(s[key], fmt) for s in summaries],
                [(None, *s[key]) if s[key] is not None else none3 for s in summaries], money)

    def avoided(label, key, fmt, money=False):
        diffs = [base[key] - s[key] for s in summaries[1:]]
        return (label, "", ["—"] + [fmt(d) for d in diffs], [none3] + [(d, None, None) for d in diffs], money)

    def any_positive(key):
        return any(s[f"mean_{key}"] > 0 for s in summaries)

    def section(label):
        return (label, "section", None, None, False)

    rows = [section("Health outcomes (students of this school)"),
            (f"Chance of {threshold} or more new cases", "",
             [_prob_str(s["prob_outbreak"]) for s in summaries],
             [(s["prob_outbreak"], None, None) for s in summaries], False),
            mr("Average cases", "cases", n1, n0, style="bold"),
            range_only(f"Likely outbreak size, if {threshold} or more new cases", "cases_range_if_outbreak", n0),
            avoided("Cases avoided, compared with your school now", "mean_cases", n1),
            mr("Average doctor visits", "outpatient_visits", n1, n0),
            mr("Average hospitalizations", "hospitalizations", n1),
            mr("Students quarantined", "students_quarantined", n0)]
    if any_positive("pep_doses"):
        rows.append(mr("MMR doses given after exposure", "pep_doses", n0))

    rows += [section("Days missed"),
             mr("School days: sick students", "school_days_missed", n0, style="indent"),
             mr("School days: quarantine", "quarantine_school_days_missed", n0, style="indent"),
             mr("Total school days missed by students", "total_school_days_missed", n0, style="subtotal"),
             mr("Caregiver workdays: sick students", "caregiver_work_days_lost", n0, style="indent"),
             mr("Caregiver workdays: quarantine", "quarantine_caregiver_work_days_lost", n0, style="indent"),
             mr("Total workdays missed by caregivers", "total_caregiver_work_days_lost", n0, style="subtotal"),
             mr("All days missed (students and caregivers)", "all_days_lost", n0, style="bold")]

    rows.append(section("Average costs"))
    for cat, (cat_name, comps) in COST_CATEGORIES.items():
        for key, name in comps.items():
            if any_positive(key):
                rows.append(mr(name, key, format_money, style="indent", money=True))
        rows.append(mr(f"Subtotal: {cat_name.lower()}", f"cost_{cat}", format_money, style="subtotal",
                       money=True))
    rows += [
        mr("Average total cost", "cost_total", format_money, style="bold", money=True),
        range_only(f"Total cost, if {threshold} or more new cases", "cost_total_range_if_outbreak",
                   format_money, money=True),
        avoided("Cost avoided, compared with your school now", "mean_cost_total", format_money, money=True),
    ]
    return rows


CSV_NOTE = ("Ranges: 95% of all simulations, including those in which measles does not spread. Rows that "
            "mention new cases: among the simulations that reach that number. Chance: from 0 to 1.")


def cost_results_csv(rows: list[tuple], scenario_labels: list[str]) -> str:
    """The comparison table as CSV: for each scenario, its average and the
    low and high ends of its range, unrounded (whole dollars for costs)."""
    def number(x, money):
        if x is None:
            return ""
        return f"{x:.0f}" if money else f"{x:.4g}" if abs(x) < 1 else f"{x:.2f}".rstrip("0").rstrip(".")

    out = io.StringIO()
    w = csv.writer(out, lineterminator="\n")
    names = [lbl.replace("\n", ", ") for lbl in scenario_labels]
    w.writerow(["Outcome"] + [f"{n}: {part}" for n in names for part in ("average", "low", "high")])
    for label, style, _, raw, money in rows:
        if style == "section":
            w.writerow([label])
        else:
            w.writerow([label + (" ($)" if money else "")] +
                       [number(x, money) for cell in raw for x in cell])
    w.writerow([])
    w.writerow([CSV_NOTE])
    return out.getvalue()


def cost_results_table(summaries: list[dict], scenario_labels: list[str],
                       threshold: int) -> html.Div:
    """
    summaries: output of cost_model.summarize_scenario, one per column, the
        first one being the school's current situation.
    Rows in three sections (health outcomes, days lost, monetary costs),
    each with one bold line. Averages are followed by the 95% range
    over all simulations. The CSV of the table goes with it (data-csv, read
    by ui.download_csv).
    """
    rows = cost_table_rows(summaries, threshold)

    def th(lbl):   # "line 1\nline 2" -> two lines; second line (quarantine) lighter
        first, _, second = lbl.partition("\n")
        return html.Th([first] + ([html.Br(), html.Span(second, style={"fontWeight": "400",
                                                                        "fontSize": "11pt"})]
                                  if second else []), style={"textAlign": "center"})

    row_styles = {"bold": {"fontWeight": "700"},
                  "subtotal": {"fontStyle": "italic", "borderTop": "1px solid #999"},
                  "indent": {}, "": {}}
    body = []
    for name, style, values, _, _ in rows:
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
    return html.Div(table, className="cost-table-scroll",
                    **{"data-csv": cost_results_csv(rows, scenario_labels)})


def _multicat_x(groups: list[str], rates: list[str]) -> list[list[str]]:
    return [groups, rates]


def cost_bar_fig(summaries: list[dict], groups: list[str], rates: list[str]) -> go.Figure:
    """Stacked bars: average cost by component, for every
    scenario (x axis: scenario group, then vaccination rate)."""
    fig = go.Figure()
    for (key, name), color in zip(COST_COMPONENTS.items(), COST_BAR_COLORS):
        values = [s[f"mean_{key}"] for s in summaries]
        if any(v > 0 for v in values):
            fig.add_trace(go.Bar(
                name=name, x=_multicat_x(groups, rates), y=values, marker_color=color,
                marker_line=dict(color="white", width=1),
                hovertemplate="%{x}<br>" + name + ": $%{y:,.0f}<extra></extra>"))
    fig.update_layout(barmode="stack", legend=dict(traceorder="normal"))
    return _style_scenario_fig(fig, "Average cost ($)", money=True, groups=groups)


def scenario_box_fig(values: list, groups: list[str], rates: list[str], rate_index: list[int],
                     y_title: str, money: bool = False) -> go.Figure:
    """One box per scenario (all simulations), colored by vaccination rate
    (current, then comparison rates)."""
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
        name = f"{'Current' if k == 0 else 'Comparison'} vaccination rate: {rate}"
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


X_AXIS_TITLE = "Percentages: vaccination rate. Below them: outbreak response"


def _style_scenario_fig(fig: go.Figure, y_title: str, money: bool = False,
                        groups: list[str] | None = None) -> go.Figure:
    fig.update_layout(plot_bgcolor="white", height=470,
                      margin=dict(l=0, r=40, t=10, b=0),
                      # legend above the plot: the slanted response names below can be long
                      legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0, font=dict(size=13)),
                      yaxis=dict(title=y_title, tickprefix="$" if money else "",
                                 tickformat=",.0f", gridcolor="rgb(235,235,235)",
                                 rangemode="tozero",
                                 title_font=dict(size=15), tickfont=dict(size=13)),
                      xaxis=dict(tickfont=dict(size=12), showdividers=False,
                                 title=dict(text=X_AXIS_TITLE if groups else "", font=dict(size=14),
                                            standoff=8)),
                      shapes=_group_bands(groups) if groups else [])
    return fig


EMPTY_COST_BAR_FIG = _style_scenario_fig(go.Figure(), "Average cost ($)", True)
EMPTY_BOX_FIG = _style_scenario_fig(go.Figure(), "")
