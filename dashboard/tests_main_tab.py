"""Main tab (app_main_tab), school lookup and shareable link (app_share)."""
import copy
from unittest import mock

import dash
import numpy as np
import pytest

import app
import app_engines
import app_main_tab as mt
import app_share
import app_text
import measles_single_population as msp
import model_engines
from cost_model import COST_DEFAULTS, suggested_comparison_rates
from model_engines import ABM_SETTINGS_DEFAULT, SCENARIO_GROUPS_ABM, run_server_engine
from tests_callbacks import _run_callback

RATES = [85.0, 90.0, 95.0]


def _request(engine="abm_numba", **settings):
    params = {**copy.deepcopy(msp.DEFAULT_MSP_PARAMS), "vax_prop": [0.85]}
    return {"engine": engine, "valid": True, "params": params, "vax_rates_pct": RATES, "n_reps": 200,
            "abm_settings": {**ABM_SETTINGS_DEFAULT, **settings}, "n_curves": 20, "seed": 5, "rerun": 0,
            "request_id": 1, "is_browser": False}


def _results(req):
    return app_engines.run_server_simulations(req)


@pytest.fixture(scope="module")
def req():
    return _request()


@pytest.fixture(scope="module")
def res(req):
    return _results(req)


@pytest.fixture(scope="module")
def summary(res):
    return mt.build_summary(res, dict(COST_DEFAULTS))


def _g2(summary, req, rate, outcome="cost_total", strategy="none", school_rate=85):
    out = mt.update_strategies_graph(summary, outcome, rate, strategy, req, school_rate)
    n = len(SCENARIO_GROUPS_ABM)
    return {"tag": out[0], "message": out[2], "values": out[3 + 3 * n:3 + 4 * n], "cases": out[3 + 4 * n:]}


def test_summary_matches_details_table(res, summary):
    """Same averages as the details tab, for every scenario."""
    from cost_model import compute_outbreak_costs
    for s in res["scenarios"]:
        costs = compute_outbreak_costs(s["new_unvax"], s["new_vax"], 1, quarantine=mt.sim_info(s))
        item = mt.find_item(summary, s["group"], s["vax_rate_pct"])
        for key in app_text.OUTCOMES:
            assert item["mean"][key] == pytest.approx(np.mean(costs[key]))


def test_headline_follows_response(summary):
    none = mt.update_headline_and_table(summary, "none")
    school = mt.update_headline_and_table(summary, "school")
    assert none[0] == "10 or more new cases" and none[1] != school[1]
    invalid = mt.update_headline_and_table({"valid": False}, "none")
    assert invalid[1] == "—"


def test_second_graph_uses_grid_or_simulates(summary, req, monkeypatch):
    calls = []
    real = model_engines._run_scenario
    monkeypatch.setattr(model_engines, "_run_scenario",
                        lambda *a, **k: calls.append(a[2]) or real(*a, **k))
    assert _g2(summary, req, 90)["tag"] and not calls            # already simulated
    out = _g2(summary, req, 71.5)
    assert calls == [71.5] * 5 and "71.5%" in out["tag"]
    assert "—" not in out["values"]
    _g2(summary, req, 71.5, outcome="cases")                     # menu change: from the cache
    assert len(calls) == 5
    assert _g2(summary, req, 85)["tag"] == ""


def test_second_graph_without_valid_rate_or_responses(summary, req):
    out = _g2(summary, req, None)
    assert out["message"] and set(out["values"]) == {"—"}        # never shown as zero
    seir = _request("seir_numba")
    out = _g2(mt.build_summary(_results(seir), {}), seir, 85)
    assert "cannot be compared" in out["message"]


def test_combined_graph_groups_rates_by_response(summary):
    """Option 2: one group per response, one row per shown rate with a bar for
    each outcome, from the grid (no simulation); the school's row highlighted."""
    rows = {"shown": [True, True, False, False, False], "edited": [False] * 5}
    out = mt.combined_graph(summary, ["cases", "cost_total"], "grade", rows, [90, 95, None, None, None], {})
    assert out[("o2_message", "children")] == "" and out[("o2_head_a", "children")] == "Cases"
    assert [out[(f"o2_row_{g}_0", "className")] for g in SCENARIO_GROUPS_ABM].count("nested-row highlighted") == 1
    assert out[("o2_row_grade_0", "className")] == "nested-row highlighted"
    assert out[("o2_row_school_2", "style")] == {} and out[("o2_row_school_3", "style")] == {"display": "none"}
    assert out[("o2_label_school_2", "children")] == "95%"
    item = mt.find_item(summary, "grade", 85)
    assert out[("o2_value_a_grade_0", "children")] == app_text.bar_value(item["mean"]["cases"])
    assert out[("o2_value_b_grade_0", "children")] == app_text.bar_value(item["mean"]["cost_total"], True)
    # a rate not simulated yet waits for the grid instead of showing zero
    out = mt.combined_graph(summary, ["cases", "cost_total"], "none", rows, [90, 71.5, None, None, None], {})
    assert out[("o2_value_a_class_2", "children")] == "Updating"
    # an invalid rate: message next to its box, row hidden in the other groups
    out = mt.combined_graph(summary, ["cases", "cost_total"], "none", rows, [90, 90, None, None, None], {})
    assert "already shown" in str(out[("o2_value_a_none_2", "children")])
    assert out[("o2_row_class_2", "style")] == {"display": "none"}
    assert len(mt.update_combined_graph(summary, "cases", "cost_total", "none", rows, None,
                                        90, 95, None, None, None)) == len(mt.O2_OUTPUTS)


def test_option2_rates_are_graph1_rates(summary, req):
    """A rate entered, added or removed in Option 2 changes Option 1's too,
    and its scenarios (every response) are simulated before the grid."""
    n = len(mt.RATE_SLOTS)
    rows = {"shown": [True, True, False, False, False], "edited": [False] * 5}

    def manage(trigger, o2_values, values=(90, 95, None, None, None)):
        args = [0] * n + list(values) + [0] + [0] * n + list(o2_values) + \
            [rows, list(values), list(values), req, summary, "none"]
        with mock.patch.object(dash, "ctx", mock.Mock(triggered_id=trigger)):
            out = mt.manage_comparison_rates(85, 0, *args)
        return out[:n], out[n:2 * n], out[2 * n], out[2 * n + 3]

    g1, o2, new_rows, quick = manage("o2_rate_2", [90, 72.5, None, None, None])
    assert g1[1] == 72.5 and o2[1] is dash.no_update and new_rows["edited"][1]
    assert sorted(quick["items"]) == sorted(mt.summary_key(g, 72.5) for g in SCENARIO_GROUPS_ABM)
    g1, o2, new_rows, _ = manage("o2_add", [90, 95, None, None, None])
    assert g1[2] == o2[2] == 97.5 and new_rows["shown"][2]
    g1, o2, new_rows, _ = manage("o2_remove_1", [90, 95, None, None, None])
    assert g1[0] is None and o2[0] is None and not new_rows["shown"][0]
    g1, o2, _, _ = manage("counterfactual_vax_rate_1", [90, 95, None, None, None], (91, 95, None, None, None))
    assert g1[0] is dash.no_update and o2[0] == 91              # Option 1 -> Option 2


def test_curves_graph_has_its_own_rate_and_response(summary, req):
    same = mt.update_curves_graph(summary, 85, "none", req, 85, "none")
    other = mt.update_curves_graph(summary, 70, "pep", req, 85, "none")
    assert same[1] == "" and "70% vaccinated, vaccination after exposure" in other[1]
    assert len(same[0].data) == len(other[0].data) == 20        # 20 different simulations
    assert mt.update_curves_graph(summary, 120, "none", req, 85, "none")[3]


def test_other_rates_of_the_school_reuse_the_cache(req):
    """Same scenarios when only the school's rate or the threshold changes."""
    p = {**req["params"], "vax_prop": [0.90], "threshold_values": [5]}
    again = run_server_engine(req["engine"], p, [90.0, 85.0], req["abm_settings"], 200, 20, 5)
    assert all(again["timing"]["reused"])


ROWS = {"shown": [True, True, False, False, False], "edited": [False] * 5}
VALUES = [90.0, 95.0, None, None, None]


def test_comparison_rates_follow_school_until_edited():
    v, rows = mt.next_rates("vax_rate_selector", 70, VALUES, ROWS)
    assert v[:2] == [80.0, 90.0]
    v, rows = mt.next_rates("counterfactual_vax_rate_1", 70, [77, 90.0, None, None, None], rows)
    v, rows = mt.next_rates("vax_rate_selector", 85, v, rows)
    assert v[:2] == [77, 95.0]


def test_add_and_remove_comparison_rates():
    v, rows = VALUES, ROWS
    for _ in range(4):                                            # the 4th click has no slot left
        v, rows = mt.next_rates("g1_add", 85, v, rows)
    assert all(rows["shown"]) and len({85, *v}) == 6
    v, rows = mt.next_rates("g1_remove_1", 85, v, rows)
    assert v[0] is None and not rows["shown"][0]
    v, rows = mt.next_rates("vax_rate_selector", 60, v, rows)     # stays removed
    assert v[0] is None


def test_added_rate_is_halfway_to_100():
    assert mt.added_rate(85, [90.0, 95.0]) == 97.5
    assert mt.added_rate(85, [90.0, 97.5]) == 98.8
    assert mt.added_rate(85, [100.0, 90.0]) == 95.0        # 100% shown: from the second highest
    assert mt.added_rate(100, []) == 95.0                   # nothing below 100%: a fixed suggestion
    assert mt.added_rate(85, [None, 120]) == 92.5           # invalid boxes are ignored


def test_invalid_comparison_rates():
    states = mt.rate_row_states(85, [85, None, 120, 91, 91.0], [True] * 5)
    assert [r for r, _ in states] == [None, None, None, 91, None]
    assert "already shown" in states[0][1] and "0 to 100" in states[1][1]


@pytest.mark.parametrize("current, expected", [(85, [90, 95]), (70, [80, 90]), (100, [95, 90])])
def test_suggested_comparison_rates(current, expected):
    assert suggested_comparison_rates(current) == expected


def test_rates_round_like_javascript():
    assert app_text.round_rate(92.25) == 92.3 and app_text.round_rate(92.31) == 92.3


# School lookup

def test_lookup_waits_for_the_user():
    counties, county = app.update_county_selector("Texas")
    assert "Hill" in counties and county is None
    schools, school = app.update_school_selector("Texas", "Hill")
    assert "Abbott ISD (Kindergarten)" in schools and school is None
    assert app.update_school_selector("Texas", None) == ([], None)
    assert app.get_school_vax_rate("Texas", "Hill", None) == [dash.no_update]
    assert app.get_school_vax_rate("Texas", "Hill", "Abbott ISD (Kindergarten)") == [92.31]


def test_every_school_option_has_a_rate():
    for state in ("New Mexico", "Kansas", "New York"):
        for county in app.county_options(state)[:8]:
            for school in app.school_options(state, county):
                assert 0 <= app.reported_vax_rate(state, county, school) <= 100


def test_fully_vaccinated_school_message():
    ok, text = app.check_inputs_validity({"I0": [1], "vax_prop": [1.0], "population": [500]})
    assert not ok and "Every student is vaccinated" in text


# Settings and shareable link

def test_custom_settings_notice():
    defaults = app.default_settings(None, "average")
    assert app.show_custom_settings(None, "average", *defaults)[0] == {"display": "none"}
    # values filled in from the state and school type are not "custom"
    texas = app.default_settings("Texas", "middle")
    assert app.show_custom_settings("Texas", "middle", *texas)[0] == {"display": "none"}
    texas[app.CUSTOM_IDS.index("cost_hospitalization_cost")] = 1
    assert "cost" in app.show_custom_settings("Texas", "middle", *texas)[1]


def _page(search):
    page = app.create_page(search)
    return {i: c for i, c in app_share.components_by_id(page).items()}


def test_link_defaults_match_settings():
    """The page without a link has the defaults used by the reset button."""
    page = _page("")
    for component_id, default in zip(app.CUSTOM_IDS, app.default_settings(None, "average")):
        assert page[component_id].value == default, component_id


def test_link_restores_inputs():
    page = _page("?state=Texas&county=Hill&school=Abbott+ISD+(Kindergarten)&school_type=elementary"
                 "&students=300&vaccinated=88&response=grade&g2_rate=75&compare=92,80,60"
                 "&graphs=2&o2_outcome_b=cases"
                 "&hospitalization_cost=50000&pep_skip_quarantine=0")
    get = lambda i: page[i].value  # noqa: E731
    assert (get("state_selector"), get("county_selector"), get("school_selector")) == \
        ("Texas", "Hill", "Abbott ISD (Kindergarten)")
    assert (get("school_size_selector"), get("vax_rate_selector"), get("g2_rate")) == (300, 88, 75)
    assert get("top_vax_rate") == 88                    # the box above the results shows the same rate
    assert (get("graph_option"), get("o2_outcome_b")) == ("2", "cases")
    # graphs follow the school, and automatic costs its state and type, unless in the link
    assert (get("ts_rate"), get("ts_strategy"), get("g1_strategy")) == (88, "grade", "grade")
    assert get("cost_school_day_value") == 71.64 and get("cost_caregiver_work_loss_prob") == 1.0
    assert get("cost_hospitalization_cost") == 50000 and get("pep_skip_quarantine") == []
    assert [get(i) for i in app_share.RATE_IDS] == [92, 80, 60, None, None]
    assert [get(i) for i in mt.O2_RATE_IDS] == [92, 80, 60, None, None]      # Option 2's boxes
    assert page["rate_rows"].data["shown"] == [True, True, True, False, False]
    assert page["grid_rates"].data == [92, 80, 60, None, None]  # simulated as soon as the page opens
    assert page["lookup_accordion"].active_item == "lookup"     # the chosen school is visible
    default = _page("")
    assert default["vax_rate_selector"].value == 85             # the template is unchanged
    assert default["lookup_accordion"].active_item is None
    assert default["grid_rates"].data == [default[i].value for i in app_share.RATE_IDS]


def test_link_ignores_invalid_values():
    page = _page("?state=Nowhere&county=Hill&vaccinated=abc&students=-5&response=zzz&r0=99"
                 "&infected=nan&compare=70,x,200&unknown=1")
    assert page["state_selector"].value is None and page["vax_rate_selector"].value == 85
    assert page["school_size_selector"].value == 500 and page["strategy_selector"].value == "none"
    assert page["R0_selector"].value == 15 and page["I0_selector"].value == 1
    assert [page[i].value for i in app_share.RATE_IDS] == [70, None, None, None, None]


def test_changing_response_keeps_hidden_columns(res):
    costs = [None] * len(mt.COST_INPUT_IDS)
    first = _run_callback(app.update_cost_results, res, None, None, "cases", "none", *costs, None)
    options, shown = first[5], first[6]
    second = _run_callback(app.update_cost_results, res, shown[1:], [], "cases", "none", *costs, options,
                           triggered="strategy_selector.value")
    assert shown[0] not in second[6]


# Page sent with its results (app_prerender)
############################################

import json  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
from pathlib import Path  # noqa: E402

import app_prerender  # noqa: E402

BUILD_REQUEST_IDS = ["rerun_button", "dashboard_params", "inputs_are_valid", "engine_selector", "abm_structure",
                     "abm_periods", "abm_isolation", "abm_quarantine", "quarantine_length", "pep_scope",
                     "pep_uptake", "pep_effectiveness", "pep_skip_quarantine", "n_reps_selector", "grid_rates"]


def _js_request(comps) -> dict:
    """engines.build_request (assets/engine_callbacks.js), run with node on
    the values of a page."""
    def value(i):
        c = comps[i]
        return c.n_clicks if i == "rerun_button" else c.data if hasattr(c, "data") else c.value
    args = [value(i) for i in BUILD_REQUEST_IDS] + [comps["engine_config"].data]
    script = Path(__file__).with_name("assets") / "engine_callbacks.js"
    code = ("global.window = {}; require(process.argv[1]); const args = JSON.parse(process.argv[2]);"
            "console.log(JSON.stringify(window.dash_clientside.engines.build_request(...args)));")
    out = subprocess.run(["node", "-e", code, str(script), json.dumps(args, default=list)],
                         capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
@pytest.mark.parametrize("search", ["", "?students=320&vaccinated=91.27&compare=95,70&quarantine_days=14"
                                        "&pep_uptake=35&r0=13.5&response=class",
                                    "?students=100&vaccinated=90&compare=100,95"])
def test_python_request_is_the_browser_request(search):
    page = app.apply_values(app.PAGE, app.parse_link(search, app.county_options, app.school_options))
    comps = app_share.components_by_id(page)
    if search:
        comps["grid_rates"].data = [95, 70, None, None, None]
    for func in app.INPUT_CALLBACKS:
        app_prerender.run_callback(comps, func)
    assert app_prerender.page_request(comps) == _js_request(comps)


def test_default_page_has_its_results():
    comps = _page("")
    assert comps["prob_outbreak"].children not in (None, "—")
    assert comps["main_results"].className == "main-results"         # not "Updating"
    assert comps["scenario_summary"].data["request_id"] == app_prerender.FIRST_REQUEST_ID
    assert comps["sim_results"].data is None                           # large: not in the page
    assert comps["spaghetti_plot"].figure.data


def test_link_pages_after_the_server_started():
    """Dash moves its callbacks to the app once the server starts: links
    still get their results (when cached) or the usual empty page."""
    client = app.app.server.test_client()
    client.get("/")

    def page(search):
        r = client.post("/_dash-update-component", json={
            "output": "page.children", "outputs": {"id": "page", "property": "children"},
            "inputs": [{"id": "url", "property": "search", "value": search}], "changedPropIds": ["url.search"]})
        assert r.status_code == 200
        return r.get_json()["response"]["page"]["children"]

    cached = json.dumps(page("?response=grade"))      # same simulations as the default page
    assert '"main-results"' in cached and '"86%"' not in cached
    assert '"main-results"' not in json.dumps(page("?students=321"))


def test_saved_scenarios_need_the_same_model(tmp_path, monkeypatch):
    path = tmp_path / "saved.pkl"
    args = ("abm_numba", {**msp.DEFAULT_MSP_PARAMS, "population": [80]}, [80.0], {}, 5, 0, 3)
    model_engines.run_server_engine(*args)
    model_engines.save_scenarios(path, *args)
    with model_engines._cache_lock:
        model_engines._cache.clear()
    assert not model_engines.is_cached(*args)
    assert model_engines.load_scenarios(path) == 5 and model_engines.is_cached(*args)
    with model_engines._cache_lock:
        model_engines._cache.clear()
    monkeypatch.setattr(model_engines, "model_fingerprint", lambda: "other model code")
    assert model_engines.load_scenarios(path) == 0 and not model_engines.is_cached(*args)
    assert model_engines.load_scenarios(tmp_path / "missing.pkl") == 0


def test_calculation_link_opens_the_details_tab():
    """"See how this was calculated" opens ?...&tab=details#calculation in a new tab."""
    assert app_share.link_tab("?students=300&tab=details") == "details"
    assert app_share.link_tab("?tab=other") == app_share.link_tab("") == "main"
    comps = _page("?students=300&tab=details")
    assert (comps["main_tab"].className, comps["details_tab"].className) == ("d-none", "")
    assert comps["school_size_selector"].value == 300
    link = comps["see_calculation"]
    assert link.target == "_blank" and link.href.endswith("tab=details#calculation")
    assert _page("")["details_tab"].className == "d-none"


def test_rates_that_leave_no_unvaccinated_student_are_rejected():
    from app_text import vaccinated_count, rate_too_high
    assert vaccinated_count(100, 29) == 29 and vaccinated_count(10, 90) == 9
    assert vaccinated_count(500, 99.9) == 499
    assert rate_too_high(100, 500, 1) and not rate_too_high(99.8, 500, 1)
    assert rate_too_high(98, 100, 3) and not rate_too_high(97, 100, 3)
    states = mt.rate_row_states(85, [100, 95], [True, True], 500, 1)
    assert states[0][0] is None and states[0][1].startswith("Too high")
    assert states[1] == (95, "")


def test_details_tab_rebuilds_only_what_changed():
    from tests_callbacks import _run_callback, _sim_results
    res = _sim_results("abm_numba")
    costs = [None] * len(app.COST_INPUT_IDS)
    no = dash.no_update
    # not opened yet: nothing is computed
    with pytest.raises(dash.exceptions.PreventUpdate):
        _run_callback(app.update_details_results, None, None, None, "cases", res, "none", *costs, None,
                      triggered="cost_cols_shown.value")
    first = _run_callback(app.update_details_results, {"n": 1, "reset": True}, None, None, "cases", res,
                          "none", *costs, None, triggered="details_trigger.data")
    assert all(x is not no for x in first)
    shown, options = first[6], first[5]
    table = _run_callback(app.update_details_results, {"n": 1, "reset": True}, shown[1:], [], "cases", res,
                          "none", *costs, options, triggered="cost_cols_shown.value")
    assert table[0] is not no and list(table[2:5]) == [no, no, no] and table[6] is no
    outcome = _run_callback(app.update_details_results, {"n": 1, "reset": True}, shown[1:], [], "cost_total",
                            res, "none", *costs, options, triggered="outcome_selector.value")
    assert outcome[4] is not no and [x for i, x in enumerate(outcome) if i != 4] == [no] * 8
    # new results keep the columns the user hid
    again = _run_callback(app.update_details_results, {"n": 2, "reset": True}, shown[1:], [], "cases", res,
                          "none", *costs, options, triggered="details_trigger.data")
    assert shown[0] not in again[6]


def test_results_sent_to_the_browser_leave_out_the_curves():
    from app_engines import browser_results, NOT_SENT_TO_BROWSER
    from tests_callbacks import _sim_results
    out = browser_results(_sim_results("abm_numba"))
    assert all(k not in s for s in out["scenarios"] for k in NOT_SENT_TO_BROWSER)
    assert all("new_unvax" in s and "quarantine_days" in s for s in out["scenarios"])


# Feedback round: choices above the results, warnings, vaccination after exposure, CSV
#####################################################################################

def _g1(summary, strategy, school_strategy):
    rows = {"shown": [True, True, False, False, False], "edited": [False] * 5}
    out = mt.update_rates_graph(summary, "cases", strategy, school_strategy, rows, None, 90, 95, None, None, None)
    return {"label": out[0], "tag": out[1], "tag_style": out[2]}


def _text(component) -> str:
    if isinstance(component, (list, tuple)):
        return "".join(_text(c) for c in component)
    if hasattr(component, "children"):
        return _text(component.children)
    return "" if component is None else str(component)


def test_warnings_say_what_differs_from_the_choices_above(summary, req):
    same = _g1(summary, "none", "none")
    assert same["tag_style"] == {"display": "none"} and "Your school" in _text(same["label"])
    other = _g1(summary, "grade", "none")
    assert other["tag"] == "The graph shows: grade quarantined, which is different from the choices " \
        "above for your school. "
    assert "Your school" not in _text(other["label"]) and "85%" in _text(other["label"])
    assert _g2(summary, req, 90)["tag"] == "The graph shows: 90% vaccinated, which is different from " \
        "the choices above for your school. "
    curves = mt.update_curves_graph(summary, 90, "grade", req, 85, "none")
    assert curves[1].startswith("The graph shows: 90% vaccinated, grade quarantined, which is different")


def test_vaccination_after_exposure_says_what_it_assumes():
    assert app_text.strategy_label("pep", "none") == "Vaccination after exposure, no quarantine"
    assert app_text.strategy_label("pep", "class") == "Vaccination after exposure, classmates quarantined"
    text = app_text.pep_description("none", "school", 50, 83, True)
    assert "the whole school" in text and "50% accept" in text and "83%" in text
    assert "Nobody is quarantined" in text
    text = app_text.pep_description("grade", "class", 60, 90, True)
    assert "quarantined, except those who accept a dose" in text
    assert app_text.pep_description("none", "school", None, 83, True) == ""
    top, g2, o2 = mt.describe_pep("none", "none", "school", 50, 83, ["on"])
    assert top == "" and g2 == o2 != ""                  # above the results only when it is chosen
    assert mt.describe_pep("pep", "none", "school", 50, 83, ["on"])[0] == g2


def test_comparison_table_csv_has_unrounded_values(res):
    import csv
    import io
    from app_computation_functions import cost_results_table
    from cost_model import summarize_scenario
    scen = res["scenarios"][:2]
    summaries = [summarize_scenario(s["new_unvax"], s["new_vax"], 1, 10, dict(COST_DEFAULTS),
                                    quarantine=mt.sim_info(s)) for s in scen]
    table = cost_results_table(summaries, ["Your school now: 85% vaccinated\nNo intervention", "B"], 10)
    rows = list(csv.reader(io.StringIO(table.to_plotly_json()["props"]["data-csv"])))
    assert rows[0][:4] == ["Outcome", "Your school now: 85% vaccinated, No intervention: average",
                           "Your school now: 85% vaccinated, No intervention: low",
                           "Your school now: 85% vaccinated, No intervention: high"]
    by_label = {r[0]: r for r in rows if r}
    total = by_label["Average total cost ($)"]
    assert float(total[1]) == pytest.approx(summaries[0]["mean_cost_total"], abs=0.5)
    assert float(total[4]) == pytest.approx(summaries[1]["mean_cost_total"], abs=0.5)
    cases = by_label["Average cases"]
    assert float(cases[1]) == pytest.approx(summaries[0]["mean_cases"], rel=1e-3)
    assert [float(x) for x in cases[2:4]] == pytest.approx(summaries[0]["range_cases"], rel=1e-3)
    assert by_label["Days missed"] == ["Days missed"]   # section headings
    assert "Ranges:" in rows[-1][0]
