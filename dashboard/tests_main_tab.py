"""Main tab (app_main_tab), school lookup and shareable link (app_share)."""
import copy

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
    return {i: c for i, c in app_share._by_id(page).items()}


def test_link_defaults_match_settings():
    """The page without a link has the defaults used by the reset button."""
    page = _page("")
    for component_id, default in zip(app.CUSTOM_IDS, app.default_settings(None, "average")):
        assert page[component_id].value == default, component_id


def test_link_restores_inputs():
    page = _page("?state=Texas&county=Hill&school=Abbott+ISD+(Kindergarten)&school_type=elementary"
                 "&students=300&vaccinated=88&response=grade&g2_rate=75&compare=92,80,60"
                 "&hospitalization_cost=50000&pep_skip_quarantine=0")
    get = lambda i: page[i].value  # noqa: E731
    assert (get("state_selector"), get("county_selector"), get("school_selector")) == \
        ("Texas", "Hill", "Abbott ISD (Kindergarten)")
    assert (get("school_size_selector"), get("vax_rate_selector"), get("g2_rate")) == (300, 88, 75)
    # graphs follow the school, and automatic costs its state and type, unless in the link
    assert (get("ts_rate"), get("ts_strategy"), get("g1_strategy")) == (88, "grade", "grade")
    assert get("cost_school_day_value") == 71.64 and get("cost_caregiver_work_loss_prob") == 1.0
    assert get("cost_hospitalization_cost") == 50000 and get("pep_skip_quarantine") == []
    assert [get(i) for i in app_share.RATE_IDS] == [92, 80, 60, None, None]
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
