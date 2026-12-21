import copy

import numpy as np
import pytest

import measles_single_population as msp
from model_engines import SERVER_ENGINES, run_server_engine, ABM_SETTINGS_DEFAULT, abm_params


@pytest.mark.parametrize("engine", SERVER_ENGINES)
def test_server_engines_share_output_structure(engine):
    params = copy.deepcopy(msp.DEFAULT_MSP_PARAMS)
    res = run_server_engine(engine, params, [85.0, 90.0, 95.0], ABM_SETTINGS_DEFAULT,
                            n_reps=200, n_curves=20, seed=1)
    base_group = res["scenarios"][0]["group"]
    rate_scen = sorted([s for s in res["scenarios"] if s["group"] == base_group],
                       key=lambda s: s["rate_index"])
    assert [s["vax_rate_pct"] for s in rate_scen] == [85.0, 90.0, 95.0]
    for s in res["scenarios"]:
        assert len(s["new_unvax"]) == len(s["new_vax"]) == 200
        # curves for every scenario (the top graph can show any of them)
        curves = np.asarray(s["curves"])
        assert curves.shape == (20, params["sim_duration_days"] + 1)
        assert len(s["curve_new_total"]) == 20
    assert len(res["timing"]["scenario_ms"]) == len(res["scenarios"])
    for s in res["scenarios"]:
        first, last = np.asarray(s["first_detect_day"]), np.asarray(s["last_detect_day"])
        assert len(first) == 200 and np.all(first >= 0) and np.all(last >= first)


def test_json_ints_do_not_break_engines():
    """Parameters that went through the browser come back as ints (15.0 -> 15)."""
    params = copy.deepcopy(msp.DEFAULT_MSP_PARAMS)
    params.update(R0=15, infectious_period=5, incubation_period=10)
    for engine in ("seir_numba", "abm_numba"):
        run_server_engine(engine, params, [85], ABM_SETTINGS_DEFAULT, 10, 2, 1)


def test_well_mixed_abm_matches_compartmental():
    params = copy.deepcopy(msp.DEFAULT_MSP_PARAMS)
    probs = {}
    for engine in ("seir_numba", "abm_numba_par"):
        res = run_server_engine(engine, params, [85.0],
                                {**ABM_SETTINGS_DEFAULT, "structure": "well_mixed",
                                 "periods": "exponential"}, 4000, 0, 3)
        s = res["scenarios"][0]
        probs[engine] = np.mean(np.add(s["new_unvax"], s["new_vax"]) >= 10)
    # SE of each estimate ~0.008
    assert abs(probs["seir_numba"] - probs["abm_numba_par"]) < 0.04


def test_parallel_engine_survives_concurrent_requests():
    """Two overlapping requests used to abort the process (Numba workqueue)."""
    import threading
    params = copy.deepcopy(msp.DEFAULT_MSP_PARAMS)
    errors = []

    def run():
        try:
            run_server_engine("abm_numba_par", params, [65.0, 75.0], ABM_SETTINGS_DEFAULT,
                              500, 5, 1)
        except Exception as e:  # pragma: no cover
            errors.append(e)

    threads = [threading.Thread(target=run) for _ in range(3)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert not errors


def test_changing_one_rate_only_reruns_that_scenario():
    params = copy.deepcopy(msp.DEFAULT_MSP_PARAMS)
    a = run_server_engine("seir_numba", params, [85.0, 90.0, 95.0], ABM_SETTINGS_DEFAULT, 300, 5, 4)
    b = run_server_engine("seir_numba", params, [85.0, 92.0, 95.0], ABM_SETTINGS_DEFAULT, 300, 5, 4)
    assert b["timing"]["reused"] == [True, False, True]   # compartmental: 3 rates only
    assert b["scenarios"][2] == a["scenarios"][2]
    c = run_server_engine("seir_numba", params, [85.0, 92.0, 95.0], ABM_SETTINGS_DEFAULT, 300, 5, 4,
                          rerun=1)
    assert c["timing"]["reused"] == [False, False, False]
    assert c["scenarios"] == b["scenarios"]   # same seeds -> same results


def test_natural_history_periods():
    """Truncated incubation / infectious periods, isolation 1 day after rash."""
    import sys
    from measles_abm import run_abm
    params = copy.deepcopy(msp.DEFAULT_MSP_PARAMS)
    p = abm_params(params, 85.0, {**ABM_SETTINGS_DEFAULT, "periods": "natural_history", "isolation": True})
    assert p["infectious_period"] == 8.0 and p["beta_days"] == 5.0 and p["isolation"]
    r = run_abm({**p, "population": 50, "vax_prop": 0.0, "R0": 0.0}, 2000, seed=1)
    # with R0 = 0 the index case is detected at day round(D/2 * 4)/4 + 1, D in [6, 10]
    first = r["first_detect_day"]
    assert np.all((first >= 3.0) & (first <= 6.0))
    assert abs(first.mean() - 5.0) < 0.1   # quarter-day steps: rash rounds up by ~0.06 d
    # exponential periods: isolation does not apply
    pe = abm_params(params, 85.0, {**ABM_SETTINGS_DEFAULT, "periods": "exponential", "isolation": True})
    assert not pe["isolation"]


def test_abm_without_quarantine_has_zero_quarantine_cost():
    import cost_model as cm
    params = copy.deepcopy(msp.DEFAULT_MSP_PARAMS)
    res = run_server_engine("abm_numba", params, [85.0], {**ABM_SETTINGS_DEFAULT, "quarantine": "none"},
                            300, 0, 2)
    s = res["scenarios"][0]
    assert s["quarantine_days"] is not None and not any(s["quarantine_days"])
    out = cm.compute_outbreak_costs(s["new_unvax"], s["new_vax"], 1, quarantine={
        "quarantine_days": s["quarantine_days"], "n_quarantined": s["n_quarantined"]})
    assert out["cost_caregiver_quarantine"].sum() == 0
    res_q = run_server_engine("abm_numba", params, [85.0], {**ABM_SETTINGS_DEFAULT, "quarantine": "class"},
                              300, 0, 2)
    assert sum(res_q["scenarios"][0]["quarantine_days"]) > 0


def test_timing_total_includes_reused_scenarios():
    from app_engines import timing_table
    params = copy.deepcopy(msp.DEFAULT_MSP_PARAMS)
    run_server_engine("seir_numba", params, [85.0, 90.0], ABM_SETTINGS_DEFAULT, 200, 2, 9)
    res = run_server_engine("seir_numba", params, [85.0, 90.0], ABM_SETTINGS_DEFAULT, 200, 2, 9)
    assert res["timing"]["reused"] == [True, True]
    text = str(timing_table(res))
    total = sum(res["timing"]["scenario_ms"])
    assert f"{total:,.0f} ms" in text and "Simulated in this update" in text


def test_abm_scenario_grid():
    """ABM: (4 quarantine approaches + PEP) x vaccination rates, base first."""
    params = copy.deepcopy(msp.DEFAULT_MSP_PARAMS)
    res = run_server_engine("abm_numba_par", params, [85.0, 90.0], ABM_SETTINGS_DEFAULT, 300, 5, 3)
    scen = res["scenarios"]
    assert len(scen) == 10
    assert (scen[0]["group"], scen[0]["rate_index"]) == ("none", 0)
    assert {(s["group"], s["rate_index"]) for s in scen} == \
        {(g, k) for g in ["none", "class", "grade", "school", "pep"] for k in (0, 1)}
    by = {(s["group"], s["rate_index"]): s for s in scen}
    assert sum(by["none", 0]["quarantine_days"]) == 0
    assert all(sum(by[g, 0]["quarantine_days"]) > 0 for g in ("class", "grade", "school"))
    # PEP group: doses given, only there
    assert sum(by["pep", 0]["n_pep_doses"]) > 0
    assert all(s["n_pep_doses"] is None for s in scen if s["group"] != "pep")
    # switching the selected quarantine reuses every non-PEP scenario
    res2 = run_server_engine("abm_numba_par", params, [85.0, 90.0],
                             {**ABM_SETTINGS_DEFAULT, "quarantine": "class"}, 300, 5, 3)
    assert (res2["scenarios"][0]["group"], res2["scenarios"][0]["rate_index"]) == ("class", 0)
    assert res2["scenarios"][0]["new_unvax"] == by["class", 0]["new_unvax"]
    reused = {(s["group"], s["rate_index"]): hit
              for s, hit in zip(res2["scenarios"], res2["timing"]["reused"])}
    assert all(hit for (g, _), hit in reused.items() if g != "pep")
    # changing a PEP setting only re-runs the PEP scenarios
    res3 = run_server_engine("abm_numba_par", params, [85.0, 90.0],
                             {**ABM_SETTINGS_DEFAULT, "pep_uptake": 0.9}, 300, 5, 3)
    for s, hit in zip(res3["scenarios"], res3["timing"]["reused"]):
        assert hit == (s["group"] != "pep")
    # compartmental engines: one group, not modelled
    seir = run_server_engine("seir_numba", params, [85.0, 90.0], ABM_SETTINGS_DEFAULT, 100, 5, 3)
    assert [s["group"] for s in seir["scenarios"]] == [None, None]


def test_pep_uptake_zero_matches_no_pep():
    from measles_abm import run_abm
    params = copy.deepcopy(msp.DEFAULT_MSP_PARAMS)
    p = abm_params(params, 85.0, {**ABM_SETTINGS_DEFAULT, "quarantine": "class"})
    a = run_abm(p, 500, seed=3)
    b = run_abm({**p, "pep": True, "pep_uptake": 0.0}, 500, seed=3)
    for k in ("new_unvax", "new_vax", "quarantine_days", "n_quarantined"):
        assert np.array_equal(a[k], b[k])
    assert b["n_pep_doses"].sum() == 0


def test_pep_recipients_skip_quarantine():
    """Everyone in the quarantine scope (grade) accepts PEP: with skip, no
    quarantine at all; without, PEP is
    given and contacts are still quarantined."""
    from measles_abm import run_abm
    params = copy.deepcopy(msp.DEFAULT_MSP_PARAMS)
    p = abm_params(params, 70.0, {**ABM_SETTINGS_DEFAULT, "quarantine": "grade"})
    skip = run_abm({**p, "pep": True, "pep_scope": 1, "pep_uptake": 1.0, "pep_skip_quarantine": True}, 300, seed=2)
    assert skip["n_pep_doses"].sum() > 0 and skip["quarantine_days"].sum() == 0
    keep = run_abm({**p, "pep": True, "pep_scope": 1, "pep_uptake": 1.0, "pep_skip_quarantine": False}, 300, seed=2)
    assert keep["quarantine_days"].sum() > 0
    # PEP protects: fewer cases than without PEP (no quarantine)
    p0 = abm_params(params, 70.0, {**ABM_SETTINGS_DEFAULT, "quarantine": "none"})
    none = run_abm(p0, 1000, seed=4)
    pep = run_abm({**p0, "pep": True, "pep_scope": 1, "pep_uptake": 1.0, "pep_effectiveness": 1.0},
                  1000, seed=4)
    assert pep["new_unvax"].mean() < none["new_unvax"].mean()


def test_quarantine_clock_does_not_restart():
    """Two cases detected two days apart in the same class: each quarantined
    student stays home exactly quarantine_days (not restarted at the second
    detection). With R0 = 0 nobody else is infected."""
    from measles_abm import run_abm
    params = copy.deepcopy(msp.DEFAULT_MSP_PARAMS)
    p = abm_params(params, 0.0, {**ABM_SETTINGS_DEFAULT, "quarantine": "class",
                                 "structure": "school"})
    p = {**p, "R0": 0.0, "population": 22, "n_grades": 1, "class_size": 22, "I0": 2,
         "quarantine_days": 21.0}
    for algorithm in ("group", "reference"):
        r = run_abm(p, 200, seed=1, algorithm=algorithm)
        # 20 susceptible classmates, each quarantined once for 21 days
        assert np.all(r["n_quarantined"] == 20)
        assert np.allclose(r["quarantine_days"], 20 * 21.0), algorithm
        assert np.any(r["last_detect_day"] > r["first_detect_day"])   # two separate detections


def test_quarantine_length_setting():
    params = copy.deepcopy(msp.DEFAULT_MSP_PARAMS)
    p = abm_params(params, 85.0, {**ABM_SETTINGS_DEFAULT, "quarantine": "class",
                                  "quarantine_days": 10})
    assert p["quarantine_days"] == 10.0


def test_pep_one_decision_per_student():
    """Each unvaccinated student decides once: with whole-school scope, doses
    never exceed uptake x unvaccinated students, and narrower scopes give fewer
    doses."""
    from measles_abm import run_abm
    params = copy.deepcopy(msp.DEFAULT_MSP_PARAMS)
    p = abm_params(params, 70.0, {**ABM_SETTINGS_DEFAULT, "quarantine": "none"})
    doses = {}
    for scope in (0, 2):
        r = run_abm({**p, "pep": True, "pep_scope": scope, "pep_uptake": 0.5}, 500, seed=5)
        doses[scope] = r["n_pep_doses"].mean()
        if scope == 2:
            unvax = (1 - 0.7) * params["population"][0]
            # one offer per student: about 50% of the unvaccinated at most
            assert r["n_pep_doses"].max() <= 0.5 * unvax + 4 * (0.25 * unvax) ** 0.5
    assert doses[0] < doses[2]


def test_school_structure_inputs():
    """Grades, class size and mixing weights from the dashboard reach the ABM
    (school structure only)."""
    params = {**copy.deepcopy(msp.DEFAULT_MSP_PARAMS), "n_grades": 4, "class_size": 25,
              "mixing_weights_pct": [60, 30, 10]}
    p = abm_params(params, 85.0, ABM_SETTINGS_DEFAULT)
    assert (p["n_grades"], p["class_size"]) == (4, 25)
    assert p["mixing_weights"] == pytest.approx((0.6, 0.3, 0.1))
    well_mixed = abm_params(params, 85.0, {**ABM_SETTINGS_DEFAULT, "structure": "well_mixed"})
    assert tuple(well_mixed["mixing_weights"]) == (0.0, 0.0, 1.0)


@pytest.mark.parametrize("days", [4.0, 5.0, 7.0])
def test_contagious_days_set_time_at_school(days):
    """The "contagious days at school" input moves detection (time at school
    before staying home); R0 still refers to 5 days at school."""
    from measles_abm import run_abm
    params = {**copy.deepcopy(msp.DEFAULT_MSP_PARAMS), "infectious_period": days}
    p = abm_params(params, 85.0, ABM_SETTINGS_DEFAULT)
    assert p["beta_days"] == 5.0 and p["infectious_period"] == 8.0
    assert p["detection_delay_days"] == pytest.approx(days - 4.0)
    r = run_abm({**p, "population": 50, "vax_prop": 0.0, "R0": 0.0}, 2000, seed=1)
    assert abs(r["first_detect_day"].mean() - days) < 0.1


def test_more_days_at_school_more_cases():
    from measles_abm import run_abm
    means = []
    for days in (4.0, 5.0, 7.0):
        p = abm_params({**copy.deepcopy(msp.DEFAULT_MSP_PARAMS), "infectious_period": days}, 85.0,
                       ABM_SETTINGS_DEFAULT)
        r = run_abm(p, 500, seed=3)
        means.append(np.mean(r["new_unvax"] + r["new_vax"]))
    assert means[0] < means[1] < means[2]


@pytest.mark.parametrize("algorithm", ["reference", "active", "group"])
def test_quarantined_case_counts_as_sick_not_quarantined(algorithm):
    """A quarantined student who becomes a case stops counting as quarantined
    when detected (their days at home count as illness): in a school where
    nearly every quarantined student falls ill, quarantine days per
    quarantined student are below the 21-day quarantine (counting whole
    quarantines, they would be 21 or more). Cases are detected about 15 days
    into their quarantine (incubation, then 5 contagious days)."""
    from measles_abm import run_abm
    params = copy.deepcopy(msp.DEFAULT_MSP_PARAMS)
    p = abm_params(params, 0.0, {**ABM_SETTINGS_DEFAULT, "quarantine": "school"})
    p.update(population=60, vax_prop=0.0, R0=40.0, quarantine_effectiveness=0.0)
    r = run_abm(p, 300, seed=2, algorithm=algorithm)
    per_student = r["quarantine_days"].sum() / r["n_quarantined"].sum()
    assert per_student < 0.9 * 21
    assert np.all(r["quarantine_days"] >= -1e-9)


def test_quarantine_days_agree_across_algorithms():
    from measles_abm import run_abm
    p = abm_params(copy.deepcopy(msp.DEFAULT_MSP_PARAMS), 85.0,
                   {**ABM_SETTINGS_DEFAULT, "quarantine": "class"})
    ref = run_abm(p, 2000, seed=5, algorithm="reference", parallel=True)["quarantine_days"].mean()
    grp = run_abm(p, 2000, seed=5, algorithm="group", parallel=True)["quarantine_days"].mean()
    assert abs(ref - grp) / ref < 0.08


def test_vaccinated_count_is_whole_numbers():
    from measles_abm import run_abm
    p = abm_params(copy.deepcopy(msp.DEFAULT_MSP_PARAMS), 29.0, ABM_SETTINGS_DEFAULT)
    # 29% of 100 is 29 vaccinated: with R0 = 0 nobody else is infected, and
    # 100 - 29 - 1 unvaccinated students stay susceptible (checked via a
    # high R0 instead: at most 71 unvaccinated cases including the index case)
    r = run_abm({**p, "population": 100, "R0": 200.0, "vaccine_efficacy": 1.0,
                 "quarantine": False, "isolation": False}, 20, seed=1)
    assert r["new_unvax"].max() == 70
