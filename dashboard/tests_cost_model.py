import numpy as np
import pytest
from randomgen import PCG64

import cost_model as cm
import measles_efficiency


def test_config_loads_and_defaults_within_bounds():
    config = cm.load_cost_config()
    for key, spec in config["parameters"].items():
        assert spec["min"] <= spec["value"] <= spec["max"], key


@pytest.mark.parametrize("baseline, expected", [
    (85, [90.0, 95.0]),
    (70, [80.0, 90.0]),
    (100, [100.0, 100.0]),
    (0, [33.3, 66.7]),
])
def test_counterfactual_rates(baseline, expected):
    assert cm.counterfactual_vax_rates(baseline, 2) == expected


def test_zero_cases_zero_cost_when_initial_cases_excluded():
    out = cm.compute_outbreak_costs([0, 0], [0, 0], initial_infected=1,
                                    include_initial_cases=False)
    assert np.all(out["cost_total"] == 0)


def test_costs_linear_in_cases():
    params = {**cm.COST_DEFAULTS, "public_health_cost_per_case": 1000.0}
    one = cm.compute_outbreak_costs([1], [0], 0, params, include_initial_cases=False)
    ten = cm.compute_outbreak_costs([10], [0], 0, params, include_initial_cases=False)
    for key in ["cost_total", "hospitalizations", "school_days_missed"]:
        assert ten[key][0] == pytest.approx(10 * one[key][0])


def test_hand_computed_example():
    params = {
        "isolation_days_per_case": 5, "caregiver_work_loss_prob": 0.5,
        "caregiver_daily_wage": 100, "school_day_value": 10,
        "outpatient_visits_per_case": 2, "outpatient_visit_cost": 50,
        "hosp_prob_unvaccinated": 0.1, "hosp_prob_vaccinated": 0.0,
        "hospitalization_cost": 10000, "public_health_cost_per_case": 0,
        "pep_dose_cost": 60,
    }
    # 9 new unvaccinated + 1 initial = 10 unvaccinated cases, 2 breakthrough
    out = cm.compute_outbreak_costs([9], [2], initial_infected=1, cost_params=params,
                                    include_initial_cases=True)
    assert out["cases"][0] == 12
    # isolation days are school days already (no conversion)
    assert out["school_days_missed"][0] == pytest.approx(60)
    assert out["caregiver_work_days_lost"][0] == pytest.approx(30)
    assert out["cost_caregiver_isolation"][0] == pytest.approx(12 * 5 * 0.5 * 100)
    assert out["cost_school_isolation"][0] == pytest.approx(600)
    assert out["cost_outpatient"][0] == 12 * 2 * 50
    assert out["hospitalizations"][0] == pytest.approx(1.0)
    assert out["cost_schools"][0] == pytest.approx(600)
    assert out["cost_other"][0] == pytest.approx(3000 + 1200 + 10000)
    assert out["cost_total"][0] == pytest.approx(600 + 3000 + 1200 + 10000)


def test_quarantine_and_pep_costs():
    params = {**cm.COST_DEFAULTS, "school_day_value": 10, "pep_dose_cost": 60,
              "quarantine_caregiver_work_loss_prob": 0.5, "caregiver_daily_wage": 100}
    out = cm.compute_outbreak_costs([0], [0], 1, params, quarantine={
        "quarantine_days": [70.0], "n_quarantined": [5], "n_pep_doses": [3]})
    # 70 calendar days = 50 school days
    assert out["cost_school_quarantine"][0] == pytest.approx(500)
    assert out["cost_caregiver_quarantine"][0] == pytest.approx(50 * 0.5 * 100)
    assert out["cost_pep"][0] == pytest.approx(180)
    assert out["cost_total"][0] == pytest.approx(out["cost_schools"][0] + out["cost_other"][0])


@pytest.mark.parametrize("state, expected", [
    (None, 97.89), ("", 97.89), ("Not a state", 97.89),
    ("Pennsylvania", round(21090.53 / 180, 2)), ("Texas", round(12894.85 / 180, 2)),
])
def test_school_day_value(state, expected):
    assert cm.school_day_value(state) == pytest.approx(expected)


def test_school_day_default_is_us_average():
    assert cm.COST_DEFAULTS["school_day_value"] == cm.school_day_value(None)


def test_summary_expected_values_and_ranges():
    s = cm.summarize_scenario([0, 0, 20, 40], [0, 0, 0, 0], initial_infected=1, threshold=10)
    assert s["prob_outbreak"] == 0.5
    assert s["mean_cases"] == pytest.approx(np.mean([1, 1, 21, 41]))
    lb, ub = s["cases_range_if_outbreak"]
    assert 21 <= lb <= ub <= 41
    s_none = cm.summarize_scenario([0, 1], [0, 0], initial_infected=1, threshold=10)
    assert s_none["cases_range_if_outbreak"] is None


def test_expected_cost_decreases_with_vaccination():
    """With common random numbers, higher coverage -> fewer expected cases and lower cost."""
    params = {**measles_efficiency.DEFAULT_MSP_EFFICIENCY_PARAMS}
    costs = []
    for rate in [85.0] + cm.counterfactual_vax_rates(85.0, 2):
        params["vax_prop"] = rate / 100
        sampler = measles_efficiency.build_transition_sampler(np.random.Generator(PCG64(seed=1)))
        unvax, vax = measles_efficiency.compute_new_infections(params, sampler, 300)
        costs.append(cm.summarize_scenario(unvax, vax, 1, 10)["mean_cost_total"])
    assert costs[0] > costs[1] > costs[2]


def test_no_quarantine_costs_without_simulated_quarantine():
    """Compartmental engines pass no quarantine info -> no quarantine costs."""
    out = cm.compute_outbreak_costs([20], [1], 1)
    assert out["students_quarantined"][0] == 0
    assert out["cost_caregiver_quarantine"][0] == 0


def test_simulated_quarantine_used_when_available():
    out = cm.compute_outbreak_costs([3], [0], 1, quarantine={"quarantine_days": [70.0],
                                                             "n_quarantined": [4]})
    assert out["students_quarantined"][0] == 4
    assert out["quarantine_school_days_missed"][0] == pytest.approx(50.0)
    assert out["total_school_days_missed"][0] == pytest.approx(
        out["school_days_missed"][0] + 50.0)


def test_summary_has_ranges_over_all_simulations():
    s = cm.summarize_scenario(list(range(100)), [0] * 100, initial_infected=1, threshold=10)
    lb, ub = s["range_cases"]
    assert 1 <= lb < s["mean_cases"] < ub <= 100


def test_format_money_negative():
    assert cm.format_money(-76334) == "−" + cm.format_money(76334)


@pytest.mark.parametrize("school_type, iso, quar", [
    ("average", 0.731, 0.144),       # 9.5 / 13; (6 x 0.25 + 3 x 0.125) / 13
    ("elementary", 1.0, 0.25),       # K-3 and half of 4th graders aged <= 9
    ("middle", 1.0, 0.125),           # team decision
    ("high", 0.125, 0.0),            # half of 9th graders aged <= 14
    (None, 0.731, 0.144),
])
def test_caregiver_shares_by_school_type(school_type, iso, quar):
    shares = cm.caregiver_shares(school_type)
    assert shares["caregiver_work_loss_prob"] == pytest.approx(iso)
    assert shares["quarantine_caregiver_work_loss_prob"] == pytest.approx(quar)


def test_caregiver_share_defaults_match_average_school():
    for key, value in cm.caregiver_shares(cm.DEFAULT_SCHOOL_TYPE).items():
        assert cm.COST_DEFAULTS[key] == pytest.approx(value), key


@pytest.mark.parametrize("grade, school_type", [
    ("Kindergarten", "elementary"), ("5th Grade", "elementary"),
    ("Child Care/Preschool", "elementary"), ("6th Grade", "middle"),
    ("7th Grade", "middle"), ("9th Grade", "high"), ("12th Grade", "high"),
    ("K-12", "average"), ("All Grades", "average"), ("All ages", "average"),
    ("", "average"), (None, "average"),
])
def test_school_type_from_grade(grade, school_type):
    assert cm.school_type_from_grade(grade) == school_type
