from app import create_params_from_selectors, check_inputs_validity, \
    update_county_selector, update_school_selector, get_school_vax_rate, \
    update_cost_results, COST_INPUT_IDS, SELECTOR_DEFAULTS
import dash
import pytest

from contextvars import copy_context
from dash._callback_context import context_value
from dash._utils import AttributeDict

all_zero_params = {
    "I0": [0],
    "vax_prop": [0.0],
    "population": [0],
}

zero_I0_all_vax = {
    "I0": [0],
    "vax_prop": [1],
    "population": [int(1e6)],
}

just_enough_unvaccinated = {
    "I0": [5],
    "vax_prop": [0.95],
    "population": [100],
}

too_many_I0 = {
    "I0": [80],
    "vax_prop": [0.5],
    "population": [100],
}

# 90% of 10 leaves 1 unvaccinated student (1 - 0.9 is 0.0999... in floating point)
small_school = {"I0": [1], "vax_prop": [0.9], "population": [10]}
# 29% of 100: 29 vaccinated, so 71 unvaccinated
rate_29 = {"I0": [71], "vax_prop": [0.29], "population": [100]}
rate_29_too_many = {"I0": [72], "vax_prop": [0.29], "population": [100]}
fractional_enrollment = {"I0": [1], "vax_prop": [0.85], "population": [500.5]}
all_vaccinated = {"I0": [1], "vax_prop": [1], "population": [100]}

warning_str = "Invalid inputs: The number of students infected at the start " \
              "cannot exceed the number of unvaccinated students. Please adjust."
counts_str = "Invalid inputs: school enrollment and students infected " \
             "at the start must be whole numbers of at least 1. Please adjust."

INPUTS_FAIL = (False, warning_str)
COUNTS_FAIL = (False, counts_str)
INPUTS_PASS = (True, "")


@pytest.mark.parametrize("test_input, expected_output",
                         [(all_zero_params, COUNTS_FAIL),
                          (zero_I0_all_vax, COUNTS_FAIL),
                          (fractional_enrollment, COUNTS_FAIL),
                          (just_enough_unvaccinated, INPUTS_PASS),
                          (small_school, INPUTS_PASS),
                          (rate_29, INPUTS_PASS),
                          (rate_29_too_many, INPUTS_FAIL),
                          (too_many_I0, INPUTS_FAIL)])
def test_check_inputs_validity(test_input, expected_output):
    assert check_inputs_validity(test_input) == expected_output


def test_every_student_vaccinated():
    valid, message = check_inputs_validity(all_vaccinated)
    assert not valid and message.startswith("Every student is vaccinated")


input_1 = {
    "params_dict": {},
    "school_size": 100,
    "vax_rate_percent": 95,
    "I0": 10,
    "R0": 3,
    "latent_period": 10,
    "infectious_period": 5,
    "outbreak_threshold": 10,
    "vaccine_efficacy": 99.7,
    "vaccinated_infectiousness": 95,
}


@pytest.mark.parametrize("test_input", [input_1])
def test_create_params_from_selectors(test_input):

    params = create_params_from_selectors(**test_input)[0]

    assert len(params["population"]) == 1
    assert len(params["vax_prop"]) == 1
    assert len(params["I0"]) == 1

    assert 1 >= params["vax_prop"][0] > 1e-6


# Reproducibility of graph
# Maybe check formatting

def _run_callback(fn, *args, triggered="sim_results.data"):
    def run():
        context_value.set(AttributeDict(triggered_inputs=[{"prop_id": triggered, "value": None}]))
        return fn(*args)
    return copy_context().run(run)


def _sim_results(engine):
    import copy
    import measles_single_population as msp
    from model_engines import run_server_engine, ABM_SETTINGS_DEFAULT
    params = copy.deepcopy(msp.DEFAULT_MSP_PARAMS)
    res = run_server_engine(engine, params, [85.0, 90.0, 95.0],
                            {**ABM_SETTINGS_DEFAULT, "quarantine": "class"}, 200, 2, 1)
    res.update(valid=True, I0=1, threshold=10, population=500, quarantine_scope="class")
    return res


@pytest.mark.parametrize("engine, n_default_cols", [("abm_numba", 6), ("seir_numba", 2)])
def test_cost_results_columns(engine, n_default_cols):
    res = _sim_results(engine)
    costs = [None] * len(COST_INPUT_IDS)
    out = _run_callback(update_cost_results, res, None, None, "cases", "class", *costs, None)
    table, notes, bar, cost_box, outcome_box, shown_opts, shown, added_opts, added = out
    # school now + 2 comparison rates + (ABM) 3 other groups at the current rate
    assert len(shown) == len(shown_opts) == n_default_cols
    assert len(added_opts) == len(res["scenarios"]) - 1 - n_default_cols
    assert len(table.children.children[0].children.children) == 1 + 1 + n_default_cols
    # hide one column and add another: kept when new results arrive
    hidden, extra = shown[0], (added_opts[0]["value"] if added_opts else None)
    prev = shown_opts
    out2 = _run_callback(update_cost_results, res, shown[1:], [extra] if extra else [], "cases", "class",
                         *costs, prev)
    assert out2[6] == shown[1:]
    out3 = _run_callback(update_cost_results, res, shown[1:], [extra] if extra else [], "cases", "class",
                         *costs, prev)
    assert hidden not in out3[6]
    # every scenario is in the figures
    n_points = sum(len(t.y) for t in bar.data) // max(len(bar.data), 1)
    assert n_points == len(res["scenarios"])


@pytest.mark.parametrize("structure, valid", [
    ({"n_grades": 6, "class_size": 22, "mixing_weights_pct": [50, 20, 30]}, True),
    ({"n_grades": 4, "class_size": 25, "mixing_weights_pct": [0, 0, 100]}, True),
    ({"mixing_weights_pct": [50, 20, 20]}, False),          # sums to 90
    ({"mixing_weights_pct": [50.5, 19.5, 30]}, False),      # not whole numbers
    ({"n_grades": 0}, False),
    ({"class_size": 2.5}, False),
])
def test_school_structure_validity(structure, valid):
    params = {"I0": [1], "vax_prop": [0.85], "population": [500], **structure}
    assert check_inputs_validity(params)[0] is valid


@pytest.mark.parametrize("school, school_type", [
    (None, dash.no_update), ("", dash.no_update),
    ("Some School (Kindergarten)", "elementary"),
    ("Some School (7th Grade)", "middle"),
    ("St. Mary (North) (12th Grade)", "high"),
    ("Some District (K-12)", "average"),
    ("Some School", "average"),
])
def test_school_type_follows_selected_school(school, school_type):
    from app import set_school_type
    assert set_school_type(school) is school_type or set_school_type(school) == school_type


def test_caregiver_shares_follow_school_type():
    from app import set_caregiver_shares
    assert set_caregiver_shares("middle") == (1.0, 0.125)
    assert set_caregiver_shares("average") == (0.731, 0.144)
