"""
Simulation engines for the test dashboard.

Every engine takes the same inputs (dashboard parameters, list of vaccination
rates, ABM settings) and returns the same structure, so the rest of the app
(figures, statistics, costs) does not know which model produced the numbers:

    {"engine": key,
     "scenarios": [{"vax_rate_pct", "rate_index", "group", "quarantine", "pep",
                    "new_unvax", "new_vax",
                    "first_detect_day", "last_detect_day",
                    "quarantine_days", "n_quarantined",     # None unless simulated
                    "n_pep_doses",                          # None unless PEP group
                    "curves": [[E+I per day] x n_curves], "curves_are_ma7",
                    "curve_new_total": [new infections of each curve simulation]},
                   ...],
     "timing": {"total_ms", "curves_ms", "scenario_ms": [...], "threads", "where"}}

The scenarios are the grid  scenario groups x vaccination rates  (rate_index 0
= current rate, then the comparison rates).
- ABM: groups "none", "class", "grade", "school" (quarantine approaches) and
  "pep" (post-exposure vaccination of contacts, combined with the quarantine
  of the ABM settings).
- Compartmental: a single group None (responses are not modelled).

Scenarios are cached individually: changing one comparison vaccination
rate only simulates that scenario (the others are identical, because each
scenario uses the same seed whatever the other rates are).

Browser engines (JavaScript) produce the same structure in
assets/measles_models.js + assets/engine_callbacks.js.
"""
import contextlib
import copy
import json
import sys
import threading
import time
from collections import OrderedDict
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
from randomgen import PCG64

import measles_efficiency
import measles_single_population as msp

_ABM_DIR = Path(__file__).resolve().parents[1] / "abm"
sys.path.insert(0, str(_ABM_DIR))
import numba  # noqa: E402
from measles_abm import run_abm  # noqa: E402
from seir_numba import seir_simulate  # noqa: E402

_PARALLEL_LOCK = threading.Lock()

# key -> (label, model, where)
ENGINES = {
    "seir_py":          ("Compartmental · Python/NumPy (server) — current dashboard", "seir", "server"),
    "seir_numba":       ("Compartmental · Python/Numba (server)", "seir", "server"),
    "seir_js":          ("Compartmental · JavaScript (browser)", "seir", "browser"),
    "abm_numba":        ("ABM · Python/Numba, 1 thread (server)", "abm", "server"),
    "abm_numba_par":    ("ABM · Python/Numba, all cores (server)", "abm", "server"),
    "abm_js":           ("ABM · JavaScript, 1 thread (browser)", "abm", "browser"),
    "abm_js_workers":   ("ABM · JavaScript, Web Workers (browser)", "abm", "browser"),
}
SERVER_ENGINES = [k for k, v in ENGINES.items() if v[2] == "server"]
DEFAULT_ENGINE = "abm_numba_par"

# ABM settings shown in the testing panel
# ---------------------------------------
# School structure. The structured school spreads less at the same beta
# (infections saturate within classrooms), so beta is multiplied by a factor
# calibrated (8000 simulations, abm/benchmark.calibrate_beta) so that the mean
# outbreak size matches the well-mixed school at 85% coverage. The factor
# depends on the period distributions.
ABM_STRUCTURES = {
    "well_mixed": {"mixing_weights": (0.0, 0.0, 1.0)},
    "school": {"mixing_weights": (0.5, 0.2, 0.3)},
}
ABM_SCHOOL_BETA_MULTIPLIER = {"exponential": 1.22, "natural_history": 1.20}

# Period distributions.
# - exponential: the dashboard SEIR. The 5-day infectious period is the time
#   infectious at school, i.e. it already ends with isolation; a case is
#   "detected" (contacts quarantined) when it ends. The isolation option does
#   not apply.
# - natural_history: incubation (infection -> prodromal symptoms = start of
#   infectiousness) gamma, mean = dashboard incubation period (10.5 d),
#   truncated to [5, 18] d; infectious 8 d on average (truncated to [6, 10]),
#   rash at the mid-point, detection and isolation 1 day after rash onset.
#   R0 is the number of infections a case causes in 5 contagious days at
#   school (4 d before rash + 1 d): beta = R0 / R0_DAYS. The dashboard's
#   "contagious days at school" input sets when cases are detected and sent
#   home (detection delay after the rash, so its mean time at school is the
#   input), so R grows about linearly with it: ~R0 x days / 5, up to ~R0 x 8 / 5
#   when cases are never sent home before they stop being contagious.
#   Gamma shapes: 98% of the untruncated distribution inside the bounds
#   (incubation SD 3.0 d, infectious SD 1.0 d).
ABM_PERIODS = {
    "exponential": {"incubation_shape": 1.0, "infectious_shape": 1.0,
                    "rash_fraction": 1.0, "detection_delay_days": 0.0},
    "natural_history": {"incubation_shape": 12.0, "incubation_min_days": 5.0,
                        "incubation_max_days": 18.0,
                        "infectious_period": 8.0, "infectious_shape": 64.0,
                        "infectious_min_days": 6.0, "infectious_max_days": 10.0,
                        "rash_fraction": 0.5, "detection_delay_days": 1.0,
                        "isolation_effectiveness": 1.0},
}
# Contagious days at school that R0 refers to (see natural_history above)
R0_DAYS = 5.0
ABM_QUARANTINE = {"none": None, "class": 0, "grade": 1, "school": 2}
SCENARIO_GROUPS_ABM = ["none", "class", "grade", "school", "pep"]
PEP_SETTING_KEYS = ("pep_scope", "pep_uptake", "pep_effectiveness", "pep_skip_quarantine")
ABM_SETTINGS_DEFAULT = {"structure": "school", "periods": "natural_history",
                        "isolation": True, "quarantine": "none", "quarantine_days": 21.0,
                        # PEP group only (see measles_abm.DEFAULT_ABM_PARAMS)
                        "pep_scope": "school", "pep_uptake": 0.5, "pep_effectiveness": 0.83,
                        "pep_skip_quarantine": True}


SCENARIO_CACHE_SIZE = 128
# Parameters that do not change the simulation of a scenario: the scenario has
# its own vaccination rate, and the threshold is applied to the results.
NOT_IN_CACHE_KEY = ("vax_prop", "threshold_values")


def _typed(params_dict: Mapping) -> dict:
    """Scalar model parameters with fixed types. Values that went through the
    browser come back as JSON numbers (15.0 -> 15), and Numba compiles a new
    specialization for each argument-type combination (seconds)."""
    return {
        "R0": float(params_dict["R0"]),
        "incubation_period": float(params_dict["incubation_period"]),
        "infectious_period": float(params_dict["infectious_period"]),
        "relative_infectiousness_vaccinated": float(params_dict["relative_infectiousness_vaccinated"]),
        "vaccine_efficacy": float(params_dict["vaccine_efficacy"]),
        "population": int(params_dict["population"][0]),
        "I0": int(params_dict["I0"][0]),
        "sim_duration_days": int(params_dict["sim_duration_days"]),
        "time_step_days": float(params_dict["time_step_days"]),
    }


def school_structure(params_dict: Mapping) -> dict:
    """Number of grades, class size and mixing weights (class, grade, school)
    from the dashboard parameters; defaults (measles_abm / ABM_STRUCTURES)
    for keys that are absent. Weights are entered as integer percentages."""
    out = {}
    if params_dict.get("n_grades") is not None:
        out["n_grades"] = int(params_dict["n_grades"])
    if params_dict.get("class_size") is not None:
        out["class_size"] = int(params_dict["class_size"])
    if params_dict.get("mixing_weights_pct") is not None:
        out["mixing_weights"] = tuple(float(w) / 100 for w in params_dict["mixing_weights_pct"])
    return out


def abm_params(params_dict: Mapping, vax_rate_pct: float, abm_settings: dict | None) -> dict:
    """Dashboard parameters + testing-panel ABM settings -> measles_abm params.
    (Mirrored in assets/engine_callbacks.js for the browser engines.)"""
    s = {**ABM_SETTINGS_DEFAULT, **(abm_settings or {})}
    q = ABM_QUARANTINE[s["quarantine"]]
    pep = bool(s.get("pep", False))
    p = _typed(params_dict)
    periods = ABM_PERIODS[s["periods"]]
    out = {
        **p,
        "vax_prop": vax_rate_pct / 100,
        **ABM_STRUCTURES[s["structure"]],
        "beta_multiplier": ABM_SCHOOL_BETA_MULTIPLIER[s["periods"]]
        if s["structure"] == "school" else 1.0,
        "beta_days": p["infectious_period"],
        **periods,
        "isolation": bool(s["isolation"]) and s["periods"] != "exponential",
        "quarantine": q is not None,
        "quarantine_scope": 0 if q is None else q,
        "quarantine_days": float(s["quarantine_days"]),
        # PEP is offered to the students of the selected scope (class, grade
        # or whole school) of each detected case
        "pep": pep,
        "pep_scope": ABM_QUARANTINE[s["pep_scope"]] if pep else 0,
        "pep_uptake": float(s["pep_uptake"]) if pep else 0.0,
        "pep_effectiveness": float(s["pep_effectiveness"]),
        "pep_skip_quarantine": bool(s["pep_skip_quarantine"]),
    }
    # school structure entered in the dashboard (epidemic parameters)
    if s["structure"] == "school":
        out.update(school_structure(params_dict))
    # natural history: R0 refers to R0_DAYS days at school, and the dashboard
    # "contagious days at school" sets the detection time (mean rash time
    # rash_fraction x infectious period, then the delay)
    if s["periods"] == "natural_history":
        out["beta_days"] = R0_DAYS
        out["detection_delay_days"] = p["infectious_period"] \
            - periods["rash_fraction"] * periods["infectious_period"]
    # dashboard incubation period outside the truncation bounds: widen them
    if "incubation_min_days" in out:
        out["incubation_min_days"] = min(out["incubation_min_days"], 0.5 * p["incubation_period"])
        out["incubation_max_days"] = max(out["incubation_max_days"], 1.5 * p["incubation_period"])
    return out


def _ms(t0: float) -> float:
    return round(1000 * (time.perf_counter() - t0), 1)


def _list(x):
    return None if x is None else np.asarray(x).tolist()


def _run_scenario(engine: str, params_dict: Mapping, rate: float, abm_settings: dict | None,
                  n_reps: int, n_curves: int, seed: int) -> dict:
    """One vaccination scenario (+ outbreak curves if n_curves > 0)."""
    curves = curve_new_total = curves_ms = None
    q_days = n_q = n_pep = None

    if engine == "seir_py":
        if n_curves:
            # Exactly what the production dashboard does: curves from a
            # separate 20-simulation run of the object-oriented model.
            t0 = time.perf_counter()
            graph_params: Any = dict(copy.deepcopy(params_dict))
            graph_params["simulation_seed"] = seed
            graph_params["vax_prop"] = [rate / 100]
            exp = msp.DashboardExperiment(graph_params, n_curves)
            curves = exp.ma7_num_infected.data  # already a 7-day moving average
            curve_new_total = exp.total_new_cases.data
            curves_ms = _ms(t0)
        t0 = time.perf_counter()
        p: Any = dict(copy.deepcopy(params_dict))
        p["vax_prop"] = [rate / 100]
        sampler = measles_efficiency.build_transition_sampler(
            np.random.Generator(PCG64(seed=seed)))
        u, v, first, last = measles_efficiency.compute_new_infections(
            p, sampler, n_reps, return_detection_days=True)
        ms = _ms(t0)
        curves_are_ma7 = True

    elif engine == "seir_numba":
        p = _typed(params_dict)
        t0 = time.perf_counter()
        u, v, c, first, last = seir_simulate(
            n_reps, seed % 2**32, p["population"], p["I0"], rate / 100, p["R0"],
            p["incubation_period"], p["infectious_period"],
            p["relative_infectiousness_vaccinated"], p["vaccine_efficacy"],
            p["time_step_days"], p["sim_duration_days"], n_curves)
        ms = _ms(t0)
        if n_curves:
            curves, curve_new_total = c, (u + v)[:n_curves]
        curves_are_ma7 = False

    elif engine in ("abm_numba", "abm_numba_par"):
        parallel = engine == "abm_numba_par"
        prm = abm_params(params_dict, rate, abm_settings)
        # Numba's default thread pool ("workqueue") aborts the whole process
        # if two threads launch parallel kernels at once, which happens when
        # the server handles overlapping requests. Run them one at a time;
        # the timer starts after any wait so the timing is compute only.
        with _PARALLEL_LOCK if parallel else contextlib.nullcontext():
            t0 = time.perf_counter()
            r = run_abm(prm, n_reps, seed=seed, n_curve_reps=n_curves, parallel=parallel)
            ms = _ms(t0)
        u, v = r["new_unvax"], r["new_vax"]
        first, last = r["first_detect_day"], r["last_detect_day"]
        # always "simulated": zeros without quarantine -> no quarantine cost
        q_days, n_q = r["quarantine_days"], r["n_quarantined"]
        if prm["pep"]:
            n_pep = r["n_pep_doses"]
        if n_curves:
            curves = r["curves"]
            curves[:, 0] = params_dict["I0"][0]
            curve_new_total = (u + v)[:n_curves]
        curves_are_ma7 = False

    else:
        raise ValueError(f"not a server engine: {engine}")

    return {
        "scenario": {"vax_rate_pct": rate, "new_unvax": _list(u), "new_vax": _list(v),
                     "first_detect_day": _list(first), "last_detect_day": _list(last),
                     "quarantine_days": _list(q_days), "n_quarantined": _list(n_q),
                     "n_pep_doses": _list(n_pep)},
        "curves": _list(curves), "curve_new_total": _list(curve_new_total),
        "curves_are_ma7": curves_are_ma7, "curves_ms": curves_ms, "ms": ms,
    }


_cache: OrderedDict = OrderedDict()
_cache_lock = threading.Lock()


def _cached_scenario(key_parts: list, compute):
    key = json.dumps(key_parts, sort_keys=True, default=str)
    with _cache_lock:
        if key in _cache:
            _cache.move_to_end(key)
            return _cache[key], True
    value = compute()
    with _cache_lock:
        _cache[key] = value
        while len(_cache) > SCENARIO_CACHE_SIZE:
            _cache.popitem(last=False)
    return value, False


def scenario_runs(model: str, vax_rates_pct: list[float], settings: dict | None) -> list[dict]:
    """The scenario grid, starting with the settings' quarantine at the
    current rate (mirrored in assets/engine_callbacks.js). Each run: rate,
    rate_index, group and the ABM settings to simulate with (None for
    compartmental engines). The app finds scenarios by group and rate, not by
    position."""
    if model != "abm":
        return [{"rate": r, "rate_index": k, "group": None, "settings": None}
                for k, r in enumerate(vax_rates_pct)]
    sel = settings["quarantine"]
    runs = []
    for group in SCENARIO_GROUPS_ABM:
        st = group_settings(settings, group)
        for k, r in enumerate(vax_rates_pct):
            runs.append({"rate": r, "rate_index": k, "group": group, "settings": st})
    base = next(i for i, x in enumerate(runs) if x["group"] == sel and x["rate_index"] == 0)
    return [runs[base]] + runs[:base] + runs[base + 1:]


def group_settings(settings: dict | None, group: str | None) -> dict | None:
    """ABM settings of one scenario group (None for compartmental engines).
    PEP settings are only kept for the PEP group, so that changing them does
    not invalidate the cached quarantine scenarios."""
    if group is None or settings is None:
        return None
    if group == "pep":
        return {**settings, "pep": True}
    return {**{k: v for k, v in settings.items() if k not in PEP_SETTING_KEYS}, "quarantine": group}


def _cache_key(engine: str, params_dict: Mapping, rate: float, st: dict | None, n_reps: int,
               n_curves: int, seed: int, rerun: int = 0) -> list:
    key_params = {k: v for k, v in params_dict.items() if k not in NOT_IN_CACHE_KEY}
    return [engine, key_params, st, float(rate), n_reps, n_curves, seed, rerun]


def _simulate(engine: str, params_dict: Mapping, rate: float, st: dict | None, n_reps: int,
              n_curves: int, seed: int, rerun: int = 0, use_cache: bool = True):
    """(result of _run_scenario, whether it came from the cache)."""
    compute = lambda: _run_scenario(engine, params_dict, rate, st, n_reps, n_curves, seed)  # noqa: E731
    if not use_cache:
        return compute(), False
    return _cached_scenario(_cache_key(engine, params_dict, rate, st, n_reps, n_curves, seed, rerun),
                            compute)


def _request_keys(engine: str, params_dict: Mapping, vax_rates_pct: list[float], abm_settings: dict,
                  n_reps: int, n_curves: int, seed: int, rerun: int = 0) -> list[str]:
    """Cache keys of the scenarios run_server_engine simulates for these arguments."""
    model = ENGINES[engine][1]
    settings = {**ABM_SETTINGS_DEFAULT, **abm_settings} if model == "abm" else None
    return [json.dumps(_cache_key(engine, params_dict, run["rate"], run["settings"], n_reps, n_curves,
                                  seed, rerun), sort_keys=True, default=str)
            for run in scenario_runs(model, vax_rates_pct, settings)]


def is_cached(engine: str, *args, **kwargs) -> bool:
    """Whether run_server_engine(engine, *args) would only read the cache."""
    if engine not in SERVER_ENGINES:
        return False
    keys = _request_keys(engine, *args, **kwargs)
    with _cache_lock:
        return all(k in _cache for k in keys)


# Saved results (see app_prerender.py): the default page's scenarios are
# simulated once (when the Docker image is built) and read by every worker,
# instead of being simulated again in each one. The file is only used with the
# model code it was made with.
_MODEL_FILES = [Path(__file__).with_name("model_engines.py"), Path(__file__).with_name("measles_efficiency.py"),
                Path(__file__).with_name("measles_single_population.py"),
                _ABM_DIR / "measles_abm.py", _ABM_DIR / "seir_numba.py"]


def model_fingerprint() -> str:
    import hashlib
    h = hashlib.sha256(f"{np.__version__} {numba.__version__}".encode())
    for f in _MODEL_FILES:
        if f.exists():
            h.update(f.name.encode() + f.read_bytes())
    return h.hexdigest()


def save_scenarios(path: Path, engine: str, *args, **kwargs) -> None:
    """Saves the cached scenarios of one run_server_engine call."""
    import pickle
    keys = _request_keys(engine, *args, **kwargs)
    with _cache_lock:
        items = {k: _cache[k] for k in keys if k in _cache}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(pickle.dumps({"fingerprint": model_fingerprint(), "items": items}))
    tmp.replace(path)


def load_scenarios(path: Path) -> int:
    """Puts saved scenarios in the cache: number loaded (0 if the file is
    missing, unreadable or made with other model code)."""
    import pickle
    try:
        saved = pickle.loads(path.read_bytes())
    except (OSError, pickle.UnpicklingError, EOFError, AttributeError, ValueError):
        return 0
    if not isinstance(saved, dict) or saved.get("fingerprint") != model_fingerprint():
        return 0
    with _cache_lock:
        for k, v in saved["items"].items():
            _cache[k] = v
            _cache.move_to_end(k)
        while len(_cache) > SCENARIO_CACHE_SIZE:
            _cache.popitem(last=False)
    return len(saved["items"])


def _scenario_dict(r: dict, group: str | None, rate_index: int | None, st: dict | None) -> dict:
    return {**r["scenario"], "rate_index": rate_index, "group": group,
            "quarantine": st["quarantine"] if st else None, "pep": group == "pep",
            "curves": r["curves"], "curves_are_ma7": r["curves_are_ma7"],
            "curve_new_total": r["curve_new_total"]}


def simulate_request_scenario(req: dict, group: str | None, rate: float) -> dict:
    """One scenario of a sim_request (app_engines), at any vaccination rate:
    used by the main-tab graphs that have their own rate and response. From
    the cache when the main grid (or an earlier call) already simulated it.
    Browser engines use the server engine of the same model."""
    engine = req["engine"]
    model = ENGINES[engine][1]
    if engine not in SERVER_ENGINES:
        engine = "abm_numba_par" if model == "abm" else "seir_numba"
    if model != "abm":
        group = None
    st = group_settings({**ABM_SETTINGS_DEFAULT, **req["abm_settings"]}, group)
    r, _ = _simulate(engine, req["params"], rate, st, req["n_reps"], req["n_curves"], req["seed"],
                     req.get("rerun", 0))
    return _scenario_dict(r, group, None, st)


def run_server_engine(engine: str, params_dict: Mapping, vax_rates_pct: list[float],
                      abm_settings: dict, n_reps: int, n_curves: int, seed: int,
                      rerun: int = 0, use_cache: bool = True) -> dict:
    """`rerun` is part of the cache key: the re-run button recomputes everything."""
    t_start = time.perf_counter()
    model = ENGINES[engine][1]
    settings = {**ABM_SETTINGS_DEFAULT, **abm_settings} if model == "abm" else None
    runs = scenario_runs(model, vax_rates_pct, settings)
    results, reused = [], []
    for run in runs:
        # curves for every scenario: the graphs can show any of them
        r, hit = _simulate(engine, params_dict, run["rate"], run["settings"], n_reps, n_curves,
                           seed, rerun, use_cache)
        results.append(r)
        reused.append(hit)
    scenarios = [_scenario_dict(r, run["group"], run["rate_index"], run["settings"])
                 for r, run in zip(results, runs)]

    return {
        "engine": engine,
        "scenarios": scenarios,
        "timing": {"total_ms": _ms(t_start), "curves_ms": (sum(r["curves_ms"] for r in results)
                                                 if results[0]["curves_ms"] is not None else None),
                   "scenario_ms": [r["ms"] for r in results], "reused": reused,
                   "threads": numba.get_num_threads() if engine == "abm_numba_par" else 1,
                   "where": "server", "n_reps": n_reps},
    }


def warm_up():
    """Load / compile the Numba kernels at startup so timings exclude JIT."""
    t0 = time.perf_counter()
    params = {**msp.DEFAULT_MSP_PARAMS, "population": [100]}
    for engine in SERVER_ENGINES:
        if engine != "seir_py":
            for periods in ABM_PERIODS:
                run_server_engine(engine, params, [80.0], {**ABM_SETTINGS_DEFAULT, "periods": periods},
                                  2, 1, 1, use_cache=False)
    return time.perf_counter() - t0
