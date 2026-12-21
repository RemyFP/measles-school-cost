"""
Page sent with its results already in it.

Without this, a page opens with empty graphs and dashes: the browser first
builds the simulation request (engines.build_request), the server simulates
it, sends the results back, and only then are the summary and graphs made.

create_page() (app.py) instead runs the same callbacks here, in Python, when
the request's scenarios are already in the server cache, and puts their
outputs in the page it sends. The browser still runs the usual callbacks once
the page is there: they give the same values, read from the cache.

The default page's scenarios are simulated once and saved
(precomputed/default_scenarios.pkl, written when the Docker image is built),
so every worker has them from the start.
"""
import copy
import json
import math
from pathlib import Path

import dash
import plotly
from dash import _callback

import app_engines
import app_main_tab as mt
from app_text import rate_too_high
from model_engines import is_cached, load_scenarios, save_scenarios, run_server_engine

SAVED_SCENARIOS = Path(__file__).with_name("precomputed") / "default_scenarios.pkl"
# First request of a page (engines.build_request counts from 1): the page's
# summary carries it, so that the results are not shown as "Updating"
FIRST_REQUEST_ID = 1


_ENTRIES = {}


def _registered(func):
    """Dash's record of a callback: inputs, states, outputs. Dash moves them
    from its global list to the app when the server starts."""
    if func not in _ENTRIES:
        maps = [_callback.GLOBAL_CALLBACK_MAP]
        try:
            maps.append(dash.get_app().callback_map)
        except Exception:
            pass
        _ENTRIES[func] = next((entry for m in maps for entry in m.values()
                               if getattr(entry.get("callback"), "__wrapped__", None) is func), None)
    if _ENTRIES[func] is None:
        raise KeyError(f"not a registered callback: {func.__name__}")
    return _ENTRIES[func]


def run_callback(comps: dict, func):
    """Runs a registered server callback on the components of a page
    ({id: component}) and writes its outputs in them, like Dash would."""
    entry = _registered(func)
    values = [copy.deepcopy(getattr(comps[d["id"]], d["property"], None))
              for d in entry["inputs"] + entry["state"]]
    order = entry["inputs_state_indices"]
    args = [values[i] for i in (order if isinstance(order, list) else [order])]
    out = func(*args)
    outputs = entry["output"] if isinstance(entry["output"], list) else [entry["output"]]
    out = out if isinstance(entry["output"], list) else [out]
    for o, value in zip(outputs, out):
        if type(value).__name__ != "NoUpdate":
            setattr(comps[o.component_id], o.component_property, value)


def _as_from_browser(x):
    """What a value looks like once it has been to the browser and back
    (JSON; whole floats become integers), so that cache keys match."""
    def fix(v):
        if isinstance(v, float) and math.isfinite(v) and v.is_integer():
            return int(v)
        if isinstance(v, list):
            return [fix(i) for i in v]
        if isinstance(v, dict):
            return {k: fix(i) for k, i in v.items()}
        return v
    return fix(json.loads(json.dumps(x, cls=plotly.utils.PlotlyJSONEncoder)))


def _js_round(x: float) -> float:
    return math.floor(x + 0.5)


def page_request(comps: dict, request_id: int = FIRST_REQUEST_ID) -> dict:
    """The request engines.build_request (assets/engine_callbacks.js) makes
    from a page: keep both in step (tests_main_tab checks they agree)."""
    def value(i):
        return getattr(comps[i], "value", None)

    def num(x, default, lo, hi):
        bad = x is None or x == "" or (isinstance(x, float) and math.isnan(x)) or not lo <= x <= hi
        return default if bad else x

    config = comps["engine_config"].data
    d = config["abm_settings_default"]
    params = _as_from_browser(comps["dashboard_params"].data)
    rates = [_js_round(10 * 100 * params["vax_prop"][0]) / 10]
    for r in comps["grid_rates"].data or []:
        if r is None or r == "" or not 0 <= r <= 100:
            continue
        rate = _js_round(10 * r) / 10
        if rate not in rates and not rate_too_high(rate, params["population"][0], params["I0"][0]):
            rates.append(rate)
    engine = value("engine_selector")
    pep_scope = value("pep_scope")
    req = {
        "request_id": request_id, "engine": engine, "valid": comps["inputs_are_valid"].data,
        "params": params, "vax_rates_pct": rates,
        "abm_settings": {
            "structure": value("abm_structure"), "periods": value("abm_periods"),
            "isolation": "on" in (value("abm_isolation") or []), "quarantine": value("abm_quarantine"),
            "quarantine_days": num(value("quarantine_length"), d["quarantine_days"], 1, 60),
            "pep_scope": pep_scope if pep_scope in ("class", "grade", "school") else d["pep_scope"],
            "pep_uptake": num(value("pep_uptake"), 100 * d["pep_uptake"], 0, 100) / 100,
            "pep_effectiveness": num(value("pep_effectiveness"), 100 * d["pep_effectiveness"], 0, 100) / 100,
            "pep_skip_quarantine": "on" in (value("pep_skip_quarantine") or [])},
        "n_reps": value("n_reps_selector"), "n_curves": config["n_curves"], "seed": config["seed"],
        "is_browser": engine in config["browser_engines"], "rerun": comps["rerun_button"].n_clicks or 0,
    }
    return _as_from_browser(req)


def _engine_args(req: dict) -> tuple:
    return (req["engine"], req["params"], req["vax_rates_pct"], req["abm_settings"], req["n_reps"],
            req["n_curves"], req["seed"], req.get("rerun", 0))


# Main-tab callbacks whose outputs are put in the page (the details tab is
# hidden when the page opens: its callbacks fill it in meanwhile)
RESULT_CALLBACKS = [mt.update_headline_and_table, mt.update_rates_graph, mt.update_strategies_graph,
                    mt.update_combined_graph, mt.update_curves_graph]


def prerender(comps: dict, input_callbacks: list, compute: bool = False) -> bool:
    """Puts the results in the page (components already copied) when its
    scenarios are in the cache (or always, with compute). Whether it did."""
    for func in input_callbacks:
        run_callback(comps, func)
    req = page_request(comps)
    if not req["valid"] or req["is_browser"] or not (compute or is_cached(*_engine_args(req))):
        return False
    comps["sim_request"].data = req
    comps["sim_results"].data = app_engines.run_server_simulations(req)
    run_callback(comps, mt.update_summary)
    comps["sim_results"].data = None       # large: the browser gets it from its own request
    for func in RESULT_CALLBACKS:
        run_callback(comps, func)
    comps["main_results"].className = "main-results"
    return True


def prepare_default(comps: dict, input_callbacks: list) -> int:
    """Loads (or simulates and saves) the default page's scenarios: number
    loaded from the saved file."""
    loaded = load_scenarios(SAVED_SCENARIOS)
    work = copy.deepcopy(comps)
    for func in input_callbacks:
        run_callback(work, func)
    req = page_request(work)
    args = _engine_args(req)
    if req["valid"] and not req["is_browser"] and not is_cached(*args):
        run_server_engine(*args)
        try:
            save_scenarios(SAVED_SCENARIOS, *args)
        except OSError:
            pass                            # read-only folder: simulated again next time
    return loaded
