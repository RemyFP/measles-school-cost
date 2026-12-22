"""
Shareable link: the inputs are saved in the page's query string, e.g.
  ?state=Texas&county=Hill&school=Abbott+ISD+(Kindergarten)&vaccinated=92.3

- Writing: assets/ui_callbacks.js (build_link), from the list in share_config().
  Only values that differ from the defaults are written, except the main ones
  (`always`), so that a link keeps its meaning if a default changes.
- Reading: parse_link() checks every value (invalid ones are ignored), and
  apply_values() puts them in a copy of the page before it is sent to the
  browser. The page is therefore created with the restored values, and the
  callbacks that fill in inputs automatically (school -> vaccination rate,
  school type -> caregiver shares, ...) do not run and cannot overwrite them.
"""
import copy
import math
from urllib.parse import parse_qs

from app_text import OUTCOMES, STRATEGIES, round_rate
from app_selectors import SELECTOR_DEFAULTS, states_list
from cost_model import COST_PARAM_SPECS, MAX_COUNTERFACTUALS, SCHOOL_TYPES, \
    caregiver_shares, school_day_value, suggested_comparison_rates


def number(lo, hi, integer=False):
    def parse(text):
        x = float(text)
        if not (math.isfinite(x) and lo <= x <= hi and (not integer or x.is_integer())):
            raise ValueError(text)
        return int(x) if x.is_integer() else x
    return parse


def choice(options):
    options = list(options)

    def parse(text):
        if text not in options:
            raise ValueError(text)
        return text
    return parse


def checkbox(text):
    return {"1": ["on"], "0": []}[text]


QUARANTINES = ["none", "class", "grade", "school"]
SCOPES = ["class", "grade", "school"]
_pct = number(0, 100)

# query key -> (component id, parser). Lookup (state, county, school) and
# comparison rates are handled separately.
FIELDS = {
    "students": ("school_size_selector", number(1, 20000, integer=True)),
    "school_type": ("cost_school_type", choice(SCHOOL_TYPES)),
    "infected": ("I0_selector", number(0, 20000, integer=True)),
    "vaccinated": ("vax_rate_selector", _pct),
    "response": ("strategy_selector", choice(STRATEGIES)),
    # graphs
    "g1_outcome": ("g1_outcome", choice(OUTCOMES)),
    "g1_response": ("g1_strategy", choice(STRATEGIES)),
    "g2_outcome": ("g2_outcome", choice(OUTCOMES)),
    "g2_rate": ("g2_rate", _pct),
    "graphs": ("graph_option", choice(["1", "2"])),
    "o2_outcome_a": ("o2_outcome_a", choice(OUTCOMES)),
    "o2_outcome_b": ("o2_outcome_b", choice(OUTCOMES)),
    "curves_rate": ("ts_rate", _pct),
    "curves_response": ("ts_strategy", choice(STRATEGIES)),
    "explore_rate": ("explorer_rate", _pct),
    "explore_response": ("explorer_strategy", choice(STRATEGIES)),
    # disease and transmission assumptions
    "r0": ("R0_selector", number(12, 18)),
    "latent": ("latent_period_selector", number(7, 12)),
    "infectious": ("infectious_period_selector", number(4, 8)),
    "outbreak_size": ("threshold_selector", number(3, 25, integer=True)),
    "ve_infection": ("vaccine_efficacy_selector", number(99, 100)),
    "ve_spread": ("vaccinated_infectiousness_selector", number(75, 100)),
    "quarantine_days": ("quarantine_length", number(1, 60, integer=True)),
    "grades": ("n_grades_selector", number(1, 13, integer=True)),
    "class_size": ("class_size_selector", number(1, 100, integer=True)),
    "mix_class": ("mixing_class_selector", number(0, 100, integer=True)),
    "mix_grade": ("mixing_grade_selector", number(0, 100, integer=True)),
    "mix_school": ("mixing_school_selector", number(0, 100, integer=True)),
    # vaccination after exposure
    "pep_quarantine": ("abm_quarantine", choice(QUARANTINES)),
    "pep_scope": ("pep_scope", choice(SCOPES)),
    "pep_uptake": ("pep_uptake", _pct),
    "pep_effectiveness": ("pep_effectiveness", _pct),
    "pep_skip_quarantine": ("pep_skip_quarantine", checkbox),
    # costs
    **{key: (f"cost_{key}", number(spec["min"], spec["max"]))
       for key, spec in COST_PARAM_SPECS.items()},
}
LOOKUP = {"state": "state_selector", "county": "county_selector", "school": "school_selector"}
ALWAYS = ["students", "infected", "vaccinated", "response"]
# Graph controls that follow the school's settings: only written when they
# differ from them
FOLLOWS = {"g1_response": "response", "g2_rate": "vaccinated",
           "curves_rate": "vaccinated", "curves_response": "response",
           "explore_rate": "vaccinated", "explore_response": "response"}
# Costs filled in from the state or the school type: written whenever one of
# these is chosen, and filled in from them when a link does not have them
AUTO_COSTS = ["school_day_value", "caregiver_work_loss_prob", "quarantine_caregiver_work_loss_prob"]
RATE_IDS = [f"counterfactual_vax_rate_{k}" for k in range(1, MAX_COUNTERFACTUALS + 1)]


def _walk(component):
    yield component
    children = getattr(component, "children", None)
    for child in children if isinstance(children, (list, tuple)) else [children]:
        if hasattr(child, "to_plotly_json"):
            yield from _walk(child)


def components_by_id(page) -> dict:
    return {c.id: c for c in _walk(page) if isinstance(getattr(c, "id", None), str)}


def share_config(page) -> dict:
    """For build_link: query keys in the order of link_ids(), with defaults."""
    comps = components_by_id(page)
    keys = list(LOOKUP) + list(FIELDS)
    ids = list(LOOKUP.values()) + [i for i, _ in FIELDS.values()]
    return {"keys": keys, "defaults": [getattr(comps[i], "value", None) for i in ids],
            "always": ALWAYS, "follows": FOLLOWS, "auto_costs": AUTO_COSTS,
            "compare_default": [comps[i].value for i in RATE_IDS if comps[i].value is not None]}


def link_ids() -> list[str]:
    """Components saved in the link: lookup, fields, then comparison rates."""
    return list(LOOKUP.values()) + [i for i, _ in FIELDS.values()] + RATE_IDS


def parse_link(search: str | None, county_options, school_options) -> dict:
    """{component id: {property: value}} for the valid values of a query string.
    county_options(state), school_options(state, county): lists of choices."""
    query = {k: v[0] for k, v in
             parse_qs((search or "").lstrip("?")[:8000], keep_blank_values=True).items()}
    out = {}
    for key, (component_id, parse) in FIELDS.items():
        if key in query:
            try:
                out[component_id] = {"value": parse(query[key])}
            except (ValueError, KeyError):
                pass

    state, county, school = (query.get(k) for k in LOOKUP)
    if state in states_list:
        counties = county_options(state)
        out["state_selector"] = {"value": state}
        out["county_selector"] = {"options": counties}
        if county in counties:
            schools = school_options(state, county)
            out["county_selector"]["value"] = county
            out["school_selector"] = {"options": schools}
            if school in schools:
                out["school_selector"]["value"] = school

    for key, school_key in FOLLOWS.items():
        school_value = out.get(FIELDS[school_key][0])
        if school_value:
            value = school_value["value"]
            out.setdefault(FIELDS[key][0],
                           {"value": round_rate(value) if school_key == "vaccinated" else value})
    school_type = out.get("cost_school_type", {}).get("value")
    auto = {**({"school_day_value": school_day_value(state)} if "state_selector" in out else {}),
            **(caregiver_shares(school_type) if school_type else {})}
    for key, value in auto.items():
        out.setdefault(FIELDS[key][0], {"value": value})

    if "compare" in query:
        rates = []
        for text in query["compare"].split(","):
            try:
                rates.append(_pct(text))
            except ValueError:
                pass
        rates = rates[:MAX_COUNTERFACTUALS]
        current = out.get("vax_rate_selector", {}).get("value", SELECTOR_DEFAULTS["vax_rate"])
        suggested = suggested_comparison_rates(current)
        n = len(RATE_IDS)
        for i, component_id in enumerate(RATE_IDS):
            out[component_id] = {"value": rates[i] if i < len(rates) else None}
        out["rate_rows"] = {"data": {
            "shown": [i < len(rates) for i in range(n)],
            "edited": [not (i < len(rates) and i < len(suggested) and rates[i] == suggested[i])
                       for i in range(n)]}}
    return out


def link_tab(search: str | None) -> str:
    """Tab a link opens on: "details" or "main" (the default)."""
    tab = parse_qs((search or "").lstrip("?")[:8000]).get("tab", ["main"])[0]
    return tab if tab in ("main", "details") else "main"


def apply_values(page, values: dict):
    """Copy of the page with these component properties."""
    page = copy.deepcopy(page)
    comps = components_by_id(page)
    for component_id, props in values.items():
        for prop, value in props.items():
            setattr(comps[component_id], prop, value)
    return page
