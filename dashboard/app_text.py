"""
Wording and number formats shared by both tabs, so that the same thing always
has the same name.
"""
import math

# Outcome key (cost_model.compute_outbreak_costs) -> label in the menus
OUTCOMES = {
    "total_school_days_missed": "school days missed",
    "cost_total": "estimated economic impact",
    "cases": "cases",
    "hospitalizations": "hospitalizations",
    "outpatient_visits": "doctor visits",
    "total_caregiver_work_days_lost": "caregiver workdays missed",
}
MONEY_OUTCOMES = {"cost_total"}

# Outbreak response (scenario group of model_engines) -> label
STRATEGIES = {
    "none": "No intervention",
    "class": "Classmates quarantined",
    "grade": "Grade quarantined",
    "school": "Whole school quarantined",
    "pep": "Vaccination after exposure",
}
DEFAULT_STRATEGY = "none"


def capitalize(text: str) -> str:
    return text[:1].upper() + text[1:]


def strategy_label(group: str | None, pep_quarantine: str | None = None) -> str:
    """Name of a response. Vaccination after exposure can be combined with a
    quarantine (details tab); the name then says so. group None: the
    compartmental model, which does not simulate responses."""
    if group is None:
        return "No intervention"
    if group == "pep":
        return f"{STRATEGIES['pep']}, " + \
            ("no quarantine" if pep_quarantine in (None, "none") else STRATEGIES[pep_quarantine].lower())
    return STRATEGIES[group]


PEP_SCOPES = {"class": "the classmates of the case", "grade": "the grade of the case",
              "school": "the whole school"}
PEP_QUARANTINES = {"class": "Unvaccinated classmates of the case", "grade": "Unvaccinated students of the case's grade",
                   "school": "All unvaccinated students"}


def pep_description(quarantine, scope, uptake, effectiveness, skip_quarantine) -> str:
    """What the "vaccination after exposure" response assumes, from its
    settings in the details tab (empty inputs: not described)."""
    if scope not in PEP_SCOPES or uptake is None or effectiveness is None:
        return ""
    text = (f"Vaccination after exposure: each time a case is found, unvaccinated students in "
            f"{PEP_SCOPES[scope]} are offered an MMR dose. {uptake:g}% accept, and the dose protects "
            f"{effectiveness:g}% of those who accept. ")
    if quarantine in PEP_QUARANTINES:
        text += f"{PEP_QUARANTINES[quarantine]} are also quarantined" + \
            (", except those who accept a dose. " if skip_quarantine else ". ")
    else:
        text += "Nobody is quarantined. "
    return text + "Sick students stay home. These assumptions can be changed in Details & assumptions."


def round_rate(x: float) -> float:
    """Vaccination rate (%) to 0.1, halves up like Math.round in
    assets/engine_callbacks.js (Python's round would turn 92.25 into 92.2)."""
    return math.floor(10 * x + 0.5) / 10


def vaccinated_count(population: int, rate_pct: float) -> int:
    """Number of vaccinated students in the simulations: the rate is used to
    0.1% (round_rate), and the count rounded down, in whole numbers so that
    29% of 100 is 29 (the model, measles_abm.run_abm, and the browser models
    use floor(N x rate) the same way)."""
    return population * int(math.floor(10 * rate_pct + 0.5)) // 1000


def rate_too_high(rate_pct: float, population, I0) -> str:
    """Message if a vaccination rate leaves fewer unvaccinated students than
    the students infected at the start (they are unvaccinated), else ""."""
    if not isinstance(population, int) or not isinstance(I0, int) or population < 1:
        return ""
    if population - vaccinated_count(population, rate_pct) >= I0:
        return ""
    return ("Too high: every student is vaccinated" if I0 == 1 else
            f"Too high: fewer than {I0} unvaccinated students")


def range_text(lo, hi) -> str:
    return f"{lo}" if lo == hi else f"{lo}–{hi}"


def rate_text(x: float) -> str:
    return f"{x:g}%"


def _significant(x: float, digits: int = 2) -> float:
    if x == 0:
        return 0.0
    step = 10 ** (math.floor(math.log10(abs(x))) - digits + 1)
    return round(x / step) * step


def rounded_average(x: float, money: bool = False) -> str:
    """Main-tab table: two significant digits, at most one decimal."""
    if money:
        return f"${_significant(x):,.0f}"
    if 0 < x < 0.05:
        return "less than 0.1"
    return f"{x:.1f}" if x < 9.95 else f"{_significant(x):,.0f}"


def rounded_bound(x: float, money: bool = False) -> str:
    """Ends of a range: whole numbers."""
    if money:
        return f"${_significant(x):,.0f}"
    return f"{x:.0f}" if x < 10 else f"{_significant(x):,.0f}"


def bar_value(x: float, money: bool = False) -> str:
    """Value at the end of a bar: a little more precise than the table, so
    that bars of different lengths show different numbers."""
    if money:
        step = 1000 if x >= 10_000 else 100 if x >= 1000 else 1
        return f"${step * round(x / step):,.0f}"
    if 0 < x < 0.05:
        return "less than 0.1"
    return f"{x:.1f}" if x < 9.95 else f"{x:,.0f}"
