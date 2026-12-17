# Measles school outbreak simulator: costs and agent-based model

Test version of the [epiENGAGE measles outbreak simulator](https://epiengage-measles.tacc.utexas.edu/)
with two tabs:

- **Your school**: chance and size of an outbreak, average hospitalizations, missed days and economic
  impact, comparisons of vaccination rates and outbreak responses, and outbreak curves. "Copy link"
  saves the settings in a link, and "Print summary" prints one page.
- **Details & assumptions**: any simulated scenario, costs by type, full comparison table, cost
  settings, model description and data sources.

It uses an agent-based model (classes / grades / school, measles natural history, isolation and
quarantine). A hidden panel (`SHOW_TESTING_PANELS` in `dashboard/app.py`) switches between simulation
engines (compartmental vs agent-based, Python vs JavaScript).

## Create the environment

You need [uv](https://docs.astral.sh/uv/getting-started/installation/), which also installs
Python if needed (Python 3.11 or later). From the repository root:

```bash
uv sync
```

This creates `.venv/` with the exact package versions in `uv.lock`.

## Run the app

```bash
cd dashboard
uv run python app.py
```

Then open <http://localhost:8050>. The app must be started from the `dashboard` folder
(it reads its data files from there). The first launch takes longer because Numba compiles
the simulation code; the compiled code is cached for later launches.

## Run the tests

```bash
cd dashboard
uv run pytest tests_cost_model.py tests_model_engines.py tests_callbacks.py tests_main_tab.py
```

## Where things are

| Path | Contents |
| --- | --- |
| `dashboard/app.py` | Dash app (main file): page, school lookup, details tab callbacks |
| `dashboard/app_main_tab.py` | Main tab: summary table, graphs and their menus |
| `dashboard/app_share.py` | Shareable link |
| `dashboard/app_text.py` | Names of outcomes and responses, number formats |
| `dashboard/cost_parameters.toml` | Default cost parameters, with sources |
| `dashboard/cost_model.py` | Cost calculations |
| `dashboard/model_engines.py`, `dashboard/app_engines.py` | Simulation engines and the engine panel |
| `dashboard/assets/` | JavaScript engines (run in the browser) |
| `abm/measles_abm.py` | Agent-based model (Numba) |
| `PLAN.md` | Design notes, validation and benchmark results |

`dashboard/README.md` is the README of the original dashboard (Docker deployment).
