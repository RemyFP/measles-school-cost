// Clientside (browser) callbacks for the model-engine testing panel.
// Registered in app_engines.py with ClientsideFunction("engines", <name>).
//
//   build_request : collects the inputs into one "sim_request" and starts the
//                   end-to-end clock (input change -> figure drawn).
//   run_browser   : runs the JavaScript engines (assets/measles_models.js) and
//                   returns the same structure as model_engines.run_server_engine.
//                   Scenarios are cached individually (as on the server), so
//                   changing one comparison rate only simulates that one.
//   end_to_end    : stops the clock once the outbreak figure has been redrawn.
const SCENARIO_CACHE = new Map();   // key -> scenario result (most recent last)
const SCENARIO_CACHE_SIZE = 64;
const toArr = (x) => (x === undefined || x === null ? null : Array.from(x));

window.dash_clientside = Object.assign({}, window.dash_clientside, {
  engines: {
    // args: rerun clicks, params, valid, engine, structure, periods, isolation,
    //       quarantine, quarantine length, PEP scope, PEP uptake (%), PEP effectiveness (%),
    //       PEP skip quarantine, nReps, comparison rates (list), config (State, last).
    // Comparison rates that are empty, out of range or repeated are skipped.
    build_request: function (...args) {
      const config = args.pop();
      const [rerun, params, valid, engine, structure, periods, isolation, quarantine,
             qDays, pepScope, pepUptake, pepEff, pepSkip, nReps, gridRates] = args;
      const cfRates = gridRates || [];
      const num = (x, dflt, lo, hi) =>
        (x === null || x === undefined || x === "" || isNaN(x) || x < lo || x > hi ? dflt : Number(x));
      const d = config.abm_settings_default;
      window.__measlesT0 = performance.now();
      const base = 100 * params.vax_prop[0];
      const rates = [Math.round(10 * base) / 10];
      // a rate that leaves fewer unvaccinated students than the initial cases
      // is not run (as app_text.rate_too_high; the graphs show a message)
      const N = params.population[0], I0 = params.I0[0];
      const tooHigh = (rate) => Number.isInteger(N) && Number.isInteger(I0) && N >= 1
        && N - Math.floor(N * Math.round(10 * rate) / 1000) < I0;
      cfRates.forEach((r) => {
        if (r === null || r === undefined || r === "" || isNaN(r) || r < 0 || r > 100) return;
        const rate = Math.round(10 * Number(r)) / 10;
        if (!rates.includes(rate) && !tooHigh(rate)) rates.push(rate);
      });
      window.__measlesRequestId = (window.__measlesRequestId || 0) + 1;
      const req = {
        request_id: window.__measlesRequestId,
        engine: engine, valid: valid, params: params, vax_rates_pct: rates,
        abm_settings: { structure: structure, periods: periods,
                        isolation: (isolation || []).includes("on"), quarantine: quarantine,
                        quarantine_days: num(qDays, d.quarantine_days, 1, 60),
                        pep_scope: ["class", "grade", "school"].includes(pepScope) ? pepScope : d.pep_scope,
                        pep_uptake: num(pepUptake, 100 * d.pep_uptake, 0, 100) / 100,
                        pep_effectiveness: num(pepEff, 100 * d.pep_effectiveness, 0, 100) / 100,
                        pep_skip_quarantine: (pepSkip || []).includes("on") },
        n_reps: Number(nReps), n_curves: config.n_curves, seed: config.seed,
        is_browser: config.browser_engines.includes(engine), rerun: rerun || 0,
      };
      // Requests that only differ by their comparison rates share a "base": the
      // main tab is not dimmed while they run (ui.updating), since only the
      // comparison rows of graph 1 change, and those are simulated first.
      const prev = window.__measlesLastRequest;
      const same = (r) => JSON.stringify(Object.assign({}, r, { request_id: 0, vax_rates_pct: r.vax_rates_pct[0] }));
      window.__measlesBase = window.__measlesBase || {};
      window.__measlesBase[req.request_id] =
        prev && same(prev) === same(req) ? window.__measlesBase[prev.request_id] : req.request_id;
      window.__measlesLastRequest = req;
      return req;
    },

    run_browser: async function (req, config) {
      if (!req || !req.valid || !req.is_browser) return window.dash_clientside.no_update;
      const M = window.MeaslesModels;
      const p = req.params;
      const model = config.engine_model[req.engine];
      const useWorkers = req.engine === "abm_js_workers";
      const nWorkers = useWorkers ? M.maxWorkers() : 1;
      const seed = req.seed % 2 ** 31;

      // model parameters for one set of ABM settings (same mapping as model_engines.abm_params)
      const buildCommon = (s) => {
        const common = {
          R0: p.R0, incubation_period: p.incubation_period, infectious_period: p.infectious_period,
          relative_infectiousness_vaccinated: p.relative_infectiousness_vaccinated,
          vaccine_efficacy: p.vaccine_efficacy, population: p.population[0], I0: p.I0[0],
          sim_duration_days: p.sim_duration_days, time_step_days: p.time_step_days,
        };
        if (model === "abm") {
          const q = config.abm_quarantine[s.quarantine];
          Object.assign(common, config.abm_structures[s.structure], {
            beta_multiplier: s.structure === "school" ? config.abm_school_beta[s.periods] : 1.0,
            beta_days: p.infectious_period,
          }, config.abm_periods[s.periods], {
            isolation: s.isolation && s.periods !== "exponential",
            quarantine: q !== null, quarantine_scope: q === null ? 0 : q,
            quarantine_days: s.quarantine_days,
            // PEP is offered to the selected scope (class, grade, whole school)
            pep: !!s.pep, pep_scope: s.pep ? config.abm_quarantine[s.pep_scope] : 0,
            pep_uptake: s.pep ? s.pep_uptake : 0.0,
            pep_effectiveness: s.pep_effectiveness,
            pep_skip_quarantine: s.pep_skip_quarantine,
          });
          // natural history: R0 refers to r0_days at school, and "contagious days
          // at school" sets the detection time (as model_engines.abm_params)
          if (s.periods === "natural_history") {
            const per = config.abm_periods[s.periods];
            common.beta_days = config.r0_days;
            common.detection_delay_days = p.infectious_period - per.rash_fraction * per.infectious_period;
          }
          // school structure entered in the dashboard (as model_engines.school_structure)
          if (s.structure === "school") {
            if (p.n_grades != null) common.n_grades = Math.round(p.n_grades);
            if (p.class_size != null) common.class_size = Math.round(p.class_size);
            if (p.mixing_weights_pct != null) common.mixing_weights = p.mixing_weights_pct.map((w) => w / 100);
          }
          common.mixing_weights = Array.from(common.mixing_weights);
          if (common.incubation_min_days !== undefined) {
            common.incubation_min_days = Math.min(common.incubation_min_days, 0.5 * p.incubation_period);
            common.incubation_max_days = Math.max(common.incubation_max_days, 1.5 * p.incubation_period);
          }
        }
        return common;
      };

      // scenario grid, base scenario first (as model_engines.scenario_runs)
      const sel = req.abm_settings.quarantine;
      let runs = [];
      if (model === "abm") {
        config.scenario_groups.forEach((g) => req.vax_rates_pct.forEach((rate, k) =>
          runs.push({ rate: rate, rate_index: k, group: g, q: g === "pep" ? sel : g, pep: g === "pep" })));
        const b = runs.findIndex((x) => x.group === sel && x.rate_index === 0);
        runs = [runs[b]].concat(runs.slice(0, b), runs.slice(b + 1));
      } else {
        runs = req.vax_rates_pct.map((rate, k) => ({ rate: rate, rate_index: k, group: null, q: null, pep: false }));
      }

      const tStart = performance.now();
      const scenarios = [], scenarioMs = [], reused = [];
      let workersStarted = false;
      for (let i = 0; i < runs.length; i++) {
        const rate = runs[i].rate;
        const common = buildCommon(Object.assign({}, req.abm_settings,
                                                 { quarantine: runs[i].q || sel, pep: runs[i].pep }));
        const prm = Object.assign({}, common, { vax_prop: rate / 100 });
        // curves for every scenario: the top graph can show any of them
        const nCurves = req.n_curves;
        const key = JSON.stringify([req.engine, prm, req.n_reps, seed, nCurves, req.rerun]);
        let entry = SCENARIO_CACHE.get(key);
        reused.push(entry !== undefined);
        if (entry === undefined) {
          const t0 = performance.now();
          let r;
          if (useWorkers) {
            r = await M.runParallel(model, prm, req.n_reps, seed, nCurves, nWorkers);
            workersStarted = workersStarted || r.workersStarted;
          } else {
            r = (model === "abm" ? M.runABM : M.runSEIR)(prm, req.n_reps, seed, 0, nCurves);
          }
          const ms = Math.round(10 * (performance.now() - t0)) / 10;
          const sc = {
            vax_rate_pct: rate, new_unvax: toArr(r.new_unvax), new_vax: toArr(r.new_vax),
            first_detect_day: toArr(r.first_detect_day), last_detect_day: toArr(r.last_detect_day),
            // ABM: always "simulated" (zeros without quarantine -> no quarantine cost)
            quarantine_days: toArr(r.quarantine_days),
            n_quarantined: toArr(r.n_quarantined),
            n_pep_doses: prm.pep ? toArr(r.n_pep_doses) : null,
          };
          sc.curves = r.curves.map((c) => Array.from(c));
          sc.curves_are_ma7 = false;
          sc.curve_new_total = sc.new_unvax.slice(0, nCurves).map((u, k) => u + sc.new_vax[k]);
          entry = { scenario: sc, ms: ms };
        } else {
          SCENARIO_CACHE.delete(key);   // re-insert below = most recently used
        }
        SCENARIO_CACHE.set(key, entry);
        while (SCENARIO_CACHE.size > SCENARIO_CACHE_SIZE) SCENARIO_CACHE.delete(SCENARIO_CACHE.keys().next().value);
        scenarioMs.push(entry.ms);
        scenarios.push(Object.assign({}, entry.scenario, {
          rate_index: runs[i].rate_index, group: runs[i].group, quarantine: runs[i].q,
          pep: runs[i].pep }));
      }
      return {
        engine: req.engine, valid: true, request_id: req.request_id, I0: p.I0[0], threshold: p.threshold_values[0],
        population: p.population[0], quarantine_scope: req.abm_settings.quarantine,
        scenarios: scenarios,
        timing: {
          total_ms: Math.round(10 * (performance.now() - tStart)) / 10, curves_ms: null,
          scenario_ms: scenarioMs, reused: reused, threads: nWorkers, where: "browser", n_reps: req.n_reps,
          workers_started: workersStarted,
        },
      };
    },

    end_to_end: function (figure, simResults) {
      if (!simResults || !simResults.valid || window.__measlesT0 === undefined) return "";
      // wait for the browser to paint the new figure before stopping the clock
      return new Promise((resolve) => requestAnimationFrame(() => setTimeout(() => {
        const ms = performance.now() - window.__measlesT0;
        resolve(`End-to-end (input change → figure drawn, includes network and plotting): ${ms.toFixed(0)} ms`);
      }, 0)));
    },
  },
});
