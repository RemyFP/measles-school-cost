// Interface callbacks in the browser (registered with ClientsideFunction("ui", <name>)).
// Parts of the Details tab are computed only while it is shown: changes made
// on the main tab mark them out of date, and they are computed when the tab
// is opened (the data they need is sent to the server only then). reset: new
// results or response (one of resetIds triggered), so the table's default
// columns are chosen again. Sets <key>_trigger.
function detailsGate(key, tab, resetIds) {
  window.__detailsGates = window.__detailsGates || {};
  const g = window.__detailsGates[key] = window.__detailsGates[key] || { stale: false, reset: false, n: 0 };
  const ids = window.dash_clientside.callback_context.triggered.map((t) => t.prop_id.split(".")[0]);
  if (ids.some((i) => i !== "tabs")) g.stale = true;
  if (ids.some((i) => resetIds.includes(i))) g.reset = true;
  if (tab === "details" && g.stale) {
    // set outside the callback graph: an output of the gate would make Dash
    // call the server callback once when the page opens, sending it the data
    window.dash_clientside.set_props(key + "_trigger", { data: { n: ++g.n, reset: g.reset } });
    g.stale = false;
    g.reset = false;
  }
  return window.dash_clientside.no_update;
}

window.dash_clientside = Object.assign({}, window.dash_clientside, {
  ui: {
    // Class of the results: "is-updating" until the summary of the latest request is there
    updating: function (request, summary) {
      const base = window.__measlesBase || {};
      const done = request && summary && (request.request_id === summary.request_id ||
        (base[request.request_id] !== undefined && base[request.request_id] === base[summary.request_id]));
      return done ? "main-results" : "main-results is-updating";
    },

    // Comparison rates waiting for the full grid of simulations: set with
    // set_props, outside the callback graph, so that Dash does not hold graph 1
    // until the grid is done (see app_main_tab.manage_comparison_rates).
    release_grid: function (_style, pending, grid) {
      if (pending && JSON.stringify(pending) !== JSON.stringify(grid)) {
        window.dash_clientside.set_props("grid_rates", { data: pending });
      }
      return window.dash_clientside.no_update;
    },

    // Both tabs stay in the page; only their visibility changes (callbacks need all inputs)
    show_tab: function (tab) {
      // graphs drawn in a hidden tab have no width: make them fit again
      setTimeout(() => window.dispatchEvent(new Event("resize")), 50);
      // the print button prints the tab that is open
      const details = tab === "details";
      return [details ? "d-none" : "", details ? "" : "d-none",
              details ? "Print this tab" : "Print summary",
              details ? "Print the details and assumptions, or save them as a PDF"
                      : "Print one page, or save it as a PDF"];
    },

    // The two boxes of the school's vaccination rate (settings panel and above the
    // results) change together
    sync_rate: function (panel, top) {
      const no = window.dash_clientside.no_update;
      const fromTop = window.dash_clientside.callback_context.triggered
        .some((t) => t.prop_id === "top_vax_rate.value");
      if (fromTop) return [top === panel ? no : top, no];
      return [no, top === panel ? no : panel];
    },

    // Main tab: the two layouts of the comparison graphs (Option 1 / Option 2)
    show_option: function (option) {
      return [option === "2" ? "graph-option d-none" : "graph-option",
              option === "2" ? "graph-option" : "graph-option d-none"];
    },

    // "Details & assumptions" link of the main tab: details tab, at its top
    go_to_details: function (nDetails) {
      if (!nDetails) return window.dash_clientside.no_update;
      setTimeout(() => document.getElementById("details_top").scrollIntoView({ behavior: "smooth" }), 300);
      return "details";
    },

    // "See how this was calculated": the page's share link, opened in a new
    // tab on the details tab at the calculation (see open_link_tab)
    // What the timing table (testing panel) needs from the results, so that
    // the results are not sent back to the server for it
    timing_info: function (res) {
      if (!res || !res.valid) return null;
      return { valid: true, engine: res.engine, timing: res.timing, quarantine_scope: res.quarantine_scope,
               scenarios: res.scenarios.map((s) => ({ vax_rate_pct: s.vax_rate_pct, group: s.group,
                                                      rate_index: s.rate_index })) };
    },

    // Details tab: table and figures (detailsGate)
    details_gate: function (res, tab) {
      return detailsGate("details", tab, ["", "sim_results", "strategy_selector"]);
    },

    // Scenario explorer (Details tab): same, from the summary and its own menus
    explorer_gate: function (summary, tab) {
      return detailsGate("explorer", tab, []);
    },

    // outbreak threshold in the Details text
    threshold_text: function (threshold) {
      const t = threshold === null || threshold === undefined ? window.dash_clientside.no_update : String(threshold);
      return [t, t, t];
    },

    calculation_link: function (url) {
      if (!url) return window.dash_clientside.no_update;
      return url + (url.includes("?") && !url.endsWith("?") ? "&" : "") + "tab=details#calculation";
    },

    // Page opened with ?tab=details (and #section): that tab, scrolled to the section
    open_link_tab: function (search) {
      const tab = new URLSearchParams(search || "").get("tab");
      if (tab !== "details") return window.dash_clientside.no_update;
      const target = window.location.hash.slice(1);
      if (target) {
        let tries = 0;
        const scroll = () => {
          const el = document.getElementById(target);
          if (el && el.offsetParent !== null) {
            el.scrollIntoView();
            // graphs drawn above it can move it: once more, unless the reader has scrolled
            const y = window.scrollY;
            setTimeout(() => { if (window.scrollY === y) el.scrollIntoView(); }, 1500);
          } else if (tries++ < 50) setTimeout(scroll, 100);
        };
        setTimeout(scroll, 100);
      }
      return "details";
    },

    // Phones: show / hide the school settings
    toggle_settings: function (n) {
      const open = (n || 0) % 2 === 1;
      return [open ? "settings-body open" : "settings-body",
              open ? "Hide school settings" : "Edit school", open ? "true" : "false"];
    },

    // Shareable link (see app_share.py). args: values of config.keys, comparison rates, config
    build_link: function (...args) {
      const config = args.pop();
      const n = config.keys.length;
      const same = (a, b) => JSON.stringify(a ?? null) === JSON.stringify(b ?? null);
      const query = new URLSearchParams();
      const value = (key) => args[config.keys.indexOf(key)];
      const autoCosts = value("state") || !same(value("school_type"), config.defaults[config.keys.indexOf("school_type")]);
      config.keys.forEach((key, i) => {
        const v = args[i];
        if (v === null || v === undefined || v === "") return;
        if (key in config.follows) {        // graph control: skip when it matches the school
          const school = value(config.follows[key]);
          if (v === school || (typeof v === "number" && Math.round(10 * school) === Math.round(10 * v))) return;
        } else if (same(v, config.defaults[i]) && !config.always.includes(key) &&
                   !(autoCosts && config.auto_costs.includes(key))) return;
        query.set(key, Array.isArray(v) ? (v.length ? "1" : "0") : String(v));
      });
      const rates = args.slice(n).filter((r) => r !== null && r !== undefined && r !== "");
      if (!same(rates, config.compare_default)) query.set("compare", rates.join(","));
      const url = window.location.origin + window.location.pathname + "?" + query.toString();
      return [url, url];
    },

    copy_link: async function (n, url) {
      if (!n) return window.dash_clientside.no_update;
      const done = () => { setTimeout(() => window.dash_clientside.set_props("copy_status", { children: "" }), 4000); };
      try {
        await navigator.clipboard.writeText(url);
        done();
        return "Link copied";
      } catch (e) {          // no clipboard access (e.g. page not served over https)
        window.prompt("Copy this link:", url);
        return "";
      }
    },

    // Details tab: the comparison table as a CSV file (built on the server with the
    // table, see app_computation_functions.cost_results_table)
    download_csv: function (n) {
      const no = window.dash_clientside.no_update;
      if (!n) return no;
      const box = document.querySelector("#cost_table .cost-table-scroll");
      if (!box || !box.dataset.csv) return "The table is not ready yet.";
      const quote = (t) => '"' + t.replace(/"/g, '""') + '"';
      const school = (document.getElementById("school_strip_text") || {}).innerText || "";
      const date = new Date().toISOString().slice(0, 10);
      const head = [quote(school.replace(/\s+/g, " ").trim()),
                    quote("Downloaded on " + date + " from " + window.location.href), ""].join("\n");
      const blob = new Blob(["\ufeff" + head + "\n" + box.dataset.csv], { type: "text/csv;charset=utf-8" });
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = "measles-school-scenarios-" + date + ".csv";
      document.body.appendChild(a);
      a.click();
      setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 1000);
      return "";
    },

    print_summary: function (n) {
      if (!n) return window.dash_clientside.no_update;
      setTimeout(() => window.print(), 100);
      return new Date().toLocaleDateString("en-US", { year: "numeric", month: "long", day: "numeric" });
    },
  },
});
