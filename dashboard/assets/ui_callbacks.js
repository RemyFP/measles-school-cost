// Interface callbacks in the browser (registered with ClientsideFunction("ui", <name>)).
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
      return [tab === "details" ? "d-none" : "", tab === "details" ? "" : "d-none"];
    },

    // Links of the main tab to the details tab
    go_to_details: function (nCalculation, nDetails) {
      const id = window.dash_clientside.callback_context.triggered_id;
      if (!(nCalculation || nDetails)) return window.dash_clientside.no_update;
      const target = id === "see_calculation" ? "calculation" : "details_top";
      setTimeout(() => document.getElementById(target).scrollIntoView({ behavior: "smooth" }), 300);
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

    print_summary: function (n) {
      if (!n) return window.dash_clientside.no_update;
      setTimeout(() => window.print(), 100);
      return new Date().toLocaleDateString("en-US", { year: "numeric", month: "long", day: "numeric" });
    },
  },
});
