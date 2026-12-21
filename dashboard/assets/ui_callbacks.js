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

    print_summary: function (n) {
      if (!n) return window.dash_clientside.no_update;
      setTimeout(() => window.print(), 100);
      return new Date().toLocaleDateString("en-US", { year: "numeric", month: "long", day: "numeric" });
    },
  },
});
