(function (global) {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const ENTITY_MAX_SPAN = 30 * 86400;
  const st = {
    deps: null, initialized: false, wired: false, initPromise: null,
    range: "7d", customWin: false, catalogs: {},
    refSeries: null, tgtSeries: null, refSummary: null, tgtSummaries: {},
    tgtNodeOpts: [], sort: { key: "ramp_1h_up_p99_pct", dir: "desc" },
    ctrl: null, seriesCtrl: null, entityCtrl: null, seq: 0,
  };

  function setStatus(msg, isErr) {
    const el = $("cmp-status");
    el.textContent = msg || "";
    el.classList.toggle("hidden", !msg);
    el.classList.toggle("error", Boolean(isErr));
  }

  function drawOverlay() {
    const { refPlot, tgtPlot } = global.ForecastCompareControls.buildOverlayInputs(st);
    const notes = global.ForecastCharts.renderCompareOverlay($("cmp-chart"), refPlot, tgtPlot, {
      scale: $("cmp-scale").value, align: $("cmp-align").value,
    });
    const res = (st.tgtSeries && st.tgtSeries.resolution) || (st.refSeries && st.refSeries.resolution) || "—";
    const meta = [`Resolution: ${res}`];
    if (refPlot && refPlot.p50Kw !== null) meta.push(`Ref p50: ${refPlot.p50Kw.toFixed(1)} kW`);
    if (tgtPlot && tgtPlot.p50Kw !== null) meta.push(`Tgt p50: ${tgtPlot.p50Kw.toFixed(1)} kW`);
    if (notes.length) meta.push(notes.join(" · "));
    $("cmp-chart-meta").textContent = meta.join(" · ");
  }

  function renderTables() {
    const C = global.ForecastCompareControls;
    const refSrc = $("cmp-ref-source").value;
    const refLvl = $("cmp-ref-level").value;
    const tgtSrc = $("cmp-tgt-source").value;
    const tgtLvl = $("cmp-tgt-level").value;
    const tgtLevels = ((st.catalogs[tgtSrc] && st.catalogs[tgtSrc].levels) || []).filter((lv) => !lv.requires_cohort);
    const overCap = C.windowSpanSeconds(st) > ENTITY_MAX_SPAN;
    const items = [{ title: `Ref · ${refSrc} (${refLvl})`, isRef: true, clickable: false, data: st.refSummary, placeholder: "Loading reference summary…" }];
    tgtLevels.forEach((lv) => {
      items.push({
        title: `${tgtSrc} · ${lv.label}`, level: lv.name, isRef: false, clickable: true,
        selected: lv.name === tgtLvl, data: st.tgtSummaries[lv.name] || null,
        placeholder: lv.name === "entity" ? (overCap ? "Entity scan capped at 30d window" : "Lazy-loaded — click to load all entities") : "Loading…",
      });
    });
    global.ForecastCompareTable.renderOverviewTable($("cmp-overview-head"), $("cmp-overview-body"), items, { onSelectLevel: selectGranularity });
    const entBtn = $("cmp-load-entities-btn");
    entBtn.disabled = overCap || Boolean(st.tgtSummaries.entity);
    entBtn.textContent = st.tgtSummaries.entity ? "Entity / GXP Loaded" : (overCap ? "Entity Scan (≤30d only)" : "Load Entity / GXP Summary");
    renderDrilldown();
  }

  function renderDrilldown() {
    const tgtLvl = $("cmp-tgt-level").value;
    const data = st.tgtSummaries[tgtLvl];
    const card = $("cmp-drill-card");
    if (!data || !data.rows || data.rows.length <= 1) { card.classList.add("hidden"); return; }
    card.classList.remove("hidden");
    const count = global.ForecastCompareTable.renderDrillTable($("cmp-drill-head"), $("cmp-drill-body"), data.rows, {
      selectedKey: $("cmp-tgt-key").value, sortState: st.sort,
      filters: {
        search: $("cmp-drill-search").value, minP50: $("cmp-drill-min-p50").value,
        minComp: $("cmp-drill-min-comp").value, hideEmbedded: $("cmp-drill-hide-emb").checked,
        hideNegative: $("cmp-drill-hide-neg").checked,
      },
      onSort: (k) => { st.sort = { key: k, dir: st.sort.key === k && st.sort.dir === "desc" ? "asc" : "desc" }; renderDrilldown(); },
      onSelectKey: (k) => {
        $("cmp-tgt-filter").value = "";
        global.ForecastCompareControls.renderTgtKeyOptions(st, false);
        $("cmp-tgt-key").value = k; renderDrilldown(); refreshSeriesOnly(false);
      },
    });
    $("cmp-drill-title").textContent = `${$("cmp-tgt-source").value} · ${tgtLvl} Breakdown (${count}/${data.rows.length} shown — click row to plot)`;
  }

  async function refreshSeriesOnly(includeRef) {
    const C = global.ForecastCompareControls;
    if (st.seriesCtrl) st.seriesCtrl.abort();
    const ctrl = new AbortController();
    st.seriesCtrl = ctrl;
    try {
      const jobs = [st.deps.apiGet("/api/series", C.seriesQueryFor(st, "tgt"), ctrl.signal)];
      if (includeRef) jobs.unshift(st.deps.apiGet("/api/series", C.seriesQueryFor(st, "ref"), ctrl.signal));
      const res = await Promise.all(jobs);
      if (ctrl.signal.aborted) return;
      if (includeRef) { st.refSeries = res[0]; st.tgtSeries = res[1]; } else { st.tgtSeries = res[0]; }
      drawOverlay();
    } catch (err) {
      if (err && err.name !== "AbortError") setStatus(`Series: ${err.message}`, true);
    }
  }

  async function loadEntitySummary() {
    const C = global.ForecastCompareControls;
    if (st.tgtSummaries.entity || C.windowSpanSeconds(st) > ENTITY_MAX_SPAN) return;
    if (st.entityCtrl) st.entityCtrl.abort();
    const ctrl = new AbortController();
    st.entityCtrl = ctrl;
    const btn = $("cmp-load-entities-btn");
    btn.disabled = true; btn.textContent = "Loading Entity / GXP…";
    try {
      const resp = await st.deps.apiGet("/api/level-summary", { source: $("cmp-tgt-source").value, levels: "entity", ...C.windowParams(st) }, ctrl.signal);
      if (ctrl.signal.aborted) return;
      if (resp.levels && resp.levels[0]) st.tgtSummaries.entity = resp.levels[0];
      renderTables(); drawOverlay();
    } catch (err) {
      if (err && err.name !== "AbortError") { btn.disabled = false; btn.textContent = "Load Entity / GXP Summary"; setStatus(`Entity scan: ${err.message}`, true); }
    }
  }

  function selectGranularity(levelName) {
    $("cmp-tgt-level").value = levelName;
    global.ForecastCompareControls.syncRoleControls(st, "tgt");
    renderTables();
    refreshSeriesOnly(false);
    if (levelName === "entity" && !st.tgtSummaries.entity) loadEntitySummary();
  }

  async function refreshCompare() {
    const C = global.ForecastCompareControls;
    if (st.ctrl) st.ctrl.abort();
    if (st.entityCtrl) st.entityCtrl.abort();
    const ctrl = new AbortController();
    st.ctrl = ctrl;
    const seq = ++st.seq;
    st.refSummary = null;
    st.tgtSummaries = {};
    renderTables();
    setStatus("Loading comparison…", false);
    const win = C.windowParams(st);
    const tgtSrc = $("cmp-tgt-source").value;
    const tgtLevels = ((st.catalogs[tgtSrc] && st.catalogs[tgtSrc].levels) || []).filter((lv) => !lv.requires_cohort && lv.name !== "entity").map((lv) => lv.name);
    const errors = [];
    await Promise.all([
      st.deps.apiGet("/api/series", C.seriesQueryFor(st, "ref"), ctrl.signal),
      st.deps.apiGet("/api/series", C.seriesQueryFor(st, "tgt"), ctrl.signal),
    ]).then(([r, t]) => { if (seq === st.seq) { st.refSeries = r; st.tgtSeries = t; drawOverlay(); } })
      .catch((e) => { if (e.name !== "AbortError") errors.push(`Series: ${e.message}`); });
    if (seq !== st.seq) return;
    await Promise.allSettled([
      st.deps.apiGet("/api/level-summary", { source: $("cmp-ref-source").value, levels: $("cmp-ref-level").value, ...win }, ctrl.signal)
        .then((r) => { if (seq === st.seq && r.levels && r.levels[0]) { st.refSummary = r.levels[0]; renderTables(); drawOverlay(); } })
        .catch((e) => { if (e.name !== "AbortError") errors.push(`Ref summary: ${e.message}`); }),
      tgtLevels.length ? st.deps.apiGet("/api/level-summary", { source: tgtSrc, levels: tgtLevels.join(","), ...win }, ctrl.signal)
        .then((r) => { if (seq === st.seq) { (r.levels || []).forEach((lv) => { st.tgtSummaries[lv.level] = lv; }); renderTables(); drawOverlay(); } })
        .catch((e) => { if (e.name !== "AbortError") errors.push(`Target summary: ${e.message}`); }) : Promise.resolve(),
    ]);
    if (seq !== st.seq) return;
    setStatus(errors.join(" · "), errors.length > 0);
    if ($("cmp-tgt-level").value === "entity") loadEntitySummary();
  }

  function wireEvents() {
    const C = global.ForecastCompareControls;
    const onErr = (e) => setStatus((e && e.message) || String(e), true);
    $("cmp-ref-source").addEventListener("change", () => C.loadRoleCatalog(st, "ref").then(refreshCompare).catch(onErr));
    $("cmp-ref-level").addEventListener("change", () => { C.syncRoleControls(st, "ref"); refreshCompare(); });
    $("cmp-ref-key").addEventListener("change", () => refreshSeriesOnly(true));
    $("cmp-tgt-source").addEventListener("change", () => C.loadRoleCatalog(st, "tgt").then(refreshCompare).catch(onErr));
    $("cmp-tgt-level").addEventListener("change", () => selectGranularity($("cmp-tgt-level").value));
    $("cmp-tgt-filter").addEventListener("input", () => C.renderTgtKeyOptions(st, true));
    $("cmp-tgt-key").addEventListener("change", () => { renderDrilldown(); refreshSeriesOnly(false); });
    ["cmp-scale", "cmp-align"].forEach((id) => $(id).addEventListener("change", drawOverlay));
    ["cmp-start", "cmp-end"].forEach((id) => {
      $(id).addEventListener("input", () => { st.customWin = true; document.querySelectorAll("#cmp-presets button").forEach((b) => b.classList.remove("active")); });
      $(id).addEventListener("keydown", (ev) => { if (ev.key === "Enter") refreshCompare(); });
    });
    document.querySelectorAll("#cmp-presets button").forEach((btn) => btn.addEventListener("click", () => { st.range = btn.dataset.range; C.syncWindowInputs(st); refreshCompare(); }));
    $("cmp-apply-btn").addEventListener("click", refreshCompare);
    $("cmp-load-entities-btn").addEventListener("click", loadEntitySummary);
    ["cmp-drill-search", "cmp-drill-min-p50", "cmp-drill-min-comp"].forEach((id) => $(id).addEventListener("input", renderDrilldown));
    ["cmp-drill-hide-emb", "cmp-drill-hide-neg"].forEach((id) => $(id).addEventListener("change", renderDrilldown));
  }

  async function doInit() {
    const C = global.ForecastCompareControls;
    let sources = (st.deps && st.deps.sources) || [];
    if (!sources.length) {
      const resp = await st.deps.apiGet("/api/sources");
      sources = (resp && resp.sources) || [];
      st.deps.sources = sources;
    }
    if (!sources.length) throw new Error("No data sources available");
    const opts = sources.map((s) => [s.source_id, s.display_name]);
    C.fillSelect($("cmp-ref-source"), opts);
    C.fillSelect($("cmp-tgt-source"), opts);
    const refDef = sources.find((s) => s.supports_fleet_modes) || sources[0];
    const tgtDef = sources.find((s) => !s.supports_fleet_modes && s.source_id !== (refDef && refDef.source_id)) || sources[1] || sources[0];
    if (refDef) $("cmp-ref-source").value = refDef.source_id;
    if (tgtDef) $("cmp-tgt-source").value = tgtDef.source_id;
    if (!st.wired) { wireEvents(); st.wired = true; }
    await Promise.all([C.loadRoleCatalog(st, "ref"), C.loadRoleCatalog(st, "tgt")]);
    C.syncWindowInputs(st);
    st.initialized = true;
  }

  function init(deps) {
    const prevSources = (st.deps && st.deps.sources) || [];
    const nextSources = (deps && deps.sources && deps.sources.length) ? deps.sources : prevSources;
    st.deps = { ...(st.deps || {}), ...deps, sources: nextSources };
    if (st.initialized) return Promise.resolve();
    if (!st.initPromise) {
      st.initPromise = doInit().catch((err) => { st.initPromise = null; throw err; });
    }
    return st.initPromise;
  }

  global.ForecastCompare = {
    onActivate: (deps) => init(deps).then(refreshCompare).catch((e) => setStatus((e && e.message) || String(e), true)),
    updateHealth: (h) => { if (st.deps) st.deps.health = h; },
  };
})(window);
