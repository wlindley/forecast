(function (global) {
  "use strict";

  const METRIC_COLS = [
    { key: "p50_kw", label: "p50 (kW)", digits: 1, suffix: "", tip: "Median 5-minute load (kW)" },
    { key: "load_factor", label: "Load Factor", digits: 2, suffix: "", tip: "Mean / Max (higher = flatter load)" },
    { key: "neg_slot_pct", label: "Neg %", digits: 1, suffix: "%", tip: "Percent of valid slots with negative load" },
    { key: "completeness_pct", label: "Complete %", digits: 1, suffix: "%", tip: "Percent of expected 5m slots present" },
    { key: "max_gap_min", label: "Max Gap (m)", digits: 0, suffix: "", tip: "Longest missing gap in minutes (incl. window edges)" },
    { key: "flat_5m_pct", label: "Flat 5m %", digits: 1, suffix: "%", tip: "Percent of exact 5m pairs with zero change" },
    { key: "cv_5m", label: "CV (5m)", digits: 3, suffix: "", tip: "5-minute Std / Mean (when mean > 0)" },
    { key: "p95_to_p50", label: "p95/p50", digits: 2, suffix: "×", tip: "95th percentile divided by median" },
    { key: "p999_to_p50", label: "p99.9/p50", digits: 2, suffix: "×", tip: "99.9th percentile divided by median" },
    { key: "peak_to_p50", label: "Peak/p50", digits: 2, suffix: "×", tip: "Maximum divided by median" },
    { key: "upper_tail_ratio", label: "Tail Stretch", digits: 2, suffix: "", tip: "(p99.9 - p50) / (p95 - p50), shift-invariant" },
    { key: "step_5m_abs_p95_pct", label: "5m Step p95", digits: 1, suffix: "%", tip: "95th pct of |Δ5m| / p50" },
    { key: "ramp_1h_up_p99_pct", label: "1h Ramp p99", digits: 1, suffix: "%", tip: "99th pct of upward 1h ramp / p50" },
    { key: "r_1h", label: "r(1h)", digits: 2, suffix: "", tip: "Lag-1h Pearson autocorrelation" },
    { key: "r_24h", label: "r(24h)", digits: 2, suffix: "", tip: "Lag-24h Pearson autocorrelation" },
    { key: "diurnal_r2", label: "Diurnal R²", digits: 2, suffix: "", tip: "Variance explained by local hour-of-day mean (>= 7d)" },
    { key: "diff_24h_abs_p95_pct", label: "24h Diff p95", digits: 1, suffix: "%", tip: "95th pct of |y[t] - y[t-24h]| / p50" },
  ];

  function fmtMetric(val, col) {
    if (val === null || val === undefined || !Number.isFinite(Number(val))) return "—";
    const num = Number(val).toLocaleString(undefined, {
      minimumFractionDigits: col.digits, maximumFractionDigits: col.digits,
    });
    return col.suffix ? `${num}${col.suffix}` : num;
  }

  function makeBadge(text, cls) {
    const span = document.createElement("span");
    span.className = `badge ${cls || ""}`.trim();
    span.textContent = text;
    return span;
  }

  function buildHead(headEl, firstLabel, extraCols, sortState, onSort) {
    headEl.textContent = "";
    const tr = document.createElement("tr");
    const cols = [{ key: "key", label: firstLabel, tip: "" }, ...extraCols, ...METRIC_COLS];
    cols.forEach((col) => {
      const th = document.createElement("th");
      const arrow = sortState && sortState.key === col.key ? (sortState.dir === "asc" ? " ▲" : " ▼") : "";
      th.textContent = `${col.label}${arrow}`;
      if (col.tip) th.title = col.tip;
      if (onSort && col.sortable !== false) {
        th.className = "sortable";
        th.addEventListener("click", () => onSort(col.key));
      }
      tr.appendChild(th);
    });
    headEl.appendChild(tr);
  }

  function appendLabelCell(tr, title, badges, subText) {
    const td = document.createElement("td");
    td.appendChild(document.createTextNode(title));
    badges.forEach(([txt, cls]) => td.appendChild(makeBadge(txt, cls)));
    if (subText) {
      const sub = document.createElement("span");
      sub.className = "sub-val";
      sub.textContent = subText;
      td.appendChild(sub);
    }
    tr.appendChild(td);
  }

  function appendOverviewRow(bodyEl, item, opts) {
    const tr = document.createElement("tr");
    if (item.isRef) tr.classList.add("ref-row");
    if (item.selected) tr.classList.add("selected-row");
    if (item.clickable) {
      tr.classList.add("clickable");
      tr.addEventListener("click", () => opts.onSelectLevel(item.level));
    }
    const badges = [];
    if (item.data) badges.push([item.data.guarded ? "guarded" : "unguarded", item.data.guarded ? "guarded" : "unguarded"]);
    const ov = item.data && item.data.overview;
    const sub = ov ? `${ov.eligible_keys}/${ov.total_keys} eligible` + (ov.incomplete_keys ? ` · ${ov.incomplete_keys} <80%` : "") + (ov.neg_p50_keys ? ` · ${ov.neg_p50_keys} neg` : "") : (item.subText || "");
    appendLabelCell(tr, item.title, badges, sub);
    if (!item.data) {
      const td = document.createElement("td");
      td.colSpan = METRIC_COLS.length;
      td.style.textAlign = "left";
      td.textContent = item.placeholder || "Loading…";
      tr.appendChild(td);
      bodyEl.appendChild(tr);
      return;
    }
    const multi = ov.total_keys > 1;
    METRIC_COLS.forEach((col) => {
      const td = document.createElement("td");
      const dist = ov.metrics && ov.metrics[col.key];
      td.appendChild(document.createTextNode(fmtMetric(dist ? dist.median : null, col)));
      if (multi && dist && dist.p10 !== null && dist.p90 !== null) {
        const subEl = document.createElement("span");
        subEl.className = "sub-val";
        subEl.textContent = `${fmtMetric(dist.p10, col)}–${fmtMetric(dist.p90, col)}`;
        td.appendChild(subEl);
      }
      tr.appendChild(td);
    });
    bodyEl.appendChild(tr);
  }

  function renderOverviewTable(headEl, bodyEl, items, opts) {
    buildHead(headEl, "Series / Granularity", [], null, null);
    bodyEl.textContent = "";
    items.forEach((item) => appendOverviewRow(bodyEl, item, opts));
  }

  function filterAndSortRows(rows, filters, sortState) {
    const q = (filters.search || "").trim().toLowerCase();
    const minP50 = filters.minP50 !== "" && filters.minP50 !== null ? Number(filters.minP50) : null;
    const minComp = Number(filters.minComp || 0);
    const filtered = rows.filter((r) => {
      if (q && !r.key.toLowerCase().includes(q) && !(r.label || "").toLowerCase().includes(q)) return false;
      if (filters.hideEmbedded && r.is_embedded) return false;
      if (filters.hideNegative && r.min_kw !== null && r.min_kw < 0) return false;
      if (r.completeness_pct < minComp) return false;
      if (minP50 !== null && Number.isFinite(minP50) && (r.p50_kw === null || r.p50_kw < minP50)) return false;
      return true;
    });
    const k = sortState.key;
    const dir = sortState.dir === "asc" ? 1 : -1;
    return filtered.sort((a, b) => {
      if (k === "key") return dir * a.key.localeCompare(b.key);
      const av = a[k];
      const bv = b[k];
      const aOk = av !== null && av !== undefined && Number.isFinite(Number(av));
      const bOk = bv !== null && bv !== undefined && Number.isFinite(Number(bv));
      if (!aOk && !bOk) return a.key.localeCompare(b.key);
      if (!aOk) return 1;
      if (!bOk) return -1;
      return dir * (Number(av) - Number(bv));
    });
  }

  function renderDrillTable(headEl, bodyEl, rows, opts) {
    const extra = [{ key: "min_active_entities", label: "Active", tip: "Min–max active entities per 5m slot" }];
    buildHead(headEl, "Key / Node", extra, opts.sortState, opts.onSort);
    bodyEl.textContent = "";
    const sorted = filterAndSortRows(rows || [], opts.filters || {}, opts.sortState);
    if (!sorted.length) {
      const tr = document.createElement("tr");
      const td = document.createElement("td");
      td.colSpan = METRIC_COLS.length + 2;
      td.style.textAlign = "left";
      td.textContent = "No keys match the active filters.";
      tr.appendChild(td);
      bodyEl.appendChild(tr);
      return 0;
    }
    sorted.forEach((r) => {
      const tr = document.createElement("tr");
      tr.classList.add("clickable");
      if (opts.selectedKey === r.key) tr.classList.add("selected-row");
      tr.addEventListener("click", () => opts.onSelectKey(r.key));
      const badges = r.is_embedded ? [["embedded", "unguarded"]] : [];
      appendLabelCell(tr, r.key, badges, r.label && r.label !== r.key ? r.label : "");
      const actTd = document.createElement("td");
      actTd.textContent = r.min_active_entities === r.max_active_entities
        ? String(Math.round(r.max_active_entities))
        : `${Math.round(r.min_active_entities)}–${Math.round(r.max_active_entities)}`;
      tr.appendChild(actTd);
      METRIC_COLS.forEach((col) => {
        const td = document.createElement("td");
        td.textContent = fmtMetric(r[col.key], col);
        tr.appendChild(td);
      });
      bodyEl.appendChild(tr);
    });
    return sorted.length;
  }

  global.ForecastCompareTable = { METRIC_COLS, renderOverviewTable, renderDrillTable };
})(window);
