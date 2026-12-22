import { useState, type ReactElement } from "react";
import { formatLocalDateTime, formatUtcIso } from "../../data/timeFormat";
import type { SystemHealthSummary, TriageAlert, TriageDigestEvent } from "../../state/triage";
import type { ViewId } from "../../state/viewRoutes";
import { InspectorShell } from "../InspectorShell";
import { causalContextForAlert, type TriageDomainFilter } from "./opsModels";

const DOMAIN_FILTERS: readonly { readonly id: TriageDomainFilter; readonly label: string }[] = [
  { id: "all", label: "All" },
  { id: "forecast", label: "Forecast" },
  { id: "data", label: "Data" },
  { id: "quality", label: "Quality" },
  { id: "ops", label: "Ops" },
];

function FilterBar({
  health,
  activeDomain,
  onSelectDomain,
}: {
  readonly health: SystemHealthSummary;
  readonly activeDomain: TriageDomainFilter;
  readonly onSelectDomain: (d: TriageDomainFilter) => void;
}): ReactElement {
  return (
    <div className="triage-filter-bar" role="group" aria-label="Filter triage by domain">
      {DOMAIN_FILTERS.map((f) => {
        const count = f.id === "all" ? health.alerts.length : health.alerts.filter((a) => a.domain === f.id).length;
        return (
          <button key={f.id} type="button" className={`chip-toggle ${activeDomain === f.id ? "active" : ""}`} aria-pressed={activeDomain === f.id} onClick={() => onSelectDomain(f.id)}>
            {f.label}{count > 0 ? <span className="mono"> ({count})</span> : null}
          </button>
        );
      })}
    </div>
  );
}

function DigestRows({
  events,
  timeZone,
  onNavigate,
}: {
  readonly events: readonly TriageDigestEvent[];
  readonly timeZone?: string;
  readonly onNavigate: (viewId: ViewId, query?: Readonly<Record<string, string>>) => void;
}): ReactElement {
  if (events.length === 0) return <div className="insp-section"><p className="meta">No recent operational events recorded.</p></div>;
  return (
    <div className="op-list">
      {events.map((ev) => (
        <button key={ev.id} type="button" className="op-row" onClick={() => onNavigate(ev.targetView, ev.targetQuery)}>
          <div className="op-row-main">
            <span className="op-row-title">
              <span className={`pill ${ev.severity === "err" ? "pill--err" : ev.severity === "warn" ? "pill--warn" : "pill--muted"}`}>{ev.domain}</span>
              <span className="trunc">{ev.title}</span>
            </span>
            <span className="op-row-sub">{ev.detail}</span>
          </div>
          <div className="op-row-right"><span className="meta" title={formatUtcIso(ev.timestamp)}>{formatLocalDateTime(ev.timestamp, timeZone)}</span></div>
        </button>
      ))}
    </div>
  );
}

function NominalStream({
  health,
  domain,
  timeZone,
  onNavigate,
}: {
  readonly health: SystemHealthSummary;
  readonly domain: TriageDomainFilter;
  readonly timeZone?: string;
  readonly onNavigate: (viewId: ViewId, query?: Readonly<Record<string, string>>) => void;
}): ReactElement {
  const filteredDigest = health.digest.filter((ev) => domain === "all" || ev.domain === domain);
  return (
    <div className="stack">
      <div className="nominal-banner" data-triage-nominal="1">
        <span>✓ All 4 domains nominal · 0 active exceptions</span>
        {health.generatedAt && <span className="mono">{formatUtcIso(health.generatedAt)}</span>}
      </div>
      <section className="card">
        <div className="card-header"><span className="card-title">System Pulse · 4 Domains</span><span className="card-meta">Click to jump</span></div>
        <div className="op-list">
          {health.beacons.map((b) => (
            <button key={b.domain} type="button" className="op-row" onClick={() => onNavigate(b.domain)}>
              <div className="op-row-main"><span className="op-row-title"><span className="pill pill--ok">✓ {b.label}</span></span><span className="op-row-sub">{b.summary}</span></div>
              <div className="op-row-right"><span className="ext-link">Open →</span></div>
            </button>
          ))}
        </div>
      </section>
      <section className="card">
        <div className="card-header"><span className="card-title">Operational Digest</span><span className="card-meta">{filteredDigest.length} events</span></div>
        <DigestRows events={filteredDigest} timeZone={timeZone} onNavigate={onNavigate} />
      </section>
    </div>
  );
}

function ExceptionCard({
  alert,
  selected,
  timeZone,
  onSelect,
  onNavigate,
}: {
  readonly alert: TriageAlert;
  readonly selected: boolean;
  readonly timeZone?: string;
  readonly onSelect: (al: TriageAlert) => void;
  readonly onNavigate: (viewId: ViewId, query?: Readonly<Record<string, string>>) => void;
}): ReactElement {
  return (
    <article className={`triage-card ${alert.severity === "err" ? "sev-err" : ""} ${selected ? "selected" : ""}`} data-triage-alert={alert.id}>
      <button type="button" className="triage-card-body" onClick={() => onSelect(alert)}>
        <div className="exception-top">
          <span className="mono">{alert.domain.toUpperCase()}</span>
          <span className={`pill ${alert.severity === "err" ? "pill--err" : "pill--warn"}`}>{alert.severity === "err" ? "✕ Breach" : "▲ Warn"}</span>
        </div>
        <div className="exception-headline">{alert.headline}</div>
        <div className="exception-narrative">{alert.narrative}</div>
      </button>
      <div className="exception-footer">
        <span className="mono meta" title={alert.observedAt ? formatUtcIso(alert.observedAt) : undefined}>{alert.metric}{alert.observedAt ? ` · ${formatLocalDateTime(alert.observedAt, timeZone)}` : ""}</span>
        <button type="button" className="cta-inline nowrap-inline" onClick={() => onNavigate(alert.targetView, alert.targetQuery)}>{alert.ctaLabel} →</button>
      </div>
    </article>
  );
}

function ExceptionList({
  alerts,
  selectedId,
  timeZone,
  onSelect,
  onNavigate,
}: {
  readonly alerts: readonly TriageAlert[];
  readonly selectedId: string;
  readonly timeZone?: string;
  readonly onSelect: (alert: TriageAlert) => void;
  readonly onNavigate: (viewId: ViewId, query?: Readonly<Record<string, string>>) => void;
}): ReactElement {
  if (alerts.length === 0) return <section className="card card--padded"><p className="meta">No active alerts in this domain filter.</p></section>;
  return (
    <div className="exception-list">
      {alerts.map((al) => <ExceptionCard key={al.id} alert={al} selected={selectedId === al.id} timeZone={timeZone} onSelect={onSelect} onNavigate={onNavigate} />)}
    </div>
  );
}

function AlertDossierSections({
  alert,
  timeZone,
  onNavigate,
  onCloseMobile,
}: {
  readonly alert: TriageAlert;
  readonly timeZone?: string;
  readonly onNavigate: (viewId: ViewId, query?: Readonly<Record<string, string>>) => void;
  readonly onCloseMobile: () => void;
}): ReactElement {
  return (
    <>
      <div className="insp-section">
        <div className="insp-row-head"><span className="mono">{alert.domain.toUpperCase()}</span><span className={`pill ${alert.severity === "err" ? "pill--err" : "pill--warn"}`}>{alert.severity === "err" ? "✕ Breach" : "▲ Warn"}</span></div>
        <div className="exception-headline insp-block-gap">{alert.headline}</div>
        <p className="insp-prose">{alert.narrative}</p>
        <div className="insp-kv-grid insp-block-gap">
          <div className="insp-kv"><div className="insp-k">Observed Metric</div><div className="insp-v">{alert.metric}</div></div>
          <div className="insp-kv"><div className="insp-k">Observed At</div><div className="insp-v">{alert.observedAt ? formatLocalDateTime(alert.observedAt, timeZone) : "—"}</div></div>
        </div>
      </div>
      <div className="insp-section">
        <div className="card-title">Causal Cross-Domain Context</div>
        <p className="insp-prose">{causalContextForAlert(alert)}</p>
        <button type="button" className="cross-link-btn" onClick={() => { onCloseMobile(); onNavigate(alert.targetView, alert.targetQuery); }}><span>{alert.ctaLabel}</span><span className="nowrap-inline">Open →</span></button>
      </div>
    </>
  );
}

function NominalDossierSection({ generatedAt }: { readonly generatedAt: string | null }): ReactElement {
  return (
    <div className="insp-section">
      <span className="pill pill--ok">✓ All 4 Domains Nominal</span>
      <p className="insp-prose">Zero forecast coverage breaches, zero data SLA violations, CI quality ratchet passing, and Claude quota below the 75% pause cap.</p>
      <div className="insp-meta-line">Bundle UTC: {generatedAt ? formatUtcIso(generatedAt) : "—"}</div>
    </div>
  );
}

export function TriageStreamPanel({
  health,
  domain,
  selectedAlertId,
  timeZone,
  onSelectDomain,
  onSelectAlert,
  onNavigate,
}: {
  readonly health: SystemHealthSummary;
  readonly domain: TriageDomainFilter;
  readonly selectedAlertId: string;
  readonly timeZone?: string;
  readonly onSelectDomain: (d: TriageDomainFilter) => void;
  readonly onSelectAlert: (alertId: string) => void;
  readonly onNavigate: (viewId: ViewId, query?: Readonly<Record<string, string>>) => void;
}): ReactElement {
  const [mobileOpen, setMobileOpen] = useState(false);
  const visible = health.alerts.filter((a) => domain === "all" || a.domain === domain);
  const activeAlert = visible.find((a) => a.id === selectedAlertId) ?? visible[0] ?? null;
  const badge = activeAlert
    ? <span className={`pill ${activeAlert.severity === "err" ? "pill--err" : "pill--warn"}`}>{activeAlert.severity === "err" ? "Breach" : "Warn"}</span>
    : <span className="pill pill--ok">Nominal</span>;
  return (
    <div className="stack">
      <FilterBar health={health} activeDomain={domain} onSelectDomain={onSelectDomain} />
      <div className="bench-grid">
        <div className="bench-main">
          {health.alerts.length === 0 ? <NominalStream health={health} domain={domain} timeZone={timeZone} onNavigate={onNavigate} /> : (
            <>
              <ExceptionList alerts={visible} selectedId={activeAlert?.id ?? ""} timeZone={timeZone} onSelect={(al) => { onSelectAlert(al.id); setMobileOpen(true); }} onNavigate={onNavigate} />
              <details className="tier3"><summary><span>Recent Operational Digest ({health.digest.length} events)</span><span className="tier3-chev mono" aria-hidden="true">▾</span></summary><DigestRows events={health.digest} timeZone={timeZone} onNavigate={onNavigate} /></details>
            </>
          )}
        </div>
        <InspectorShell title="Triage Dossier" badge={badge} mobileOpen={mobileOpen} onCloseMobile={() => setMobileOpen(false)}>
          {activeAlert ? <AlertDossierSections alert={activeAlert} timeZone={timeZone} onNavigate={onNavigate} onCloseMobile={() => setMobileOpen(false)} /> : <NominalDossierSection generatedAt={health.generatedAt} />}
        </InspectorShell>
      </div>
    </div>
  );
}
