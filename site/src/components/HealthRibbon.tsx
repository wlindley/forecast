import { useEffect, type ReactElement } from "react";
import { formatLocalDateTime } from "../data/timeFormat";
import type { SiteManifest } from "../data/types";
import type { RefreshPhase } from "../state/refreshController";
import type { AlertSeverity, DomainBeacon, SystemHealthSummary } from "../state/triage";
import type { ViewId } from "../state/viewRoutes";

const WARN_STALE_SEC = 36 * 3600;
const ERR_STALE_SEC = 72 * 3600;

export type FreshnessTone = "ok" | "warn" | "err" | "accent" | "muted";

export interface FreshnessIndicator {
  readonly label: string;
  readonly shortAge: string;
  readonly tone: FreshnessTone;
}

export function formatRelativeAge(isoTimestamp: string, nowMs: number): string {
  const diffSec = Math.max(0, Math.floor((nowMs - Date.parse(isoTimestamp)) / 1000));
  if (diffSec < 60) return "just now";
  const mins = Math.floor(diffSec / 60);
  if (mins < 60) return `${mins}m ago`;
  const hours = Math.floor(mins / 60);
  if (hours < 24) return `${hours}h ago`;
  return `${Math.floor(hours / 24)}d ago`;
}

export function computeFreshness(
  manifest: SiteManifest | null,
  phase: RefreshPhase,
  offline: boolean,
  nowMs: number,
): FreshnessIndicator {
  if (phase === "reloading") return { label: "Updating app…", shortAge: "updating", tone: "accent" };
  if (offline) return { label: "Offline — retrying", shortAge: "offline", tone: "warn" };
  if (phase === "refreshing") return { label: "Refreshing…", shortAge: "syncing", tone: "accent" };
  if (!manifest) return { label: "Loading…", shortAge: "…", tone: "muted" };
  const diffSec = Math.max(0, Math.floor((nowMs - Date.parse(manifest.generatedAt)) / 1000));
  const age = formatRelativeAge(manifest.generatedAt, nowMs);
  if (diffSec >= ERR_STALE_SEC) return { label: `Stale ${age}`, shortAge: age, tone: "err" };
  if (diffSec >= WARN_STALE_SEC) return { label: `Stale ${age}`, shortAge: age, tone: "warn" };
  return { label: `Updated ${age}`, shortAge: age, tone: "ok" };
}

function beaconSymbol(severity: AlertSeverity): string {
  if (severity === "err") return "!";
  if (severity === "warn") return "▲";
  return "✓";
}

function pillSeverityClass(health: SystemHealthSummary, freshnessTone: FreshnessTone): string {
  if (health.overallSeverity === "err" || freshnessTone === "err") return "breach";
  if (health.overallSeverity === "warn" || freshnessTone === "warn") return "warn";
  return "";
}

export interface HealthRibbonProps {
  readonly manifest: SiteManifest | null;
  readonly health: SystemHealthSummary;
  readonly phase: RefreshPhase;
  readonly offline: boolean;
  readonly nowMs: number;
  readonly timeZone?: string;
  readonly onOpenSheet: () => void;
}

export function HealthRibbon({
  manifest,
  health,
  phase,
  offline,
  nowMs,
  timeZone,
  onOpenSheet,
}: HealthRibbonProps): ReactElement {
  const freshness = computeFreshness(manifest, phase, offline, nowMs);
  const pillClass = pillSeverityClass(health, freshness.tone);
  const tooltip = manifest
    ? `${formatLocalDateTime(manifest.generatedAt, timeZone)} (${manifest.generatedAt})`
    : undefined;

  return (
    <>
      <button
        type="button"
        className={`health-pill ${pillClass}`.trim()}
        onClick={onOpenSheet}
        aria-label="Open Cross-Domain System Health"
        data-health-pill="1"
      >
        <span className="domain-beacons">
          {health.beacons.map((b) => (
            <span key={b.domain} className={`beacon-item ${b.severity}`} data-beacon={b.code}>
              {b.code}
              <span aria-hidden="true">{beaconSymbol(b.severity)}</span>
            </span>
          ))}
        </span>
        {health.activeAlertCount > 0 && (
          <>
            <span className="age-sep" aria-hidden="true">·</span>
            <span>{health.activeAlertCount}</span>
          </>
        )}
      </button>
      <button
        type="button"
        className={`freshness-chip ${freshness.tone === "ok" || freshness.tone === "muted" ? "" : freshness.tone}`.trim()}
        onClick={onOpenSheet}
        title={tooltip}
        role="status"
        data-freshness-chip="1"
      >
        <span aria-hidden="true">◷</span>
        <span>{freshness.label}</span>
      </button>
    </>
  );
}

export function MobileAlertTrigger({
  health,
  activeViewId,
  onNavigate,
}: {
  readonly health: SystemHealthSummary;
  readonly activeViewId?: ViewId;
  readonly onNavigate: (viewId: ViewId, query?: Readonly<Record<string, string>>) => void;
}): ReactElement | null {
  if (activeViewId === "ops" || health.activeAlertCount === 0) return null;
  const top = health.alerts[0];
  const isWarnOnly = health.errCount === 0;
  return (
    <button
      type="button"
      className={`mobile-alert-trigger ${isWarnOnly ? "warn" : ""}`.trim()}
      onClick={() => onNavigate("ops", { tab: "triage" })}
      data-mobile-alert-trigger="1"
    >
      <span className="summary-text">
        {health.activeAlertCount} active {health.activeAlertCount === 1 ? "alert" : "alerts"}: {top.headline}
      </span>
      <span className="tap-cta">Triage →</span>
    </button>
  );
}

function DomainRow({
  beacon,
  onJump,
}: {
  readonly beacon: DomainBeacon;
  readonly onJump: () => void;
}): ReactElement {
  const pillTone = beacon.severity === "err" ? "pill--err" : beacon.severity === "warn" ? "pill--warn" : "pill--ok";
  return (
    <button type="button" className="op-row" onClick={onJump}>
      <div className="op-row-main">
        <div className="op-row-title">
          <span className={`pill ${pillTone}`}>{beacon.code}</span>
          <span className="trunc">{beacon.label}</span>
        </div>
        <div className="op-row-sub">{beacon.summary}</div>
      </div>
      <div className="op-row-right">
        <span className={`pill ${pillTone}`}>
          {beacon.alertCount > 0 ? `${beacon.alertCount} alert${beacon.alertCount === 1 ? "" : "s"}` : "OK"}
        </span>
      </div>
    </button>
  );
}

export interface HealthSheetProps {
  readonly open: boolean;
  readonly manifest: SiteManifest | null;
  readonly health: SystemHealthSummary;
  readonly phase: RefreshPhase;
  readonly offline: boolean;
  readonly nowMs: number;
  readonly timeZone?: string;
  readonly onClose: () => void;
  readonly onRefresh: () => void;
  readonly onNavigate: (viewId: ViewId, query?: Readonly<Record<string, string>>) => void;
}

export function HealthSheet({
  open,
  manifest,
  health,
  phase,
  offline,
  nowMs,
  timeZone,
  onClose,
  onRefresh,
  onNavigate,
}: HealthSheetProps): ReactElement | null {
  useEffect(() => {
    if (!open) return;
    const onKeyDown = (event: KeyboardEvent): void => {
      if (event.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [open, onClose]);

  if (!open) return null;
  const freshness = computeFreshness(manifest, phase, offline, nowMs);

  return (
    <div
      className="overlay-backdrop open popover-mode"
      data-health-sheet="1"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="sheet-panel" role="dialog" aria-modal="true" aria-label="System Health and Freshness">
        <div className="sheet-handle" aria-hidden="true" />
        <div className="sheet-header">
          <div className="sheet-title">System Health &amp; Freshness</div>
          <button type="button" className="icon-btn" onClick={onClose} aria-label="Close health panel">
            ✕
          </button>
        </div>
        <div className="sheet-body">
          <div className="insp-section">
            <div className="insp-kv-grid">
              <div className="insp-kv">
                <div className="insp-k">Status</div>
                <div className="insp-v">{freshness.label}</div>
              </div>
              <div className="insp-kv">
                <div className="insp-k">Build SHA</div>
                <div className="insp-v">{manifest?.gitShortSha ?? "—"}</div>
              </div>
              <div className="insp-kv">
                <div className="insp-k">UTC Timestamp</div>
                <div className="insp-v" data-exact-utc="1">{manifest?.generatedAt ?? "—"}</div>
              </div>
              <div className="insp-kv">
                <div className="insp-k">Local Time</div>
                <div className="insp-v">
                  {manifest ? formatLocalDateTime(manifest.generatedAt, timeZone) : "—"}
                </div>
              </div>
            </div>
            <button
              type="button"
              className="cross-link-btn"
              onClick={onRefresh}
              disabled={phase === "refreshing"}
            >
              <span>{phase === "refreshing" ? "Refreshing manifest…" : "Refresh status data now"}</span>
              <span className="mono">↻</span>
            </button>
          </div>
          <div className="op-list">
            {health.beacons.map((b) => (
              <DomainRow
                key={b.domain}
                beacon={b}
                onJump={() => {
                  onClose();
                  onNavigate(b.domain);
                }}
              />
            ))}
          </div>
          {health.alerts.length > 0 && (
            <div className="insp-section">
              <button
                type="button"
                className="cross-link-btn"
                onClick={() => {
                  onClose();
                  onNavigate("ops", { tab: "triage" });
                }}
              >
                <span>Open full Triage stream ({health.alerts.length})</span>
                <span>→</span>
              </button>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
