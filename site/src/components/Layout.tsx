import type { ReactElement, ReactNode } from "react";
import type { ThemeMode } from "../boundaries/browser";
import type { SiteManifest } from "../data/types";
import type { RefreshPhase } from "../state/refreshController";
import type { DomainBeacon, SystemHealthSummary } from "../state/triage";
import { VIEW_IDS, VIEW_META, type ViewId } from "../state/viewRoutes";
import { HealthRibbon, HealthSheet, MobileAlertTrigger, formatRelativeAge } from "./HealthRibbon";

export { formatRelativeAge };

export interface LayoutProps {
  readonly manifest: SiteManifest | null;
  readonly activeViewId: ViewId;
  readonly health: SystemHealthSummary;
  readonly phase: RefreshPhase;
  readonly offline: boolean;
  readonly nowMs: number;
  readonly timeZone?: string;
  readonly theme: ThemeMode;
  readonly healthSheetOpen: boolean;
  readonly onToggleHealthSheet: (open: boolean) => void;
  readonly onOpenShortcuts: () => void;
  readonly onToggleTheme: () => void;
  readonly onNavigate: (viewId: ViewId, query?: Readonly<Record<string, string>>) => void;
  readonly onRefresh: () => void;
  readonly children: ReactNode;
}

function beaconForView(health: SystemHealthSummary, viewId: ViewId): DomainBeacon | undefined {
  return health.beacons.find((b) => b.domain === viewId);
}

function DesktopNav({
  activeViewId,
  health,
  onNavigate,
}: {
  readonly activeViewId: ViewId;
  readonly health: SystemHealthSummary;
  readonly onNavigate: (viewId: ViewId) => void;
}): ReactElement {
  return (
    <nav className="desktop-nav" aria-label="Primary views">
      {VIEW_IDS.map((viewId) => {
        const meta = VIEW_META[viewId];
        const active = viewId === activeViewId;
        const beacon = beaconForView(health, viewId);
        return (
          <button
            key={viewId}
            type="button"
            className={`dnav-btn ${active ? "active" : ""}`.trim()}
            aria-current={active ? "page" : undefined}
            onClick={() => onNavigate(viewId)}
          >
            <span>{meta.label}</span>
            {beacon && beacon.alertCount > 0 && (
              <span className={`dnav-alert-tri ${beacon.severity === "err" ? "err" : ""}`.trim()} aria-label={`${beacon.alertCount} alerts`}>
                {beacon.severity === "err" ? "!" : "▲"}
              </span>
            )}
          </button>
        );
      })}
    </nav>
  );
}

function BottomTabIcon({ viewId }: { readonly viewId: ViewId }): ReactElement {
  return (
    <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      {viewId === "forecast" && (
        <>
          <path d="M3 17l6-6 4 4 8-8" />
          <path d="M15 7h6v6" />
        </>
      )}
      {viewId === "data" && (
        <>
          <ellipse cx="12" cy="5" rx="8" ry="3" />
          <path d="M4 5v14c0 1.66 3.58 3 8 3s8-1.34 8-3V5" />
          <path d="M4 12c0 1.66 3.58 3 8 3s8-1.34 8-3" />
        </>
      )}
      {viewId === "quality" && (
        <>
          <path d="M12 3l7 3v5c0 4.5-3 8.2-7 10-4-1.8-7-5.5-7-10V6l7-3z" />
          <path d="M9 12l2 2 4-4" />
        </>
      )}
      {viewId === "ops" && <path d="M2 12h4l3-7 5 14 3-7h5" />}
    </svg>
  );
}

function MobileBottomTabs({
  activeViewId,
  health,
  onNavigate,
}: {
  readonly activeViewId: ViewId;
  readonly health: SystemHealthSummary;
  readonly onNavigate: (viewId: ViewId) => void;
}): ReactElement {
  return (
    <nav className="bottom-tabs" aria-label="Primary mobile navigation">
      {VIEW_IDS.map((viewId) => {
        const meta = VIEW_META[viewId];
        const active = viewId === activeViewId;
        const beacon = beaconForView(health, viewId);
        return (
          <button
            key={viewId}
            type="button"
            className={`btab ${active ? "active" : ""}`.trim()}
            aria-current={active ? "page" : undefined}
            onClick={() => onNavigate(viewId)}
          >
            <BottomTabIcon viewId={viewId} />
            <span>{meta.label}</span>
            {beacon && beacon.alertCount > 0 && (
              <span className={`btab-badge ${beacon.severity === "warn" ? "warn" : ""}`.trim()}>
                {beacon.alertCount}
              </span>
            )}
          </button>
        );
      })}
    </nav>
  );
}

function BrandMark(): ReactElement {
  return (
    <div className="brand-mark" aria-hidden="true">
      <svg width="14" height="14" viewBox="0 0 16 16" fill="none">
        <path d="M1.5 11.5L5.5 7.5L8.5 9.5L14.5 3.5" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" />
        <path d="M1.5 6.5L14.5 2.5" stroke="currentColor" strokeWidth="1.2" strokeDasharray="2 2" opacity="0.7" />
      </svg>
    </div>
  );
}

function ThemeToggleIcon(): ReactElement {
  return (
    <svg width="16" height="16" viewBox="0 0 16 16" fill="none" aria-hidden="true">
      <circle cx="8" cy="8" r="5.5" stroke="currentColor" strokeWidth="1.5" />
      <path d="M8 2.5A5.5 5.5 0 0 1 8 13.5V2.5Z" fill="currentColor" />
    </svg>
  );
}

export function Layout({
  manifest,
  activeViewId,
  health,
  phase,
  offline,
  nowMs,
  timeZone,
  theme,
  healthSheetOpen,
  onToggleHealthSheet,
  onOpenShortcuts,
  onToggleTheme,
  onNavigate,
  onRefresh,
  children,
}: LayoutProps): ReactElement {
  return (
    <div className="shell">
      <header className="app-header">
        <div className="brand-wrap">
          <button
            type="button"
            className="brand-btn"
            onClick={() => onNavigate("forecast")}
            aria-label="wlindley/forecast home"
          >
            <BrandMark />
            <span className="brand-title brand-repo">wlindley/forecast</span>
            <span className="brand-view-mobile">{VIEW_META[activeViewId].label}</span>
          </button>
          <DesktopNav activeViewId={activeViewId} health={health} onNavigate={(id) => onNavigate(id)} />
        </div>
        <div className="header-right">
          <HealthRibbon
            manifest={manifest}
            health={health}
            phase={phase}
            offline={offline}
            nowMs={nowMs}
            timeZone={timeZone}
            onOpenSheet={() => onToggleHealthSheet(true)}
          />
          <button
            type="button"
            className="icon-btn desktop-only-btn"
            onClick={onOpenShortcuts}
            title="Keyboard shortcuts (?)"
            aria-label="Keyboard shortcuts"
          >
            <span className="mono">?</span>
          </button>
          <button
            type="button"
            className="icon-btn"
            onClick={onToggleTheme}
            title={`Switch to ${theme === "dark" ? "light" : "dark"} theme (t)`}
            aria-label={`Switch to ${theme === "dark" ? "light" : "dark"} theme`}
            data-theme-toggle="1"
          >
            <ThemeToggleIcon />
          </button>
        </div>
      </header>

      <main className="app-main">
        {activeViewId !== "ops" && <MobileAlertTrigger health={health} activeViewId={activeViewId} onNavigate={onNavigate} />}
        {children}
        <footer className="app-footer">
          <span>
            Data licensed under CC BY 4.0 · Sources: HeatpumpMonitor.org &amp; Electricity Authority Te Mana Hiko
          </span>
          <span>
            Auto-refreshes every 60s ·{" "}
            <a href="https://github.com/wlindley/forecast" target="_blank" rel="noreferrer">
              wlindley/forecast
            </a>
          </span>
        </footer>
      </main>

      <MobileBottomTabs activeViewId={activeViewId} health={health} onNavigate={(id) => onNavigate(id)} />

      <HealthSheet
        open={healthSheetOpen}
        manifest={manifest}
        health={health}
        phase={phase}
        offline={offline}
        nowMs={nowMs}
        timeZone={timeZone}
        onClose={() => onToggleHealthSheet(false)}
        onRefresh={onRefresh}
        onNavigate={onNavigate}
      />
    </div>
  );
}
