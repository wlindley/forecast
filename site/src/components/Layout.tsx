/**
 * Responsive navigation shell and live freshness header for the status SPA.
 *
 * User docs:
 *   Wraps the active section page with a grouped sidebar/topbar nav, live
 *   freshness badge (`Updated Xm ago` / `Refreshing…` / `Offline — retrying` /
 *   `Updating app…`), and manual refresh button.
 *
 * Maintainer docs:
 *   Depends only on `../data/{timeFormat,types}` and `../state/refreshController`
 *   (type-only). Pure presentation component — zero browser globals or side-effects.
 */
import type { ReactElement, ReactNode } from "react";
import { formatLocalDateTime } from "../data/timeFormat";
import {
  CATEGORY_LABELS,
  SECTION_CATEGORIES,
  type ManifestEntry,
  type SectionCategory,
  type SiteManifest,
} from "../data/types";
import type { RefreshPhase } from "../state/refreshController";

export interface LayoutProps {
  readonly manifest: SiteManifest | null;
  readonly activeSectionId: string;
  readonly phase: RefreshPhase;
  readonly offline: boolean;
  readonly nowMs: number;
  readonly timeZone?: string;
  readonly onNavigate: (sectionId: string) => void;
  readonly onRefresh: () => void;
  readonly children: ReactNode;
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

function freshnessIndicator(
  manifest: SiteManifest | null, phase: RefreshPhase, offline: boolean, nowMs: number,
): { readonly label: string; readonly tone: string } {
  if (phase === "reloading") return { label: "Updating app…", tone: "pill--accent" };
  if (offline) return { label: "Offline — retrying", tone: "pill--warn" };
  if (phase === "refreshing") return { label: "Refreshing…", tone: "pill--accent" };
  if (!manifest) return { label: "Loading…", tone: "" };
  return { label: `Updated ${formatRelativeAge(manifest.generatedAt, nowMs)}`, tone: "pill--ok" };
}

function groupByCategory(sections: readonly ManifestEntry[]): readonly [SectionCategory, readonly ManifestEntry[]][] {
  return SECTION_CATEGORIES
    .map((cat): [SectionCategory, readonly ManifestEntry[]] => [cat, sections.filter((s) => s.category === cat)])
    .filter(([, items]) => items.length > 0);
}

function SidebarNav({
  sections, activeSectionId, onNavigate,
}: {
  readonly sections: readonly ManifestEntry[];
  readonly activeSectionId: string;
  readonly onNavigate: (sectionId: string) => void;
}): ReactElement {
  return (
    <nav className="sidebar" aria-label="Status sections">
      {groupByCategory(sections).map(([category, items]) => (
        <div key={category} className="nav-group">
          <div className="nav-group-title">{CATEGORY_LABELS[category]}</div>
          {items.map((item) => (
            <button
              key={item.id}
              type="button"
              className={`nav-item ${item.id === activeSectionId ? "nav-item--active" : ""}`}
              aria-current={item.id === activeSectionId ? "page" : undefined}
              onClick={() => onNavigate(item.id)}
            >
              <span className={`dot dot--${item.status}`} aria-hidden="true" />
              <span>{item.title}</span>
            </button>
          ))}
        </div>
      ))}
    </nav>
  );
}

export function Layout({
  manifest, activeSectionId, phase, offline, nowMs, timeZone, onNavigate, onRefresh, children,
}: LayoutProps): ReactElement {
  const indicator = freshnessIndicator(manifest, phase, offline, nowMs);
  const freshnessTitle = manifest ? formatLocalDateTime(manifest.generatedAt, timeZone) : undefined;
  return (
    <div className="shell">
      <header className="topbar">
        <div className="brand">
          <button type="button" className="brand-title" onClick={() => onNavigate("overview")}>
            wlindley/forecast
          </button>
          <span className="subtitle">Project Status</span>
        </div>
        <div className="topbar-meta">
          {manifest && (
            <span className="pill mono" title={manifest.gitSha}>
              {manifest.gitShortSha}
            </span>
          )}
          <span className={`pill ${indicator.tone}`} role="status" title={freshnessTitle}>
            {indicator.label}
          </span>
          <button type="button" className="btn" onClick={onRefresh} disabled={phase === "refreshing"}>
            Refresh
          </button>
        </div>
      </header>

      <div className="workspace">
        {manifest && (
          <SidebarNav sections={manifest.sections} activeSectionId={activeSectionId} onNavigate={onNavigate} />
        )}
        <main className="content">{children}</main>
      </div>

      <footer className="footer">
        <span>Auto-refreshes every 60s while active · Preserves route &amp; scroll position</span>
        <a href="https://github.com/wlindley/forecast" target="_blank" rel="noreferrer">
          GitHub Repository
        </a>
      </footer>
    </div>
  );
}
