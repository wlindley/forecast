/**
 * Generic fallback view for registered sections without a dedicated page yet.
 *
 * User docs:
 *   Automatically rendered for any section registered in `manifest.json` that
 *   does not yet have a custom component in `pages/registry.ts`. Displays
 *   status, freshness, summary, and raw JSON preview once snapshots arrive.
 *
 * Maintainer docs:
 *   Depends only on `../components/StatusBadge`, `../data/{timeFormat,types}`,
 *   and `./pageProps`.
 */
import type { ReactElement } from "react";
import { StatusBadge } from "../components/StatusBadge";
import { formatLocalDateTime } from "../data/timeFormat";
import { CATEGORY_LABELS } from "../data/types";
import type { PageProps } from "./pageProps";

function formatFreshness(seconds: number | null | undefined): string {
  if (!seconds) return "No freshness limit";
  const hours = Math.round((seconds / 3600) * 10) / 10;
  return `Freshness SLA: ${hours}h`;
}

export function SectionPlaceholderPage({ entry, snapshot, onNavigate, timeZone }: PageProps): ReactElement {
  const description = typeof snapshot?.payload.description === "string" ? snapshot.payload.description : null;
  const hasLivePayload = snapshot !== null && entry.status !== "pending";

  return (
    <div className="stack">
      <section className="card">
        <div className="card-head">
          <div>
            <h2>{entry.title}</h2>
            <p className="meta">{CATEGORY_LABELS[entry.category]} · {formatFreshness(snapshot?.freshnessMaxAgeSeconds)}</p>
          </div>
          <StatusBadge status={entry.status} />
        </div>
        <p>{entry.summary}</p>
        {description && <p className="meta">{description}</p>}
        <p className="meta">
          Last updated:{" "}
          <span className="mono" title={entry.updatedAt}>{formatLocalDateTime(entry.updatedAt, timeZone)}</span>
        </p>
      </section>

      {hasLivePayload && (
        <section className="card">
          <div className="card-head">
            <h2>Latest Snapshot Payload</h2>
            <span className="meta">{snapshot.history.length} history points</span>
          </div>
          <pre className="json-preview">{JSON.stringify(snapshot.payload, null, 2)}</pre>
        </section>
      )}

      <div>
        <button type="button" className="btn" onClick={() => onNavigate("overview")}>
          ← Back to System Overview
        </button>
      </div>
    </div>
  );
}
