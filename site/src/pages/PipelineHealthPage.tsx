/**
 * Data Pipeline Health dashboard page (`#/pipeline_health`).
 *
 * User docs:
 *   Displays all 5 pipeline health cards (Source Freshness & Lag, 5m
 *   Completeness across 24h/7d/30d, Reconciliation Parity, Recent
 *   Ingest/Reconcile Runs, and Redacted GCS Backup Status) plus the 30-day
 *   daily completeness & freshness trend charts.
 *
 * Maintainer docs:
 *   Depends on `../components/{PipelineHealthTrendChart,PipelineHealthViews,StatusBadge}`,
 *   `../data/{types,validators}`, and `./pageProps`. Degrades cleanly to a
 *   pending card before the first snapshot arrives or on schema mismatch.
 */
import type { ReactElement } from "react";
import { PipelineHealthTrendSection } from "../components/PipelineHealthTrendChart";
import {
  CompletenessCard,
  GcsBackupCard,
  IngestRunsCard,
  ReconciliationParityCard,
  SourceFreshnessCard,
} from "../components/PipelineHealthViews";
import { StatusBadge } from "../components/StatusBadge";
import type { PipelineHealthPayload } from "../data/types";
import { parsePipelineHealthPayload } from "../data/validators";
import type { PageProps } from "./pageProps";

function safePipelineHealthPayload(
  raw: Readonly<Record<string, unknown>> | undefined,
): PipelineHealthPayload | null {
  if (!raw || raw.awaitingFirstSnapshot === true) return null;
  try {
    return parsePipelineHealthPayload(raw);
  } catch {
    return null;
  }
}

export function PipelineHealthPage({ entry, snapshot, timeZone }: PageProps): ReactElement {
  const data = safePipelineHealthPayload(snapshot?.payload);

  if (!snapshot || !data || (snapshot.status === "pending" && data.sources.every((s) => s.observationCount === 0))) {
    return (
      <section className="card">
        <div className="card-head">
          <h2>{entry.title}</h2>
          <StatusBadge status={entry.status} />
        </div>
        <p className="meta">
          {entry.summary || "Awaiting first Data Pipeline Health snapshot from agents-vm."}
        </p>
      </section>
    );
  }

  return (
    <div className="stack">
      <SourceFreshnessCard
        title={entry.title}
        status={snapshot.status}
        summary={snapshot.summary}
        sources={data.sources}
        timeZone={timeZone}
      />
      <CompletenessCard sources={data.sources} />
      <PipelineHealthTrendSection
        dailySeries={data.dailyCompleteness30d}
        history={snapshot.history}
        timeZone={timeZone}
      />
      <ReconciliationParityCard reconciliation={data.reconciliation} timeZone={timeZone} />
      <IngestRunsCard ingestRuns={data.ingestRuns} timeZone={timeZone} />
      <GcsBackupCard backups={data.backups} timeZone={timeZone} />
    </div>
  );
}
