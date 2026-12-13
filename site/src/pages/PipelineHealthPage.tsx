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
