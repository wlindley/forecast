import { useState, type ReactElement } from "react";
import {
  DimensionDistributionsCard,
  JudgeHealthFooterCard,
  ModuleHeatmapCard,
} from "../components/CodeReviewViews";
import { ModuleDrillDownCard } from "../components/ModuleDrillDownCard";
import { StatusBadge } from "../components/StatusBadge";
import { formatLocalDateTime } from "../data/timeFormat";
import type { CodeReviewPayload, SectionStatus } from "../data/types";
import { parseCodeReviewPayload } from "../data/validators";
import type { PageProps } from "./pageProps";

function safeCodeReviewPayload(raw: Readonly<Record<string, unknown>> | undefined): CodeReviewPayload | null {
  if (!raw || raw.awaitingFirstSnapshot === true) return null;
  try {
    return parseCodeReviewPayload(raw);
  } catch {
    return null;
  }
}

function ReviewStatusBanner({
  status, summary, data, timeZone,
}: {
  readonly status: SectionStatus;
  readonly summary: string;
  readonly data: CodeReviewPayload;
  readonly timeZone?: string;
}): ReactElement | null {
  const { judgeHealth: h, coverage: c } = data;
  const needsBanner =
    status === "stale" || status === "error" || h.quotaCapped || h.quotaUnavailable === true
    || (c.eligibleModuleCount > 0 && c.evaluatedModuleCount === 0);
  if (!needsBanner) return null;
  const heading = status === "error" ? "Qualitative Code Review Error" : "Qualitative Code Review Warning";
  const lastEval = h.lastEvaluatedAt ?? null;
  return (
    <section className="card" role="status" aria-label="Qualitative code review status alert">
      <div className="card-head">
        <h2>{heading}</h2>
        <StatusBadge status={status} />
      </div>
      <p className="meta">{summary}</p>
      <p className="meta">
        Last module evaluated:{" "}
        <span className="mono">{lastEval ? formatLocalDateTime(lastEval, timeZone) : "None"}</span>
      </p>
    </section>
  );
}

export function CodeReviewPage({ entry, snapshot, timeZone }: PageProps): ReactElement {
  const data = safeCodeReviewPayload(snapshot?.payload);
  const [selectedPath, setSelectedPath] = useState<string | null>(null);

  if (!snapshot || !data) {
    return (
      <section className="card">
        <div className="card-head">
          <h2>{entry.title}</h2>
          <StatusBadge status={entry.status} />
        </div>
        <p className="meta">
          {entry.summary || "Awaiting first nightly Qualitative Code Review snapshot from agents-vm."}
        </p>
      </section>
    );
  }

  const activeModule =
    data.modules.find((m) => m.path === selectedPath) ?? data.modules[0] ?? null;

  return (
    <div className="stack">
      <ReviewStatusBanner status={entry.status} summary={entry.summary} data={data} timeZone={timeZone} />
      <DimensionDistributionsCard data={data} history={snapshot.history} timeZone={timeZone} />
      <ModuleHeatmapCard
        data={data}
        selectedPath={activeModule?.path ?? null}
        onSelect={setSelectedPath}
      />
      {activeModule && (
        <ModuleDrillDownCard
          repository={data.repository}
          module={activeModule}
          dimensions={data.dimensions}
        />
      )}
      <JudgeHealthFooterCard health={data.judgeHealth} />
    </div>
  );
}
