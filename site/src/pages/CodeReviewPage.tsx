/**
 * Qualitative Code Review dashboard page (`#/code_review`).
 *
 * User docs:
 *   Renders all 4 advisory BARS code-review views: dimension distributions and
 *   version-annotated ordinal median trends, hotspot-sorted module × dimension
 *   anchor heatmap, interactive module drill-down with paired deterministic
 *   proxies and SHA-pinned GitHub permalinks, and judge-health telemetry.
 *
 * Maintainer docs:
 *   Depends on `../components/{CodeReviewViews,ModuleDrillDownCard,StatusBadge}`,
 *   `../data/{types,validators}`, and `./pageProps`.
 */
import { useState, type ReactElement } from "react";
import {
  DimensionDistributionsCard,
  JudgeHealthFooterCard,
  ModuleHeatmapCard,
} from "../components/CodeReviewViews";
import { ModuleDrillDownCard } from "../components/ModuleDrillDownCard";
import { StatusBadge } from "../components/StatusBadge";
import type { CodeReviewPayload } from "../data/types";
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
