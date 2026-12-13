/**
 * Ops & Harness dashboard page (`#/ops_harness`).
 *
 * User docs:
 *   Displays the single operational cockpit for the repo and VM harness:
 *   Issue-Agent & Shepherd throughput/reliability + 30-day trend + allowlisted
 *   Recent Runs, Unified Token Usage / Estimated API-Equivalent $ spend & live
 *   `agy` quota headroom, Auto-Deploy (`forecast-data`) status, and Core
 *   GitHub Actions workflow health.
 *
 * Maintainer docs:
 *   Depends on `../components/{OpsHarnessViews,StatusBadge}`,
 *   `../data/{types,validators}`, and `./pageProps`. Degrades cleanly to a
 *   pending card before the first snapshot arrives or on schema mismatch.
 */
import { useState, type ReactElement } from "react";
import {
  AgentThroughputCard,
  AutoDeployCard,
  SpendAndQuotaCard,
  WorkflowHealthCard,
} from "../components/OpsHarnessViews";
import { StatusBadge } from "../components/StatusBadge";
import type { OpsHarnessPayload, OpsWindowKey } from "../data/types";
import { parseOpsHarnessPayload } from "../data/validators";
import type { PageProps } from "./pageProps";

function safeOpsHarnessPayload(
  raw: Readonly<Record<string, unknown>> | undefined,
): OpsHarnessPayload | null {
  if (!raw || raw.awaitingFirstSnapshot === true) return null;
  try {
    return parseOpsHarnessPayload(raw);
  } catch {
    return null;
  }
}

export function OpsHarnessPage({ entry, snapshot, timeZone }: PageProps): ReactElement {
  const data = safeOpsHarnessPayload(snapshot?.payload);
  const [windowKey, setWindowKey] = useState<OpsWindowKey>("7d");

  if (!snapshot || !data || snapshot.status === "pending") {
    return (
      <section className="card">
        <div className="card-head">
          <h2>{entry.title}</h2>
          <StatusBadge status={entry.status} />
        </div>
        <p className="meta">
          {entry.summary || "Awaiting first Ops & Harness snapshot from agents-vm."}
        </p>
      </section>
    );
  }

  return (
    <div className="stack">
      <AgentThroughputCard
        title={entry.title}
        status={snapshot.status}
        summary={snapshot.summary}
        repository={data.repository}
        throughput={data.agentThroughput}
        windowKey={windowKey}
        onWindowChange={setWindowKey}
        timeZone={timeZone}
      />
      <SpendAndQuotaCard
        spendAndQuota={data.spendAndQuota}
        windowKey={windowKey}
        rateTableVersion={data.rateTableVersion}
      />
      <AutoDeployCard autoDeploy={data.autoDeploy} timeZone={timeZone} />
      <WorkflowHealthCard workflows={data.workflowHealth} timeZone={timeZone} />
    </div>
  );
}
