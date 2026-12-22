import type { ReactElement } from "react";
import "../components/domains.css";
import { StatusBadge } from "../components/StatusBadge";
import { OpsSpendPanel } from "../components/ops/OpsSpendPanel";
import { TriageStreamPanel } from "../components/ops/TriageStreamPanel";
import {
  OPS_WINDOWS,
  OPS_WINDOW_LABELS,
  resolveOpsTab,
  resolveOpsWindow,
  resolveTriageDomain,
  type OpsTabId,
} from "../components/ops/opsModels";
import type { OpsHarnessPayload, OpsWindowKey } from "../data/opsHarnessTypes";
import { parseOpsHarnessPayload } from "../data/validators";
import type { ViewPageProps } from "./pageProps";

function safeOpsPayload(raw: Readonly<Record<string, unknown>> | undefined): OpsHarnessPayload | null {
  if (!raw || raw.awaitingFirstSnapshot === true) return null;
  try { return parseOpsHarnessPayload(raw); } catch { return null; }
}

function PendingCard({ title, summary }: { readonly title: string; readonly summary: string }): ReactElement {
  return (
    <section className="card card--padded">
      <div className="card-head">
        <h2>{title}</h2>
        <StatusBadge status="pending" />
      </div>
      <p className="meta">{summary}</p>
    </section>
  );
}

function OpsTopBar({
  tab,
  alertCount,
  windowKey,
  onTabChange,
  onWindowChange,
}: {
  readonly tab: OpsTabId;
  readonly alertCount: number;
  readonly windowKey: OpsWindowKey;
  readonly onTabChange: (next: OpsTabId) => void;
  readonly onWindowChange: (win: OpsWindowKey) => void;
}): ReactElement {
  return (
    <div className="subtab-row">
      <div className="seg-group" role="tablist" aria-label="Ops sub-modes">
        <button type="button" role="tab" aria-selected={tab === "triage"} className={`seg-btn ${tab === "triage" ? "active" : ""}`} onClick={() => onTabChange("triage")}>Triage{alertCount > 0 ? ` (${alertCount})` : ""}</button>
        <button type="button" role="tab" aria-selected={tab === "spend"} className={`seg-btn ${tab === "spend" ? "active" : ""}`} onClick={() => onTabChange("spend")}>Ops &amp; Spend</button>
      </div>
      {tab === "spend" ? (
        <div className="seg-group" role="group" aria-label="Ops time window">
          {OPS_WINDOWS.map((w) => (
            <button key={w} type="button" className={`seg-btn ${windowKey === w ? "active" : ""}`} aria-pressed={windowKey === w} onClick={() => onWindowChange(w)}>{OPS_WINDOW_LABELS[w]}</button>
          ))}
        </div>
      ) : <span className="card-meta">Cross-domain severity stream · Plain-English diagnoses</span>}
    </div>
  );
}

function renderSpendTab(props: ViewPageProps, windowKey: OpsWindowKey): ReactElement {
  const opsSnap = props.sections.ops_harness;
  const opsData = safeOpsPayload(opsSnap?.payload);
  if (!opsSnap || !opsData || opsSnap.status === "pending") {
    return <PendingCard title="Ops & Spend" summary={opsSnap?.summary || "Awaiting first Ops & Harness snapshot."} />;
  }
  return (
    <OpsSpendPanel
      data={opsData}
      manifest={props.manifest}
      overviewHistory={props.sections.overview?.history ?? []}
      health={props.health}
      windowKey={windowKey}
      selectedWf={props.query.wf ?? ""}
      timeZone={props.timeZone}
      onSelectWf={(wf) => props.onQueryChange({ tab: "spend", wf })}
      onOpenTriage={() => props.onQueryChange({ tab: "triage" })}
      onScrubLockChange={props.onScrubLockChange}
    />
  );
}

export function OpsPage(props: ViewPageProps): ReactElement {
  const tab = resolveOpsTab(props.query);
  const windowKey = resolveOpsWindow(props.query);
  const domain = resolveTriageDomain(props.query.domain);
  return (
    <div className="stack" data-view-page="ops">
      <OpsTopBar
        tab={tab}
        alertCount={props.health.activeAlertCount}
        windowKey={windowKey}
        onTabChange={(next) => props.onQueryChange({ tab: next })}
        onWindowChange={(win) => props.onQueryChange({ tab: "spend", window: win })}
      />
      {tab === "triage" ? (
        <TriageStreamPanel
          health={props.health}
          domain={domain}
          selectedAlertId={props.query.alert ?? ""}
          timeZone={props.timeZone}
          onSelectDomain={(d) => props.onQueryChange({ tab: "triage", domain: d === "all" ? null : d })}
          onSelectAlert={(alert) => props.onQueryChange({ tab: "triage", alert })}
          onNavigate={props.onNavigate}
        />
      ) : renderSpendTab(props, windowKey)}
    </div>
  );
}
