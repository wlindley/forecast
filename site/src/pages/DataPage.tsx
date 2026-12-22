import type { ReactElement } from "react";
import "../components/domains.css";
import { GranularityExplorerPanel } from "../components/data/GranularityExplorerPanel";
import { PipelineSlasPanel } from "../components/data/PipelineSlasPanel";
import { resolveDataTab, type DataTabId } from "../components/data/dataModels";
import { StatusBadge } from "../components/StatusBadge";
import type { DataGranularityPayload } from "../data/granularityTypes";
import { parseDataGranularityPayload } from "../data/granularityValidator";
import type { PipelineHealthPayload } from "../data/types";
import { parsePipelineHealthPayload } from "../data/validators";
import type { ViewPageProps } from "./pageProps";

function safePipelinePayload(raw: Readonly<Record<string, unknown>> | undefined): PipelineHealthPayload | null {
  if (!raw || raw.awaitingFirstSnapshot === true) return null;
  try { return parsePipelineHealthPayload(raw); } catch { return null; }
}

function safeGranularityPayload(raw: Readonly<Record<string, unknown>> | undefined): DataGranularityPayload | null {
  if (!raw || raw.awaitingFirstSnapshot === true) return null;
  try { return parseDataGranularityPayload(raw); } catch { return null; }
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

function DataSubTabs({ tab, onTabChange }: { readonly tab: DataTabId; readonly onTabChange: (next: DataTabId) => void }): ReactElement {
  return (
    <div className="subtab-row">
      <div className="seg-group" role="tablist" aria-label="Data sub-views">
        <button type="button" role="tab" aria-selected={tab === "slas"} className={`seg-btn ${tab === "slas" ? "active" : ""}`} onClick={() => onTabChange("slas")}>SLAs</button>
        <button type="button" role="tab" aria-selected={tab === "explorer"} className={`seg-btn ${tab === "explorer" ? "active" : ""}`} onClick={() => onTabChange("explorer")}>Explorer</button>
      </div>
      <span className="card-meta">5m UTC signed load_kw · zero forward-fill</span>
    </div>
  );
}

function renderSlasTab(props: ViewPageProps): ReactElement {
  const snap = props.sections.pipeline_health;
  const data = safePipelinePayload(snap?.payload);
  const ready = Boolean(snap && data && !(snap.status === "pending" && data.sources.every((s) => s.observationCount === 0)));
  if (!ready || !data || !snap) return <PendingCard title="Pipeline SLAs" summary={snap?.summary || "Awaiting first Data Pipeline Health snapshot."} />;
  return (
    <PipelineSlasPanel
      data={data}
      history={snap.history}
      selectedFeedId={props.query.feed ?? ""}
      timeZone={props.timeZone}
      onSelectFeed={(feed) => props.onQueryChange({ tab: "slas", feed })}
      onNavigate={props.onNavigate}
      onScrubLockChange={props.onScrubLockChange}
    />
  );
}

function renderExplorerTab(props: ViewPageProps): ReactElement {
  const snap = props.sections.data_granularity;
  const data = safeGranularityPayload(snap?.payload);
  if (!snap || !data || data.sources.length === 0) return <PendingCard title="Data Explorer" summary={snap?.summary || "Awaiting first Data Granularity snapshot."} />;
  return (
    <GranularityExplorerPanel
      data={data}
      query={props.query}
      timeZone={props.timeZone}
      onQueryChange={props.onQueryChange}
      onScrubLockChange={props.onScrubLockChange}
    />
  );
}

export function DataPage(props: ViewPageProps): ReactElement {
  const tab = resolveDataTab(props.query);
  return (
    <div className="stack" data-view-page="data">
      <DataSubTabs tab={tab} onTabChange={(next) => props.onQueryChange({ tab: next })} />
      {tab === "slas" ? renderSlasTab(props) : renderExplorerTab(props)}
    </div>
  );
}
