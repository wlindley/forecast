import type { ReactElement } from "react";
import "../components/domains.css";
import { StatusBadge } from "../components/StatusBadge";
import { BarsLedgerPanel } from "../components/quality/BarsLedgerPanel";
import { ConformancePanel } from "../components/quality/ConformancePanel";
import { ModuleDagPanel } from "../components/quality/ModuleDagPanel";
import { resolveDimensionFilter, resolveQualityTab, type QualityTabId } from "../components/quality/qualityModels";
import type { CodeQualityPayload, CodeReviewPayload } from "../data/types";
import { parseCodeQualityPayload, parseCodeReviewPayload } from "../data/validators";
import type { ViewPageProps } from "./pageProps";

function safeCodeQuality(raw: Readonly<Record<string, unknown>> | undefined): CodeQualityPayload | null {
  if (!raw || raw.awaitingFirstSnapshot === true) return null;
  try { return parseCodeQualityPayload(raw); } catch { return null; }
}

function safeCodeReview(raw: Readonly<Record<string, unknown>> | undefined): CodeReviewPayload | null {
  if (!raw || raw.awaitingFirstSnapshot === true) return null;
  try { return parseCodeReviewPayload(raw); } catch { return null; }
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

function QualitySubTabs({
  tab,
  rubricVersion,
  onTabChange,
}: {
  readonly tab: QualityTabId;
  readonly rubricVersion: string | null;
  readonly onTabChange: (next: QualityTabId) => void;
}): ReactElement {
  return (
    <div className="subtab-row">
      <div className="seg-group" role="tablist" aria-label="Quality sub-views">
        <button type="button" role="tab" aria-selected={tab === "bars"} className={`seg-btn ${tab === "bars" ? "active" : ""}`} onClick={() => onTabChange("bars")}>BARS &amp; Risks</button>
        <button type="button" role="tab" aria-selected={tab === "dag"} className={`seg-btn ${tab === "dag" ? "active" : ""}`} onClick={() => onTabChange("dag")}>Module DAG</button>
        <button type="button" role="tab" aria-selected={tab === "conformance"} className={`seg-btn ${tab === "conformance" ? "active" : ""}`} onClick={() => onTabChange("conformance")}>Conformance</button>
      </div>
      <span className="card-meta">{rubricVersion ? `Ordinal BARS v${rubricVersion} · ` : ""}Zero composite vanity scores</span>
    </div>
  );
}

function renderBarsTab(props: ViewPageProps, cr: CodeReviewPayload | null, cq: CodeQualityPayload | null): ReactElement {
  const crSnap = props.sections.code_review;
  if (!cr || !crSnap) return <PendingCard title="BARS & Risks" summary={crSnap?.summary || "Awaiting first Qualitative Code Review snapshot."} />;
  const activeDim = resolveDimensionFilter(props.query.dim);
  return (
    <BarsLedgerPanel
      cr={cr}
      cq={cq}
      status={crSnap.status}
      summary={crSnap.summary}
      activeDim={activeDim}
      selectedModule={props.query.module ?? ""}
      timeZone={props.timeZone}
      onToggleDim={(dim) => props.onQueryChange({ dim: activeDim === dim ? null : dim })}
      onSelectModule={(mod) => props.onQueryChange({ tab: "bars", module: mod })}
      onJumpDag={(pkg) => props.onQueryChange({ tab: "dag", pkg })}
      onNavigate={props.onNavigate}
    />
  );
}

function renderDagTab(props: ViewPageProps, cq: CodeQualityPayload | null, cr: CodeReviewPayload | null): ReactElement {
  if (!cq) return <PendingCard title="Module DAG" summary={props.sections.code_quality?.summary || "Awaiting Code Quality DAG snapshot."} />;
  return (
    <ModuleDagPanel
      cq={cq}
      cr={cr}
      selectedPkg={props.query.pkg ?? ""}
      onSelectPkg={(pkg) => props.onQueryChange({ tab: "dag", pkg })}
      onInspectModule={(mod) => props.onQueryChange({ tab: "bars", module: mod })}
    />
  );
}

function renderConformanceTab(props: ViewPageProps, cq: CodeQualityPayload | null, cr: CodeReviewPayload | null): ReactElement {
  const cqSnap = props.sections.code_quality;
  if (!cq || !cqSnap) return <PendingCard title="Conformance" summary={cqSnap?.summary || "Awaiting Code Quality snapshot."} />;
  return (
    <ConformancePanel
      cq={cq}
      cr={cr}
      history={cqSnap.history}
      timeZone={props.timeZone}
      onNavigate={props.onNavigate}
      onScrubLockChange={props.onScrubLockChange}
    />
  );
}

export function QualityPage(props: ViewPageProps): ReactElement {
  const tab = resolveQualityTab(props.query);
  const cr = safeCodeReview(props.sections.code_review?.payload);
  const cq = safeCodeQuality(props.sections.code_quality?.payload);
  return (
    <div className="stack" data-view-page="quality">
      <QualitySubTabs tab={tab} rubricVersion={cr?.rubricVersion ?? null} onTabChange={(next) => props.onQueryChange({ tab: next })} />
      {tab === "bars" ? renderBarsTab(props, cr, cq) : tab === "dag" ? renderDagTab(props, cq, cr) : renderConformanceTab(props, cq, cr)}
    </div>
  );
}
