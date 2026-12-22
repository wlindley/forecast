import type { ReactElement } from "react";
import { formatLocalDateTime } from "../../data/timeFormat";
import { coverageTone, formatBreachRatio, formatCovPct, formatDurationSec, formatHorizonTitle, formatWqlPct } from "./formatters";
import type { HorizonSlug } from "./forecastState";
import type { ForecastModelRow } from "./leaderboardModel";

export interface ModelDossierProps {
  readonly model: ForecastModelRow | null;
  readonly horizon: HorizonSlug;
  readonly isCompareA: boolean;
  readonly isCompareB: boolean;
  readonly timeZone?: string;
  readonly onSetCompareA: (alias: string) => void;
  readonly onSetCompareB: (alias: string) => void;
  readonly onInspectDataSlas: () => void;
}

function DossierSummarySection({ model, horizon, isCompareA, isCompareB, onSetCompareA, onSetCompareB }: Omit<ModelDossierProps, "model" | "timeZone" | "onInspectDataSlas"> & { readonly model: ForecastModelRow }): ReactElement {
  const badgeClass = model.isActiveChampion ? "pill pill--accent" : model.isWarmup ? "pill pill--warn" : "pill pill--muted";
  const badgeText = model.isActiveChampion ? "Active" : model.isWarmup ? "Warmup" : "Challenger";
  return (
    <div className="insp-section">
      <div className="fc-row-flex" style={{ justifyContent: "space-between" }}><strong className="mono">{model.modelAlias}</strong><span className={badgeClass}>{badgeText}</span></div>
      <div className="fc-dossier-actions">
        <button type="button" className={`chip-toggle${isCompareA ? " active" : ""}`} onClick={() => onSetCompareA(model.modelAlias)}>Set as Compare A</button>
        <button type="button" className={`chip-toggle${isCompareB ? " active-b" : ""}`} onClick={() => onSetCompareB(model.modelAlias)}>Set as Compare B</button>
      </div>
      <div className="insp-kv-grid" style={{ marginTop: "8px" }}>
        <div className="insp-kv"><div className="insp-k">GeoMean wQL</div><div className="insp-v">{formatWqlPct(model.normalizedPinballPct)}</div></div>
        <div className="insp-kv"><div className="insp-k">Coverage (b/N)</div><div className="insp-v">{formatCovPct(model.coveragePct)} ({formatBreachRatio(model.exceedanceCount, model.evaluatedSlots)})</div></div>
        <div className="insp-kv"><div className="insp-k">Over-Fcst · Max Exc</div><div className="insp-v">{model.overForecastPct !== null ? `+${model.overForecastPct.toFixed(1)}%` : "—"} · {model.maxExceedancePct !== null ? `${model.maxExceedancePct.toFixed(1)}%` : "—"}</div></div>
        <div className="insp-kv"><div className="insp-k">Exc Loss · Time</div><div className="insp-v">{model.exceedanceLossSharePct !== null ? `${Math.round(model.exceedanceLossSharePct)}% exc` : "—"} · {formatDurationSec(model.runtimeSeconds)}</div></div>
      </div>
      <div className="fc-dossier-note">{model.modelName}@{model.modelVersion} ({model.modelKind}) · {formatHorizonTitle(horizon)}{model.monteCarlo ? ` · MC SLA ${model.monteCarlo.slaPassCount}/${model.monteCarlo.trialCount} (${model.monteCarlo.slaPassRatePct.toFixed(1)}%)` : ""}</div>
    </div>
  );
}

function DossierSeriesList({ model }: { readonly model: ForecastModelRow }): ReactElement {
  return (
    <div className="insp-section">
      <div className="fc-row-flex" style={{ justifyContent: "space-between", marginBottom: "6px" }}>
        <span className="card-title">Per-Series Breakdown ({model.seriesBreakdown.length})</span>
        <span className="card-meta">Coverage (b/N)</span>
      </div>
      {model.seriesBreakdown.map((s) => {
        const tone = coverageTone(s.coveragePct);
        const tip = `${s.seriesId}${s.overForecastPct !== null ? ` · Over-Fcst +${s.overForecastPct.toFixed(1)}%` : ""}${s.maxExceedancePct !== null ? ` · Max Exc ${s.maxExceedancePct.toFixed(1)}%` : ""}`;
        return (
          <div key={s.seriesId} className="fc-series-row">
            <span className="mono fc-trunc" title={tip}>{s.shortLabel}</span>
            <span className="mono">
              <strong className={tone !== "muted" ? `fc-cov-pct--${tone}` : ""}>{formatCovPct(s.coveragePct)}</strong>{" "}
              <span className="fc-cov-denom">({formatBreachRatio(s.exceedanceCount, s.abstainedSlots > 0 ? s.totalSlots : s.evaluatedSlots, s.abstainedSlots, true)}) · {formatWqlPct(s.normalizedPinballPct)}</span>
            </span>
          </div>
        );
      })}
    </div>
  );
}

function DossierArtifacts({ model, timeZone }: { readonly model: ForecastModelRow; readonly timeZone?: string }): ReactElement | null {
  if (model.savedArtifacts.length === 0) return null;
  return (
    <div className="insp-section">
      <div className="card-title" style={{ marginBottom: "6px" }}>Saved Artifacts</div>
      {model.savedArtifacts.map((art) => (
        <div key={art.artifactId} className="fc-series-row">
          <span className="mono fc-trunc" title={art.artifactId}>{art.artifactId}</span>
          <span className="mono fc-cov-denom">{formatLocalDateTime(art.trainedAsOfUtc, timeZone)}</span>
        </div>
      ))}
    </div>
  );
}

export function ModelDossier(props: ModelDossierProps): ReactElement {
  if (!props.model) {
    return <div className="insp-section"><p className="meta">Select any model row in the leaderboard to inspect per-series coverage and artifacts.</p></div>;
  }
  return (
    <div data-model-dossier={props.model.modelAlias}>
      <DossierSummarySection model={props.model} horizon={props.horizon} isCompareA={props.isCompareA} isCompareB={props.isCompareB} onSetCompareA={props.onSetCompareA} onSetCompareB={props.onSetCompareB} />
      <DossierSeriesList model={props.model} />
      <DossierArtifacts model={props.model} timeZone={props.timeZone} />
      <div className="insp-section">
        <div className="card-title" style={{ marginBottom: "4px" }}>Upstream Feed Health</div>
        <button type="button" className="cross-link-btn" onClick={props.onInspectDataSlas}><span>Inspect Data SLAs →</span><span className="mono">Data</span></button>
      </div>
    </div>
  );
}
