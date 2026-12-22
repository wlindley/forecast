import { useId, type ReactElement } from "react";
import { buildBaselineAreaPath } from "./exceedanceVisuals";
import {
  coverageTone,
  formatBreachRatio,
  formatCovPct,
  formatHorizonTitle,
  formatRelativeAge,
  formatWqlPct,
} from "./formatters";
import type { HorizonCardView, HorizonSlug, PhoneForecastTab } from "./forecastState";

export interface HorizonDeckProps {
  readonly cards: readonly HorizonCardView[];
  readonly activeHorizon: HorizonSlug;
  readonly phoneTab: PhoneForecastTab;
  readonly nowMs: number;
  readonly onSelectHorizon: (slug: HorizonSlug) => void;
  readonly onSelectPhoneTab: (tab: PhoneForecastTab) => void;
}

function sparkCoords(values: readonly number[], w: number, h: number, padX: number, padY: number) {
  const minVal = Math.min(-5, ...values);
  const maxVal = Math.max(1.5, ...values);
  const spanY = Math.max(1e-3, maxVal - minVal);
  const xOf = (i: number): number => padX + (i / (values.length - 1)) * (w - padX * 2);
  const yOf = (v: number): number => padY + (1 - (v - minVal) / spanY) * (h - padY * 2);
  const pts = values.map((v, i) => ({ x: xOf(i), y: yOf(v) }));
  const yZero = yOf(0);
  const lineD = pts.map((p, i) => `${i === 0 ? "M" : "L"}${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(" ");
  return { yZero, lineD, areaD: buildBaselineAreaPath(pts, yZero), hasBreach: values.some((v) => v > 0) };
}

function HeadroomSparkline({ values, label }: { readonly values: readonly number[]; readonly label: string }): ReactElement {
  const clipId = useId();
  const w = 320;
  const h = 64;
  if (values.length < 2) {
    return (
      <svg className="fc-spark-svg" viewBox={`0 0 ${w} ${h}`} role="img" aria-label={`${label} headroom sparkline`}>
        <line x1={8} y1={32} x2={w - 8} y2={32} stroke="var(--border)" strokeDasharray="3 3" />
        <text x={w / 2} y={28} textAnchor="middle" fill="var(--muted)" fontSize="10" fontFamily="var(--font-mono)">Awaiting headroom series</text>
      </svg>
    );
  }
  const c = sparkCoords(values, w, h, 8, 8);
  return (
    <svg className="fc-spark-svg" viewBox={`0 0 ${w} ${h}`} role="img" aria-label={`${label} 30d headroom sparkline`}>
      <defs>
        <clipPath id={clipId}>
          <rect x={8} y={0} width={w - 16} height={Math.max(0, c.yZero)} />
        </clipPath>
      </defs>
      <rect x={8} y={8} width={w - 16} height={Math.max(0, c.yZero - 8)} fill="var(--err-bg)" opacity="0.55" />
      <line x1={8} y1={c.yZero} x2={w - 8} y2={c.yZero} stroke="var(--err)" strokeWidth="1.2" strokeDasharray="4 3" />
      {c.hasBreach && <path d={c.areaD} fill="var(--err)" fillOpacity="0.18" clipPath={`url(#${clipId})`} data-breach-fill="1" />}
      <path d={c.lineD} fill="none" stroke="var(--accent)" strokeWidth="1.8" strokeLinejoin="round" />
      {c.hasBreach && <path d={c.lineD} fill="none" stroke="var(--err)" strokeWidth="2" strokeLinejoin="round" clipPath={`url(#${clipId})`} />}
    </svg>
  );
}

function statusPillMeta(card: HorizonCardView) {
  const tone = card.status === "error" ? "err" : coverageTone(card.coveragePct);
  const degraded = tone === "err" || card.status === "error";
  if (degraded) return { degraded, cls: "pill pill--err", label: "▲ Alert" };
  if (tone === "warn") return { degraded: false, cls: "pill pill--warn", label: "Watch" };
  if (card.status === "pending") return { degraded: false, cls: "pill pill--muted", label: "Pending" };
  return { degraded: false, cls: "pill pill--ok", label: "✓ SLA" };
}

function HorizonCard({
  card, focused, nowMs, onSelect,
}: {
  readonly card: HorizonCardView; readonly focused: boolean; readonly nowMs: number; readonly onSelect: () => void;
}): ReactElement {
  const meta = statusPillMeta(card);
  return (
    <button type="button" className={`sm-card${focused ? " focused" : ""}${meta.degraded ? " degraded" : ""}`} onClick={onSelect} aria-pressed={focused} data-horizon-card={card.slug}>
      <div className="sm-top">
        <span className="sm-horizon">{formatHorizonTitle(card.slug).toUpperCase()}<span className={meta.cls}>{meta.label}</span></span>
        <span className="sm-champ" title={card.activeForecasterId ?? "pending"}>{card.activeForecasterId ?? "Pending"}</span>
      </div>
      <div className="sm-metrics">
        <span className="fc-sm-wql">wQL <strong>{formatWqlPct(card.wqlPct)}</strong></span>
        <span className="fc-sm-cov">
          <strong className={meta.degraded ? "ro-breach" : ""}>{formatCovPct(card.coveragePct)}</strong>
          <span className="fc-sm-denom">({formatBreachRatio(card.breaches, card.slots, card.abstainedSlots, true)})</span>
        </span>
      </div>
      <div className="sm-spark-wrap"><HeadroomSparkline values={card.headroomSpark} label={card.label} /></div>
      <div className="sm-footer"><span>{focused ? "● Focused below" : "Click to focus"}</span><span>{formatRelativeAge(card.generatedAt, nowMs)}</span></div>
    </button>
  );
}

function PhoneHorizonControls({
  cards, activeHorizon, phoneTab, onSelectHorizon, onSelectPhoneTab,
}: Omit<HorizonDeckProps, "nowMs">): ReactElement {
  return (
    <>
      <div className="forecast-sticky-bar fc-phone-only">
        <div className="phone-context-bar fc-seg-fill" role="region" aria-label="Horizon selector">
          <div className="seg-group fc-seg-fill" role="group" aria-label="Forecast horizon">
            {cards.map((card) => (
              <button key={card.slug} type="button" className={`seg-btn${card.slug === activeHorizon ? " active" : ""}`} aria-pressed={card.slug === activeHorizon} onClick={() => onSelectHorizon(card.slug)}>
                {card.slug}{(card.status === "error" || coverageTone(card.coveragePct) === "err") && <span className="fc-horizon-flag">▲</span>}
              </button>
            ))}
          </div>
        </div>
      </div>
      <div className="phone-mode-bar">
        <div className="seg-group fc-seg-fill" role="tablist" aria-label="Forecast sub-view">
          {(["active", "leaderboard", "compare"] as const).map((tab) => (
            <button key={tab} type="button" role="tab" aria-selected={phoneTab === tab} className={`seg-btn${phoneTab === tab ? " active" : ""}`} onClick={() => onSelectPhoneTab(tab)}>
              {tab === "active" ? "Active" : tab === "leaderboard" ? "Leaderboard" : "Compare (2)"}
            </button>
          ))}
        </div>
      </div>
    </>
  );
}

export function HorizonDeck(props: HorizonDeckProps): ReactElement {
  return (
    <>
      <section className="small-multiples-deck" aria-label="3-Horizon Synchronized Small Multiples">
        {props.cards.map((card) => (
          <HorizonCard key={card.slug} card={card} focused={card.slug === props.activeHorizon} nowMs={props.nowMs} onSelect={() => props.onSelectHorizon(card.slug)} />
        ))}
      </section>
      <PhoneHorizonControls {...props} />
    </>
  );
}
