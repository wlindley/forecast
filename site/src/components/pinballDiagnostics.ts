import { formatLocalDateTime } from "../data/timeFormat";
import { computeNiceTicks, formatTraceXTick, type TraceViewMode } from "./modelsTraceModel";

export const DIAG_W = 760;
export const DIAG_PAD_L = 62;
export const DIAG_PAD_R = 16;
export const STRIP_H = 26;
export const STRIP_BAR_Y = 6;
export const STRIP_BAR_H = 14;
export const PINBALL_H = 132;
export const PINBALL_PAD_T = 16;
export const PINBALL_PAD_B = 28;

export type PinballDisplayMode = "cumulative" | "step";

export interface PinballDetailInput {
  readonly tsUtc: number;
  readonly actualKw: number | null;
  readonly forecastKw: number | null;
  readonly baselineKw?: number | null;
  readonly isExceedance: boolean;
}

export interface PinballHourlyInput {
  readonly bucketStartUtc: number;
  readonly actualMeanKw: number | null;
  readonly actualMaxKw: number | null;
  readonly forecastAtMaxActualKw: number | null;
  readonly forecastMeanKw: number | null;
  readonly exceedanceCount: number;
  readonly slotCount: number;
  readonly evaluatedSlots?: number;
  readonly shortfallSumKw?: number;
  readonly excessSumKw?: number;
}

export interface PinballExceedanceInput {
  readonly tsUtc: number;
  readonly shortfallKw: number;
}

export interface PinballSwitchInput {
  readonly key: string;
  readonly tsUtc: number;
  readonly label: string;
}

export interface ExceedanceStripCell {
  readonly key: string;
  readonly x: number;
  readonly width: number;
  readonly opacity: number;
  readonly count: number;
  readonly tooltip: string;
}

export interface ExceedanceStripModel {
  readonly cells: readonly ExceedanceStripCell[];
  readonly totalExceedances: number;
  readonly affectedBuckets: number;
  readonly totalBuckets: number;
  readonly isHourly: boolean;
}

export interface PinballAxisTick {
  readonly pos: number;
  readonly label: string;
}

export interface PinballBar {
  readonly key: string;
  readonly x: number;
  readonly width: number;
  readonly excessY: number;
  readonly excessH: number;
  readonly shortfallY: number;
  readonly shortfallH: number;
  readonly tooltip: string;
}

export interface PinballSwitchLine {
  readonly key: string;
  readonly x: number;
  readonly label: string;
}

export interface PinballSummary {
  readonly meanPinballKw: number | null;
  readonly meanShortfallPinballKw: number | null;
  readonly meanExcessPinballKw: number | null;
  readonly shortfallSharePct: number | null;
  readonly baselineMeanPinballKw: number | null;
  readonly isEstimated: boolean;
}

export interface PinballPlotGeometry {
  readonly hasData: boolean;
  readonly mode: PinballDisplayMode;
  readonly unitLabel: string;
  readonly excessAreaPath: string;
  readonly shortfallAreaPath: string;
  readonly totalLinePath: string;
  readonly baselinePath: string;
  readonly bars: readonly PinballBar[];
  readonly switches: readonly PinballSwitchLine[];
  readonly yTicks: readonly PinballAxisTick[];
  readonly xTicks: readonly PinballAxisTick[];
}

export interface PinballChartModel extends PinballPlotGeometry {
  readonly summary: PinballSummary;
}

export interface SeriesExceedanceStripRow {
  readonly seriesId: string;
  readonly shortLabel: string;
  readonly color: string;
  readonly strip: ExceedanceStripModel;
}

export interface CombinedWqlSeriesInput {
  readonly seriesId: string;
  readonly shortLabel: string;
  readonly color: string;
  readonly detailPoints?: readonly PinballDetailInput[];
  readonly hourlyBuckets?: readonly PinballHourlyInput[];
  readonly exceedances?: readonly PinballExceedanceInput[];
}

export interface CombinedWqlSummary {
  readonly meanWqlPct: number | null;
  readonly meanShortfallWqlPct: number | null;
  readonly meanExcessWqlPct: number | null;
  readonly shortfallSharePct: number | null;
  readonly baselineMeanWqlPct: number | null;
  readonly seriesCount: number;
  readonly isEstimated: boolean;
}

export interface CombinedWqlChartModel extends PinballPlotGeometry {
  readonly summary: CombinedWqlSummary;
}

interface PinballStepPoint {
  readonly tsUtc: number;
  readonly spanSeconds: number;
  readonly weightHours: number;
  readonly shortfall: number;
  readonly excess: number;
  readonly baseline: number | null;
}

interface PlotConfig {
  readonly unitLabel: string;
  readonly cumulativeUnitLabel: string;
  readonly cumulativeScale: (totalWeightHours: number) => number;
  readonly minScaleMax: number;
  readonly formatStepTooltip: (tsUtc: number, shortfall: number, excess: number, timeZone?: string) => string;
}

const KW_PLOT_CONFIG: PlotConfig = {
  unitLabel: "kW",
  cumulativeUnitLabel: "kWh",
  cumulativeScale: () => 1,
  minScaleMax: 0.001,
  formatStepTooltip: (tsUtc, shortfall, excess, timeZone) =>
    `${formatLocalDateTime(tsUtc, timeZone)} · Pinball ${(shortfall + excess).toFixed(2)} kW (shortfall ${shortfall.toFixed(2)} · excess ${excess.toFixed(2)})`,
};

const WQL_PLOT_CONFIG: PlotConfig = {
  unitLabel: "%",
  cumulativeUnitLabel: "%",
  cumulativeScale: (totalWeightHours) => (totalWeightHours > 0 ? 1 / totalWeightHours : 0),
  minScaleMax: 0.0001,
  formatStepTooltip: (tsUtc, shortfall, excess, timeZone) =>
    `${formatLocalDateTime(tsUtc, timeZone)} · Combined wQL ${(shortfall + excess).toFixed(3)}% (shortfall ${shortfall.toFixed(3)}% · excess ${excess.toFixed(3)}%)`,
};

export function computeSlotPinball(
  actualKw: number,
  forecastKw: number,
  tau: number,
): { readonly shortfallCost: number; readonly excessCost: number; readonly total: number } {
  const shortfallCost = tau * Math.max(0, actualKw - forecastKw);
  const excessCost = (1 - tau) * Math.max(0, forecastKw - actualKw);
  return { shortfallCost, excessCost, total: shortfallCost + excessCost };
}

function makeXOf(startUtc: number, endUtc: number): (ts: number) => number {
  const spanX = Math.max(1, endUtc - startUtc);
  const plotW = DIAG_W - DIAG_PAD_L - DIAG_PAD_R;
  return (ts: number) => DIAG_PAD_L + Math.max(0, Math.min(1, (ts - startUtc) / spanX)) * plotW;
}

export function formatPinballTick(v: number): string {
  const abs = Math.abs(v);
  if (abs >= 1_000_000) return `${Number((v / 1_000_000).toFixed(2))}M`;
  if (abs >= 1000) return `${Number((v / 1000).toFixed(2))}k`;
  if (abs >= 100 || Number.isInteger(v)) return v.toFixed(0);
  if (abs >= 10) return v.toFixed(1);
  if (abs >= 0.1) return v.toFixed(2);
  if (abs >= 0.01) return `${Number(v.toFixed(3))}`;
  return `${Number(v.toFixed(4))}`;
}

export function buildDetailExceedanceStrip(
  points: readonly PinballDetailInput[],
  startUtc: number,
  endUtc: number,
  timeZone?: string,
): ExceedanceStripModel {
  const xOf = makeXOf(startUtc, endUtc);
  const plotW = DIAG_W - DIAG_PAD_L - DIAG_PAD_R;
  const tickW = Math.max(2, plotW / Math.max(1, points.length));
  const cells: ExceedanceStripCell[] = [];
  for (const pt of points) {
    if (!pt.isExceedance || pt.tsUtc < startUtc || pt.tsUtc > endUtc) continue;
    const x = Math.max(DIAG_PAD_L, xOf(pt.tsUtc) - tickW / 2);
    cells.push({
      key: `strip-d-${pt.tsUtc}`,
      x,
      width: tickW,
      opacity: 0.9,
      count: 1,
      tooltip: `${formatLocalDateTime(pt.tsUtc, timeZone)} · 5m exceedance`,
    });
  }
  return {
    cells,
    totalExceedances: cells.length,
    affectedBuckets: cells.length,
    totalBuckets: points.length,
    isHourly: false,
  };
}

export function buildHourlyExceedanceStrip(
  buckets: readonly PinballHourlyInput[],
  startUtc: number,
  endUtc: number,
  timeZone?: string,
): ExceedanceStripModel {
  const xOf = makeXOf(startUtc, endUtc);
  const cells: ExceedanceStripCell[] = [];
  let totalExceedances = 0;
  for (const b of buckets) {
    if (b.exceedanceCount <= 0) continue;
    totalExceedances += b.exceedanceCount;
    const x0 = xOf(Math.max(startUtc, b.bucketStartUtc));
    const x1 = xOf(Math.min(endUtc, b.bucketStartUtc + 3600));
    const rate = b.exceedanceCount / Math.max(1, b.slotCount);
    cells.push({
      key: `strip-h-${b.bucketStartUtc}`,
      x: x0,
      width: Math.max(1.8, x1 - x0),
      opacity: Number((0.35 + 0.65 * Math.min(1, rate)).toFixed(2)),
      count: b.exceedanceCount,
      tooltip: `${formatLocalDateTime(b.bucketStartUtc, timeZone)} · ${b.exceedanceCount}/${b.slotCount} slots exceeded`,
    });
  }
  return {
    cells,
    totalExceedances,
    affectedBuckets: cells.length,
    totalBuckets: buckets.length,
    isHourly: true,
  };
}

function groupExceedancesByHour(
  exceedances: readonly PinballExceedanceInput[],
): Map<number, { sum: number; count: number }> {
  const byHour = new Map<number, { sum: number; count: number }>();
  for (const e of exceedances) {
    const bStart = Math.floor((e.tsUtc - 300) / 3600) * 3600;
    const prev = byHour.get(bStart);
    if (prev) {
      prev.sum += e.shortfallKw;
      prev.count += 1;
    } else {
      byHour.set(bStart, { sum: e.shortfallKw, count: 1 });
    }
  }
  return byHour;
}

function detailSteps(points: readonly PinballDetailInput[], tau: number): readonly PinballStepPoint[] {
  const steps: PinballStepPoint[] = [];
  for (const p of points) {
    if (p.actualKw === null || p.forecastKw === null) continue;
    const { shortfallCost, excessCost } = computeSlotPinball(p.actualKw, p.forecastKw, tau);
    const baselineKw = p.baselineKw !== undefined && p.baselineKw !== null
      ? computeSlotPinball(p.actualKw, p.baselineKw, tau).total
      : null;
    steps.push({
      tsUtc: p.tsUtc,
      spanSeconds: 300,
      weightHours: 300 / 3600,
      shortfall: shortfallCost,
      excess: excessCost,
      baseline: baselineKw,
    });
  }
  return steps;
}

function hourlySteps(
  buckets: readonly PinballHourlyInput[],
  exceedances: readonly PinballExceedanceInput[],
  tau: number,
): { readonly steps: readonly PinballStepPoint[]; readonly isEstimated: boolean } {
  const excByHour = groupExceedancesByHour(exceedances);
  const steps: PinballStepPoint[] = [];
  let hasEstimated = false;
  for (const b of buckets) {
    if (b.slotCount <= 0) continue;
    const denom = b.evaluatedSlots ?? b.slotCount;
    if (denom > 0 && b.shortfallSumKw !== undefined && b.excessSumKw !== undefined) {
      steps.push({
        tsUtc: b.bucketStartUtc + 1800,
        spanSeconds: 3600,
        weightHours: (denom * 300) / 3600,
        shortfall: (tau * b.shortfallSumKw) / denom,
        excess: ((1 - tau) * b.excessSumKw) / denom,
        baseline: null,
      });
      continue;
    }
    if (b.actualMeanKw === null && b.actualMaxKw === null) continue;
    if (b.forecastMeanKw === null && b.forecastAtMaxActualKw === null) continue;
    hasEstimated = true;
    const exc = excByHour.get(b.bucketStartUtc);
    let shortfallKw = 0;
    if (b.exceedanceCount > 0) {
      if (exc && exc.count > 0) {
        shortfallKw = (tau * exc.sum * (b.exceedanceCount / exc.count)) / b.slotCount;
      } else if (b.actualMaxKw !== null && b.forecastAtMaxActualKw !== null) {
        shortfallKw = tau * Math.max(0, b.actualMaxKw - b.forecastAtMaxActualKw) * (b.exceedanceCount / b.slotCount);
      }
    }
    const covFrac = Math.max(0, (b.slotCount - b.exceedanceCount) / b.slotCount);
    const excessKw = b.actualMeanKw !== null && b.forecastMeanKw !== null
      ? (1 - tau) * Math.max(0, b.forecastMeanKw - b.actualMeanKw) * covFrac
      : 0;
    steps.push({
      tsUtc: b.bucketStartUtc + 1800,
      spanSeconds: 3600,
      weightHours: (b.slotCount * 300) / 3600,
      shortfall: shortfallKw,
      excess: excessKw,
      baseline: null,
    });
  }
  return { steps, isEstimated: steps.length > 0 && hasEstimated };
}

function summarizeSteps(steps: readonly PinballStepPoint[], isEstimated: boolean): PinballSummary {
  if (steps.length === 0) {
    return {
      meanPinballKw: null,
      meanShortfallPinballKw: null,
      meanExcessPinballKw: null,
      shortfallSharePct: null,
      baselineMeanPinballKw: null,
      isEstimated,
    };
  }
  let wSum = 0;
  let sfSum = 0;
  let exSum = 0;
  let baseSum = 0;
  let baseW = 0;
  for (const s of steps) {
    wSum += s.weightHours;
    sfSum += s.shortfall * s.weightHours;
    exSum += s.excess * s.weightHours;
    if (s.baseline !== null) {
      baseSum += s.baseline * s.weightHours;
      baseW += s.weightHours;
    }
  }
  const meanShortfall = wSum > 0 ? sfSum / wSum : null;
  const meanExcess = wSum > 0 ? exSum / wSum : null;
  const meanTotal = meanShortfall !== null && meanExcess !== null ? meanShortfall + meanExcess : null;
  const shortfallSharePct = meanTotal !== null && meanTotal > 0 && meanShortfall !== null
    ? (meanShortfall / meanTotal) * 100
    : meanTotal === 0 ? 0 : null;
  return {
    meanPinballKw: meanTotal,
    meanShortfallPinballKw: meanShortfall,
    meanExcessPinballKw: meanExcess,
    shortfallSharePct,
    baselineMeanPinballKw: baseW > 0 ? baseSum / baseW : null,
    isEstimated,
  };
}

function buildAreaPolygon(
  xs: readonly number[],
  loYs: readonly number[],
  hiYs: readonly number[],
): string {
  if (xs.length < 2) return "";
  const upper = xs.map((x, i) => `${i === 0 ? "M" : "L"} ${x.toFixed(1)} ${hiYs[i].toFixed(1)}`);
  const lower = [...xs].reverse().map((x, idx) => {
    const orig = xs.length - 1 - idx;
    return `L ${x.toFixed(1)} ${loYs[orig].toFixed(1)}`;
  });
  return `${upper.join(" ")} ${lower.join(" ")} Z`;
}

function buildPolyline(xs: readonly number[], ys: readonly number[]): string {
  if (xs.length === 0) return "";
  return xs.map((x, i) => `${i === 0 ? "M" : "L"} ${x.toFixed(1)} ${ys[i].toFixed(1)}`).join(" ");
}

function buildPlotGeometry(
  steps: readonly PinballStepPoint[],
  startUtc: number,
  endUtc: number,
  mode: PinballDisplayMode,
  switches: readonly PinballSwitchInput[],
  config: PlotConfig,
  timeZone?: string,
): PinballPlotGeometry {
  const xOf = makeXOf(startUtc, endUtc);
  const plotH = PINBALL_H - PINBALL_PAD_T - PINBALL_PAD_B;
  const span = Math.max(1, endUtc - startUtc);
  const xTicks: PinballAxisTick[] = [0, 1, 2, 3, 4].map((i) => {
    const ts = Math.round(startUtc + (span * i) / 4);
    return { pos: xOf(ts), label: formatTraceXTick(ts, span, timeZone) };
  });
  const switchLines: PinballSwitchLine[] = switches
    .filter((sw) => sw.tsUtc >= startUtc && sw.tsUtc <= endUtc)
    .map((sw) => ({ key: sw.key, x: xOf(sw.tsUtc), label: sw.label }));

  if (steps.length === 0) {
    return {
      hasData: false,
      mode,
      unitLabel: mode === "cumulative" ? config.cumulativeUnitLabel : config.unitLabel,
      excessAreaPath: "",
      shortfallAreaPath: "",
      totalLinePath: "",
      baselinePath: "",
      bars: [],
      switches: switchLines,
      yTicks: [],
      xTicks,
    };
  }
  if (mode === "cumulative") {
    return buildCumulativePlot(steps, xOf, plotH, switchLines, xTicks, config);
  }
  return buildStepBarsPlot(steps, startUtc, endUtc, xOf, plotH, switchLines, xTicks, config, timeZone);
}

function buildCumulativePlot(
  steps: readonly PinballStepPoint[],
  xOf: (ts: number) => number,
  plotH: number,
  switches: readonly PinballSwitchLine[],
  xTicks: readonly PinballAxisTick[],
  config: PlotConfig,
): PinballPlotGeometry {
  const totalW = steps.reduce((acc, s) => acc + s.weightHours, 0);
  const scale = config.cumulativeScale(totalW);
  const xs: number[] = [];
  const cumEx: number[] = [];
  const cumTot: number[] = [];
  const baseXs: number[] = [];
  const cumBase: number[] = [];
  let exAcc = 0;
  let sfAcc = 0;
  let baseAcc = 0;
  for (const s of steps) {
    exAcc += s.excess * s.weightHours * scale;
    sfAcc += s.shortfall * s.weightHours * scale;
    const x = xOf(s.tsUtc);
    xs.push(x);
    cumEx.push(exAcc);
    cumTot.push(exAcc + sfAcc);
    if (s.baseline !== null) {
      baseAcc += s.baseline * s.weightHours * scale;
      baseXs.push(x);
      cumBase.push(baseAcc);
    }
  }
  const maxVal = Math.max(config.minScaleMax, ...cumTot, ...cumBase);
  const yTickVals = computeNiceTicks(0, maxVal, 4);
  const maxY = yTickVals[yTickVals.length - 1];
  const yOf = (v: number): number => PINBALL_PAD_T + plotH - Math.max(0, Math.min(1, v / maxY)) * plotH;
  const zeroYs = xs.map(() => yOf(0));
  const exYs = cumEx.map(yOf);
  const totYs = cumTot.map(yOf);
  return {
    hasData: true,
    mode: "cumulative",
    unitLabel: config.cumulativeUnitLabel,
    excessAreaPath: buildAreaPolygon(xs, zeroYs, exYs),
    shortfallAreaPath: buildAreaPolygon(xs, exYs, totYs),
    totalLinePath: buildPolyline(xs, totYs),
    baselinePath: buildPolyline(baseXs, cumBase.map(yOf)),
    bars: [],
    switches,
    yTicks: yTickVals.map((val) => ({ pos: yOf(val), label: formatPinballTick(val) })),
    xTicks,
  };
}

function buildStepBarsPlot(
  steps: readonly PinballStepPoint[],
  startUtc: number,
  endUtc: number,
  xOf: (ts: number) => number,
  plotH: number,
  switches: readonly PinballSwitchLine[],
  xTicks: readonly PinballAxisTick[],
  config: PlotConfig,
  timeZone?: string,
): PinballPlotGeometry {
  const totals = steps.map((s) => s.excess + s.shortfall);
  const baseVals = steps.map((s) => s.baseline).filter((v): v is number => v !== null);
  const maxVal = Math.max(config.minScaleMax, ...totals, ...baseVals);
  const yTickVals = computeNiceTicks(0, maxVal, 4);
  const maxY = yTickVals[yTickVals.length - 1];
  const yOf = (v: number): number => PINBALL_PAD_T + plotH - Math.max(0, Math.min(1, v / maxY)) * plotH;
  const baseY = yOf(0);
  const plotW = DIAG_W - DIAG_PAD_L - DIAG_PAD_R;
  const spanSec = Math.max(1, endUtc - startUtc);
  const bars: PinballBar[] = steps.map((s) => {
    const rawW = (s.spanSeconds / spanSec) * plotW;
    const width = Math.max(1.5, rawW * 0.85);
    const x = Math.max(DIAG_PAD_L, xOf(s.tsUtc) - width / 2);
    const exTop = yOf(s.excess);
    const totTop = yOf(s.excess + s.shortfall);
    return {
      key: `pbar-${s.tsUtc}`,
      x,
      width,
      excessY: exTop,
      excessH: Math.max(0, baseY - exTop),
      shortfallY: totTop,
      shortfallH: Math.max(0, exTop - totTop),
      tooltip: config.formatStepTooltip(s.tsUtc, s.shortfall, s.excess, timeZone),
    };
  });
  const baseXs: number[] = [];
  const baseYs: number[] = [];
  for (const s of steps) {
    if (s.baseline === null) continue;
    baseXs.push(xOf(s.tsUtc));
    baseYs.push(yOf(s.baseline));
  }
  return {
    hasData: true,
    mode: "step",
    unitLabel: config.unitLabel,
    excessAreaPath: "",
    shortfallAreaPath: "",
    totalLinePath: "",
    baselinePath: buildPolyline(baseXs, baseYs),
    bars,
    switches,
    yTicks: yTickVals.map((val) => ({ pos: yOf(val), label: formatPinballTick(val) })),
    xTicks,
  };
}

function buildPinballModelFromSteps(
  steps: readonly PinballStepPoint[],
  startUtc: number,
  endUtc: number,
  mode: PinballDisplayMode,
  switches: readonly PinballSwitchInput[],
  isEstimated: boolean,
  timeZone?: string,
): PinballChartModel {
  return {
    ...buildPlotGeometry(steps, startUtc, endUtc, mode, switches, KW_PLOT_CONFIG, timeZone),
    summary: summarizeSteps(steps, isEstimated),
  };
}

export function buildDetailPinballModel(
  points: readonly PinballDetailInput[],
  tau: number,
  startUtc: number,
  endUtc: number,
  mode: PinballDisplayMode,
  switches: readonly PinballSwitchInput[] = [],
  timeZone?: string,
): PinballChartModel {
  const filtered = points.filter((p) => p.tsUtc >= startUtc && p.tsUtc <= endUtc);
  return buildPinballModelFromSteps(detailSteps(filtered, tau), startUtc, endUtc, mode, switches, false, timeZone);
}

export function buildHourlyPinballModel(
  buckets: readonly PinballHourlyInput[],
  exceedances: readonly PinballExceedanceInput[],
  tau: number,
  startUtc: number,
  endUtc: number,
  mode: PinballDisplayMode,
  switches: readonly PinballSwitchInput[] = [],
  timeZone?: string,
): PinballChartModel {
  const filtered = buckets.filter((b) => b.bucketStartUtc + 3600 >= startUtc && b.bucketStartUtc <= endUtc);
  const { steps, isEstimated } = hourlySteps(filtered, exceedances, tau);
  return buildPinballModelFromSteps(steps, startUtc, endUtc, mode, switches, isEstimated, timeZone);
}

export function buildOverlayExceedanceStrips(
  series: readonly CombinedWqlSeriesInput[],
  viewMode: TraceViewMode,
  startUtc: number,
  endUtc: number,
  timeZone?: string,
): readonly SeriesExceedanceStripRow[] {
  return series.map((s) => {
    const rawStrip = viewMode === "detail"
      ? buildDetailExceedanceStrip(s.detailPoints ?? [], startUtc, endUtc, timeZone)
      : buildHourlyExceedanceStrip(
        (s.hourlyBuckets ?? []).filter((b) => b.bucketStartUtc + 3600 >= startUtc && b.bucketStartUtc <= endUtc),
        startUtc, endUtc, timeZone,
      );
    return {
      seriesId: s.seriesId,
      shortLabel: s.shortLabel,
      color: s.color,
      strip: {
        ...rawStrip,
        cells: rawStrip.cells.map((c) => ({
          ...c,
          key: `${s.seriesId}-${c.key}`,
          tooltip: `${s.shortLabel} · ${c.tooltip}`,
        })),
      },
    };
  });
}

function meanDetailActualKw(points: readonly PinballDetailInput[]): number | null {
  let sum = 0;
  let count = 0;
  for (const p of points) {
    if (p.actualKw === null) continue;
    sum += Math.abs(p.actualKw);
    count += 1;
  }
  return count > 0 && sum / count > 0 ? sum / count : null;
}

function meanHourlyActualKw(buckets: readonly PinballHourlyInput[]): number | null {
  let sum = 0;
  let slots = 0;
  for (const b of buckets) {
    if (b.slotCount <= 0 || b.actualMeanKw === null) continue;
    sum += Math.abs(b.actualMeanKw) * b.slotCount;
    slots += b.slotCount;
  }
  return slots > 0 && sum / slots > 0 ? sum / slots : null;
}

function normalizeSeriesWqlSteps(
  series: CombinedWqlSeriesInput,
  viewMode: TraceViewMode,
  tau: number,
  startUtc: number,
  endUtc: number,
): { readonly steps: readonly PinballStepPoint[]; readonly summary: PinballSummary } | null {
  const isHourly = viewMode === "hourly";
  const detailFiltered = (series.detailPoints ?? []).filter((p) => p.tsUtc >= startUtc && p.tsUtc <= endUtc);
  const hourlyFiltered = (series.hourlyBuckets ?? []).filter(
    (b) => b.bucketStartUtc + 3600 >= startUtc && b.bucketStartUtc <= endUtc,
  );
  const meanActual = isHourly ? meanHourlyActualKw(hourlyFiltered) : meanDetailActualKw(detailFiltered);
  if (meanActual === null) return null;
  const hourlyRes = isHourly ? hourlySteps(hourlyFiltered, series.exceedances ?? [], tau) : null;
  const rawSteps = hourlyRes ? hourlyRes.steps : detailSteps(detailFiltered, tau);
  const isEstimated = hourlyRes ? hourlyRes.isEstimated : false;
  if (rawSteps.length === 0) return null;
  const scale = 100 / meanActual;
  const scaled = rawSteps.map((st) => ({
    ...st,
    shortfall: st.shortfall * scale,
    excess: st.excess * scale,
    baseline: st.baseline === null ? null : st.baseline * scale,
  }));
  return { steps: scaled, summary: summarizeSteps(scaled, isEstimated) };
}

function equalWeightStepsByTimestamp(
  seriesSteps: readonly (readonly PinballStepPoint[])[],
): readonly PinballStepPoint[] {
  const byTs = new Map<number, {
    spanSeconds: number; weightSum: number; sfSum: number; exSum: number;
    baseSum: number; baseCount: number; count: number;
  }>();
  for (const steps of seriesSteps) {
    for (const s of steps) {
      let acc = byTs.get(s.tsUtc);
      if (!acc) {
        acc = { spanSeconds: s.spanSeconds, weightSum: 0, sfSum: 0, exSum: 0, baseSum: 0, baseCount: 0, count: 0 };
        byTs.set(s.tsUtc, acc);
      }
      acc.weightSum += s.weightHours;
      acc.sfSum += s.shortfall;
      acc.exSum += s.excess;
      if (s.baseline !== null) { acc.baseSum += s.baseline; acc.baseCount += 1; }
      acc.count += 1;
    }
  }
  return [...byTs.entries()].sort(([a], [b]) => a - b).map(([tsUtc, acc]) => ({
    tsUtc, spanSeconds: acc.spanSeconds, weightHours: acc.weightSum / acc.count,
    shortfall: acc.sfSum / acc.count, excess: acc.exSum / acc.count,
    baseline: acc.baseCount > 0 ? acc.baseSum / acc.baseCount : null,
  }));
}

function averageNonNull(vals: readonly (number | null)[]): number | null {
  const valid = vals.filter((v): v is number => v !== null);
  return valid.length > 0 ? valid.reduce((a, b) => a + b, 0) / valid.length : null;
}

function summarizeCombinedWql(
  summaries: readonly PinballSummary[],
  isEstimated: boolean,
): CombinedWqlSummary {
  const meanShortfallWqlPct = averageNonNull(summaries.map((s) => s.meanShortfallPinballKw));
  const meanExcessWqlPct = averageNonNull(summaries.map((s) => s.meanExcessPinballKw));
  const meanWqlPct = meanShortfallWqlPct !== null && meanExcessWqlPct !== null
    ? meanShortfallWqlPct + meanExcessWqlPct
    : null;
  const shortfallSharePct = meanWqlPct !== null && meanWqlPct > 0 && meanShortfallWqlPct !== null
    ? (meanShortfallWqlPct / meanWqlPct) * 100
    : meanWqlPct === 0 ? 0 : null;
  return {
    meanWqlPct, meanShortfallWqlPct, meanExcessWqlPct, shortfallSharePct,
    baselineMeanWqlPct: averageNonNull(summaries.map((s) => s.baselineMeanPinballKw)),
    seriesCount: summaries.length, isEstimated,
  };
}

export function buildCombinedWqlModel(
  series: readonly CombinedWqlSeriesInput[],
  viewMode: TraceViewMode,
  tau: number,
  startUtc: number,
  endUtc: number,
  mode: PinballDisplayMode,
  timeZone?: string,
): CombinedWqlChartModel {
  const normalized = series
    .map((s) => normalizeSeriesWqlSteps(s, viewMode, tau, startUtc, endUtc))
    .filter((v): v is NonNullable<typeof v> => v !== null);
  const combinedSteps = equalWeightStepsByTimestamp(normalized.map((n) => n.steps));
  const anyEstimated = normalized.some((n) => n.summary.isEstimated);
  const summary = summarizeCombinedWql(normalized.map((n) => n.summary), anyEstimated);
  return {
    ...buildPlotGeometry(combinedSteps, startUtc, endUtc, mode, [], WQL_PLOT_CONFIG, timeZone),
    summary,
  };
}
