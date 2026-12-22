export interface PlotPoint {
  readonly x: number;
  readonly y: number;
}

export interface RibbonSample {
  readonly x: number;
  readonly actual: number | null;
  readonly forecast: number | null;
}

interface ValidRibbonSample {
  readonly x: number;
  readonly actual: number;
  readonly forecast: number;
  readonly diff: number;
}

interface RibbonRun {
  readonly upper: PlotPoint[];
  readonly lower: PlotPoint[];
}

function sameVertex(a: PlotPoint, b: PlotPoint): boolean {
  return Math.abs(a.x - b.x) < 1e-6 && Math.abs(a.y - b.y) < 1e-6;
}

function toValidSample(sample: RibbonSample): ValidRibbonSample | null {
  if (sample.actual === null || sample.forecast === null) return null;
  if (!Number.isFinite(sample.actual) || !Number.isFinite(sample.forecast)) return null;
  return { x: sample.x, actual: sample.actual, forecast: sample.forecast, diff: sample.actual - sample.forecast };
}

function interpolateCrossing(prev: ValidRibbonSample, curr: ValidRibbonSample, yOf: (value: number) => number): PlotPoint {
  const denom = curr.diff - prev.diff;
  const rawT = Math.abs(denom) < 1e-12 ? 0 : -prev.diff / denom;
  const t = Math.max(0, Math.min(1, rawT));
  return {
    x: prev.x + t * (curr.x - prev.x),
    y: yOf(prev.actual + t * (curr.actual - prev.actual)),
  };
}

function pushSampleVertex(run: RibbonRun, sample: ValidRibbonSample, yOf: (value: number) => number): void {
  run.upper.push({ x: sample.x, y: yOf(sample.actual) });
  run.lower.push({ x: sample.x, y: yOf(sample.forecast) });
}

function closeRibbonRun(run: RibbonRun): string | null {
  if (run.upper.length < 2) return null;
  const revLower = [...run.lower].reverse();
  const tail = sameVertex(run.upper[run.upper.length - 1], revLower[0]) ? revLower.slice(1) : revLower;
  const trimmed = tail.length > 0 && sameVertex(run.upper[0], tail[tail.length - 1]) ? tail.slice(0, -1) : tail;
  const ring = [...run.upper, ...trimmed];
  if (ring.length < 3) return null;
  const coords = ring.map((pt, idx) => `${idx === 0 ? "M" : "L"}${pt.x.toFixed(1)},${pt.y.toFixed(1)}`);
  return `${coords.join(" ")} Z`;
}

function flushRun(run: RibbonRun | null, paths: string[]): null {
  if (!run) return null;
  const closed = closeRibbonRun(run);
  if (closed) paths.push(closed);
  return null;
}

function startRun(sample: ValidRibbonSample, yOf: (value: number) => number, seed?: PlotPoint): RibbonRun {
  const run: RibbonRun = seed ? { upper: [seed], lower: [seed] } : { upper: [], lower: [] };
  pushSampleVertex(run, sample, yOf);
  return run;
}

function stepValidSample(
  prev: ValidRibbonSample | null,
  curr: ValidRibbonSample,
  active: RibbonRun | null,
  yOf: (value: number) => number,
  paths: string[],
): RibbonRun | null {
  if (!prev) return curr.diff > 0 ? startRun(curr, yOf) : null;
  if (prev.diff <= 0 && curr.diff > 0) return startRun(curr, yOf, interpolateCrossing(prev, curr, yOf));
  if (prev.diff > 0 && curr.diff > 0) {
    const run = active ?? { upper: [], lower: [] };
    pushSampleVertex(run, curr, yOf);
    return run;
  }
  if (prev.diff > 0 && curr.diff <= 0 && active) {
    const cross = interpolateCrossing(prev, curr, yOf);
    active.upper.push(cross);
    active.lower.push(cross);
  }
  return flushRun(active, paths);
}

export function buildBaselineAreaPath(points: readonly PlotPoint[], baselineY: number): string {
  if (points.length < 2) return "";
  const first = points[0];
  const last = points[points.length - 1];
  const base = baselineY.toFixed(1);
  const curve = points.map((p) => `L${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(" ");
  return `M${first.x.toFixed(1)},${base} ${curve} L${last.x.toFixed(1)},${base} Z`;
}

export function buildExceedanceRibbonPaths(
  samples: readonly RibbonSample[],
  yOf: (value: number) => number,
): readonly string[] {
  const paths: string[] = [];
  let prev: ValidRibbonSample | null = null;
  let active: RibbonRun | null = null;
  for (const raw of samples) {
    const curr = toValidSample(raw);
    if (!curr) {
      active = flushRun(active, paths);
      prev = null;
      continue;
    }
    active = stepValidSample(prev, curr, active, yOf, paths);
    prev = curr;
  }
  flushRun(active, paths);
  return paths;
}

export function collectBreachRugXs(xs: readonly number[], minSpacingPx = 1): readonly number[] {
  const finite = xs.filter((x) => Number.isFinite(x)).sort((a, b) => a - b);
  const kept: number[] = [];
  for (const x of finite) {
    if (kept.length === 0 || x - kept[kept.length - 1] >= minSpacingPx) {
      kept.push(x);
    }
  }
  return kept;
}
