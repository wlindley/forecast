import type {
  CodeQualityPayload,
  CodeReviewDimensionId,
  CodeReviewModule,
  CodeReviewPayload,
  DagPackageSummary,
  HotspotEntry,
  ModuleDagSummary,
  MutationModuleSummary,
  SectionStatus,
} from "../../data/types";

export type QualityTabId = "bars" | "dag" | "conformance";

export const DIMENSION_IDS: readonly CodeReviewDimensionId[] = [
  "d1_module_depth",
  "d2_cohesion_stamina",
  "d3_test_discipline",
  "d4_interface_ergonomics",
];

export const DIMENSION_SHORT: Readonly<Record<CodeReviewDimensionId, string>> = {
  d1_module_depth: "D1 Depth",
  d2_cohesion_stamina: "D2 Cohesion",
  d3_test_discipline: "D3 Tests",
  d4_interface_ergonomics: "D4 Interface",
};

export function resolveQualityTab(query: Readonly<Record<string, string>>): QualityTabId {
  if (query.tab === "dag" || query.tab === "conformance") return query.tab;
  return "bars";
}

export function resolveDimensionFilter(raw: string | undefined): CodeReviewDimensionId | null {
  if (!raw) return null;
  return DIMENSION_IDS.includes(raw as CodeReviewDimensionId) ? (raw as CodeReviewDimensionId) : null;
}

export function barsPillClass(level: number | null): string {
  if (level === null) return "pill pill--muted";
  if (level >= 4) return "pill pill--ok";
  if (level === 3) return "pill pill--accent";
  if (level === 2) return "pill pill--warn";
  return "pill pill--err";
}

export interface UnifiedModuleRow {
  readonly module: CodeReviewModule;
  readonly worstDim: CodeReviewDimensionId;
  readonly worstLevel: number;
  readonly worstLabel: string;
  readonly layerBand: number | null;
  readonly hotspot: HotspotEntry | null;
  readonly mutation: MutationModuleSummary | null;
  readonly branchCoveragePct: number | null;
  readonly mutationScorePct: number | null;
  readonly survivedCount: number | null;
  readonly weaklyTested: boolean;
}

function worstDimensionOf(
  mod: CodeReviewModule,
  filterDim: CodeReviewDimensionId | null,
): { readonly dim: CodeReviewDimensionId; readonly level: number; readonly label: string } {
  if (filterDim) {
    const sc = mod.scores[filterDim];
    return { dim: filterDim, level: sc.level ?? 6, label: sc.anchorLabel };
  }
  let bestDim: CodeReviewDimensionId = DIMENSION_IDS[0];
  let bestLevel = 6;
  let bestLabel = mod.scores[bestDim].anchorLabel;
  for (const dim of DIMENSION_IDS) {
    const sc = mod.scores[dim];
    const lvl = sc.level ?? 6;
    if (lvl < bestLevel) {
      bestLevel = lvl;
      bestDim = dim;
      bestLabel = sc.anchorLabel;
    }
  }
  return { dim: bestDim, level: bestLevel, label: bestLabel };
}

export function buildUnifiedModules(
  cr: CodeReviewPayload,
  cq: CodeQualityPayload | null,
  filterDim: CodeReviewDimensionId | null,
): readonly UnifiedModuleRow[] {
  const hotspots = new Map<string, HotspotEntry>((cq?.hotspots.entries ?? []).map((e) => [e.path, e]));
  const mutations = new Map<string, MutationModuleSummary>((cq?.mutation?.modules ?? []).map((m) => [m.path, m]));
  const bands = new Map<string, number>((cq?.moduleDag.packages ?? []).map((p) => [p.name, p.layerBand]));
  return cr.modules
    .map((mod) => {
      const worst = worstDimensionOf(mod, filterDim);
      const hs = hotspots.get(mod.path) ?? null;
      const mut = mutations.get(mod.path) ?? null;
      return {
        module: mod,
        worstDim: worst.dim,
        worstLevel: worst.level,
        worstLabel: worst.label,
        layerBand: bands.get(mod.package) ?? null,
        hotspot: hs,
        mutation: mut,
        branchCoveragePct: hs?.branchCoveragePct ?? mod.proxies.d3.branchCoveragePct,
        mutationScorePct: mut?.mutationScorePct ?? hs?.mutationScorePct ?? null,
        survivedCount: mut?.survived ?? hs?.survivedCount ?? null,
        weaklyTested: hs?.weaklyTested ?? false,
      };
    })
    .sort((a, b) => a.worstLevel - b.worstLevel || b.module.hotspotRank - a.module.hotspotRank || a.module.path.localeCompare(b.module.path));
}

export function isJudgeAttentionNeeded(cr: CodeReviewPayload, status: SectionStatus): boolean {
  const h = cr.judgeHealth;
  return (
    status === "stale" ||
    status === "error" ||
    h.quotaCapped ||
    h.quotaUnavailable === true ||
    (cr.coverage.eligibleModuleCount > 0 && cr.coverage.evaluatedModuleCount === 0)
  );
}

export interface DagPkgEdge {
  readonly key: string;
  readonly from: string;
  readonly to: string;
  readonly count: number;
  readonly violating: boolean;
}

export interface DagPackageNode {
  readonly pkg: DagPackageSummary;
  readonly dependsOn: readonly string[];
  readonly usedBy: readonly string[];
  readonly violationCount: number;
  readonly worstBarsLabel: string | null;
}

export interface DagGraphModel {
  readonly bands: readonly number[];
  readonly nodes: readonly DagPackageNode[];
  readonly nodeMap: ReadonlyMap<string, DagPackageNode>;
  readonly edges: readonly DagPkgEdge[];
  readonly totalViolatingEdges: number;
}

function summarizePkgEdges(dag: ModuleDagSummary): readonly DagPkgEdge[] {
  const map = new Map<string, { from: string; to: string; count: number; violating: boolean }>();
  for (const e of dag.edges) {
    if (!e.crossPackage) continue;
    const key = `${e.sourcePackage}->${e.targetPackage}`;
    const prev = map.get(key);
    const bad = e.violationKinds.length > 0;
    if (prev) { prev.count += 1; prev.violating = prev.violating || bad; }
    else map.set(key, { from: e.sourcePackage, to: e.targetPackage, count: 1, violating: bad });
  }
  return [...map.entries()].map(([key, v]) => ({ key, ...v })).sort((a, b) => Number(a.violating) - Number(b.violating));
}

function worstBarsByPackage(cr: CodeReviewPayload | null): ReadonlyMap<string, string> {
  const out = new Map<string, { level: number; label: string }>();
  for (const mod of cr?.modules ?? []) {
    const worst = worstDimensionOf(mod, null);
    if (worst.level > 5) continue;
    const prev = out.get(mod.package);
    if (!prev || worst.level < prev.level) out.set(mod.package, { level: worst.level, label: `L${worst.level} ${worst.label}` });
  }
  return new Map([...out.entries()].map(([k, v]) => [k, v.label]));
}

export function buildDagGraph(dag: ModuleDagSummary, cr: CodeReviewPayload | null): DagGraphModel {
  const edges = summarizePkgEdges(dag);
  const worstMap = worstBarsByPackage(cr);
  const bands = [...new Set(dag.packages.map((p) => p.layerBand))].sort((a, b) => b - a);
  const nodes: DagPackageNode[] = dag.packages.map((pkg) => {
    const outEdges = edges.filter((e) => e.from === pkg.name);
    const inEdges = edges.filter((e) => e.to === pkg.name);
    const depSet = new Set<string>([...pkg.allowedDependencies, ...outEdges.map((e) => e.to)]);
    const violCount = dag.edges.filter((e) => (e.sourcePackage === pkg.name || e.targetPackage === pkg.name) && e.violationKinds.length > 0).length;
    return {
      pkg,
      dependsOn: [...depSet].filter((d) => dag.packages.some((p) => p.name === d)).sort(),
      usedBy: [...new Set(inEdges.map((e) => e.from))].sort(),
      violationCount: violCount,
      worstBarsLabel: worstMap.get(pkg.name) ?? null,
    };
  });
  const sorted = nodes.sort((a, b) => b.pkg.layerBand - a.pkg.layerBand || b.violationCount - a.violationCount || a.pkg.name.localeCompare(b.pkg.name));
  return {
    bands,
    nodes: sorted,
    nodeMap: new Map(sorted.map((n) => [n.pkg.name, n])),
    edges,
    totalViolatingEdges: dag.edges.filter((e) => e.violationKinds.length > 0).length,
  };
}

export function computeTransitiveNeighborhood(
  graph: DagGraphModel,
  selectedPkg: string,
): { readonly upstream: ReadonlySet<string>; readonly downstream: ReadonlySet<string> } {
  const upstream = new Set<string>();
  const downstream = new Set<string>();
  const upStack = [...(graph.nodeMap.get(selectedPkg)?.dependsOn ?? [])];
  while (upStack.length > 0) {
    const cur = upStack.pop()!;
    if (upstream.has(cur) || cur === selectedPkg) continue;
    upstream.add(cur);
    for (const next of graph.nodeMap.get(cur)?.dependsOn ?? []) upStack.push(next);
  }
  const downStack = [...(graph.nodeMap.get(selectedPkg)?.usedBy ?? [])];
  while (downStack.length > 0) {
    const cur = downStack.pop()!;
    if (downstream.has(cur) || cur === selectedPkg) continue;
    downstream.add(cur);
    for (const next of graph.nodeMap.get(cur)?.usedBy ?? []) downStack.push(next);
  }
  return { upstream, downstream };
}
