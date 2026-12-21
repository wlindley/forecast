import type { BrowserPorts, ScrollPosition, TimerHandle } from "../boundaries/browser";
import type { DataClient } from "../data/client";
import type { ManifestEntry, SectionSnapshot, SiteManifest } from "../data/types";
import { NavStateStore } from "./navStateStorage";
import { IdleReloadScheduler } from "./reloadScheduler";
import { parseHashRoute } from "./router";

export type RefreshPhase = "loading" | "ready" | "refreshing" | "reloading" | "error";

export interface RefreshState {
  readonly manifest: SiteManifest | null;
  readonly sections: Readonly<Record<string, SectionSnapshot>>;
  readonly traces: Readonly<Record<string, Readonly<Record<string, unknown>>>>;
  readonly activeSectionId: string;
  readonly phase: RefreshPhase;
  readonly offline: boolean;
  readonly lastCheckedAtMs: number | null;
  readonly lastError: string | null;
}

export interface RefreshConfig {
  readonly pollIntervalMs: number;
  readonly idleQuietMs: number;
  readonly maxReloadDeferMs: number;
  readonly restoreMaxAgeMs: number;
  readonly storageKey: string;
}

export const DEFAULT_REFRESH_CONFIG: RefreshConfig = {
  pollIntervalMs: 60_000, idleQuietMs: 5_000, maxReloadDeferMs: 30_000,
  restoreMaxAgeMs: 60_000, storageKey: "forecast_status_nav_state_v1",
};

const INITIAL_STATE: RefreshState = {
  manifest: null, sections: {}, traces: {}, activeSectionId: "overview",
  phase: "loading", offline: false, lastCheckedAtMs: null, lastError: null,
};

export class RefreshController {
  private readonly config: RefreshConfig;
  private readonly navStore: NavStateStore;
  private readonly reloader: IdleReloadScheduler;
  private readonly listeners = new Set<(state: RefreshState) => void>();
  private state: RefreshState = INITIAL_STATE;
  private pollTimer: TimerHandle | null = null;
  private pendingRestoreScroll: ScrollPosition | null = null;
  private inFlight: Promise<void> | null = null;
  private readonly companionPaths = new Map<string, string>();
  private readonly companionInFlight = new Map<string, Promise<void>>();
  private readonly traceInFlight = new Map<string, Promise<void>>();
  private unsubscribers: (() => void)[] = [];
  private stopped = false;

  constructor(
    private readonly client: DataClient,
    private readonly ports: BrowserPorts,
    config: Partial<RefreshConfig> = {},
  ) {
    this.config = { ...DEFAULT_REFRESH_CONFIG, ...config };
    this.navStore = new NavStateStore(ports.storage, ports.clock, this.config.storageKey, this.config.restoreMaxAgeMs);
    this.reloader = new IdleReloadScheduler(
      ports.timers, ports.clock, this.config.idleQuietMs, this.config.maxReloadDeferMs, () => this.persistAndReload(),
    );
  }

  getState(): RefreshState { return this.state; }

  subscribe(listener: (state: RefreshState) => void): () => void {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  }

  async start(initialSectionId: string): Promise<void> {
    this.stopped = false;
    this.pendingRestoreScroll = this.navStore.consumeIfFresh(this.ports.locationHash);
    const activeSectionId = this.pendingRestoreScroll
      ? parseHashRoute(this.ports.locationHash.getHash()).sectionId
      : initialSectionId;
    this.updateState({ activeSectionId });
    this.unsubscribers = [
      this.ports.visibility.subscribe((hidden) => this.onVisibilityChange(hidden)),
      this.ports.interaction.subscribe(() => this.reloader.recordInteraction()),
    ];
    await this.refreshNow();
    if (!this.stopped && !this.ports.visibility.isHidden() && !this.reloader.isPending) {
      this.startPollTimer();
    }
  }

  stop(): void {
    this.stopped = true;
    this.clearPollTimer();
    this.reloader.cancel();
    for (const unsub of this.unsubscribers) unsub();
    this.unsubscribers = [];
  }

  async setActiveSection(sectionId: string): Promise<void> {
    this.updateState({ activeSectionId: sectionId });
    const entry = this.state.manifest?.sections.find((s) => s.id === sectionId);
    if (!entry || this.state.sections[sectionId]) return;
    try {
      const snap = await this.client.fetchSection(entry.dataPath);
      if (this.stopped) return;
      this.updateState({ sections: { ...this.state.sections, [sectionId]: snap }, offline: false, lastError: null });
    } catch (err) {
      if (this.stopped) return;
      this.updateState({ offline: true, lastError: err instanceof Error ? err.message : String(err) });
    }
  }

  async loadCompanionSection(sectionId: string, dataPath: string): Promise<void> {
    this.companionPaths.set(sectionId, dataPath);
    if (this.state.sections[sectionId]) return;
    const existing = this.companionInFlight.get(sectionId);
    if (existing) return existing;
    const task = (async () => {
      try {
        const snap = await this.client.fetchSection(dataPath);
        if (this.stopped) return;
        this.updateState({ sections: { ...this.state.sections, [sectionId]: snap } });
      } catch {
        return;
      }
    })().finally(() => { this.companionInFlight.delete(sectionId); });
    this.companionInFlight.set(sectionId, task);
    return task;
  }

  async loadTraceShard(tracePath: string): Promise<void> {
    if (this.state.traces[tracePath]) return;
    const existing = this.traceInFlight.get(tracePath);
    if (existing) return existing;
    const task = (async () => {
      try {
        const data = await this.client.fetchTrace(tracePath);
        if (this.stopped) return;
        this.updateState({ traces: { ...this.state.traces, [tracePath]: data } });
      } catch {
        return;
      }
    })().finally(() => { this.traceInFlight.delete(tracePath); });
    this.traceInFlight.set(tracePath, task);
    return task;
  }

  refreshNow(): Promise<void> {
    if (this.inFlight) return this.inFlight;
    this.inFlight = this.executeRefresh().finally(() => { this.inFlight = null; });
    return this.inFlight;
  }

  private async executeRefresh(): Promise<void> {
    const prev = this.state.manifest;
    this.updateState({ phase: prev ? "refreshing" : "loading" });
    try {
      const next = await this.client.fetchManifest();
      if (this.stopped) return;
      if (prev && next.appVersion !== prev.appVersion) {
        this.clearPollTimer();
        this.updateState({ phase: "reloading", offline: false, lastError: null });
        this.reloader.requestReload();
        return;
      }
      const { sections, traces } = await this.syncChangedSections(prev, next);
      if (this.stopped) return;
      this.updateState({
        manifest: next, sections, traces, phase: "ready", offline: false,
        lastCheckedAtMs: this.ports.clock.nowMs(), lastError: null,
      });
      this.applyPendingScrollRestore();
    } catch (err) {
      if (this.stopped) return;
      this.updateState({
        phase: prev ? "ready" : "error", offline: true,
        lastCheckedAtMs: this.ports.clock.nowMs(),
        lastError: err instanceof Error ? err.message : String(err),
      });
    }
  }

  private async syncChangedSections(
    prev: SiteManifest | null, next: SiteManifest,
  ): Promise<{
    readonly sections: Readonly<Record<string, SectionSnapshot>>;
    readonly traces: Readonly<Record<string, Readonly<Record<string, unknown>>>>;
  }> {
    const prevHashes = new Map<string, string>((prev?.sections ?? []).map((e) => [e.id, e.contentHash]));
    const updated: Record<string, SectionSnapshot> = { ...this.state.sections };
    const updatedTraces: Record<string, Readonly<Record<string, unknown>>> = { ...this.state.traces };
    const toFetch = next.sections.filter((entry) => this.shouldFetchEntry(entry, prevHashes, updated));
    const fetched = await Promise.all(toFetch.map(async (e) => [e.id, await this.client.fetchSection(e.dataPath)] as const));
    for (const [id, snap] of fetched) updated[id] = snap;
    if (toFetch.length > 0) {
      const changedIds = new Set(toFetch.map((e) => e.id));
      const compTasks = [...this.companionPaths.entries()]
        .filter(([cid]) => [...changedIds].some((pid) => cid.startsWith(`${pid}_`)))
        .map(async ([cid, path]) => {
          try { updated[cid] = await this.client.fetchSection(path); } catch { return; }
        });
      const traceTasks = Object.keys(updatedTraces)
        .filter((tp) => [...changedIds].some((pid) => tp.startsWith(`data/traces/${pid}--`) || tp.startsWith(`data/traces/${pid}_`)))
        .map(async (tp) => {
          try { updatedTraces[tp] = await this.client.fetchTrace(tp); } catch { return; }
        });
      await Promise.all([...compTasks, ...traceTasks]);
    }
    return { sections: updated, traces: updatedTraces };
  }

  private shouldFetchEntry(
    entry: ManifestEntry, prevHashes: ReadonlyMap<string, string>, cached: Readonly<Record<string, SectionSnapshot>>,
  ): boolean {
    if (!cached[entry.id]) return entry.id === this.state.activeSectionId;
    return prevHashes.get(entry.id) !== entry.contentHash;
  }

  private applyPendingScrollRestore(): void {
    if (!this.pendingRestoreScroll) return;
    const { x, y } = this.pendingRestoreScroll;
    this.pendingRestoreScroll = null;
    this.ports.scroll.scrollTo(x, y);
  }

  private onVisibilityChange(hidden: boolean): void {
    if (hidden) { this.clearPollTimer(); return; }
    if (this.reloader.isPending) return;
    void this.refreshNow();
    this.startPollTimer();
  }

  private persistAndReload(): void {
    this.navStore.save(this.ports.locationHash, this.ports.scroll);
    this.ports.reload.reload();
  }

  private startPollTimer(): void {
    this.clearPollTimer();
    this.pollTimer = this.ports.timers.setInterval(() => void this.refreshNow(), this.config.pollIntervalMs);
  }

  private clearPollTimer(): void {
    if (this.pollTimer === null) return;
    this.ports.timers.clearInterval(this.pollTimer);
    this.pollTimer = null;
  }

  private updateState(patch: Partial<RefreshState>): void {
    this.state = { ...this.state, ...patch };
    for (const listener of this.listeners) listener(this.state);
  }
}
