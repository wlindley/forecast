import type {
  BrowserPorts,
  FetchPort,
  FetchResponseLike,
  LocationHashPort,
  ScrollPosition,
  ThemeMode,
  ThemePort,
  TimerHandle,
} from "../boundaries/browser";

export interface FakeFetchCall {
  readonly url: string;
  readonly cache?: RequestCache;
}

export function makeFakeFetch(responses: Record<string, FetchResponseLike | Error>): {
  readonly calls: FakeFetchCall[];
  readonly port: FetchPort;
} {
  const calls: FakeFetchCall[] = [];
  const port: FetchPort = async (url, init) => {
    calls.push({ url, cache: init?.cache });
    const resp = responses[url];
    if (!resp) return { ok: false, status: 404, json: async () => ({}) };
    if (resp instanceof Error) throw resp;
    return resp;
  };
  return { calls, port };
}

export class FakeLocationHash implements LocationHashPort {
  private hash: string;
  private readonly listeners = new Set<(hash: string) => void>();

  constructor(initialHash = "#/") {
    this.hash = initialHash;
  }

  getHash(): string {
    return this.hash;
  }

  setHash(next: string): void {
    if (this.hash === next) return;
    this.hash = next;
    for (const listener of this.listeners) listener(next);
  }

  subscribe(listener: (hash: string) => void): () => void {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  }
}

export class FakeThemePort implements ThemePort {
  private systemDark: boolean;
  private saved: ThemeMode | null;
  private readonly listeners = new Set<(dark: boolean) => void>();
  readonly applied: ThemeMode[] = [];

  constructor(initialDark = false, initialSaved: ThemeMode | null = null) {
    this.systemDark = initialDark;
    this.saved = initialSaved;
  }

  prefersDark(): boolean {
    return this.systemDark;
  }

  subscribeSystem(listener: (dark: boolean) => void): () => void {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  }

  applyTheme(theme: ThemeMode): void {
    this.applied.push(theme);
  }

  readSaved(): ThemeMode | null {
    return this.saved;
  }

  writeSaved(theme: ThemeMode): void {
    this.saved = theme;
  }

  setSystemDark(dark: boolean): void {
    this.systemDark = dark;
    for (const listener of this.listeners) listener(dark);
  }
}

interface ScheduledTask {
  readonly id: TimerHandle;
  readonly callback: () => void;
  readonly intervalMs: number | null;
  nextRunAtMs: number;
}

export class FakeBrowserEnv {
  private now: number;
  private tz: string;
  private nextTimerId = 1;

  constructor(initialNowMs = 1_700_000_000_000, initialTimeZone = "UTC") {
    this.now = initialNowMs;
    this.tz = initialTimeZone;
  }
  private readonly tasks = new Map<TimerHandle, ScheduledTask>();
  private hidden = false;
  private readonly visListeners = new Set<(hidden: boolean) => void>();
  private readonly interactListeners = new Set<() => void>();
  private readonly locationHashPort = new FakeLocationHash("#/");
  readonly themePort = new FakeThemePort();
  private scrollPos: ScrollPosition = { x: 0, y: 0 };
  readonly storageMap = new Map<string, string>();
  readonly scrollCalls: ScrollPosition[] = [];
  readonly fetchCalls: string[] = [];
  reloadCount = 0;
  responses: Record<string, FetchResponseLike | Error> = {};

  get ports(): BrowserPorts {
    return {
      fetch: async (url) => {
        this.fetchCalls.push(url);
        const resp = this.responses[url];
        if (!resp) return { ok: false, status: 404, json: async () => ({}) };
        if (resp instanceof Error) throw resp;
        return resp;
      },
      timers: {
        setInterval: (cb, ms) => this.schedule(cb, ms, ms),
        clearInterval: (id) => { this.tasks.delete(id); },
        setTimeout: (cb, ms) => this.schedule(cb, ms, null),
        clearTimeout: (id) => { this.tasks.delete(id); },
      },
      clock: { nowMs: () => this.now, timeZone: () => this.tz },
      visibility: {
        isHidden: () => this.hidden,
        subscribe: (fn) => {
          this.visListeners.add(fn);
          return () => this.visListeners.delete(fn);
        },
      },
      storage: {
        getItem: (k) => this.storageMap.get(k) ?? null,
        setItem: (k, v) => { this.storageMap.set(k, v); },
        removeItem: (k) => { this.storageMap.delete(k); },
      },
      scroll: {
        getPosition: () => this.scrollPos,
        scrollTo: (x, y) => {
          this.scrollPos = { x, y };
          this.scrollCalls.push({ x, y });
        },
      },
      reload: { reload: () => { this.reloadCount += 1; } },
      interaction: {
        subscribe: (fn) => {
          this.interactListeners.add(fn);
          return () => this.interactListeners.delete(fn);
        },
      },
      locationHash: this.locationHashPort,
      theme: this.themePort,
    };
  }

  get currentNowMs(): number {
    return this.now;
  }

  setTimeZone(next: string): void {
    this.tz = next;
  }

  setScroll(x: number, y: number): void {
    this.scrollPos = { x, y };
  }

  setHidden(next: boolean): void {
    this.hidden = next;
    for (const fn of this.visListeners) fn(next);
  }

  emitInteraction(): void {
    for (const fn of this.interactListeners) fn();
  }

  async advanceMs(deltaMs: number): Promise<void> {
    const target = this.now + deltaMs;
    while (true) {
      let earliest: ScheduledTask | null = null;
      for (const task of this.tasks.values()) {
        if (task.nextRunAtMs <= target && (!earliest || task.nextRunAtMs < earliest.nextRunAtMs)) {
          earliest = task;
        }
      }
      if (!earliest) break;
      this.now = earliest.nextRunAtMs;
      if (earliest.intervalMs !== null) {
        earliest.nextRunAtMs += earliest.intervalMs;
      } else {
        this.tasks.delete(earliest.id);
      }
      earliest.callback();
      await flushMicrotasks();
    }
    this.now = target;
    await flushMicrotasks();
  }

  private schedule(callback: () => void, delayMs: number, intervalMs: number | null): TimerHandle {
    const id = this.nextTimerId++;
    this.tasks.set(id, { id, callback, intervalMs, nextRunAtMs: this.now + delayMs });
    return id;
  }
}

export async function flushMicrotasks(): Promise<void> {
  for (let i = 0; i < 20; i += 1) {
    await Promise.resolve();
  }
}

export function jsonOk(payload: unknown): FetchResponseLike {
  return { ok: true, status: 200, json: async () => payload };
}
