/**
 * Hand-written fake `BrowserPorts` and JSON fixture builders for Vitest tests.
 *
 * Maintainer docs:
 *   Zero mocking frameworks. Provides deterministic manual timer advancement,
 *   fake clock, fake visibility/interaction emitters, fake storage/scroll, and
 *   scripted fetch responses.
 */
import type { BrowserPorts, FetchResponseLike, ScrollPosition, TimerHandle } from "../boundaries/browser";

interface ScheduledTask {
  readonly id: TimerHandle;
  readonly callback: () => void;
  readonly intervalMs: number | null;
  nextRunAtMs: number;
}

export class FakeBrowserEnv {
  private now: number;
  private nextTimerId = 1;

  constructor(initialNowMs = 1_700_000_000_000) {
    this.now = initialNowMs;
  }
  private readonly tasks = new Map<TimerHandle, ScheduledTask>();
  private hidden = false;
  private readonly visListeners = new Set<(hidden: boolean) => void>();
  private readonly interactListeners = new Set<() => void>();
  private readonly hashListeners = new Set<(hash: string) => void>();
  private hash = "#/";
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
      clock: { nowMs: () => this.now },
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
      locationHash: {
        getHash: () => this.hash,
        setHash: (next) => {
          if (this.hash === next) return;
          this.hash = next;
          for (const fn of this.hashListeners) fn(next);
        },
        subscribe: (fn) => {
          this.hashListeners.add(fn);
          return () => this.hashListeners.delete(fn);
        },
      },
    };
  }

  get currentNowMs(): number {
    return this.now;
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

  activeTimerCount(): number {
    return this.tasks.size;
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
