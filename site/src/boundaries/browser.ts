/**
 * Explicit browser boundary ports for deterministic, mock-free testing.
 *
 * User docs:
 *   Pass `createBrowserPorts()` in production (`main.tsx`), or pass a
 *   hand-written fake `BrowserPorts` object in Vitest unit tests.
 *
 * Maintainer docs:
 *   Leaf module (zero internal imports). Isolates every browser global
 *   (`fetch`, timers, `Date.now`, `Intl` timezone, `document.visibilityState`,
 *   `sessionStorage`, scroll, `location.reload`, user-interaction listeners,
 *   and `location.hash`).
 */

export interface FetchResponseLike {
  readonly ok: boolean;
  readonly status: number;
  json(): Promise<unknown>;
}

export type FetchPort = (
  url: string,
  init?: { readonly cache?: RequestCache },
) => Promise<FetchResponseLike>;

export type TimerHandle = number;

export interface TimerPort {
  setInterval(callback: () => void, ms: number): TimerHandle;
  clearInterval(id: TimerHandle): void;
  setTimeout(callback: () => void, ms: number): TimerHandle;
  clearTimeout(id: TimerHandle): void;
}

export interface ClockPort {
  nowMs(): number;
  timeZone(): string;
}

export interface VisibilityPort {
  isHidden(): boolean;
  subscribe(listener: (hidden: boolean) => void): () => void;
}

export interface StoragePort {
  getItem(key: string): string | null;
  setItem(key: string, value: string): void;
  removeItem(key: string): void;
}

export interface ScrollPosition {
  readonly x: number;
  readonly y: number;
}

export interface ScrollPort {
  getPosition(): ScrollPosition;
  scrollTo(x: number, y: number): void;
}

export interface ReloadPort {
  reload(): void;
}

export interface InteractionPort {
  subscribe(listener: () => void): () => void;
}

export interface LocationHashPort {
  getHash(): string;
  setHash(hash: string): void;
  subscribe(listener: (hash: string) => void): () => void;
}

export interface BrowserPorts {
  readonly fetch: FetchPort;
  readonly timers: TimerPort;
  readonly clock: ClockPort;
  readonly visibility: VisibilityPort;
  readonly storage: StoragePort;
  readonly scroll: ScrollPort;
  readonly reload: ReloadPort;
  readonly interaction: InteractionPort;
  readonly locationHash: LocationHashPort;
}

function createSafeSessionStorage(): StoragePort {
  // Private browsing modes or restricted iframes can throw on sessionStorage
  // access; degrade gracefully to no-op storage rather than crashing the SPA.
  const safeCall = <T,>(fn: () => T, fallback: T): T => {
    try {
      return fn();
    } catch {
      return fallback;
    }
  };
  return {
    getItem: (key) => safeCall(() => window.sessionStorage.getItem(key), null),
    setItem: (key, value) => safeCall(() => window.sessionStorage.setItem(key, value), undefined),
    removeItem: (key) => safeCall(() => window.sessionStorage.removeItem(key), undefined),
  };
}

function createInteractionPort(): InteractionPort {
  const events: readonly (keyof WindowEventMap)[] = ["pointerdown", "keydown", "wheel", "touchstart"];
  return {
    subscribe: (listener) => {
      for (const name of events) window.addEventListener(name, listener, { passive: true });
      return () => {
        for (const name of events) window.removeEventListener(name, listener);
      };
    },
  };
}

export function createBrowserPorts(): BrowserPorts {
  return {
    fetch: (url, init) => window.fetch(url, init),
    timers: {
      setInterval: (cb, ms) => window.setInterval(cb, ms),
      clearInterval: (id) => window.clearInterval(id),
      setTimeout: (cb, ms) => window.setTimeout(cb, ms),
      clearTimeout: (id) => window.clearTimeout(id),
    },
    clock: {
      nowMs: () => Date.now(),
      timeZone: () => Intl.DateTimeFormat().resolvedOptions().timeZone || "UTC",
    },
    visibility: {
      isHidden: () => document.visibilityState === "hidden",
      subscribe: (listener) => {
        const onChange = () => listener(document.visibilityState === "hidden");
        document.addEventListener("visibilitychange", onChange);
        return () => document.removeEventListener("visibilitychange", onChange);
      },
    },
    storage: createSafeSessionStorage(),
    scroll: {
      getPosition: () => ({ x: window.scrollX, y: window.scrollY }),
      scrollTo: (x, y) => window.scrollTo(x, y),
    },
    reload: { reload: () => window.location.reload() },
    interaction: createInteractionPort(),
    locationHash: {
      getHash: () => window.location.hash,
      setHash: (hash) => {
        if (window.location.hash !== hash) window.location.hash = hash;
      },
      subscribe: (listener) => {
        const onHash = () => listener(window.location.hash);
        window.addEventListener("hashchange", onHash);
        return () => window.removeEventListener("hashchange", onHash);
      },
    },
  };
}
