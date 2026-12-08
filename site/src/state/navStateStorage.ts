/**
 * Session-scoped navigation and scroll persistence across app-bundle reloads.
 *
 * User docs:
 *   Used by `RefreshController` to save `{ hash, scrollX, scrollY }` right
 *   before reloading a new frontend bundle and restore it on the next mount.
 *
 * Maintainer docs:
 *   Depends only on `../boundaries/browser`. Consumes (deletes) the stored
 *   entry immediately on read and ignores expired or corrupt payloads.
 */
import type { ClockPort, LocationHashPort, ScrollPort, ScrollPosition, StoragePort } from "../boundaries/browser";

export interface SavedNavState {
  readonly hash: string;
  readonly scrollX: number;
  readonly scrollY: number;
  readonly savedAtMs: number;
}

function parseSavedNavState(raw: string | null): SavedNavState | null {
  if (!raw) return null;
  try {
    const obj = JSON.parse(raw) as Partial<SavedNavState>;
    if (
      typeof obj.hash !== "string" || !obj.hash.startsWith("#") ||
      typeof obj.scrollX !== "number" || typeof obj.scrollY !== "number" ||
      typeof obj.savedAtMs !== "number"
    ) return null;
    return { hash: obj.hash, scrollX: obj.scrollX, scrollY: obj.scrollY, savedAtMs: obj.savedAtMs };
  } catch {
    return null;
  }
}

export class NavStateStore {
  private readonly storage: StoragePort;
  private readonly clock: ClockPort;
  private readonly storageKey: string;
  private readonly maxAgeMs: number;

  constructor(storage: StoragePort, clock: ClockPort, storageKey: string, maxAgeMs: number) {
    this.storage = storage;
    this.clock = clock;
    this.storageKey = storageKey;
    this.maxAgeMs = maxAgeMs;
  }

  save(locationHash: LocationHashPort, scroll: ScrollPort): void {
    const pos = scroll.getPosition();
    const payload: SavedNavState = {
      hash: locationHash.getHash() || "#/",
      scrollX: pos.x,
      scrollY: pos.y,
      savedAtMs: this.clock.nowMs(),
    };
    this.storage.setItem(this.storageKey, JSON.stringify(payload));
  }

  consumeIfFresh(locationHash: LocationHashPort): ScrollPosition | null {
    const saved = parseSavedNavState(this.storage.getItem(this.storageKey));
    this.storage.removeItem(this.storageKey);
    if (!saved) return null;
    const ageMs = this.clock.nowMs() - saved.savedAtMs;
    if (ageMs < -5_000 || ageMs > this.maxAgeMs) return null;
    locationHash.setHash(saved.hash);
    return { x: saved.scrollX, y: saved.scrollY };
  }
}
