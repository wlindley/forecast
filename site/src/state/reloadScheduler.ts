/**
 * Idle-deferred reload scheduler for seamless app-bundle upgrades.
 *
 * User docs:
 *   When `RefreshController` detects a newer `appVersion`, `IdleReloadScheduler`
 *   waits for `idleQuietMs` (5s) after the last user interaction before
 *   reloading, capped at `maxDeferMs` (30s) so tabs never stay stale forever.
 *
 * Maintainer docs:
 *   Depends only on `../boundaries/browser`. Zero global timer calls.
 */
import type { ClockPort, TimerHandle, TimerPort } from "../boundaries/browser";

export class IdleReloadScheduler {
  private readonly timers: TimerPort;
  private readonly clock: ClockPort;
  private readonly idleQuietMs: number;
  private readonly maxDeferMs: number;
  private readonly onTrigger: () => void;
  private requestedAtMs: number | null = null;
  private lastInteractionAtMs: number | null = null;
  private timer: TimerHandle | null = null;

  constructor(
    timers: TimerPort,
    clock: ClockPort,
    idleQuietMs: number,
    maxDeferMs: number,
    onTrigger: () => void,
  ) {
    this.timers = timers;
    this.clock = clock;
    this.idleQuietMs = idleQuietMs;
    this.maxDeferMs = maxDeferMs;
    this.onTrigger = onTrigger;
  }

  get isPending(): boolean {
    return this.requestedAtMs !== null;
  }

  recordInteraction(): void {
    this.lastInteractionAtMs = this.clock.nowMs();
    if (this.requestedAtMs !== null) this.reschedule();
  }

  requestReload(): void {
    if (this.requestedAtMs === null) this.requestedAtMs = this.clock.nowMs();
    this.reschedule();
  }

  cancel(): void {
    this.requestedAtMs = null;
    if (this.timer !== null) {
      this.timers.clearTimeout(this.timer);
      this.timer = null;
    }
  }

  private reschedule(): void {
    if (this.timer !== null) {
      this.timers.clearTimeout(this.timer);
      this.timer = null;
    }
    if (this.requestedAtMs === null) return;
    const now = this.clock.nowMs();
    const idleWait = this.lastInteractionAtMs === null
      ? 0
      : Math.max(0, this.idleQuietMs - (now - this.lastInteractionAtMs));
    const capWait = Math.max(0, this.maxDeferMs - (now - this.requestedAtMs));
    const delayMs = Math.min(idleWait, capWait);
    if (delayMs === 0) {
      this.requestedAtMs = null;
      this.onTrigger();
      return;
    }
    this.timer = this.timers.setTimeout(() => this.reschedule(), delayMs);
  }
}
