import type { ThemeMode, ThemePort } from "../boundaries/browser";

export const THEME_STORAGE_KEY = "forecast_status_theme_v1";

export class ThemeController {
  private theme: ThemeMode;
  private hasManualOverride: boolean;
  private readonly listeners = new Set<(theme: ThemeMode) => void>();
  private unsubSystem: (() => void) | null = null;

  constructor(private readonly port: ThemePort) {
    const saved = port.readSaved();
    this.hasManualOverride = saved !== null;
    this.theme = saved ?? (port.prefersDark() ? "dark" : "light");
  }

  currentTheme(): ThemeMode {
    return this.theme;
  }

  start(): void {
    this.port.applyTheme(this.theme);
    this.unsubSystem?.();
    this.unsubSystem = this.port.subscribeSystem((dark) => {
      if (this.hasManualOverride) return;
      this.applyAndNotify(dark ? "dark" : "light");
    });
  }

  stop(): void {
    this.unsubSystem?.();
    this.unsubSystem = null;
  }

  setTheme(next: ThemeMode): void {
    this.hasManualOverride = true;
    this.port.writeSaved(next);
    this.applyAndNotify(next);
  }

  toggle(): ThemeMode {
    const next: ThemeMode = this.theme === "dark" ? "light" : "dark";
    this.setTheme(next);
    return next;
  }

  subscribe(listener: (theme: ThemeMode) => void): () => void {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  }

  private applyAndNotify(next: ThemeMode): void {
    this.theme = next;
    this.port.applyTheme(next);
    for (const listener of this.listeners) listener(next);
  }
}
