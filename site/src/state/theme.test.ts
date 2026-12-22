import { describe, expect, it } from "vitest";
import { FakeThemePort } from "../testing/fakes";
import { ThemeController } from "./theme";

describe("ThemeController", () => {
  it("resolves system preference when no saved override exists and tracks OS changes", () => {
    const port = new FakeThemePort(true, null);
    const ctrl = new ThemeController(port);
    const seen: string[] = [];
    const unsub = ctrl.subscribe((t) => seen.push(t));

    expect(ctrl.currentTheme()).toBe("dark");
    ctrl.start();
    expect(port.applied).toEqual(["dark"]);

    port.setSystemDark(false);
    expect(ctrl.currentTheme()).toBe("light");
    expect(seen).toEqual(["light"]);
    expect(port.readSaved()).toBeNull();

    unsub();
    ctrl.stop();
  });

  it("prefers saved manual override and ignores subsequent OS theme changes", () => {
    const port = new FakeThemePort(true, "light");
    const ctrl = new ThemeController(port);
    ctrl.start();
    expect(ctrl.currentTheme()).toBe("light");

    port.setSystemDark(false);
    port.setSystemDark(true);
    expect(ctrl.currentTheme()).toBe("light");

    const toggled = ctrl.toggle();
    expect(toggled).toBe("dark");
    expect(port.readSaved()).toBe("dark");
    expect(port.applied[port.applied.length - 1]).toBe("dark");
    ctrl.stop();
  });
});
