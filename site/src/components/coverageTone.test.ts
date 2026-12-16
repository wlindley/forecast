import { describe, expect, it } from "vitest";
import { coverageTintClass, coverageTone } from "./coverageTone";

describe("coverageTone", () => {
  it("computes dynamic thresholds for tau=0.99 and tau=0.999", () => {
    expect(coverageTone(null, 0.99)).toBeNull();
    expect(coverageTintClass(null, 0.99)).toBe("pill");

    expect(coverageTone(99.15, 0.99)).toBe("ok");
    expect(coverageTone(99.0, 0.99)).toBe("ok");
    expect(coverageTone(98.5, 0.99)).toBe("warn");
    expect(coverageTone(98.0, 0.99)).toBe("warn");
    expect(coverageTone(97.99, 0.99)).toBe("err");

    expect(coverageTintClass(99.15, 0.99)).toBe("pill pill--ok");
    expect(coverageTintClass(98.5, 0.99)).toBe("pill pill--warn");
    expect(coverageTintClass(97.5, 0.99)).toBe("pill pill--err");

    expect(coverageTone(99.92, 0.999)).toBe("ok");
    expect(coverageTone(99.9, 0.999)).toBe("ok");
    expect(coverageTone(99.5, 0.999)).toBe("warn");
    expect(coverageTone(99.0, 0.999)).toBe("warn");
    expect(coverageTone(98.99, 0.999)).toBe("err");
  });
});
