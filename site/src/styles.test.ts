import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";

const SRC_DIR = dirname(fileURLToPath(import.meta.url));
const STYLES_CSS = readFileSync(join(SRC_DIR, "styles.css"), "utf8");
const INDEX_HTML = readFileSync(join(SRC_DIR, "../index.html"), "utf8");

function extractRootBlock(css: string): string {
  const match = css.match(/:root\s*\{([^}]*)\}/);
  if (!match) throw new Error("Missing :root block in styles.css");
  return match[1];
}

function parseHexTokens(rootBlock: string): ReadonlyMap<string, string> {
  const tokens = new Map<string, string>();
  for (const match of rootBlock.matchAll(/(--[a-z0-9-]+)\s*:\s*(#[0-9a-fA-F]{6})\s*;/g)) {
    tokens.set(match[1], match[2].toLowerCase());
  }
  return tokens;
}

function linearizeChannel(byteVal: number): number {
  const srgb = byteVal / 255;
  return srgb <= 0.03928 ? srgb / 12.92 : ((srgb + 0.055) / 1.055) ** 2.4;
}

function relativeLuminance(hex: string): number {
  const r = linearizeChannel(Number.parseInt(hex.slice(1, 3), 16));
  const g = linearizeChannel(Number.parseInt(hex.slice(3, 5), 16));
  const b = linearizeChannel(Number.parseInt(hex.slice(5, 7), 16));
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}

function contrastRatio(fgHex: string, bgHex: string): number {
  const l1 = relativeLuminance(fgHex);
  const l2 = relativeLuminance(bgHex);
  return (Math.max(l1, l2) + 0.05) / (Math.min(l1, l2) + 0.05);
}

function requireToken(tokens: ReadonlyMap<string, string>, name: string): string {
  const value = tokens.get(name);
  if (!value) throw new Error(`Missing required CSS token ${name}`);
  return value;
}

const SURFACE_TOKENS = ["--bg", "--panel", "--panel-alt"] as const;

const WCAG_AA_PAIRS: readonly (readonly [string, string])[] = [
  ["--text", "--bg"],
  ["--text", "--panel"],
  ["--text", "--panel-alt"],
  ["--text", "--accent-bg"],
  ["--muted", "--bg"],
  ["--muted", "--panel"],
  ["--muted", "--panel-alt"],
  ["--accent", "--bg"],
  ["--accent", "--panel"],
  ["--accent", "--panel-alt"],
  ["--accent", "--accent-bg"],
  ["--ok", "--panel"],
  ["--ok", "--panel-alt"],
  ["--ok", "--ok-bg"],
  ["--warn", "--panel"],
  ["--warn", "--panel-alt"],
  ["--warn", "--warn-bg"],
  ["--err", "--panel"],
  ["--err", "--panel-alt"],
  ["--err", "--err-bg"],
];

describe("Status page light-mode theme", () => {
  it("declares light color-scheme in both index.html and :root CSS", () => {
    expect(INDEX_HTML).toMatch(/<meta\s+name="color-scheme"\s+content="light"\s*\/?>/);
    expect(extractRootBlock(STYLES_CSS)).toMatch(/color-scheme\s*:\s*light\s*;/);
  });

  it("uses light background surfaces and dark text with WCAG AA contrast", () => {
    const tokens = parseHexTokens(extractRootBlock(STYLES_CSS));
    for (const surface of SURFACE_TOKENS) {
      expect(relativeLuminance(requireToken(tokens, surface))).toBeGreaterThan(0.8);
    }
    for (const [fg, bg] of WCAG_AA_PAIRS) {
      expect(
        contrastRatio(requireToken(tokens, fg), requireToken(tokens, bg)),
        `${fg} on ${bg}`,
      ).toBeGreaterThanOrEqual(4.5);
    }
  });

  it("keeps all color literals inside :root as the single source of truth", () => {
    const cssWithoutRoot = STYLES_CSS.replace(/:root\s*\{[^}]*\}/, "");
    expect(cssWithoutRoot).not.toMatch(/#[0-9a-fA-F]{3,8}\b/);
    expect(cssWithoutRoot).not.toMatch(/\brgba?\(/i);
  });

  it("defines a shared mobile aligned-scroll container with sticky in-place subheaders", () => {
    expect(STYLES_CSS).toMatch(/\.aligned-charts-shell\s*\{[^}]*container-type\s*:\s*inline-size\s*;/);
    expect(STYLES_CSS).toMatch(/\.svg-scroll-wrap--aligned\s*\{[^}]*overflow-y\s*:\s*hidden\s*;/);
    expect(STYLES_CSS).toMatch(/\.aligned-charts-sticky\s*\{[^}]*position\s*:\s*sticky\s*;[^}]*left\s*:\s*0\s*;[^}]*width\s*:\s*100cqi\s*;/);
    const mobileBlock = STYLES_CSS.slice(STYLES_CSS.indexOf("@media (max-width: 640px)"));
    expect(mobileBlock).toMatch(/\.aligned-charts-track[^{]*\{[^}]*min-width\s*:\s*560px\s*;/);
  });

  it("defines 12 WCAG-AA series palette tokens and a scrollable series toggle panel", () => {
    const tokens = parseHexTokens(extractRootBlock(STYLES_CSS));
    const panel = requireToken(tokens, "--panel");
    for (let i = 0; i < 12; i += 1) {
      const fg = requireToken(tokens, `--series-${i}`);
      const bg = requireToken(tokens, `--series-${i}-bg`);
      expect(contrastRatio(fg, panel), `--series-${i} on --panel`).toBeGreaterThanOrEqual(4.5);
      expect(contrastRatio(fg, bg), `--series-${i} on --series-${i}-bg`).toBeGreaterThanOrEqual(4.5);
    }
    expect(STYLES_CSS).toMatch(/\.series-toggle-panel\s*\{[^}]*max-height\s*:[^;]+;[^}]*overflow-y\s*:\s*auto\s*;/);
  });
});
