import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";

const SRC_DIR = dirname(fileURLToPath(import.meta.url));
const STYLES_CSS = readFileSync(join(SRC_DIR, "styles.css"), "utf8");
const INDEX_HTML = readFileSync(join(SRC_DIR, "../index.html"), "utf8");

function extractBlock(css: string, selector: string, pattern: RegExp): string {
  const match = css.match(pattern);
  if (!match) throw new Error(`Missing ${selector} block in styles.css`);
  return match[1];
}

function parseHexTokens(block: string): ReadonlyMap<string, string> {
  const tokens = new Map<string, string>();
  for (const match of block.matchAll(/(--[a-z0-9-]+)\s*:\s*(#[0-9a-fA-F]{6})\s*;/g)) {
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
  ["--text-secondary", "--bg"],
  ["--text-secondary", "--panel"],
  ["--text-secondary", "--panel-alt"],
  ["--muted", "--bg"],
  ["--muted", "--panel"],
  ["--muted", "--panel-alt"],
  ["--accent", "--bg"],
  ["--accent", "--panel"],
  ["--accent", "--panel-alt"],
  ["--accent", "--accent-bg"],
  ["--model-b", "--bg"],
  ["--model-b", "--panel"],
  ["--model-b", "--panel-alt"],
  ["--model-b", "--model-b-bg"],
  ["--ok", "--panel"],
  ["--ok", "--panel-alt"],
  ["--ok", "--ok-bg"],
  ["--warn", "--panel"],
  ["--warn", "--panel-alt"],
  ["--warn", "--warn-bg"],
  ["--err", "--panel"],
  ["--err", "--panel-alt"],
  ["--err", "--err-bg"],
  ["--actual-stroke", "--panel"],
  ["--on-solid", "--accent"],
  ["--on-solid", "--model-b"],
  ["--on-solid", "--bars-l1"],
  ["--on-solid", "--bars-l2"],
  ["--on-solid", "--bars-l3"],
  ["--on-solid", "--bars-l4"],
  ["--on-solid", "--bars-l5"],
];

function assertThemeContrast(tokens: ReadonlyMap<string, string>, label: string): void {
  for (const [fg, bg] of WCAG_AA_PAIRS) {
    expect(
      contrastRatio(requireToken(tokens, fg), requireToken(tokens, bg)),
      `${label}: ${fg} on ${bg}`,
    ).toBeGreaterThanOrEqual(4.5);
  }
  const panel = requireToken(tokens, "--panel");
  for (let i = 0; i < 12; i += 1) {
    const fg = requireToken(tokens, `--series-${i}`);
    const bg = requireToken(tokens, `--series-${i}-bg`);
    expect(contrastRatio(fg, panel), `${label}: --series-${i} on --panel`).toBeGreaterThanOrEqual(4.5);
    expect(contrastRatio(fg, bg), `${label}: --series-${i} on --series-${i}-bg`).toBeGreaterThanOrEqual(4.5);
  }
}

describe("Swiss Editorial dual-theme CSS contract", () => {
  it("declares light dark color-scheme in index.html and matching token blocks in styles.css", () => {
    expect(INDEX_HTML).toMatch(/<meta\s+name="color-scheme"\s+content="light dark"\s*\/?>/);
    const rootBlock = extractBlock(STYLES_CSS, ":root", /:root\s*\{([^}]*)\}/);
    const darkBlock = extractBlock(STYLES_CSS, '[data-theme="dark"]', /\[data-theme="dark"\]\s*\{([^}]*)\}/);
    expect(rootBlock).toMatch(/color-scheme\s*:\s*light\s*;/);
    expect(darkBlock).toMatch(/color-scheme\s*:\s*dark\s*;/);
  });

  it("enforces WCAG AA >= 4.5:1 contrast across Light and Dark themes and avoids pure black", () => {
    const lightTokens = parseHexTokens(extractBlock(STYLES_CSS, ":root", /:root\s*\{([^}]*)\}/));
    const darkTokens = parseHexTokens(extractBlock(STYLES_CSS, '[data-theme="dark"]', /\[data-theme="dark"\]\s*\{([^}]*)\}/));

    for (const surface of SURFACE_TOKENS) {
      expect(relativeLuminance(requireToken(lightTokens, surface))).toBeGreaterThan(0.8);
      expect(relativeLuminance(requireToken(darkTokens, surface))).toBeLessThan(0.05);
    }
    expect(requireToken(darkTokens, "--bg")).toBe("#0b0f17");
    expect(requireToken(darkTokens, "--bg")).not.toBe("#000000");

    assertThemeContrast(lightTokens, "light");
    assertThemeContrast(darkTokens, "dark");
  });

  it("keeps all color literals inside :root and [data-theme='dark'] in styles.css only", () => {
    const cssWithoutTokens = STYLES_CSS
      .replace(/:root\s*\{[^}]*\}/, "")
      .replace(/\[data-theme="dark"\]\s*\{[^}]*\}/, "");
    const forecastCss = readFileSync(join(SRC_DIR, "components/forecast/forecast.css"), "utf8");
    const domainsCss = readFileSync(join(SRC_DIR, "components/domains.css"), "utf8");
    for (const [label, css] of [
      ["styles.css", cssWithoutTokens],
      ["forecast.css", forecastCss],
      ["domains.css", domainsCss],
    ] as const) {
      expect(css, `${label} hex literal`).not.toMatch(/#[0-9a-fA-F]{3,8}\b/);
      expect(css, `${label} rgb literal`).not.toMatch(/\brgba?\(/i);
    }
  });

  it("defines rubric-required touch-action, tabular-nums, focus-visible, container queries, and mobile chrome/tap rules", () => {
    expect(STYLES_CSS).toMatch(/\.plot-area\s*\{[^}]*touch-action\s*:\s*pan-y\s*;/);
    expect(STYLES_CSS).toMatch(/font-variant-numeric\s*:\s*tabular-nums\s*;/);
    expect(STYLES_CSS).toMatch(/:focus-visible\s*\{[^}]*outline\s*:/);
    expect(STYLES_CSS).toMatch(/\.card\s*\{[^}]*container-type\s*:\s*inline-size\s*;/);
    expect(STYLES_CSS).toMatch(/\.kpi-tile\s*\{[^}]*container-type\s*:\s*inline-size\s*;/);
    expect(STYLES_CSS).toMatch(/@container\s*\(/);
    expect(STYLES_CSS).toMatch(/\.app-header\s*\{[^}]*height\s*:\s*44px\s*;/);
    expect(STYLES_CSS).toMatch(/\.bottom-tabs\s*\{[^}]*height\s*:\s*calc\(56px \+ env\(safe-area-inset-bottom\)\)\s*;/);
    expect(STYLES_CSS).toMatch(/\.expand-btn\s*\{[^}]*min-width\s*:\s*44px\s*;[^}]*min-height\s*:\s*44px\s*;/);
  });

  it("preserves aligned-scroll container and series toggle panel styles", () => {
    expect(STYLES_CSS).toMatch(/\.aligned-charts-shell\s*\{[^}]*container-type\s*:\s*inline-size\s*;/);
    expect(STYLES_CSS).toMatch(/\.svg-scroll-wrap--aligned\s*\{[^}]*overflow-y\s*:\s*hidden\s*;/);
    expect(STYLES_CSS).toMatch(/\.aligned-charts-sticky\s*\{[^}]*position\s*:\s*sticky\s*;[^}]*left\s*:\s*0\s*;[^}]*width\s*:\s*100cqi\s*;/);
    const mobileBlock = STYLES_CSS.slice(STYLES_CSS.indexOf("@media (max-width: 640px)"));
    expect(mobileBlock).toMatch(/\.aligned-charts-track[^{]*\{[^}]*min-width\s*:\s*560px\s*;/);
    expect(STYLES_CSS).toMatch(/\.series-toggle-panel\s*\{[^}]*max-height\s*:[^;]+;[^}]*overflow-y\s*:\s*auto\s*;/);
  });

  it("provides inline SVG favicon and enforces sticky inspector, table cursor, and responsive shared classes", () => {
    const forecastCss = readFileSync(join(SRC_DIR, "components/forecast/forecast.css"), "utf8");
    const domainsCss = readFileSync(join(SRC_DIR, "components/domains.css"), "utf8");

    expect(INDEX_HTML).toMatch(/<link\s+rel="icon"\s+type="image\/svg\+xml"\s+href="data:image\/svg\+xml,/);
    expect(STYLES_CSS).toMatch(/html,\s*body\s*\{[^}]*overflow-x\s*:\s*clip\s*;/);
    expect(STYLES_CSS).toMatch(/\.split-inspector\s*\{[^}]*position\s*:\s*sticky\s*;[^}]*top\s*:\s*64px\s*;[^}]*align-self\s*:\s*start\s*;[^}]*max-height\s*:\s*calc\(100vh - 80px\)\s*;[^}]*overflow-y\s*:\s*auto\s*;/);
    expect(STYLES_CSS).not.toMatch(/table\.qtable\s+tbody\s+tr\s*\{\s*cursor\s*:\s*pointer\s*;/);
    expect(STYLES_CSS).toMatch(/table\.qtable\s+tbody\s+tr\.is-clickable\s*\{\s*cursor\s*:\s*pointer\s*;/);
    expect(STYLES_CSS).toMatch(/table\.qtable\.compact-mobile/);
    expect(STYLES_CSS).toMatch(/\.tier3-chev\s*\{[^}]*transition\s*:\s*transform/);
    expect(STYLES_CSS).toMatch(/details\[open\]\s*>\s*summary\s+\.tier3-chev\s*\{\s*transform\s*:\s*rotate\(180deg\)\s*;/);
    expect(STYLES_CSS).toMatch(/\.nowrap-inline\s*\{\s*white-space\s*:\s*nowrap\s*;/);
    expect(STYLES_CSS).toMatch(/\.tier3-meta\s*\{[^}]*white-space\s*:\s*nowrap\s*;/);
    expect(STYLES_CSS).toMatch(/\.tier3\s*>\s*summary\s*\{[^}]*flex-wrap\s*:\s*wrap\s*;/);
    expect(STYLES_CSS).toMatch(/\.fs-title-wrap\s*\{[^}]*flex-direction\s*:\s*column\s*;[^}]*flex\s*:\s*1\s*;/);
    expect(STYLES_CSS).toMatch(/\.kpi-sub\s*\{[^}]*white-space\s*:\s*normal\s*;[^}]*overflow-wrap\s*:\s*break-word\s*;/);
    expect(STYLES_CSS).toMatch(/\.bkpi-s\s*\{[^}]*white-space\s*:\s*normal\s*;[^}]*overflow-wrap\s*:\s*break-word\s*;/);
    expect(STYLES_CSS).toMatch(/@container\s*\(max-width:\s*440px\)\s*\{[\s\S]*?\.bar-list\s*\{[^}]*align-items\s*:\s*stretch\s*;[\s\S]*?\.bar-row\s*\{[^}]*width\s*:\s*100%\s*;[\s\S]*?\.bar-label\s*\{[^}]*text-align\s*:\s*left\s*;[^}]*width\s*:\s*auto\s*;[^}]*flex\s*:\s*1 1 auto\s*;/);
    expect(STYLES_CSS).toMatch(/@media\s*\(max-width:\s*640px\)\s*\{[\s\S]*?\.bar-list\s*\{[^}]*align-items\s*:\s*stretch\s*;[\s\S]*?\.bar-row\s*\{[^}]*width\s*:\s*100%\s*;/);
    expect(domainsCss).toMatch(/\.ro-ref\s*\{[^}]*color\s*:\s*var\(--series-0\)/);
    expect(domainsCss).toMatch(/\.ro-tgt\s*\{[^}]*color\s*:\s*var\(--series-1\)/);
    expect(domainsCss).toMatch(/\.dag-modal-scroll\s*\{[^}]*overflow\s*:\s*auto/);
    expect(forecastCss).toMatch(/\.forecast-sticky-bar\s*\{[^}]*position\s*:\s*sticky\s*;[^}]*top\s*:\s*44px\s*;/);
    expect(forecastCss).toMatch(/\.fc-legend-line--promoted\s*\{[^}]*dotted\s+var\(--muted\)/);
    expect(forecastCss).toMatch(/\.fc-legend-line--switch\s*\{[^}]*var\(--warn\)/);
  });
});
