# `site/` — Static Status Page SPA

TypeScript + React + Vite static single-page application for `https://wlindley.github.io/forecast/`. Consumes static JSON artifacts emitted by `status_page/` (`data/manifest.json` and `data/sections/<id>.json`) with silent auto-refresh and route/scroll preservation.

---

## User / Consumer Guide

### Local Development
1. Generate a local data bundle into `site/public/` (ignored by git):
   ```bash
   python3 -m status_page build --out-dir site/public --no-write-history
   ```
2. Start the Vite dev server (uses system Node >= 20, or auto-caches SHA-256-verified Node 22 LTS under `~/.cache/forecast-node/` with zero `sudo`):
   ```bash
   python3 site/scripts/node_toolchain.py -- npm --prefix site install
   python3 site/scripts/node_toolchain.py -- npm --prefix site run dev
   ```

### Running Tests & Production Build
Run everything (Node toolchain tests, `tsc --noEmit`, Vitest, live `status_page` → TypeScript JSON contract verification, and Vite build check) via the repository runner:
```bash
python3 tools/run_tests.py site/tests
```

### Live Auto-Refresh Behavior
- Polls `data/manifest.json` (`cache: "no-store"`) every **60 seconds** while the tab is visible; pauses when hidden and polls immediately on tab focus.
- **Data-only updates** (`appVersion` unchanged): compares each section's SHA-256 `contentHash`, fetches only changed sections, and hot-swaps them in place without resetting route, scroll position, or UI state.
- **App-bundle updates** (`appVersion` changed): saves `{ hash, scrollX, scrollY }` to `sessionStorage`, waits for 5s of user idle (capped at 30s), reloads cleanly, and restores exact route + scroll position.
- **Offline resilience**: transient network errors keep rendered data visible and surface an `Offline — retrying` header badge.

---

## Developer / Maintainer Guide

### Strict One-Way Module DAG (`site/src/`)
```text
main.tsx ──▶ App.tsx ──▶ components/Layout.tsx
               │  │  └──▶ pages/registry.ts ──▶ pages/{OverviewPage,SectionPlaceholderPage}.tsx ──▶ pages/pageProps.ts
               │  └─────▶ state/refreshController.ts ──▶ state/{navStateStorage,reloadScheduler,router}.ts
               │             ├──▶ data/client.ts ──▶ data/validators.ts ──▶ data/types.ts
               │             └──▶ boundaries/browser.ts
               └────────▶ state/router.ts ──▶ {boundaries/browser.ts, data/types.ts}
```

### Adding a New Page (Follow-Up Issues)
1. Ensure the corresponding `SectionCollector` is registered in `status_page/registry.py`.
2. Create `site/src/pages/<Name>Page.tsx` implementing `PageComponent` (`(props: PageProps) => ReactElement`).
3. Register `{ sectionId: "<id>", Component: <Name>Page }` inside `createDefaultPageRegistry()` in `site/src/pages/registry.ts`.
4. Add rendering tests in `site/src/pages/` using `renderToStaticMarkup` and run `python3 tools/run_tests.py site/tests`.

### Why Key Design Choices Exist
- **Relative `base: "./"` + Hash Routing (`#/`, `#/<section>`)**: works identically under `https://wlindley.github.io/forecast/` and any future custom root domain without 404 hacks.
- **Explicit `BrowserPorts` (`boundaries/browser.ts`)**: isolates every browser global so `RefreshController`, `DataClient`, and `HashRouter` achieve full deterministic test coverage with hand-written fakes (`testing/fakes.ts`) and zero mocking frameworks.
- **Light-mode CSS custom properties (`src/styles.css`)**: centralizes all colors (including tinted badge/pill backgrounds) in `:root` with `color-scheme: light` and WCAG AA+ contrast verified by `src/styles.test.ts`.
- **User-space Node 22 helper (`scripts/node_toolchain.py`)**: eliminates manual VM Node installs while acting as a zero-network no-op on GitHub Actions `ubuntu-latest` (where Node >= 20 is preinstalled).
