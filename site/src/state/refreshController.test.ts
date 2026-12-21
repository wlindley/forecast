import { describe, expect, it } from "vitest";
import { DataClient, MANIFEST_PATH } from "../data/client";
import { FakeBrowserEnv, flushMicrotasks, jsonOk } from "../testing/fakes";
import { makeManifest, makeManifestEntry, makeSectionSnapshot } from "../testing/fixtures";
import { DEFAULT_REFRESH_CONFIG, RefreshController } from "./refreshController";

const HASH_A = "1".repeat(64);
const HASH_B = "2".repeat(64);
const HASH_C = "3".repeat(64);

function makeTestManifest(appVersion: string, ovHash: string, cqHash: string): ReturnType<typeof makeManifest> {
  return makeManifest({
    appVersion,
    sections: [
      makeManifestEntry({ id: "overview", contentHash: ovHash, summary: `ov-${ovHash[0]}` }),
      makeManifestEntry({
        id: "code_quality", category: "quality", title: "Code Quality",
        status: "pending", contentHash: cqHash, summary: `cq-${cqHash[0]}`,
      }),
    ],
  });
}

function makeSnapshot(id: string, summary: string): ReturnType<typeof makeSectionSnapshot> {
  return makeSectionSnapshot({
    sectionId: id,
    category: id === "overview" ? "overview" : "quality",
    title: id,
    summary,
    payload: { marker: summary },
  });
}

function setupEnv(): { env: FakeBrowserEnv; ctrl: RefreshController } {
  const env = new FakeBrowserEnv();
  env.responses = {
    [MANIFEST_PATH]: jsonOk(makeTestManifest("v1", HASH_A, HASH_B)),
    "data/sections/overview.json": jsonOk(makeSnapshot("overview", "ov-1")),
    "data/sections/code_quality.json": jsonOk(makeSnapshot("code_quality", "cq-2")),
  };
  const ctrl = new RefreshController(new DataClient(env.ports.fetch), env.ports);
  return { env, ctrl };
}

describe("RefreshController", () => {
  it("pauses polling when hidden, polls on focus, and hot-swaps only changed sections", async () => {
    const { env, ctrl } = setupEnv();
    await ctrl.start("overview");
    expect(ctrl.getState().sections.overview?.summary).toBe("ov-1");
    expect(env.fetchCalls).toEqual([MANIFEST_PATH, "data/sections/overview.json"]);

    env.setHidden(true);
    await env.advanceMs(300_000);
    expect(env.fetchCalls).toHaveLength(2);

    env.responses[MANIFEST_PATH] = jsonOk(makeTestManifest("v1", HASH_C, HASH_B));
    env.responses["data/sections/overview.json"] = jsonOk(makeSnapshot("overview", "ov-3"));
    env.setHidden(false);
    await flushMicrotasks();

    expect(ctrl.getState().sections.overview?.summary).toBe("ov-3");
    expect(env.reloadCount).toBe(0);

    env.fetchCalls.length = 0;
    await env.advanceMs(60_000);
    expect(env.fetchCalls).toEqual([MANIFEST_PATH]);
    ctrl.stop();
  });

  it("defers app-bundle reload while user is active, reloads on idle, and restores nav/scroll", async () => {
    const { env, ctrl } = setupEnv();
    env.ports.locationHash.setHash("#/code_quality");
    env.setScroll(12, 480);
    await ctrl.start("code_quality");

    env.emitInteraction();
    env.responses[MANIFEST_PATH] = jsonOk(makeTestManifest("v2", HASH_A, HASH_B));
    await ctrl.refreshNow();

    expect(ctrl.getState().phase).toBe("reloading");
    expect(env.reloadCount).toBe(0);

    await env.advanceMs(3_000);
    env.emitInteraction();
    await env.advanceMs(3_000);
    expect(env.reloadCount).toBe(0);

    await env.advanceMs(2_000);
    expect(env.reloadCount).toBe(1);
    const saved = env.storageMap.get(DEFAULT_REFRESH_CONFIG.storageKey);
    expect(saved).toBeTruthy();

    ctrl.stop();
    const freshEnv = new FakeBrowserEnv(env.currentNowMs + 500);
    freshEnv.responses = env.responses;
    freshEnv.storageMap.set(DEFAULT_REFRESH_CONFIG.storageKey, saved!);
    const freshCtrl = new RefreshController(new DataClient(freshEnv.ports.fetch), freshEnv.ports);
    await freshCtrl.start("overview");
    expect(freshEnv.ports.locationHash.getHash()).toBe("#/code_quality");
    expect(freshCtrl.getState().activeSectionId).toBe("code_quality");
    expect(freshCtrl.getState().sections.code_quality?.summary).toBe("cq-2");
    expect(freshEnv.fetchCalls).toEqual([MANIFEST_PATH, "data/sections/code_quality.json"]);
    expect(freshEnv.scrollCalls).toContainEqual({ x: 12, y: 480 });
    expect(freshEnv.storageMap.has(DEFAULT_REFRESH_CONFIG.storageKey)).toBe(false);
    freshCtrl.stop();
  });

  it("caps reload deferral at maxReloadDeferMs even under continuous interaction", async () => {
    const { env, ctrl } = setupEnv();
    await ctrl.start("overview");
    env.emitInteraction();
    env.responses[MANIFEST_PATH] = jsonOk(makeTestManifest("v2", HASH_A, HASH_B));
    await ctrl.refreshNow();

    for (let i = 0; i < 9; i += 1) {
      await env.advanceMs(3_000);
      env.emitInteraction();
    }
    expect(env.reloadCount).toBe(0);
    await env.advanceMs(3_000);
    expect(env.reloadCount).toBe(1);
    ctrl.stop();
  });

  it("retains rendered data on transient offline error and recovers on next poll", async () => {
    const { env, ctrl } = setupEnv();
    await ctrl.start("overview");
    env.responses[MANIFEST_PATH] = new Error("network down");
    await env.advanceMs(60_000);

    expect(ctrl.getState().offline).toBe(true);
    expect(ctrl.getState().phase).toBe("ready");
    expect(ctrl.getState().sections.overview?.summary).toBe("ov-1");

    env.responses[MANIFEST_PATH] = jsonOk(makeTestManifest("v1", HASH_A, HASH_B));
    await env.advanceMs(60_000);
    expect(ctrl.getState().offline).toBe(false);
    expect(ctrl.getState().lastError).toBeNull();
    ctrl.stop();
  });

  it("loads sections on demand once, ignores expired saved nav, and handles initial error", async () => {
    const { env, ctrl } = setupEnv();
    env.storageMap.set(
      DEFAULT_REFRESH_CONFIG.storageKey,
      JSON.stringify({ hash: "#/stale", scrollX: 1, scrollY: 99, savedAtMs: env.currentNowMs - 120_000 }),
    );
    await ctrl.start("overview");
    expect(env.ports.locationHash.getHash()).toBe("#/");
    expect(env.scrollCalls).toEqual([]);

    env.fetchCalls.length = 0;
    await ctrl.setActiveSection("code_quality");
    await ctrl.setActiveSection("code_quality");
    expect(env.fetchCalls).toEqual(["data/sections/code_quality.json"]);
    ctrl.stop();

    const errEnv = new FakeBrowserEnv();
    errEnv.responses[MANIFEST_PATH] = new Error("unreachable");
    const errCtrl = new RefreshController(new DataClient(errEnv.ports.fetch), errEnv.ports);
    await errCtrl.start("overview");
    expect(errCtrl.getState().phase).toBe("error");
    expect(errCtrl.getState().offline).toBe(true);
    errCtrl.stop();
  });

  it("lazy-loads companion horizon sections once and refreshes them when parent changes", async () => {
    const { env, ctrl } = setupEnv();
    env.responses["data/sections/overview_1w.json"] = jsonOk(makeSnapshot("overview_1w", "ov-1w-1"));
    await ctrl.start("overview");
    env.fetchCalls.length = 0;

    await ctrl.loadCompanionSection("overview_1w", "data/sections/overview_1w.json");
    await ctrl.loadCompanionSection("overview_1w", "data/sections/overview_1w.json");
    expect(env.fetchCalls).toEqual(["data/sections/overview_1w.json"]);
    expect(ctrl.getState().sections.overview_1w?.summary).toBe("ov-1w-1");

    env.responses[MANIFEST_PATH] = jsonOk(makeTestManifest("v1", HASH_C, HASH_B));
    env.responses["data/sections/overview.json"] = jsonOk(makeSnapshot("overview", "ov-3"));
    env.responses["data/sections/overview_1w.json"] = jsonOk(makeSnapshot("overview_1w", "ov-1w-2"));
    await ctrl.refreshNow();
    expect(ctrl.getState().sections.overview_1w?.summary).toBe("ov-1w-2");
    ctrl.stop();
  });

  it("lazy-loads trace shards once and refreshes them when owning section changes", async () => {
    const { env, ctrl } = setupEnv();
    const tp = "data/traces/overview_1h--hp-12345678.json";
    env.responses[tp] = jsonOk({ seriesId: "heatpump/fleet_total", v: 1 });
    await ctrl.start("overview");
    env.fetchCalls.length = 0;

    await ctrl.loadTraceShard(tp);
    await ctrl.loadTraceShard(tp);
    expect(env.fetchCalls).toEqual([tp]);
    expect(ctrl.getState().traces[tp]).toEqual({ seriesId: "heatpump/fleet_total", v: 1 });

    env.responses[MANIFEST_PATH] = jsonOk(makeTestManifest("v1", HASH_C, HASH_B));
    env.responses["data/sections/overview.json"] = jsonOk(makeSnapshot("overview", "ov-4"));
    env.responses[tp] = jsonOk({ seriesId: "heatpump/fleet_total", v: 2 });
    await ctrl.refreshNow();
    expect(ctrl.getState().traces[tp]).toEqual({ seriesId: "heatpump/fleet_total", v: 2 });
    ctrl.stop();
  });

  it("fetches multiple required sections in parallel without clobbering cached sections", async () => {
    const { env, ctrl } = setupEnv();
    await ctrl.start("overview");
    expect(ctrl.getState().sections.overview?.summary).toBe("ov-1");
    env.fetchCalls.length = 0;

    await ctrl.setActiveSections(["overview", "code_quality"]);
    expect(env.fetchCalls).toEqual(["data/sections/code_quality.json"]);
    expect(ctrl.getState().sections.overview?.summary).toBe("ov-1");
    expect(ctrl.getState().sections.code_quality?.summary).toBe("cq-2");
    ctrl.stop();
  });

  it("defers polled state emissions while interaction-locked and flushes immediately on unlock", async () => {
    const { env, ctrl } = setupEnv();
    await ctrl.start("overview");
    const emitted: string[] = [];
    const unsub = ctrl.subscribe((s) => emitted.push(s.sections.overview?.summary ?? "none"));

    ctrl.setInteractionLocked(true);
    env.responses[MANIFEST_PATH] = jsonOk(makeTestManifest("v1", HASH_C, HASH_B));
    env.responses["data/sections/overview.json"] = jsonOk(makeSnapshot("overview", "ov-locked"));
    await ctrl.refreshNow();

    expect(emitted).toEqual([]);
    expect(ctrl.getState().sections.overview?.summary).toBe("ov-1");

    ctrl.setInteractionLocked(false);
    expect(emitted).toEqual(["ov-locked"]);
    expect(ctrl.getState().sections.overview?.summary).toBe("ov-locked");
    unsub();
    ctrl.stop();
  });
});
