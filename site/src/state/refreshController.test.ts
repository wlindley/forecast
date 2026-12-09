import { describe, expect, it } from "vitest";
import { DataClient, MANIFEST_PATH } from "../data/client";
import { FakeBrowserEnv, flushMicrotasks, jsonOk } from "../testing/fakes";
import { DEFAULT_REFRESH_CONFIG, RefreshController } from "./refreshController";

const HASH_A = "1".repeat(64);
const HASH_B = "2".repeat(64);
const HASH_C = "3".repeat(64);

function makeManifest(appVersion: string, ovHash: string, cqHash: string): Record<string, unknown> {
  return {
    schemaVersion: 1,
    appVersion,
    generatedAt: "2026-12-08T04:00:00Z",
    trigger: "push",
    gitSha: "0123456789abcdef0123456789abcdef01234567",
    gitShortSha: "0123456",
    gitCommitTime: "2026-12-08T03:59:00Z",
    sections: [
      {
        id: "overview", category: "overview", title: "System Overview", status: "ok",
        updatedAt: "2026-12-08T04:00:00Z", dataPath: "data/sections/overview.json",
        contentHash: ovHash, summary: `ov-${ovHash[0]}`,
      },
      {
        id: "code_quality", category: "quality", title: "Code Quality", status: "pending",
        updatedAt: "2026-12-08T04:00:00Z", dataPath: "data/sections/code_quality.json",
        contentHash: cqHash, summary: `cq-${cqHash[0]}`,
      },
    ],
  };
}

function makeSnapshot(id: string, summary: string): Record<string, unknown> {
  return {
    schemaVersion: 1, sectionId: id, category: id === "overview" ? "overview" : "quality",
    title: id, generatedAt: "2026-12-08T04:00:00Z", status: "ok",
    freshnessMaxAgeSeconds: 129600, summary, payload: { marker: summary }, history: [],
  };
}

function setupEnv(): { env: FakeBrowserEnv; ctrl: RefreshController } {
  const env = new FakeBrowserEnv();
  env.responses = {
    [MANIFEST_PATH]: jsonOk(makeManifest("v1", HASH_A, HASH_B)),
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

    // Tab hidden: advancing 5 minutes causes zero fetches.
    env.setHidden(true);
    await env.advanceMs(300_000);
    expect(env.fetchCalls).toHaveLength(2);

    // Update only overview's hash and bring tab back to visible -> immediate poll.
    env.responses[MANIFEST_PATH] = jsonOk(makeManifest("v1", HASH_C, HASH_B));
    env.responses["data/sections/overview.json"] = jsonOk(makeSnapshot("overview", "ov-3"));
    env.setHidden(false);
    await flushMicrotasks();

    expect(ctrl.getState().sections.overview?.summary).toBe("ov-3");
    expect(env.reloadCount).toBe(0);

    // Next 60s poll with unchanged hashes fetches only manifest.json, not sections.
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

    // User interacts just before a new appVersion arrives.
    env.emitInteraction();
    env.responses[MANIFEST_PATH] = jsonOk(makeManifest("v2", HASH_A, HASH_B));
    await ctrl.refreshNow();

    expect(ctrl.getState().phase).toBe("reloading");
    expect(env.reloadCount).toBe(0);

    // Activity within idle window defers reload; 5s of quiet triggers reload.
    await env.advanceMs(3_000);
    env.emitInteraction();
    await env.advanceMs(3_000);
    expect(env.reloadCount).toBe(0);

    await env.advanceMs(2_000);
    expect(env.reloadCount).toBe(1);
    const saved = env.storageMap.get(DEFAULT_REFRESH_CONFIG.storageKey);
    expect(saved).toBeTruthy();

    // Simulated reload in a fresh controller restores hash, active section, and scroll position.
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
    env.responses[MANIFEST_PATH] = jsonOk(makeManifest("v2", HASH_A, HASH_B));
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

    env.responses[MANIFEST_PATH] = jsonOk(makeManifest("v1", HASH_A, HASH_B));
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
});
