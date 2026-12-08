import { describe, expect, it } from "vitest";
import type { FetchPort, FetchResponseLike } from "../boundaries/browser";
import { SchemaValidationError } from "./types";
import { DataClient, DataFetchError, MANIFEST_PATH, fetchManifest, fetchSection } from "./client";

const VALID_HASH = "b".repeat(64);

const SAMPLE_MANIFEST = {
  schemaVersion: 1,
  appVersion: "v1",
  generatedAt: "2026-12-08T04:00:00Z",
  trigger: "push",
  gitSha: "0123456789abcdef0123456789abcdef01234567",
  gitShortSha: "0123456",
  gitCommitTime: "2026-12-08T03:59:00Z",
  sections: [
    {
      id: "overview",
      category: "overview",
      title: "System Overview",
      status: "ok",
      updatedAt: "2026-12-08T04:00:00Z",
      dataPath: "data/sections/overview.json",
      contentHash: VALID_HASH,
      summary: "Build 0123456 (push)",
    },
  ],
};

const SAMPLE_SECTION = {
  schemaVersion: 1,
  sectionId: "overview",
  category: "overview",
  title: "System Overview",
  generatedAt: "2026-12-08T04:00:00Z",
  status: "ok",
  freshnessMaxAgeSeconds: 129600,
  summary: "Build 0123456 (push)",
  payload: { ok: true },
  history: [],
};

interface FakeCall {
  readonly url: string;
  readonly cache?: RequestCache;
}

function makeFakeFetch(responses: Record<string, FetchResponseLike | Error>): {
  readonly calls: FakeCall[];
  readonly port: FetchPort;
} {
  const calls: FakeCall[] = [];
  const port: FetchPort = async (url, init) => {
    calls.push({ url, cache: init?.cache });
    const resp = responses[url];
    if (!resp) return { ok: false, status: 404, json: async () => ({}) };
    if (resp instanceof Error) throw resp;
    return resp;
  };
  return { calls, port };
}

describe("DataClient", () => {
  it("fetches manifest and section with cache: no-store", async () => {
    const fake = makeFakeFetch({
      [MANIFEST_PATH]: { ok: true, status: 200, json: async () => SAMPLE_MANIFEST },
      "data/sections/overview.json": { ok: true, status: 200, json: async () => SAMPLE_SECTION },
    });
    const client = new DataClient(fake.port);
    const manifest = await client.fetchManifest();
    const section = await client.fetchSection("data/sections/overview.json");

    expect(manifest.appVersion).toBe("v1");
    expect(section.sectionId).toBe("overview");
    expect(fake.calls).toEqual([
      { url: "data/manifest.json", cache: "no-store" },
      { url: "data/sections/overview.json", cache: "no-store" },
    ]);
  });

  it("throws DataFetchError on HTTP error, network failure, or invalid JSON", async () => {
    const httpErr = makeFakeFetch({ [MANIFEST_PATH]: { ok: false, status: 503, json: async () => ({}) } });
    await expect(fetchManifest(httpErr.port)).rejects.toThrow(DataFetchError);

    const netErr = makeFakeFetch({ [MANIFEST_PATH]: new Error("offline") });
    await expect(fetchManifest(netErr.port)).rejects.toThrow(DataFetchError);

    const badJson = makeFakeFetch({
      [MANIFEST_PATH]: { ok: true, status: 200, json: async () => { throw new SyntaxError("bad json"); } },
    });
    await expect(fetchManifest(badJson.port)).rejects.toThrow(DataFetchError);
  });

  it("rejects schema-invalid responses and unsafe section paths", async () => {
    const badSchema = makeFakeFetch({ [MANIFEST_PATH]: { ok: true, status: 200, json: async () => ({ bad: 1 }) } });
    await expect(fetchManifest(badSchema.port)).rejects.toThrow(SchemaValidationError);

    const unused = makeFakeFetch({});
    await expect(fetchSection(unused.port, "../secret.json")).rejects.toThrow(DataFetchError);
    expect(unused.calls).toEqual([]);
  });
});
