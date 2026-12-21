import { describe, expect, it } from "vitest";
import { jsonOk, makeFakeFetch } from "../testing/fakes";
import { makeManifest, makeSectionSnapshot } from "../testing/fixtures";
import { SchemaValidationError } from "./types";
import { DataClient, DataFetchError, MANIFEST_PATH, fetchManifest, fetchSection, fetchTrace } from "./client";

const SAMPLE_MANIFEST = makeManifest({ appVersion: "v1" });
const SAMPLE_SECTION = makeSectionSnapshot();

describe("DataClient", () => {
  it("fetches manifest and section with cache: no-store", async () => {
    const fake = makeFakeFetch({
      [MANIFEST_PATH]: jsonOk(SAMPLE_MANIFEST),
      "data/sections/overview.json": jsonOk(SAMPLE_SECTION),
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
    const badSchema = makeFakeFetch({ [MANIFEST_PATH]: jsonOk({ bad: 1 }) });
    await expect(fetchManifest(badSchema.port)).rejects.toThrow(SchemaValidationError);

    const unused = makeFakeFetch({});
    await expect(fetchSection(unused.port, "../secret.json")).rejects.toThrow(DataFetchError);
    await expect(fetchTrace(unused.port, "data/traces/../escape.json")).rejects.toThrow(DataFetchError);
    expect(unused.calls).toEqual([]);
  });

  it("fetches valid trace shards and rejects non-object JSON", async () => {
    const tp = "data/traces/active_model_1h--hp-12345678.json";
    const fake = makeFakeFetch({ [tp]: jsonOk({ seriesId: "heatpump/fleet_total" }) });
    const client = new DataClient(fake.port);
    expect(await client.fetchTrace(tp)).toEqual({ seriesId: "heatpump/fleet_total" });

    const arrFake = makeFakeFetch({ [tp]: jsonOk([1, 2, 3]) });
    await expect(fetchTrace(arrFake.port, tp)).rejects.toThrow(DataFetchError);
  });
});
