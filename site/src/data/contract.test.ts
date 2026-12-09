import { readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import {
  parseCodeQualityPayload,
  parseCodeReviewPayload,
  parseManifest,
  parseOverviewPayload,
  parseSectionSnapshot,
} from "./validators";

const CONTRACT_DIR = process.env.STATUS_PAGE_CONTRACT_DIR;

describe("Python-to-TypeScript status_page JSON contract", () => {
  it.skipIf(!CONTRACT_DIR)("parses a live bundle emitted by `python3 -m status_page build`", () => {
    const contractDir = CONTRACT_DIR as string;
    const rawManifest = JSON.parse(readFileSync(join(contractDir, "data/manifest.json"), "utf8"));
    const manifest = parseManifest(rawManifest);
    expect(manifest.sections.length).toBeGreaterThanOrEqual(1);

    for (const entry of manifest.sections) {
      const rawSnap = JSON.parse(readFileSync(join(contractDir, entry.dataPath), "utf8"));
      const snap = parseSectionSnapshot(rawSnap);
      expect(snap.sectionId).toBe(entry.id);
      if (entry.id === "overview") {
        const overview = parseOverviewPayload(snap.payload);
        expect(overview.sections.length).toBe(manifest.sections.length);
      }
      if (entry.id === "code_quality") {
        const cq = parseCodeQualityPayload(snap.payload);
        expect(cq.repository).toBe("wlindley/forecast");
        expect(cq.moduleDag.packages.length).toBeGreaterThanOrEqual(1);
        expect(cq.toolVersions.versionTag.length).toBeGreaterThan(0);
        expect(cq.mutation?.available).toBe(true);
        expect(cq.mutation?.modules.length).toBeGreaterThanOrEqual(1);
      }
      if (entry.id === "code_review" && snap.status !== "pending") {
        const cr = parseCodeReviewPayload(snap.payload);
        expect(cr.repository).toBe("wlindley/forecast");
        expect(cr.dimensions).toHaveLength(4);
        expect(cr.versionTag.length).toBeGreaterThan(0);
      }
    }
  });
});
