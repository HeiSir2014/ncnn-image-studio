import { afterAll, describe, expect, it } from "bun:test";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import type { ServerConfig } from "../config";
import type { FaceDetectResult } from "../types";
import {
  handleDeleteFace,
  handleDetectFaces,
  handleGetFace,
  handleListFaces,
  handleRegisterFace,
  handleSearchFaces,
  handleUpdateFace,
  handleVerifyFace,
  type FaceRunner,
} from "./faces";

const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), "qi-faces-test-"));
const staticDir = path.join(tmpRoot, "outputs");
fs.mkdirSync(staticDir, { recursive: true });

afterAll(() => {
  fs.rmSync(tmpRoot, { recursive: true, force: true });
});

function makeConfig(): ServerConfig {
  return {
    staticDir,
    dataDir: tmpRoot,
    allowLocalRefFiles: false,
    localRefRoot: tmpRoot,
    allowRemoteRefUrls: false,
    publicBaseUrl: "http://127.0.0.1:8080",
    corsOrigin: "*",
  } as unknown as ServerConfig;
}

function unitVec(first: number, second: number): number[] {
  const v = new Array<number>(512).fill(0);
  v[0] = first;
  v[1] = second;
  const n = Math.hypot(first, second);
  v[0] /= n;
  v[1] /= n;
  return v;
}

const PNG_1X1_A = Buffer.from("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==", "base64");
const PNG_1X1_B = Buffer.from("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==", "base64");

describe("Dual-Core Face Bank routes (/v1/faces/*)", () => {
  const cfg = makeConfig();

  const mockRunner: FaceRunner = async ({ imageBuffer }) => {
    const isStranger = imageBuffer.equals(PNG_1X1_B);
    const res: FaceDetectResult = {
      packId: "face-dual-lvfaceb-glintr100-ncnn",
      width: 1440,
      height: 1920,
      hasVit: true,
      hasCnn: true,
      faces: [
        {
          bbox: [500, 200, 720, 440],
          detScore: 0.96,
          faceHeightRatio: 0.125,
          landmarks: [560, 280, 660, 280, 610, 340, 570, 390, 650, 390],
          vitEmbedding: isStranger ? unitVec(0, 1) : unitVec(0.95, 0.31),
          vitRawNorm: 19.5,
          cnnEmbedding: isStranger ? unitVec(0, 1) : unitVec(0.98, 0.19),
          cnnRawNorm: 24.8,
        },
      ],
      timings: { loadMs: 0, decodeMs: 2, detectMs: 20, vitMs: 40, cnnMs: 35, totalMs: 97 },
    };
    return res;
  };

  it("registers a face identity, verifies matching vs stranger photos, searches, and deletes", async () => {
    const dataUrlA = `data:image/png;base64,${PNG_1X1_A.toString("base64")}`;
    const dataUrlB = `data:image/png;base64,${PNG_1X1_B.toString("base64")}`;

    const regReq = new Request("http://localhost/v1/faces", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ id: "brand_model_a", name: "Model A", images: [dataUrlA] }),
    });
    const regResp = await handleRegisterFace(regReq, mockRunner, cfg);
    expect(regResp.status).toBe(201);
    const regJson = (await regResp.json()) as { id: string; anchor_count: number; has_vit: boolean; has_cnn: boolean };
    expect(regJson.id).toBe("brand_model_a");
    expect(regJson.anchor_count).toBe(1);
    expect(regJson.has_vit).toBe(true);
    expect(regJson.has_cnn).toBe(true);

    const listResp = handleListFaces(new Request("http://localhost/v1/faces?prefix=brand_"), cfg, true);
    const listJson = (await listResp.json()) as { data: Array<{ id: string }> };
    expect(listJson.data.map((d) => d.id)).toEqual(["brand_model_a"]);

    const getResp = handleGetFace("brand_model_a", cfg);
    expect(getResp.status).toBe(200);

    const detResp = await handleDetectFaces(
      new Request("http://localhost/v1/faces/detect", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ image: dataUrlA }),
      }),
      mockRunner,
      cfg
    );
    const detJson = (await detResp.json()) as { face_count: number; faces: Array<{ face_height_ratio: number }> };
    expect(detJson.face_count).toBe(1);
    expect(detJson.faces[0].face_height_ratio).toBeCloseTo(0.125, 3);

    const passResp = await handleVerifyFace(
      new Request("http://localhost/v1/faces/verify", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ face_id: "brand_model_a", image: dataUrlA }),
      }),
      mockRunner,
      cfg
    );
    const passJson = (await passResp.json()) as { passed: boolean; best_match: { fused: number } };
    expect(passJson.passed).toBe(true);
    expect(passJson.best_match.fused).toBeGreaterThan(0.99);

    const failResp = await handleVerifyFace(
      new Request("http://localhost/v1/faces/verify", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ face_id: "brand_model_a", image: dataUrlB }),
      }),
      mockRunner,
      cfg
    );
    const failJson = (await failResp.json()) as { passed: boolean; fail_reasons: string[] };
    expect(failJson.passed).toBe(false);
    expect(failJson.fail_reasons.some((r) => r.includes("fused_below_threshold"))).toBe(true);

    const searchResp = await handleSearchFaces(
      new Request("http://localhost/v1/faces/search", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ image: dataUrlA, prefix: "brand_" }),
      }),
      mockRunner,
      cfg
    );
    const searchJson = (await searchResp.json()) as { matches: Array<{ id: string; fused: number }> };
    expect(searchJson.matches[0]?.id).toBe("brand_model_a");

    const delResp = await handleDeleteFace("brand_model_a", cfg);
    expect(delResp.status).toBe(200);
    expect(handleGetFace("brand_model_a", cfg).status).toBe(404);
  });

  it("rejects non-finite (NaN) or out-of-range numeric thresholds with HTTP 400 to prevent gate bypass", async () => {
    const dataUrlA = `data:image/png;base64,${PNG_1X1_A.toString("base64")}`;
    await handleRegisterFace(
      new Request("http://localhost/v1/faces", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ id: "guard_test_face", name: "Guard Test", images: [dataUrlA], overwrite: true }),
      }),
      mockRunner,
      cfg
    );

    const nanResp = await handleVerifyFace(
      new Request("http://localhost/v1/faces/verify", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ face_id: "guard_test_face", image: dataUrlA, threshold: "not-a-number" }),
      }),
      mockRunner,
      cfg
    );
    expect(nanResp.status).toBe(400);

    const invertedRatioResp = await handleVerifyFace(
      new Request("http://localhost/v1/faces/verify", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          face_id: "guard_test_face",
          image: dataUrlA,
          min_face_ratio: 0.4,
          max_face_ratio: 0.1,
        }),
      }),
      mockRunner,
      cfg
    );
    expect(invertedRatioResp.status).toBe(400);

    const badTopKResp = await handleSearchFaces(
      new Request("http://localhost/v1/faces/search", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ image: dataUrlA, top_k: "NaN" }),
      }),
      mockRunner,
      cfg
    );
    expect(badTopKResp.status).toBe(400);
  });

  it("supports PATCH /v1/faces/:id to update metadata, add anchors, and recompute centroids", async () => {
    const dataUrlA = `data:image/png;base64,${PNG_1X1_A.toString("base64")}`;
    await handleRegisterFace(
      new Request("http://localhost/v1/faces", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ id: "patch_test_face", name: "Initial Name", images: [dataUrlA], overwrite: true }),
      }),
      mockRunner,
      cfg
    );

    const patchResp = await handleUpdateFace(
      "patch_test_face",
      new Request("http://localhost/v1/faces/patch_test_face", {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          name: "Model A Editorial",
          description: "Added second anchor",
          add_images: [dataUrlA],
        }),
      }),
      mockRunner,
      cfg
    );
    expect(patchResp.status).toBe(200);
    const patched = (await patchResp.json()) as {
      name: string;
      anchor_count: number;
      vit_anchor_consistency: number | null;
      cnn_anchor_consistency: number | null;
    };
    expect(patched.name).toBe("Model A Editorial");
    expect(patched.anchor_count).toBe(2);
    expect(patched.vit_anchor_consistency).toBeGreaterThan(0.99);
    expect(patched.cnn_anchor_consistency).toBeGreaterThan(0.99);
  });

  it("serializes concurrent POST /v1/faces registrations without losing faces.json entries", async () => {
    const dataUrlA = `data:image/png;base64,${PNG_1X1_A.toString("base64")}`;
    const slowRunner: FaceRunner = async (opts) => {
      await new Promise((r) => setTimeout(r, 15));
      return mockRunner(opts);
    };
    const [r1, r2] = await Promise.all([
      handleRegisterFace(
        new Request("http://localhost/v1/faces", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ id: "concurrent_a", name: "Model A", images: [dataUrlA], overwrite: true }),
        }),
        slowRunner,
        cfg
      ),
      handleRegisterFace(
        new Request("http://localhost/v1/faces", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ id: "concurrent_b", name: "Model B", images: [dataUrlA], overwrite: true }),
        }),
        slowRunner,
        cfg
      ),
    ]);
    expect(r1.status).toBe(201);
    expect(r2.status).toBe(201);
    expect(handleGetFace("concurrent_a", cfg).status).toBe(200);
    expect(handleGetFace("concurrent_b", cfg).status).toBe(200);
  });

  it("supports match_mode ('best' | 'centroid' | 'max_anchor') with paired per-anchor anti-spoof protection", async () => {
    const imgAnchor0 = Buffer.concat([PNG_1X1_A, Buffer.from("anchor-0-updo")]);
    const imgAnchor1 = Buffer.concat([PNG_1X1_A, Buffer.from("anchor-1-wavy")]);
    const imgProbeWavy = Buffer.concat([PNG_1X1_A, Buffer.from("probe-wavy-match")]);
    const imgProbeSpoof = Buffer.concat([PNG_1X1_A, Buffer.from("probe-cross-anchor-spoof")]);

    const embMap = new Map<string, { vit: number[]; cnn: number[] }>([
      // Two distinct hairstyle anchors of the same person (~60 deg apart in synthetic 2D space -> centroid ~0.866)
      [imgAnchor0.toString("base64"), { vit: unitVec(1, 0), cnn: unitVec(1, 0) }],
      [imgAnchor1.toString("base64"), { vit: unitVec(0.5, 0.866), cnn: unitVec(0.5, 0.866) }],
      // Probe matches anchor #1 very closely (~0.99), but centroid only ~0.86
      [imgProbeWavy.toString("base64"), { vit: unitVec(0.45, 0.893), cnn: unitVec(0.45, 0.893) }],
      // Anti-spoof probe: ViT aligns with anchor #0 (1.0), CNN aligns with anchor #1 (1.0), but neither anchor passes both!
      [imgProbeSpoof.toString("base64"), { vit: unitVec(1, 0), cnn: unitVec(0.5, 0.866) }],
    ]);

    const multiRunner: FaceRunner = async ({ imageBuffer }) => {
      const pair = embMap.get(imageBuffer.toString("base64")) ?? { vit: unitVec(0, 1), cnn: unitVec(0, 1) };
      return {
        packId: "face-dual-lvfaceb-glintr100-ncnn",
        width: 1440,
        height: 1920,
        hasVit: true,
        hasCnn: true,
        faces: [
          {
            bbox: [400, 180, 660, 460],
            detScore: 0.95,
            faceHeightRatio: 0.145,
            landmarks: [460, 280, 580, 280, 520, 340, 470, 390, 570, 390],
            vitEmbedding: pair.vit,
            vitRawNorm: 18.0,
            cnnEmbedding: pair.cnn,
            cnnRawNorm: 22.0,
          },
        ],
        timings: { loadMs: 0, decodeMs: 1, detectMs: 10, vitMs: 20, cnnMs: 20, totalMs: 51 },
      };
    };

    const toDataUrl = (b: Buffer) => `data:image/png;base64,${b.toString("base64")}`;

    const reg = await handleRegisterFace(
      new Request("http://localhost/v1/faces", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          id: "multi_style_model",
          name: "Multi Style",
          images: [toDataUrl(imgAnchor0), toDataUrl(imgAnchor1)],
          overwrite: true,
        }),
      }),
      multiRunner,
      cfg
    );
    expect(reg.status).toBe(201);

    // At threshold=0.92, centroid (~0.85) fails, while paired anchor #1 (~0.998) passes under match_mode='best' and 'max_anchor'.
    const bestResp = await handleVerifyFace(
      new Request("http://localhost/v1/faces/verify", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          face_id: "multi_style_model",
          image: toDataUrl(imgProbeWavy),
          threshold: 0.92,
          vit_floor: 0.88,
          cnn_floor: 0.88,
          match_mode: "best",
        }),
      }),
      multiRunner,
      cfg
    );
    const bestJson = (await bestResp.json()) as {
      passed: boolean;
      matched_via: string;
      best_match: { best_anchor_index: number; best_anchor_fused: number; fused_centroid: number; fused: number };
    };
    expect(bestJson.passed).toBe(true);
    expect(bestJson.matched_via).toBe("anchor");
    expect(bestJson.best_match.best_anchor_index).toBe(1);
    expect(bestJson.best_match.best_anchor_fused).toBeGreaterThan(0.99);
    expect(bestJson.best_match.fused_centroid).toBeLessThan(0.92);
    expect(bestJson.best_match.fused).toBe(bestJson.best_match.best_anchor_fused);

    const centroidResp = await handleVerifyFace(
      new Request("http://localhost/v1/faces/verify", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          face_id: "multi_style_model",
          image: toDataUrl(imgProbeWavy),
          threshold: 0.92,
          vit_floor: 0.88,
          cnn_floor: 0.88,
          match_mode: "centroid",
        }),
      }),
      multiRunner,
      cfg
    );
    const centroidJson = (await centroidResp.json()) as { passed: boolean; matched_via: string };
    expect(centroidJson.passed).toBe(false);
    expect(centroidJson.matched_via).toBe("none");

    // Cross-anchor spoof must FAIL: anchor 0 has ViT=1.0 but CNN=0.5; anchor 1 has ViT=0.5 but CNN=1.0.
    const spoofResp = await handleVerifyFace(
      new Request("http://localhost/v1/faces/verify", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          face_id: "multi_style_model",
          image: toDataUrl(imgProbeSpoof),
          threshold: 0.72,
          vit_floor: 0.60,
          cnn_floor: 0.76,
          match_mode: "max_anchor",
        }),
      }),
      multiRunner,
      cfg
    );
    const spoofJson = (await spoofResp.json()) as { passed: boolean; fail_reasons: string[] };
    expect(spoofJson.passed).toBe(false);
    expect(spoofJson.fail_reasons.some((r) => r.includes("below_floor"))).toBe(true);

    // Invalid match_mode rejected with 400.
    const badModeResp = await handleVerifyFace(
      new Request("http://localhost/v1/faces/verify", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          face_id: "multi_style_model",
          image: toDataUrl(imgProbeWavy),
          match_mode: "invalid_mode",
        }),
      }),
      multiRunner,
      cfg
    );
    expect(badModeResp.status).toBe(400);
  });
});
