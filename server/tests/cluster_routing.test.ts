import { describe, expect, test } from "bun:test";
import { encodeEnvelope } from "../src/cluster/protocol";
import { capabilitiesForFamily, WorkerHub, type WorkerSocketData } from "../src/cluster/worker_hub";
import type { ServerWebSocket } from "bun";

function createMockWs() {
  const sent: Uint8Array[] = [];
  const ws = {
    data: { authenticated: true } as WorkerSocketData,
    sendBinary(buf: Uint8Array | ArrayBuffer) {
      sent.push(new Uint8Array(buf));
      return buf.byteLength;
    },
    close() {},
  } as unknown as ServerWebSocket<WorkerSocketData>;
  return { ws, sent };
}

function registerWorker(
  hub: WorkerHub,
  opts: {
    workerId: string;
    gpuName: string;
    presets: Array<{ id: string; label: string; family: string; isTurboModel: boolean; defaultSteps: number }>;
    activeModelId?: string;
    modelsLoaded?: boolean;
    workerRoles?: Array<"full" | "encode" | "denoise">;
  }
) {
  const { ws, sent } = createMockWs();
  hub.handleMessage(
    ws,
    encodeEnvelope({
      type: "worker.hello",
      workerId: opts.workerId,
      sessionId: `sess-${opts.workerId}`,
      lastServerSeq: 0,
      presets: opts.presets,
      capabilities: capabilitiesForFamily(opts.presets[0]?.family ?? "qwen-image-2.1"),
      gpuName: opts.gpuName,
      vramTotalMb: 16384,
      vramUsedMb: 2048,
      modelsLoaded: Boolean(opts.modelsLoaded),
      queuedJobs: 0,
      activeModelId: opts.activeModelId,
      workerRoles: opts.workerRoles ?? ["full"],
    })
  );
  return { ws, sent };
}

const QWEN_PRESETS = [
  { id: "qwen-image-2.1-4step", label: "Qwen 4-Step", family: "qwen-image-2.1", isTurboModel: false, defaultSteps: 4 },
  { id: "qwen-image-2.1-turbo", label: "Qwen Turbo", family: "qwen-image-2.1", isTurboModel: true, defaultSteps: 8 },
];

const ALL_PRESETS = [
  ...QWEN_PRESETS,
  { id: "z-image-turbo", label: "Z-Image-Turbo", family: "zimage", isTurboModel: true, defaultSteps: 9 },
  { id: "minimax-h3-image", label: "MiniMax H3-Image", family: "h3image", isTurboModel: true, defaultSteps: 6 },
];

describe("WorkerHub heterogeneous multi-model routing", () => {
  test("routes exclusive models (z-image-turbo, minimax-h3-image) strictly to workers that have them", () => {
    const assigned: Array<{ jobId: string; workerId: string }> = [];
    const hub = new WorkerHub({
      initialNodeSpeeds: { macmini: 80_000, YANTAO: 20_000, "main-4070tis": 15_000 },
      onJobAssigned: (jobId, workerId) => assigned.push({ jobId, workerId }),
    });
    try {
      registerWorker(hub, { workerId: "macmini", gpuName: "Apple M4", presets: QWEN_PRESETS, activeModelId: "qwen-image-2.1-4step", modelsLoaded: true });
      registerWorker(hub, { workerId: "YANTAO", gpuName: "NVIDIA RTX 4070", presets: QWEN_PRESETS, activeModelId: "qwen-image-2.1-4step", modelsLoaded: true });
      registerWorker(hub, { workerId: "main-4070tis", gpuName: "NVIDIA RTX 4070 Ti SUPER", presets: ALL_PRESETS, activeModelId: "minimax-h3-image", modelsLoaded: true });

      const status = hub.getClusterStatus();
      expect(status.modelAvailability["qwen-image-2.1-4step"]).toBe(3);
      expect(status.modelAvailability["z-image-turbo"]).toBe(1);
      expect(status.modelAvailability["minimax-h3-image"]).toBe(1);

      // Dispatch z-image-turbo -> MUST go to main-4070tis
      const zDriver = hub.createRemoteDriver({
        id: "z-image-turbo",
        label: "Z-Image-Turbo",
        family: "zimage",
        modelDir: "",
        isTurboModel: true,
        defaultSteps: 9,
      });
      expect(zDriver.capabilities.maxRefImages).toBe(0);
      expect(zDriver.capabilities.supportsNegativePrompt).toBe(false);
      void zDriver.generate({ prompt: "a cat", width: 512, height: 512, modelId: "z-image-turbo" }).catch(() => {});
      expect(assigned.at(-1)?.workerId).toBe("main-4070tis");

      // Dispatch minimax-h3-image -> MUST go to main-4070tis
      const h3Driver = hub.createRemoteDriver({
        id: "minimax-h3-image",
        label: "MiniMax H3-Image",
        family: "h3image",
        modelDir: "",
        isTurboModel: true,
        defaultSteps: 6,
      });
      expect(h3Driver.capabilities.family).toBe("h3image");
      expect(h3Driver.capabilities.refTagFormat).toBe("<Picture {n}>");
      void h3Driver.generate({ prompt: "a dog", width: 512, height: 512, modelId: "minimax-h3-image" }).catch(() => {});
      expect(assigned.at(-1)?.workerId).toBe("main-4070tis");
    } finally {
      hub.stop();
    }
  });

  test("prefers Qwen-only node (YANTAO) over main-4070tis when main-4070tis is hot on H3-Image", () => {
    const assigned: Array<{ jobId: string; workerId: string }> = [];
    const hub = new WorkerHub({
      initialNodeSpeeds: { macmini: 80_000, YANTAO: 22_000, "main-4070tis": 15_000 },
      onJobAssigned: (jobId, workerId) => assigned.push({ jobId, workerId }),
    });
    try {
      registerWorker(hub, { workerId: "macmini", gpuName: "Apple M4", presets: QWEN_PRESETS, activeModelId: "qwen-image-2.1-4step", modelsLoaded: true });
      registerWorker(hub, { workerId: "YANTAO", gpuName: "NVIDIA RTX 4070", presets: QWEN_PRESETS, activeModelId: "qwen-image-2.1-4step", modelsLoaded: true });
      registerWorker(hub, { workerId: "main-4070tis", gpuName: "NVIDIA RTX 4070 Ti SUPER", presets: ALL_PRESETS, activeModelId: "minimax-h3-image", modelsLoaded: true });

      const qwenDriver = hub.createRemoteDriver({
        id: "qwen-image-2.1-4step",
        label: "Qwen 4-Step",
        family: "qwen-image-2.1",
        modelDir: "",
        isTurboModel: false,
        defaultSteps: 4,
      });
      void qwenDriver.generate({ prompt: "sunset", width: 1024, height: 1024, modelId: "qwen-image-2.1-4step" }).catch(() => {});
      expect(assigned.at(-1)?.workerId).toBe("YANTAO");
    } finally {
      hub.stop();
    }
  });

  test("draining the exclusive worker hides exclusive models from listPresets", () => {
    const hub = new WorkerHub({});
    try {
      registerWorker(hub, { workerId: "YANTAO", gpuName: "NVIDIA RTX 4070", presets: QWEN_PRESETS });
      registerWorker(hub, { workerId: "main-4070tis", gpuName: "NVIDIA RTX 4070 Ti SUPER", presets: ALL_PRESETS });

      expect(hub.listPresets([]).map((p) => p.id)).toContain("minimax-h3-image");
      hub.setWorkerDraining("main-4070tis", true);
      const activeIds = hub.listPresets([]).map((p) => p.id);
      expect(activeIds).toContain("qwen-image-2.1-4step");
      expect(activeIds).not.toContain("minimax-h3-image");
      expect(activeIds).not.toContain("z-image-turbo");
    } finally {
      hub.stop();
    }
  });

  test("video dispatch strictly targets workers advertising minimax-h3-video", async () => {
    const hub = new WorkerHub({});
    try {
      registerWorker(hub, { workerId: "macmini", gpuName: "Apple M4", presets: QWEN_PRESETS });
      registerWorker(hub, { workerId: "YANTAO", gpuName: "NVIDIA RTX 4070", presets: QWEN_PRESETS });
      expect(hub.getClusterStatus().videoAvailable).toBe(false);
      await expect(
        hub.dispatchVideoJob({ mode: "t2va", prompt: "test", width: 384, height: 256, frames: 56 })
      ).rejects.toThrow("No online GPU worker available for video model");

      const main = registerWorker(hub, {
        workerId: "main-4070tis",
        gpuName: "NVIDIA RTX 4070 Ti SUPER",
        presets: [
          ...ALL_PRESETS,
          { id: "minimax-h3-video", label: "MiniMax H3-Video", family: "h3video", isTurboModel: true, defaultSteps: 8 },
        ],
      });
      expect(hub.getClusterStatus().videoAvailable).toBe(true);
      const p = hub.dispatchVideoJob({ mode: "t2va", prompt: "test", width: 384, height: 256, frames: 56 });
      // Verify frame was sent to main-4070tis (hello welcome + video.dispatch = >=2 frames)
      expect(main.sent.length).toBeGreaterThanOrEqual(2);
      hub.stop();
      await expect(p).rejects.toThrow();
    } finally {
      hub.stop();
    }
  });
});
