import { describe, expect, test } from "bun:test";
import { WorkerHub } from "./worker_hub";
import type { GenerateOptions } from "../types";

interface MockSession {
  workerId: string;
  sessionId: string;
  state: "online" | "reconnecting";
  draining: boolean;
  presets: Array<{ id: string; label: string; family: string; isTurboModel: boolean; defaultSteps: number }>;
  availableLoras: string[];
  workerRoles: Array<"encode" | "denoise" | "full">;
  lanGroup: string;
  lanUrl: string;
  modelsLoaded: boolean;
  activeModelId?: string;
  cachedConditionKeys: Set<string>;
  pendingJobs: Map<string, unknown>;
  pendingEncodes: Map<string, unknown>;
  pendingVideos: Map<string, unknown>;
  pendingCutouts: Map<string, unknown>;
  pendingTts: Map<string, unknown>;
  queuedJobs: number;
  ewmaJobMs: number | null;
  ewmaDenoiseMs: number | null;
  ewmaEncodeMs: number | null;
  ewmaByModel: Map<string, number>;
  rttMs: number | null;
  controlnetAvailable: boolean;
  cutoutAvailable: boolean;
  upscaleAvailable: boolean;
  ttsAvailable: boolean;
  connectedAt: number;
  lastSeenAt: number;
  completedJobs: number;
  failedJobs: number;
  totalImages: number;
  totalJobMs: number;
  resumeCount: number;
  outbox: Map<number, unknown>;
}

function makeSession(overrides: Partial<MockSession> & { workerId: string }): MockSession {
  return {
    sessionId: `sess-${overrides.workerId}`,
    state: "online",
    draining: false,
    presets: [
      { id: "qwen-image-2.1-turbo", label: "Qwen Turbo", family: "qwen-image-2.1", isTurboModel: true, defaultSteps: 8 },
      { id: "flux3-klein", label: "FLUX.3 Klein", family: "flux3", isTurboModel: false, defaultSteps: 16 },
      { id: "z-image-turbo", label: "Z-Image", family: "zimage", isTurboModel: true, defaultSteps: 8 },
    ],
    availableLoras: [],
    workerRoles: ["full"],
    lanGroup: "home-lan",
    lanUrl: "",
    modelsLoaded: true,
    activeModelId: "flux3-klein",
    cachedConditionKeys: new Set<string>(),
    pendingJobs: new Map(),
    pendingEncodes: new Map(),
    pendingVideos: new Map(),
    pendingCutouts: new Map(),
    pendingTts: new Map(),
    queuedJobs: 0,
    ewmaJobMs: 40_000,
    ewmaDenoiseMs: 32_000,
    ewmaEncodeMs: 1_500,
    ewmaByModel: new Map<string, number>(),
    rttMs: 20,
    controlnetAvailable: false,
    cutoutAvailable: false,
    upscaleAvailable: false,
    ttsAvailable: false,
    connectedAt: Date.now() - 10_000,
    lastSeenAt: Date.now(),
    completedJobs: 0,
    failedJobs: 0,
    totalImages: 0,
    totalJobMs: 0,
    resumeCount: 0,
    outbox: new Map(),
    ...overrides,
  };
}

// Access private scheduling methods strictly for deterministic unit testing
type HubInternals = {
  sessions: Map<string, MockSession>;
  computeConditionKey: (modelId: string, options: GenerateOptions) => string;
  selectExecutionPlan: (
    modelId: string,
    options: GenerateOptions,
    conditionKey: string
  ) =>
    | { mode: "full"; worker: MockSession; etaMs: number }
    | { mode: "split_cached"; denoiser: MockSession; encoder?: MockSession; etaMs: number }
    | { mode: "split"; encoder: MockSession; denoiser: MockSession; sameLan: boolean; etaMs: number }
    | null;
};

function createTestHub(sessions: MockSession[]): HubInternals {
  const hub = new WorkerHub({});
  const internals = hub as unknown as HubInternals;
  for (const s of sessions) {
    internals.sessions.set(s.workerId, s);
  }
  return internals;
}

describe("WorkerHub split scheduling for FLUX.3", () => {
  const opts: GenerateOptions = {
    prompt: "natural light portrait of a young Chinese woman",
    width: 896,
    height: 1184,
    steps: 16,
  };

  test("selects split:encoder->denoiser(lan) for flux3-klein when same-LAN encoder and denoiser are online", () => {
    const encoder = makeSession({
      workerId: "mac-mini-m4",
      workerRoles: ["encode"],
      lanUrl: "http://127.0.0.1:9900",
    });
    const denoiser = makeSession({
      workerId: "YANTAO",
      workerRoles: ["denoise", "full"],
    });
    const hub = createTestHub([encoder, denoiser]);
    const key = hub.computeConditionKey("flux3-klein", opts);
    const plan = hub.selectExecutionPlan("flux3-klein", opts, key);

    expect(plan).not.toBeNull();
    expect(plan?.mode).toBe("split");
    if (plan?.mode === "split") {
      expect(plan.encoder.workerId).toBe("mac-mini-m4");
      expect(plan.denoiser.workerId).toBe("YANTAO");
      expect(plan.sameLan).toBe(true);
    }
  });

  test("selects split_cached fast path when denoiser already caches the flux3 conditionKey", () => {
    const encoder = makeSession({
      workerId: "mac-mini-m4",
      workerRoles: ["encode"],
      lanUrl: "http://127.0.0.1:9900",
    });
    const denoiser = makeSession({
      workerId: "YANTAO",
      workerRoles: ["denoise", "full"],
    });
    const hub = createTestHub([encoder, denoiser]);
    const key = hub.computeConditionKey("flux3-klein", opts);
    denoiser.cachedConditionKeys.add(key);

    const plan = hub.selectExecutionPlan("flux3-klein", opts, key);
    expect(plan).not.toBeNull();
    expect(plan?.mode).toBe("split_cached");
    if (plan?.mode === "split_cached") {
      expect(plan.denoiser.workerId).toBe("YANTAO");
      expect(plan.encoder?.workerId).toBe("mac-mini-m4");
    }
  });

  test("falls back to full worker for flux3-klein when encoder is offline", () => {
    const denoiser = makeSession({
      workerId: "YANTAO",
      workerRoles: ["denoise", "full"],
    });
    const hub = createTestHub([denoiser]);
    const key = hub.computeConditionKey("flux3-klein", opts);
    const plan = hub.selectExecutionPlan("flux3-klein", opts, key);

    expect(plan).not.toBeNull();
    expect(plan?.mode).toBe("full");
    if (plan?.mode === "full") {
      expect(plan.worker.workerId).toBe("YANTAO");
    }
  });

  test("keeps zimage on full mode (no unsupported split)", () => {
    const encoder = makeSession({
      workerId: "mac-mini-m4",
      workerRoles: ["encode"],
      lanUrl: "http://127.0.0.1:9900",
    });
    const denoiser = makeSession({
      workerId: "YANTAO",
      workerRoles: ["denoise", "full"],
    });
    const hub = createTestHub([encoder, denoiser]);
    const key = hub.computeConditionKey("z-image-turbo", opts);
    const plan = hub.selectExecutionPlan("z-image-turbo", opts, key);

    expect(plan).not.toBeNull();
    expect(plan?.mode).toBe("full");
  });
});

describe("WorkerHub dual-role encode+full failover & LoRA routing", () => {
  const loraOpts: GenerateOptions = {
    prompt: "high fidelity portrait restoration",
    width: 1248,
    height: 1664,
    steps: 8,
    loraPath: "qwen-image-2.1-restore.safetensors",
    loraScale: 0.8,
  };

  test("prefers split enc->gpu when both dual-role encode+full and denoise+full are online on same LAN with LoRA", () => {
    const enc = makeSession({
      workerId: "enc-node-01",
      workerRoles: ["encode", "full"],
      lanUrl: "http://127.0.0.1:18795",
      ewmaJobMs: 180_000,
      availableLoras: ["qwen-image-2.1-restore.safetensors"],
    });
    const gpu = makeSession({
      workerId: "gpu-node-01",
      workerRoles: ["denoise", "full"],
      ewmaJobMs: 65_000,
      availableLoras: ["qwen-image-2.1-restore.safetensors"],
    });
    const hub = createTestHub([enc, gpu]);
    const key = hub.computeConditionKey("qwen-image-2.1-turbo", loraOpts);
    const plan = hub.selectExecutionPlan("qwen-image-2.1-turbo", loraOpts, key);

    expect(plan).not.toBeNull();
    expect(plan?.mode).toBe("split");
    if (plan?.mode === "split") {
      expect(plan.encoder.workerId).toBe("enc-node-01");
      expect(plan.denoiser.workerId).toBe("gpu-node-01");
    }
  });

  test("automatically fails over to full on encode+full worker when discrete GPU denoiser is reconnecting/offline", () => {
    const enc = makeSession({
      workerId: "enc-node-01",
      workerRoles: ["encode", "full"],
      lanUrl: "http://127.0.0.1:18795",
      ewmaJobMs: 180_000,
      availableLoras: ["qwen-image-2.1-restore.safetensors"],
    });
    const gpu = makeSession({
      workerId: "gpu-node-01",
      state: "reconnecting",
      workerRoles: ["denoise", "full"],
      availableLoras: ["qwen-image-2.1-restore.safetensors"],
    });
    const hub = createTestHub([enc, gpu]);
    const key = hub.computeConditionKey("qwen-image-2.1-turbo", loraOpts);
    const plan = hub.selectExecutionPlan("qwen-image-2.1-turbo", loraOpts, key);

    expect(plan).not.toBeNull();
    expect(plan?.mode).toBe("full");
    if (plan?.mode === "full") {
      expect(plan.worker.workerId).toBe("enc-node-01");
    }
  });

  test("routes to full on encode+full worker when denoiser lacks the requested LoRA", () => {
    const enc = makeSession({
      workerId: "enc-node-01",
      workerRoles: ["encode", "full"],
      lanUrl: "http://127.0.0.1:18795",
      availableLoras: ["qwen-image-2.1-restore.safetensors"],
    });
    const gpu = makeSession({
      workerId: "gpu-node-01",
      workerRoles: ["denoise", "full"],
      availableLoras: [],
    });
    const hub = createTestHub([enc, gpu]);
    const key = hub.computeConditionKey("qwen-image-2.1-turbo", loraOpts);
    const plan = hub.selectExecutionPlan("qwen-image-2.1-turbo", loraOpts, key);

    expect(plan).not.toBeNull();
    expect(plan?.mode).toBe("full");
    if (plan?.mode === "full") {
      expect(plan.worker.workerId).toBe("enc-node-01");
    }
  });

  test("does not report phantom model availability for encode-only worker when no denoiser is online", () => {
    const hub = new WorkerHub({});
    const internals = hub as unknown as HubInternals;
    internals.sessions.set(
      "enc-node-01",
      makeSession({
        workerId: "enc-node-01",
        workerRoles: ["encode"],
        availableLoras: ["qwen-image-2.1-restore.safetensors"],
      })
    );
    const status = hub.getClusterStatus();
    expect(status.modelAvailability["qwen-image-2.1-turbo"] ?? 0).toBe(0);
    expect(status.availableLoras).toEqual([]);
  });
});
