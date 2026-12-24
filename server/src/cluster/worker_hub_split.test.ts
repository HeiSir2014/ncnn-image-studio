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
