import { describe, expect, test } from "bun:test";
import { evaluateResourceAdmission, reconcileSelfVramAccounting, WorkerResourceRejectedError } from "./resource_guard";
import {
  shouldBypassSelfBusyVramAdmission,
  shouldBypassUpscaleVramAdmission,
  WorkerHub,
} from "./worker_hub";
import type { GenerateOptions } from "../types";

describe("evaluateResourceAdmission", () => {
  test("blocks Ideogram 4.6 when an external local job exhausts host RAM (reproduces 2026-12-29 incident)", () => {
    // 24 GB RAM host with external Python holding 17.5 GB + DWM/OS => only 1.0 GB free RAM;
    // 16 GB GPU with external Python holding 4.7 GB + DWM 1.1 GB => 10.6 GB free VRAM.
    const res = evaluateResourceAdmission(
      {
        ramTotalMb: 24_494,
        ramUsedMb: 23_470,
        processRssMb: 120,
        vramTotalMb: 16_376,
        vramUsedMb: 5_800,
        selfVramUsedMb: 0,
        gpuName: "NVIDIA GeForce RTX 4070 Ti SUPER",
        platform: "win32",
        modelsLoaded: false,
      },
      { kind: "image", modelId: "ideogram-4.6", modelFamily: "ideogram" }
    );
    expect(res.allowed).toBe(false);
    expect(res.code).toBe("insufficient_ram");
  });

  test("blocks Ideogram 4.6 on 16 GB GPU even if RAM is ample when external process occupies 4.7 GB VRAM", () => {
    const res = evaluateResourceAdmission(
      {
        ramTotalMb: 32_768,
        ramUsedMb: 10_000,
        processRssMb: 150,
        vramTotalMb: 16_376,
        vramUsedMb: 5_900, // ~10.48 GB free < 11.5 GB required for Ideogram 4.6
        selfVramUsedMb: 0,
        gpuName: "NVIDIA GeForce RTX 4070 Ti SUPER",
        platform: "win32",
        modelsLoaded: false,
      },
      { kind: "image", modelId: "ideogram-4.6", modelFamily: "ideogram" }
    );
    expect(res.allowed).toBe(false);
    expect(res.code).toBe("insufficient_vram");
  });

  test("allows Ideogram 4.6 on a healthy idle 16 GB GPU + 24 GB RAM host", () => {
    const res = evaluateResourceAdmission(
      {
        ramTotalMb: 24_494,
        ramUsedMb: 8_500,
        processRssMb: 150,
        vramTotalMb: 16_376,
        vramUsedMb: 1_200, // DWM + desktop only => ~15.1 GB free VRAM
        selfVramUsedMb: 0,
        gpuName: "NVIDIA GeForce RTX 4070 Ti SUPER",
        platform: "win32",
        modelsLoaded: false,
      },
      { kind: "image", modelId: "ideogram-4.6", modelFamily: "ideogram" }
    );
    expect(res.allowed).toBe(true);
    expect(res.pressurePenaltyMs).toBe(0);
  });

  test("allows Ideogram 4.6 when already hot-loaded on self VRAM with healthy headroom", () => {
    const res = evaluateResourceAdmission(
      {
        ramTotalMb: 24_494,
        ramUsedMb: 15_000,
        processRssMb: 6_500,
        vramTotalMb: 16_376,
        vramUsedMb: 14_200, // 2.17 GB headroom while Ideogram itself is hot-loaded
        selfVramUsedMb: 13_000,
        gpuName: "NVIDIA GeForce RTX 4070 Ti SUPER",
        platform: "win32",
        modelsLoaded: true,
        activeModelId: "ideogram-4.6",
      },
      { kind: "image", modelId: "ideogram-4.6", modelFamily: "ideogram" }
    );
    expect(res.allowed).toBe(true);
    expect(res.isHotModel).toBe(true);
  });

  test("blocks hot-loaded Ideogram 4.6 when an external process drains physical RAM below safety floor", () => {
    const res = evaluateResourceAdmission(
      {
        ramTotalMb: 24_494,
        ramUsedMb: 23_400, // only ~1.1 GB free RAM
        processRssMb: 600,
        vramTotalMb: 16_376,
        vramUsedMb: 14_000,
        selfVramUsedMb: 10_000,
        gpuName: "NVIDIA GeForce RTX 4070 Ti SUPER",
        platform: "win32",
        modelsLoaded: true,
        activeModelId: "ideogram-4.6",
      },
      { kind: "image", modelId: "ideogram-4.6", modelFamily: "ideogram" }
    );
    expect(res.allowed).toBe(false);
    expect(res.code).toBe("insufficient_ram");
  });

  test("allows model switch when releasable self RAM/VRAM frees enough headroom", () => {
    // Switching from qwen-image-2.1 (self 8 GB VRAM, 5 GB RSS) to ideogram-4.6 on a clean 16 GB GPU
    const res = evaluateResourceAdmission(
      {
        ramTotalMb: 24_494,
        ramUsedMb: 14_000, // 10.5 GB free + 4.5 GB releasable
        processRssMb: 5_000,
        vramTotalMb: 16_376,
        vramUsedMb: 9_200, // 7.1 GB free + 8.0 GB releasable = 15.1 GB available
        selfVramUsedMb: 8_000,
        gpuName: "NVIDIA GeForce RTX 4070 Ti SUPER",
        platform: "win32",
        modelsLoaded: true,
        activeModelId: "qwen-image-2.1-turbo",
      },
      { kind: "image", modelId: "ideogram-4.6", modelFamily: "ideogram" }
    );
    expect(res.allowed).toBe(true);
  });

  test("allows model switch when own hot qwen host RSS pushes raw free RAM below safety floor (reproduces 2027-01-01 19:01 incident)", () => {
    // 24 GB host: qwen engine holds ~14.5 GB process RSS so raw free RAM is 1.4 GB (< 1.5 GB floor).
    // Unloading qwen returns that RSS to the OS, leaving ~15 GB available for Ideogram 4.6.
    const res = evaluateResourceAdmission(
      {
        ramTotalMb: 24_492,
        ramUsedMb: 23_050, // raw free 1,442 MB < 1,536 MB safety floor
        processRssMb: 14_500,
        vramTotalMb: 16_376,
        vramUsedMb: 13_100,
        selfVramUsedMb: 11_600, // 3.3 GB raw + 11.6 GB self = 14.9 GB available
        gpuName: "NVIDIA GeForce RTX 4070 Ti SUPER",
        platform: "win32",
        modelsLoaded: true,
        activeModelId: "qwen-image-2.1-turbo",
      },
      { kind: "image", modelId: "ideogram-4.6", modelFamily: "ideogram" }
    );
    expect(res.allowed).toBe(true);
  });

  test("allows hot same-model reuse when own 14.5 GB RSS leaves 1.4 GB raw free RAM, but still blocks below 768 MB floor", () => {
    const allowed = evaluateResourceAdmission(
      {
        ramTotalMb: 24_492,
        ramUsedMb: 23_050, // raw free 1,442 MB
        processRssMb: 14_500, // own hot qwen resident RSS
        vramTotalMb: 16_376,
        vramUsedMb: 13_100,
        selfVramUsedMb: 11_600,
        gpuName: "NVIDIA GeForce RTX 4070 Ti SUPER",
        platform: "win32",
        modelsLoaded: true,
        activeModelId: "qwen-image-2.1-turbo",
      },
      { kind: "image", modelId: "qwen-image-2.1-turbo", modelFamily: "qwen-image-2.1" }
    );
    expect(allowed.allowed).toBe(true);

    const blocked = evaluateResourceAdmission(
      {
        ramTotalMb: 24_492,
        ramUsedMb: 23_992, // raw free 500 MB < 768 MB hot floor
        processRssMb: 14_500,
        vramTotalMb: 16_376,
        vramUsedMb: 13_100,
        selfVramUsedMb: 11_600,
        gpuName: "NVIDIA GeForce RTX 4070 Ti SUPER",
        platform: "win32",
        modelsLoaded: true,
        activeModelId: "qwen-image-2.1-turbo",
      },
      { kind: "image", modelId: "qwen-image-2.1-turbo", modelFamily: "qwen-image-2.1" }
    );
    expect(blocked.allowed).toBe(false);
    expect(blocked.code).toBe("insufficient_ram");
  });

  test("blocks non-hot switch when raw RAM plus releasable self RAM stays below safety floor", () => {
    const res = evaluateResourceAdmission(
      {
        ramTotalMb: 24_492,
        ramUsedMb: 23_600, // raw free 892 MB
        processRssMb: 1_000, // only 488 MB releasable -> effective 1.35 GB < 1.5 GB floor
        vramTotalMb: 16_376,
        vramUsedMb: 2_000,
        selfVramUsedMb: 0,
        gpuName: "NVIDIA GeForce RTX 4070 Ti SUPER",
        platform: "win32",
        modelsLoaded: true,
        activeModelId: "qwen-image-2.1-turbo",
      },
      { kind: "image", modelId: "ideogram-4.6", modelFamily: "ideogram" }
    );
    expect(res.allowed).toBe(false);
    expect(res.code).toBe("insufficient_ram");
  });

  test("blocks model switch when external VRAM prevents the target model from fitting after unload", () => {
    // Worker holds 6 GB self VRAM, external Python holds 5 GB + DWM 1 GB = 12 GB used -> after unload only 10.3 GB left < 11.5 GB
    const res = evaluateResourceAdmission(
      {
        ramTotalMb: 32_768,
        ramUsedMb: 12_000,
        processRssMb: 4_000,
        vramTotalMb: 16_376,
        vramUsedMb: 12_000,
        selfVramUsedMb: 6_000,
        gpuName: "NVIDIA GeForce RTX 4070 Ti SUPER",
        platform: "win32",
        modelsLoaded: true,
        activeModelId: "z-image-turbo",
      },
      { kind: "image", modelId: "ideogram-4.6", modelFamily: "ideogram" }
    );
    expect(res.allowed).toBe(false);
    expect(res.code).toBe("insufficient_vram");
  });

  test("never falsely blocks an idle 12 GB or 8 GB GPU due to proportional capping", () => {
    const gpu12 = evaluateResourceAdmission(
      {
        ramTotalMb: 16_384,
        ramUsedMb: 6_500,
        processRssMb: 150,
        vramTotalMb: 12_288,
        vramUsedMb: 1_000, // ~11.2 GB free on 12 GB card
        selfVramUsedMb: 0,
        platform: "win32",
        modelsLoaded: false,
      },
      { kind: "image", modelId: "ideogram-4.6", modelFamily: "ideogram" }
    );
    expect(gpu12.allowed).toBe(true);

    const gpu8 = evaluateResourceAdmission(
      {
        ramTotalMb: 16_384,
        ramUsedMb: 6_500,
        processRssMb: 150,
        vramTotalMb: 8_192,
        vramUsedMb: 900, // ~7.3 GB free on 8 GB card
        selfVramUsedMb: 0,
        platform: "win32",
        modelsLoaded: false,
      },
      { kind: "image", modelId: "qwen-image-2.1-4step", modelFamily: "qwen-image-2.1" }
    );
    expect(gpu8.allowed).toBe(true);
  });

  test("fails open when telemetry fields are absent (legacy workers / mock tests)", () => {
    const res = evaluateResourceAdmission(
      { modelsLoaded: false },
      { kind: "image", modelId: "ideogram-4.6", modelFamily: "ideogram" }
    );
    expect(res.allowed).toBe(true);
  });

  test("does not falsely block upscale on a GPU whose resident image model has unknown/zero selfVramUsedMb", () => {
    // Reproduces 12 GB GPU holding qwen-image-2.1-turbo (~8.5 GB) on a legacy worker
    // where selfVramUsedMb was omitted or stuck at 0 while modelsLoaded=true.
    for (const selfVramUsedMb of [undefined, 0]) {
      const res = evaluateResourceAdmission(
        {
          ramTotalMb: 32_606,
          ramUsedMb: 14_696,
          processRssMb: 120,
          vramTotalMb: 12_288,
          vramUsedMb: 9_900,
          selfVramUsedMb,
          gpuName: "NVIDIA GeForce RTX 3060",
          platform: "win32",
          modelsLoaded: true,
          activeModelId: "qwen-image-2.1-turbo",
        },
        { kind: "upscale" }
      );
      expect(res.allowed).toBe(true);
    }
  });

  test("fails open on legacy macOS os.freemem() RAM reporting, while enforcing vm_stat unified-memory telemetry", () => {
    // Legacy darwin worker (no vramTotalMb from sysctl/vm_stat): raw os.freemem() omits file cache
    const legacyMac = evaluateResourceAdmission(
      {
        ramTotalMb: 24_576,
        ramUsedMb: 24_450,
        processRssMb: 3_055,
        platform: "darwin",
        modelsLoaded: false,
      },
      { kind: "upscale" }
    );
    expect(legacyMac.allowed).toBe(true);

    // Updated darwin worker reporting unified memory via sysctl + vm_stat: genuinely low RAM still blocks
    const updatedMacLow = evaluateResourceAdmission(
      {
        ramTotalMb: 24_576,
        ramUsedMb: 23_800,
        processRssMb: 300,
        vramTotalMb: 24_576,
        vramUsedMb: 23_800,
        selfVramUsedMb: 0,
        gpuName: "Apple M4 (MoltenVK Unified)",
        platform: "darwin",
        modelsLoaded: false,
      },
      { kind: "upscale" }
    );
    expect(updatedMacLow.allowed).toBe(false);
    expect(updatedMacLow.code).toBe("insufficient_ram");
  });
});

describe("WorkerHub resource admission routing & failover", () => {
  function makeMockWorker(overrides: Record<string, unknown> & { workerId: string }) {
    return {
      sessionId: `sess-${overrides.workerId}`,
      state: "online",
      draining: false,
      presets: [
        { id: "ideogram-4.6", label: "Ideogram 4.6", family: "ideogram", isTurboModel: false, defaultSteps: 12 },
        { id: "minimax-h3-video", label: "H3 Video", family: "h3video", isTurboModel: false, defaultSteps: 8 },
      ],
      availableLoras: [],
      workerRoles: ["full"],
      lanGroup: "",
      lanUrl: "",
      modelsLoaded: false,
      activeModelId: undefined,
      cachedConditionKeys: new Set<string>(),
      pendingJobs: new Map(),
      pendingEncodes: new Map(),
      pendingVideos: new Map(),
      pendingCutouts: new Map(),
      pendingUpscales: new Map(),
      pendingTts: new Map(),
      pendingFaces: new Map(),
      queuedJobs: 0,
      ewmaJobMs: 45_000,
      ewmaDenoiseMs: null,
      ewmaEncodeMs: null,
      ewmaByModel: new Map<string, number>(),
      jobFailCooldownUntil: 0,
      rttMs: 15,
      controlnetAvailable: false,
      cutoutAvailable: false,
      faceAvailable: false,
      upscaleAvailable: true,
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

  test("skips resource-starved worker and routes Ideogram job to healthy peer", () => {
    const hub = new WorkerHub({}) as unknown as {
      sessions: Map<string, ReturnType<typeof makeMockWorker>>;
      computeConditionKey: (modelId: string, options: GenerateOptions) => string;
      selectExecutionPlan: (
        modelId: string,
        options: GenerateOptions,
        conditionKey: string,
        exclude?: Set<string>,
        blocked?: string[]
      ) => { mode: string; worker?: { workerId: string } } | null;
    };

    const busyLocal = makeMockWorker({
      workerId: "busy-pc",
      ramTotalMb: 24_494,
      ramUsedMb: 23_400,
      processRssMb: 100,
      vramTotalMb: 16_376,
      vramUsedMb: 5_800,
      selfVramUsedMb: 0,
      ewmaJobMs: 30_000, // even though faster historically!
    });
    const healthyPeer = makeMockWorker({
      workerId: "healthy-pc",
      ramTotalMb: 32_768,
      ramUsedMb: 9_000,
      processRssMb: 150,
      vramTotalMb: 16_376,
      vramUsedMb: 1_100,
      selfVramUsedMb: 0,
      ewmaJobMs: 60_000,
    });
    hub.sessions.set(busyLocal.workerId, busyLocal);
    hub.sessions.set(healthyPeer.workerId, healthyPeer);

    const opts: GenerateOptions = { prompt: "poster", width: 1024, height: 1024, steps: 12 };
    const key = hub.computeConditionKey("ideogram-4.6", opts);
    const blocked: string[] = [];
    const plan = hub.selectExecutionPlan("ideogram-4.6", opts, key, undefined, blocked);

    expect(plan).not.toBeNull();
    expect(plan?.mode).toBe("full");
    expect(plan?.worker?.workerId).toBe("healthy-pc");
    expect(blocked.length).toBe(1);
    expect(blocked[0]).toContain("busy-pc");
  });

  test("refuses dispatch cleanly when the ONLY Ideogram worker is resource-starved", async () => {
    const hub = new WorkerHub({});
    const internals = hub as unknown as {
      sessions: Map<string, ReturnType<typeof makeMockWorker>>;
      dispatchJob: (defaultModelId: string, options: GenerateOptions) => Promise<unknown>;
    };
    internals.sessions.set(
      "only-pc",
      makeMockWorker({
        workerId: "only-pc",
        ramTotalMb: 24_494,
        ramUsedMb: 23_500,
        processRssMb: 100,
        vramTotalMb: 16_376,
        vramUsedMb: 5_800,
        selfVramUsedMb: 0,
      })
    );

    await expect(
      internals.dispatchJob("ideogram-4.6", { prompt: "poster", width: 1024, height: 1024, steps: 12 })
    ).rejects.toThrow(/sufficient free RAM\/VRAM.*only-pc/i);
  });

  test("transparently fails over to second worker when first rejects at execution time with WorkerResourceRejectedError", async () => {
    const hub = new WorkerHub({});
    const internals = hub as unknown as {
      sessions: Map<string, ReturnType<typeof makeMockWorker>>;
      dispatchJob: (defaultModelId: string, options: GenerateOptions) => Promise<{ backend: string }>;
      dispatchToWorker: (session: { workerId: string }) => Promise<{ images: unknown[]; timings: unknown; backend: string }>;
    };
    const w1 = makeMockWorker({ workerId: "worker-a", ewmaJobMs: 25_000 });
    const w2 = makeMockWorker({ workerId: "worker-b", ewmaJobMs: 50_000 });
    internals.sessions.set(w1.workerId, w1);
    internals.sessions.set(w2.workerId, w2);

    const attempted: string[] = [];
    internals.dispatchToWorker = async (session) => {
      attempted.push(session.workerId);
      if (session.workerId === "worker-a") {
        throw new WorkerResourceRejectedError("worker-a", "insufficient free RAM");
      }
      return { images: [], timings: { totalMs: 1000 }, backend: `mock@${session.workerId}` };
    };

    const res = await internals.dispatchJob("ideogram-4.6", {
      prompt: "poster",
      width: 1024,
      height: 1024,
      steps: 12,
    });
    expect(attempted).toEqual(["worker-a", "worker-b"]);
    expect(res.backend).toBe("mock@worker-b");
  });

  test("transparently fails over to healthy peer when first worker fails with a GPU inference error", async () => {
    const hub = new WorkerHub({});
    const internals = hub as unknown as {
      sessions: Map<string, ReturnType<typeof makeMockWorker>>;
      dispatchJob: (defaultModelId: string, options: GenerateOptions) => Promise<{ backend: string }>;
      dispatchToWorker: (session: { workerId: string }, modelId: string, opts: GenerateOptions) => Promise<unknown>;
    };
    internals.sessions.set(
      "mac-worker",
      makeMockWorker({
        workerId: "mac-worker",
        ramTotalMb: 24_576,
        ramUsedMb: 8_000,
        vramTotalMb: 24_576,
        vramUsedMb: 8_000,
        ewmaJobMs: 25_000,
      })
    );
    internals.sessions.set(
      "rtx-worker",
      makeMockWorker({
        workerId: "rtx-worker",
        ramTotalMb: 32_768,
        ramUsedMb: 10_000,
        vramTotalMb: 16_376,
        vramUsedMb: 1_200,
        ewmaJobMs: 40_000,
      })
    );

    const attempted: string[] = [];
    internals.dispatchToWorker = async (session) => {
      attempted.push(session.workerId);
      if (session.workerId === "mac-worker") {
        throw new Error("single_blocks GPU inference failed");
      }
      return { images: [], timings: { totalMs: 1000 }, backend: `mock@${session.workerId}` };
    };

    const res = await internals.dispatchJob("ideogram-4.6", {
      prompt: "edit",
      width: 1280,
      height: 736,
      steps: 12,
    });
    expect(attempted).toEqual(["mac-worker", "rtx-worker"]);
    expect(res.backend).toBe("mock@rtx-worker");
  });
});

describe("reconcileSelfVramAccounting", () => {
  test("captures the external baseline when no model is loaded", () => {
    const next = reconcileSelfVramAccounting({
      modelsLoaded: false,
      vramUsedMb: 1_100,
      externalVramBaseMb: undefined,
      previousSelfVramMb: 9_500,
      allowBaselineRefresh: true,
    });
    expect(next).toEqual({ selfVramUsedMb: 0, externalVramBaseMb: 1_100 });
  });

  test("derives fresh self VRAM while a model stays hot (fixes stale 622 MB hot-switch refusal)", () => {
    // Worker baseline is 1.1 GB; qwen hot-resident holds ~10.6 GB global usage.
    // The old sticky measurement stayed at 622 MB and blocked Ideogram 4.6 switching.
    const next = reconcileSelfVramAccounting({
      modelsLoaded: true,
      vramUsedMb: 10_597,
      externalVramBaseMb: 1_100,
      previousSelfVramMb: 622,
      allowBaselineRefresh: true,
    });
    expect(next.selfVramUsedMb).toBe(9_497);
    expect(next.externalVramBaseMb).toBe(1_100);
  });

  test("does not overwrite the external baseline while a model is loaded", () => {
    const next = reconcileSelfVramAccounting({
      modelsLoaded: true,
      vramUsedMb: 9_600,
      externalVramBaseMb: 1_100,
      previousSelfVramMb: 0,
      allowBaselineRefresh: true,
    });
    expect(next).toEqual({ selfVramUsedMb: 8_500, externalVramBaseMb: 1_100 });
  });

  test("allows Ideogram 4.6 admission after releasing a hot qwen model", () => {
    // Reproduces 2027-01-01 17:37:49: qwen hot at 12724 MB, baseline 1743 MB.
    const acct = reconcileSelfVramAccounting({
      modelsLoaded: true,
      vramUsedMb: 12_724,
      externalVramBaseMb: 1_743,
      previousSelfVramMb: 1_743,
      allowBaselineRefresh: true,
    });
    const res = evaluateResourceAdmission(
      {
        ramTotalMb: 32_768,
        ramUsedMb: 18_951,
        processRssMb: 400,
        vramTotalMb: 16_376,
        vramUsedMb: 12_724,
        selfVramUsedMb: acct.selfVramUsedMb,
        gpuName: "NVIDIA GeForce RTX 4070 Ti SUPER",
        platform: "win32",
        modelsLoaded: true,
        activeModelId: "qwen-image-2.1-turbo",
      },
      { kind: "image", modelId: "ideogram-4.6", modelFamily: "ideogram" }
    );
    expect(res.allowed).toBe(true);
  });

  test("caps derived self VRAM by maxSelfVramMb so newly launched external GPU apps cannot cause OOM mis-admission", () => {
    // Baseline 1.5 GB, anchored qwen model ceiling 10.5 GB.
    // External app starts while qwen is hot and adds 4.5 GB -> global VRAM jumps to 15.5 GB.
    const acct = reconcileSelfVramAccounting({
      modelsLoaded: true,
      vramUsedMb: 15_500,
      externalVramBaseMb: 1_500,
      previousSelfVramMb: 9_500,
      allowBaselineRefresh: false,
      maxSelfVramMb: 10_500,
    });
    expect(acct.selfVramUsedMb).toBe(10_500);

    // Effective free after unloading qwen = (16376 - 15500) + 10500 = 11376 MB < 11500 MB Ideogram req
    const res = evaluateResourceAdmission(
      {
        ramTotalMb: 32_768,
        ramUsedMb: 12_000,
        processRssMb: 4_000,
        vramTotalMb: 16_376,
        vramUsedMb: 15_500,
        selfVramUsedMb: acct.selfVramUsedMb,
        gpuName: "NVIDIA GeForce RTX 4070 Ti SUPER",
        platform: "win32",
        modelsLoaded: true,
        activeModelId: "qwen-image-2.1-turbo",
      },
      { kind: "image", modelId: "ideogram-4.6", modelFamily: "ideogram" }
    );
    expect(res.allowed).toBe(false);
    expect(res.code).toBe("insufficient_vram");
  });
});

describe("shouldBypassSelfBusyVramAdmission", () => {
  const deniedVram = {
    allowed: false,
    code: "insufficient_vram" as const,
    reason: "insufficient free VRAM for upscale (0.6 GB available < 5.4 GB required)",
    isHotModel: false,
    pressurePenaltyMs: 0,
  };
  const deniedRam = {
    allowed: false,
    code: "insufficient_ram" as const,
    reason: "insufficient available RAM for upscale",
    isHotModel: false,
    pressurePenaltyMs: 0,
  };

  test("queues behind a worker's own in-flight upscale job (reproduces 2027-01-01 YANTAO burst)", () => {
    // RTX 3060 12GB: Kandinsky-SR subprocess holds ~11GB -> ping reports 0.6GB free.
    expect(
      shouldBypassUpscaleVramAdmission(deniedVram, { pendingUpscales: { size: 1 }, lastUpscaleActivityAt: 0 })
    ).toBe(true);
  });

  test("bypasses stale telemetry right after an upscale finishes (for upscale only)", () => {
    const now = 1_000_000;
    expect(
      shouldBypassUpscaleVramAdmission(
        deniedVram,
        { pendingUpscales: { size: 0 }, lastUpscaleActivityAt: now - 10_000 },
        "upscale",
        now
      )
    ).toBe(true);
    expect(
      shouldBypassUpscaleVramAdmission(
        deniedVram,
        { pendingUpscales: { size: 0 }, lastUpscaleActivityAt: now - 10_000 },
        "image",
        now
      )
    ).toBe(false);
    expect(
      shouldBypassUpscaleVramAdmission(
        deniedVram,
        { pendingUpscales: { size: 0 }, lastUpscaleActivityAt: now - 45_000 },
        "upscale",
        now
      )
    ).toBe(false);
  });

  test("queues behind a worker's own in-flight video job as well", () => {
    expect(
      shouldBypassSelfBusyVramAdmission(deniedVram, {
        pendingUpscales: { size: 0 },
        pendingVideos: { size: 1 },
        lastUpscaleActivityAt: 0,
      })
    ).toBe(true);
  });

  test("never bypasses RAM pressure or an already-allowed admission", () => {
    expect(
      shouldBypassUpscaleVramAdmission(deniedRam, { pendingUpscales: { size: 1 }, lastUpscaleActivityAt: 0 })
    ).toBe(false);
    expect(
      shouldBypassUpscaleVramAdmission(
        { ...deniedVram, allowed: true, code: undefined },
        { pendingUpscales: { size: 1 }, lastUpscaleActivityAt: 0 }
      )
    ).toBe(false);
  });
});
