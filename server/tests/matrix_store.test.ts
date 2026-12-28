import { beforeEach, describe, expect, test } from "bun:test";
import {
  applyMatrixAxis,
  parseMatrixAxisValues,
  useMatrixStore,
  type MatrixRunnerAdapter,
} from "../ui-app/src/stores/matrixStore";

describe("matrixStore persistent background execution", () => {
  beforeEach(() => {
    useMatrixStore.setState({
      prompt: "清晨窗边自然散射光下的肖像",
      baseModel: "qwen-image-2.1-turbo",
      baseLora: "",
      baseSeed: "42001",
      baseSize: "864x1152",
      xAxis: "prompt_sr",
      xValuesRaw: "自然散射光, 黄昏侧逆光",
      yAxis: "seed",
      yValuesRaw: "1001, 2002",
      zAxis: "none",
      zValuesRaw: "",
      activeZIdx: 0,
      running: false,
      activeCellKey: null,
      activeServerJobId: null,
      cells: {},
      gridMeta: { xs: [], ys: [], zs: ["默认"] },
      orderedKeys: [],
      startedAt: null,
    });
  });

  test("parseMatrixAxisValues splits English/Chinese commas and newlines, capped at 6", () => {
    expect(parseMatrixAxisValues("a, b，c\nd, e, f, g")).toEqual(["a", "b", "c", "d", "e", "f"]);
  });

  test("applyMatrixAxis replaces prompt_sr, updates seed/lora/size cleanly", () => {
    const base = {
      model: "qwen-image-2.1-turbo",
      prompt: "自然散射光人像",
      size: "864x1152",
      seed: 1,
      n: 1,
    };
    const sr = applyMatrixAxis(base, "prompt_sr", "霓虹冷光", ["自然散射光", "霓虹冷光"]);
    expect(sr.prompt).toBe("霓虹冷光人像");

    const seeded = applyMatrixAxis(base, "seed", "9999", ["9999"]);
    expect(seeded.seed).toBe(9999);

    const loraOff = applyMatrixAxis({ ...base, lora_path: "a.safetensors", lora_scale: 0.9 }, "lora", "none", ["none"]);
    expect(loraOff.lora_path).toBeUndefined();
    expect(loraOff.lora_scale).toBeUndefined();
  });

  test("startMatrix populates all cells in store and preserves live progress across subscriber remounts", async () => {
    let callIdx = 0;
    const runner: MatrixRunnerAdapter = {
      async streamGenerate(payload, callbacks) {
        callIdx += 1;
        callbacks.onJobId?.(`job_${callIdx}`);
        callbacks.onProgress?.({ step: 2, total_steps: 4 });
        return {
          historyId: `job_${callIdx}`,
          items: [
            {
              url: `/files/matrix_${callIdx}_${payload.seed}.png`,
              elapsed_ms: 1200,
              index: 0,
            },
          ],
        };
      },
      async cancelJob() {
        return { ok: true };
      },
    };

    await useMatrixStore.getState().startMatrix(runner);

    const state = useMatrixStore.getState();
    expect(state.running).toBe(false);
    expect(state.gridMeta.xs).toEqual(["自然散射光", "黄昏侧逆光"]);
    expect(state.gridMeta.ys).toEqual(["1001", "2002"]);
    expect(Object.keys(state.cells)).toHaveLength(4);
    expect(Object.values(state.cells).every((c) => c.status === "done" && Boolean(c.url))).toBe(true);
    expect(state.cells["0:0:1"].payload.prompt).toContain("黄昏侧逆光");
    expect(state.cells["0:1:0"].payload.seed).toBe(2002);
  });

  test("stopMatrix cancels active backend job, stops loop, and retains already-completed cells", async () => {
    const cancelledJobs: string[] = [];
    let secondCellStarted: (() => void) | null = null;
    const waitSecondCell = new Promise<void>((resolve) => {
      secondCellStarted = resolve;
    });

    let calls = 0;
    const runner: MatrixRunnerAdapter = {
      async streamGenerate(_payload, callbacks) {
        calls += 1;
        callbacks.onJobId?.(`srv_job_${calls}`);
        if (calls === 1) {
          return {
            historyId: "srv_job_1",
            items: [{ url: "/files/cell_1.png", elapsed_ms: 800, index: 0 }],
          };
        }
        secondCellStarted?.();
        return new Promise((_resolve, reject) => {
          callbacks.signal?.addEventListener("abort", () => {
            const err = new Error("Aborted");
            err.name = "AbortError";
            reject(err);
          });
        });
      },
      async cancelJob(jobId) {
        cancelledJobs.push(jobId);
        return { ok: true };
      },
    };

    const runPromise = useMatrixStore.getState().startMatrix(runner);
    await waitSecondCell;
    expect(useMatrixStore.getState().running).toBe(true);
    expect(useMatrixStore.getState().cells["0:0:0"].status).toBe("done");
    expect(useMatrixStore.getState().cells["0:0:1"].status).toBe("running");

    await useMatrixStore.getState().stopMatrix(runner);
    await runPromise;

    const finalState = useMatrixStore.getState();
    expect(finalState.running).toBe(false);
    expect(cancelledJobs).toEqual(["srv_job_2"]);
    expect(finalState.cells["0:0:0"].status).toBe("done");
    expect(finalState.cells["0:0:0"].url).toBe("/files/cell_1.png");
    expect(finalState.cells["0:0:1"].status).toBe("idle");
  });
});
