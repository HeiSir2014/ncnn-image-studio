import { create } from "zustand";
import { persist } from "zustand/middleware";
import { api } from "../api/client";
import type { GenerateRequestPayload, StreamCompletedEvent } from "../api/types";
import { isRecoverableStreamDisconnect, waitForServerJobCompletion } from "./queueStore";
import { showToast } from "./toastStore";

export type AxisKind = "none" | "prompt_sr" | "model" | "lora" | "lora_scale" | "seed" | "sr_creativity" | "size";

export interface MatrixCell {
  key: string;
  xLabel: string;
  yLabel: string;
  zLabel: string;
  status: "idle" | "running" | "done" | "error";
  progressText?: string;
  serverJobId?: string;
  url?: string;
  elapsedMs?: number;
  error?: string;
  payload: GenerateRequestPayload;
}

export interface MatrixGridMeta {
  xs: string[];
  ys: string[];
  zs: string[];
}

export interface MatrixRunnerAdapter {
  streamGenerate: (
    payload: GenerateRequestPayload,
    callbacks: {
      signal?: AbortSignal;
      onJobId?: (jobId: string) => void;
      onProgress?: (ev: { step?: number; total_steps?: number; message?: string }) => void;
    }
  ) => Promise<{ historyId: string | null; items: StreamCompletedEvent[] }>;
  cancelJob: (jobId: string) => Promise<unknown>;
}

const defaultRunner: MatrixRunnerAdapter = {
  streamGenerate: (payload, callbacks) => api.streamGenerate(payload, callbacks),
  cancelJob: (jobId) => api.cancelJob(jobId),
};

export function parseMatrixAxisValues(raw: string): string[] {
  return raw
    .split(/[,，\n]+/)
    .map((s) => s.trim())
    .filter(Boolean)
    .slice(0, 6);
}

export function applyMatrixAxis(
  payload: GenerateRequestPayload,
  kind: AxisKind,
  rawVal: string,
  allValues: string[]
): GenerateRequestPayload {
  const val = rawVal.trim();
  const next = { ...payload };
  if (kind === "prompt_sr" && val && allValues[0]) {
    const searchTerm = allValues[0].trim();
    if (searchTerm && next.prompt.includes(searchTerm)) {
      next.prompt = next.prompt.split(searchTerm).join(val);
    } else {
      next.prompt = `${next.prompt}，${val}`;
    }
  } else if (kind === "model" && val) {
    next.model = val;
  } else if (kind === "lora") {
    if (!val || val.toLowerCase() === "none" || val.toLowerCase() === "off") {
      delete next.lora_path;
      delete next.lora_scale;
    } else {
      next.lora_path = val;
      next.lora_scale = next.lora_scale ?? 0.85;
    }
  } else if (kind === "lora_scale") {
    const n = Number(val);
    if (Number.isFinite(n) && n > 0) next.lora_scale = n;
  } else if (kind === "seed") {
    const n = Number(val);
    if (Number.isFinite(n) && n > 0) next.seed = Math.trunc(n);
  } else if (kind === "sr_creativity") {
    const n = Number(val);
    if (Number.isFinite(n)) {
      next.sr_scale = 2;
      next.sr_creativity = Math.max(0, Math.min(8, Math.round(n)));
    }
  } else if (kind === "size" && val) {
    next.size = val;
    delete next.aspect_ratio;
    delete next.resolution;
  }
  return next;
}

export interface MatrixStoreState {
  labTab: "xyz" | "batch";
  batchLines: string;
  batchSrScale: 0 | 2;
  prompt: string;
  baseModel: string;
  baseLora: string;
  baseSeed: string;
  baseSize: string;
  xAxis: AxisKind;
  xValuesRaw: string;
  yAxis: AxisKind;
  yValuesRaw: string;
  zAxis: AxisKind;
  zValuesRaw: string;
  activeZIdx: number;

  running: boolean;
  activeCellKey: string | null;
  activeServerJobId: string | null;
  cells: Record<string, MatrixCell>;
  gridMeta: MatrixGridMeta;
  orderedKeys: string[];
  startedAt: number | null;

  patch: (partial: Partial<Pick<
    MatrixStoreState,
    | "labTab"
    | "batchLines"
    | "batchSrScale"
    | "prompt"
    | "baseModel"
    | "baseLora"
    | "baseSeed"
    | "baseSize"
    | "xAxis"
    | "xValuesRaw"
    | "yAxis"
    | "yValuesRaw"
    | "zAxis"
    | "zValuesRaw"
    | "activeZIdx"
  >>) => void;

  startMatrix: (runner?: MatrixRunnerAdapter) => Promise<void>;
  resumeIncomplete: (runner?: MatrixRunnerAdapter) => Promise<void>;
  retryCell: (key: string, runner?: MatrixRunnerAdapter) => Promise<void>;
  stopMatrix: (runner?: MatrixRunnerAdapter) => Promise<void>;
  clearResults: () => void;
}

let activeMatrixAbort: AbortController | null = null;

function dispatchHistoryRefresh() {
  if (typeof window !== "undefined") {
    window.dispatchEvent(new CustomEvent("studio:history-refresh"));
  }
}

async function runCellSequence(
  keysToRun: string[],
  get: () => MatrixStoreState,
  set: (partial: Partial<MatrixStoreState> | ((s: MatrixStoreState) => Partial<MatrixStoreState>)) => void,
  runner: MatrixRunnerAdapter
): Promise<void> {
  if (keysToRun.length === 0) return;

  const ac = new AbortController();
  activeMatrixAbort = ac;
  set({ running: true, startedAt: Date.now() });

  for (const key of keysToRun) {
    if (ac.signal.aborted) break;
    const cell = get().cells[key];
    if (!cell) continue;

    let capturedJobId: string | undefined;
    set((s) => ({
      activeCellKey: key,
      activeServerJobId: null,
      cells: {
        ...s.cells,
        [key]: {
          ...s.cells[key],
          status: "running",
          progressText: "排队/初始化…",
          error: undefined,
        },
      },
    }));

    try {
      const res = await runner.streamGenerate(cell.payload, {
        signal: ac.signal,
        onJobId: (jobId) => {
          capturedJobId = jobId;
          set((s) => ({
            activeServerJobId: jobId,
            cells: s.cells[key]
              ? { ...s.cells, [key]: { ...s.cells[key], serverJobId: jobId } }
              : s.cells,
          }));
        },
        onProgress: (ev) => {
          const text =
            ev.step != null && ev.total_steps
              ? `去噪 ${ev.step}/${ev.total_steps}`
              : ev.message || "推理中…";
          set((s) => ({
            cells: s.cells[key]
              ? { ...s.cells, [key]: { ...s.cells[key], progressText: text } }
              : s.cells,
          }));
        },
      });

      const first = res.items[0];
      set((s) => ({
        cells: s.cells[key]
          ? {
              ...s.cells,
              [key]: {
                ...s.cells[key],
                status: first?.url ? "done" : "error",
                url: first?.url,
                elapsedMs: first?.elapsed_ms,
                progressText: undefined,
                error: first?.url ? undefined : "未返回图像",
              },
            }
          : s.cells,
      }));
      if (first?.url) dispatchHistoryRefresh();
    } catch (err) {
      if (ac.signal.aborted) {
        set((s) => ({
          cells: s.cells[key] && s.cells[key].status === "running"
            ? {
                ...s.cells,
                [key]: {
                  ...s.cells[key],
                  status: "idle",
                  progressText: undefined,
                },
              }
            : s.cells,
        }));
        break;
      }

      if (capturedJobId && isRecoverableStreamDisconnect(err, ac.signal.aborted)) {
        set((s) => ({
          cells: s.cells[key]
            ? { ...s.cells, [key]: { ...s.cells[key], progressText: "网络重连，等待后端完成…" } }
            : s.cells,
        }));
        const recovered = await waitForServerJobCompletion(capturedJobId, { signal: ac.signal });
        if (recovered && recovered.status === "done" && recovered.files[0]) {
          const recoveredUrl = `/files/${recovered.files[0]}`;
          set((s) => ({
            cells: s.cells[key]
              ? {
                  ...s.cells,
                  [key]: {
                    ...s.cells[key],
                    status: "done",
                    url: recoveredUrl,
                    elapsedMs: recovered.timings?.totalMs,
                    progressText: undefined,
                    error: undefined,
                  },
                }
              : s.cells,
          }));
          dispatchHistoryRefresh();
          continue;
        }
      }

      set((s) => ({
        cells: s.cells[key]
          ? {
              ...s.cells,
              [key]: {
                ...s.cells[key],
                status: "error",
                progressText: undefined,
                error: err instanceof Error ? err.message : String(err),
              },
            }
          : s.cells,
      }));
    }
  }

  if (activeMatrixAbort === ac) {
    activeMatrixAbort = null;
  }
  set({ running: false, activeCellKey: null, activeServerJobId: null });
  dispatchHistoryRefresh();
}

export const useMatrixStore = create<MatrixStoreState>()(
  persist(
    (set, get) => ({
      labTab: "xyz",
      batchLines:
        "清晨窗边自然散射光下的年轻东亚女性中近景肖像，胶片人像\n黄昏逆光下的江南古镇青石拱桥，电影胶片色调\n2D 日系手绘赛璐璐动画风格，夏日海边电车站少女",
      batchSrScale: 0,
      prompt:
        "清晨窗边自然散射光下的年轻东亚女性中近景肖像，浅灰素色墙面，米白粗针织开衫，自然哑光肤质与细碎发丝，胶片人像摄影",
      baseModel: "qwen-image-2.1-turbo",
      baseLora: "",
      baseSeed: "42001",
      baseSize: "864x1152",
      xAxis: "prompt_sr",
      xValuesRaw: "自然散射光, 黄昏侧逆光, 影棚柔和轮廓光",
      yAxis: "lora",
      yValuesRaw: "none, lenovo.safetensors",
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

      patch: (partial) => set(partial),

      startMatrix: async (runner = defaultRunner) => {
        const s = get();
        if (!s.prompt.trim() || s.running) return;
        const xs = s.xAxis === "none" ? ["默认"] : parseMatrixAxisValues(s.xValuesRaw);
        const ys = s.yAxis === "none" ? ["默认"] : parseMatrixAxisValues(s.yValuesRaw);
        const zs = s.zAxis === "none" ? ["默认"] : parseMatrixAxisValues(s.zValuesRaw);
        if (xs.length === 0 || ys.length === 0 || zs.length === 0) return;

        const basePayload: GenerateRequestPayload = {
          model: s.baseModel,
          prompt: s.prompt.trim(),
          size: s.baseSize,
          seed: Number(s.baseSeed) || 42001,
          n: 1,
          output_format: "png",
          response_format: "url",
          stream: true,
          ...(s.baseLora ? { lora_path: s.baseLora, lora_scale: 0.85 } : {}),
        };

        const initialCells: Record<string, MatrixCell> = {};
        const orderedKeys: string[] = [];
        for (let zi = 0; zi < zs.length; zi++) {
          for (let yi = 0; yi < ys.length; yi++) {
            for (let xi = 0; xi < xs.length; xi++) {
              const key = `${zi}:${yi}:${xi}`;
              let p = { ...basePayload };
              if (s.xAxis !== "none") p = applyMatrixAxis(p, s.xAxis, xs[xi], xs);
              if (s.yAxis !== "none") p = applyMatrixAxis(p, s.yAxis, ys[yi], ys);
              if (s.zAxis !== "none") p = applyMatrixAxis(p, s.zAxis, zs[zi], zs);
              initialCells[key] = {
                key,
                xLabel: xs[xi],
                yLabel: ys[yi],
                zLabel: zs[zi],
                status: "idle",
                payload: p,
              };
              orderedKeys.push(key);
            }
          }
        }

        set({
          activeZIdx: 0,
          gridMeta: { xs, ys, zs },
          cells: initialCells,
          orderedKeys,
        });

        await runCellSequence(orderedKeys, get, set, runner);
      },

      resumeIncomplete: async (runner = defaultRunner) => {
        const s = get();
        if (s.running) return;
        const keys = (s.orderedKeys.length > 0 ? s.orderedKeys : Object.keys(s.cells)).filter((k) => {
          const c = s.cells[k];
          return c && c.status !== "done";
        });
        if (keys.length === 0) return;
        await runCellSequence(keys, get, set, runner);
      },

      retryCell: async (key, runner = defaultRunner) => {
        const s = get();
        if (s.running || !s.cells[key]) return;
        await runCellSequence([key], get, set, runner);
      },

      stopMatrix: async (runner = defaultRunner) => {
        const jobId = get().activeServerJobId;
        activeMatrixAbort?.abort();
        activeMatrixAbort = null;

        set((s) => {
          const nextCells = { ...s.cells };
          for (const [k, c] of Object.entries(nextCells)) {
            if (c.status === "running") {
              nextCells[k] = { ...c, status: "idle", progressText: undefined };
            }
          }
          return {
            running: false,
            activeCellKey: null,
            activeServerJobId: null,
            cells: nextCells,
          };
        });

        if (jobId) {
          try {
            await runner.cancelJob(jobId);
          } catch {
            // job may have already finished on backend
          }
        }
        showToast("已停止矩阵跑批，已完成结果已保留", "info", 2400);
      },

      clearResults: () => {
        if (get().running) return;
        set({
          cells: {},
          gridMeta: { xs: [], ys: [], zs: ["默认"] },
          orderedKeys: [],
          activeZIdx: 0,
          startedAt: null,
        });
      },
    }),
    {
      name: "ncnn-studio-matrix-v2",
      partialize: (s) => ({
        labTab: s.labTab,
        batchLines: s.batchLines,
        batchSrScale: s.batchSrScale,
        prompt: s.prompt,
        baseModel: s.baseModel,
        baseLora: s.baseLora,
        baseSeed: s.baseSeed,
        baseSize: s.baseSize,
        xAxis: s.xAxis,
        xValuesRaw: s.xValuesRaw,
        yAxis: s.yAxis,
        yValuesRaw: s.yValuesRaw,
        zAxis: s.zAxis,
        zValuesRaw: s.zValuesRaw,
        activeZIdx: s.activeZIdx,
        cells: s.cells,
        gridMeta: s.gridMeta,
        orderedKeys: s.orderedKeys,
      }),
      onRehydrateStorage: () => (state) => {
        if (!state) return;
        // On a full page reload (NOT route navigation), any previously "running" cell has no live SSE stream
        state.running = false;
        state.activeCellKey = null;
        state.activeServerJobId = null;
        for (const key of Object.keys(state.cells)) {
          if (state.cells[key]?.status === "running") {
            state.cells[key] = { ...state.cells[key], status: "idle", progressText: undefined };
          }
        }
      },
    }
  )
);
