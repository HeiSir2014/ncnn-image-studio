import { create } from "zustand";
import { persist } from "zustand/middleware";
import { ApiError, api } from "../api/client";
import type { GenerateRequestPayload, HistoryRecord } from "../api/types";
import { showToast } from "./toastStore";
import { useWorkbenchStore } from "./workbenchStore";

/**
 * Returns true when an error from streamGenerate looks like a transient browser/proxy
 * network disconnect (e.g. HTTP/2 stream reset, Wi-Fi switch, mobile backgrounding)
 * rather than an explicit server-returned API/generation error or user abort.
 */
export function isRecoverableStreamDisconnect(err: unknown, aborted: boolean): boolean {
  if (aborted) return false;
  if (err instanceof ApiError) return false;
  if (err instanceof Error && err.name === "AbortError") return false;
  return true;
}

export async function waitForServerJobCompletion(
  jobId: string,
  opts: {
    signal?: AbortSignal;
    fetchHistory?: () => Promise<HistoryRecord[]>;
    pollIntervalMs?: number;
    maxWaitMs?: number;
    onTick?: (rec: HistoryRecord) => void;
  } = {}
): Promise<HistoryRecord | null> {
  const fetchHistory = opts.fetchHistory ?? (async () => (await api.listHistory({ limit: 40 })).items);
  const pollIntervalMs = opts.pollIntervalMs ?? 3000;
  const maxWaitMs = opts.maxWaitMs ?? 15 * 60 * 1000;
  const deadline = Date.now() + maxWaitMs;

  while (Date.now() < deadline) {
    if (opts.signal?.aborted) return null;
    try {
      const items = await fetchHistory();
      const hit = items.find((r) => r.id === jobId);
      if (hit) {
        opts.onTick?.(hit);
        if (hit.status === "done" || hit.status === "error") {
          return hit;
        }
      }
    } catch {
      // ignore transient network errors while reconnecting
    }
    await new Promise<void>((resolve) => {
      const timer = setTimeout(resolve, pollIntervalMs);
      if (opts.signal) {
        opts.signal.addEventListener(
          "abort",
          () => {
            clearTimeout(timer);
            resolve();
          },
          { once: true }
        );
      }
    });
  }
  return null;
}

async function resolveFallbackServerJobId(
  knownId: string | undefined,
  payload: GenerateRequestPayload,
  startedAt: number
): Promise<string | undefined> {
  if (knownId) return knownId;
  try {
    const { items } = await api.listHistory({ limit: 20 });
    const cleanPrompt = payload.prompt.trim();
    const match = items.find(
      (r) =>
        r.prompt.trim() === cleanPrompt &&
        r.model === payload.model &&
        Math.abs(r.createdAt - startedAt) < 45_000
    );
    return match?.id;
  } catch {
    return undefined;
  }
}

export interface LocalQueueItem {
  id: string;
  label: string;
  payload: GenerateRequestPayload;
  status: "queued" | "running" | "done" | "error" | "cancelled";
  serverJobId?: string;
  progressText?: string;
  outputUrls: string[];
  errorMessage?: string;
  createdAt: number;
  finishedAt?: number;
}

interface QueueStoreState {
  items: LocalQueueItem[];
  paused: boolean;
  runningId: string | null;
  enqueue: (payload: GenerateRequestPayload, label?: string) => string;
  enqueueFromHistory: (rec: HistoryRecord) => string | null;
  togglePause: () => void;
  moveItem: (id: string, dir: -1 | 1) => void;
  duplicateItem: (id: string) => void;
  retryItem: (id: string) => void;
  removeItem: (id: string) => void;
  cancelRunning: () => Promise<void>;
  clearCompleted: () => void;
  pump: () => void;
}

let activeAbortController: AbortController | null = null;

export const useQueueStore = create<QueueStoreState>()(
  persist(
    (set, get) => ({
      items: [],
      paused: false,
      runningId: null,

      enqueue: (payload, label) => {
        const id = crypto.randomUUID();
        const item: LocalQueueItem = {
          id,
          label: label || payload.prompt.slice(0, 48),
          payload,
          status: "queued",
          outputUrls: [],
          createdAt: Date.now(),
        };
        set((s) => ({ items: [item, ...s.items].slice(0, 80) }));
        queueMicrotask(() => get().pump());
        return id;
      },

      enqueueFromHistory: (rec) => {
        const cleanPrompt = rec.prompt.replace(/^\[超分[^\]]*\]\s*/g, "").trim();
        if (!cleanPrompt) return null;
        const payload: GenerateRequestPayload = {
          model: rec.model,
          prompt: cleanPrompt,
          n: 1,
          output_format: "png",
          response_format: "url",
          stream: true,
        };
        if (rec.negativePrompt?.trim()) payload.negative_prompt = rec.negativePrompt.trim();
        if (rec.width > 0 && rec.height > 0) payload.size = `${rec.width}x${rec.height}`;
        if (rec.steps && rec.steps > 0) payload.steps = rec.steps;
        if (rec.loraPath) {
          payload.lora_path = rec.loraPath;
          payload.lora_scale = rec.loraScale ?? 0.85;
        }
        if (rec.refFiles.length > 0) {
          payload.images = rec.refFiles.map((f) => `/files/refs/${f}`);
        }
        const id = get().enqueue(payload, `重试 · ${cleanPrompt.slice(0, 40)}`);
        showToast(`已重新提交任务：${rec.model}`, "ok");
        return id;
      },

      togglePause: () => {
        const next = !get().paused;
        set({ paused: next });
        if (!next) queueMicrotask(() => get().pump());
      },

      moveItem: (id, dir) => {
        set((s) => {
          const idx = s.items.findIndex((x) => x.id === id);
          const target = idx + dir;
          if (idx < 0 || target < 0 || target >= s.items.length) return s;
          const copy = [...s.items];
          const [it] = copy.splice(idx, 1);
          copy.splice(target, 0, it);
          return { items: copy };
        });
      },

      duplicateItem: (id) => {
        const src = get().items.find((x) => x.id === id);
        if (!src) return;
        const copyPayload: GenerateRequestPayload = {
          ...src.payload,
          seed: undefined,
        };
        get().enqueue(copyPayload, `${src.label} (副本)`);
      },

      retryItem: (id) => {
        const src = get().items.find((x) => x.id === id);
        if (!src) return;
        get().enqueue({ ...src.payload }, src.label);
      },

      removeItem: (id) => {
        set((s) => ({ items: s.items.filter((x) => x.id !== id) }));
      },

      cancelRunning: async () => {
        const runId = get().runningId;
        if (!runId) return;
        const item = get().items.find((x) => x.id === runId);
        activeAbortController?.abort();
        if (item?.serverJobId) {
          await api.cancelJob(item.serverJobId).catch(() => {
            // job may have already ended
          });
        }
        set((s) => ({
          runningId: null,
          items: s.items.map((x) =>
            x.id === runId ? { ...x, status: "cancelled", progressText: "已取消", finishedAt: Date.now() } : x
          ),
        }));
        useWorkbenchStore.getState().setStage({ liveStatus: null, liveJobId: null });
      },

      clearCompleted: () => {
        set((s) => ({
          items: s.items.filter((x) => x.status === "queued" || x.status === "running"),
        }));
      },

      pump: () => {
        const state = get();
        if (state.paused || state.runningId) return;
        // Pick the oldest queued item (FIFO)
        const next = [...state.items].reverse().find((x) => x.status === "queued");
        if (!next) return;

        const controller = new AbortController();
        activeAbortController = controller;
        const startedAt = Date.now();
        let capturedJobId: string | undefined;

        set((s) => ({
          runningId: next.id,
          items: s.items.map((x) =>
            x.id === next.id ? { ...x, status: "running", progressText: "提交到集群节点…" } : x
          ),
        }));
        useWorkbenchStore.getState().setStage({
          liveStatus: `正在生成 · ${next.payload.model}`,
          liveJobId: null,
        });

        const markDone = (jobId: string | undefined, urls: string[]) => {
          set((s) => ({
            runningId: null,
            items: s.items.map((x) =>
              x.id === next.id
                ? {
                    ...x,
                    status: "done",
                    serverJobId: jobId ?? x.serverJobId,
                    outputUrls: urls.length > 0 ? urls : x.outputUrls,
                    progressText: "完成",
                    errorMessage: undefined,
                    finishedAt: Date.now(),
                  }
                : x
            ),
          }));
          if (urls.length > 0) {
            useWorkbenchStore.getState().setStage({
              activeImageUrl: urls[urls.length - 1],
              activeRecordId: jobId ?? null,
              liveStatus: null,
              liveJobId: null,
            });
          } else {
            useWorkbenchStore.getState().setStage({ liveStatus: null, liveJobId: null });
          }
          window.dispatchEvent(new CustomEvent("studio:history-refresh"));
        };

        const markFailed = (aborted: boolean, msg: string) => {
          set((s) => ({
            runningId: null,
            items: s.items.map((x) =>
              x.id === next.id
                ? {
                    ...x,
                    status: aborted ? "cancelled" : "error",
                    errorMessage: aborted ? undefined : msg,
                    progressText: aborted ? "已取消" : "失败",
                    finishedAt: Date.now(),
                  }
                : x
            ),
          }));
          useWorkbenchStore.getState().setStage({ liveStatus: null, liveJobId: null });
        };

        const recoverInBackground = async (fallbackErrMsg: string): Promise<void> => {
          const jobId = await resolveFallbackServerJobId(capturedJobId, next.payload, startedAt);
          if (!jobId) {
            markFailed(controller.signal.aborted, fallbackErrMsg);
            return;
          }
          capturedJobId = jobId;
          set((s) => ({
            items: s.items.map((x) =>
              x.id === next.id
                ? { ...x, serverJobId: jobId, progressText: "连接波动 · 后台持续追踪中…" }
                : x
            ),
          }));
          useWorkbenchStore.getState().setStage({
            liveStatus: "连接波动，任务仍在集群后台运行，完成后自动回填…",
            liveJobId: jobId,
          });
          showToast("连接已波动，任务仍在集群后台运行，完成后自动回填", "info", 3200);

          const settled = await waitForServerJobCompletion(jobId, {
            signal: controller.signal,
          });
          if (controller.signal.aborted) {
            markFailed(true, "已取消");
            return;
          }
          if (!settled) {
            markFailed(false, "后台追踪超时，请在队列或画廊查看最终结果");
            return;
          }
          if (settled.status === "done") {
            const urls = settled.files.map((f) => `/files/${f}`);
            markDone(settled.id, urls);
          } else {
            markFailed(false, settled.errorMessage || "集群后台生成失败");
          }
        };

        void (async () => {
          try {
            const res = await api.streamGenerate(next.payload, {
              signal: controller.signal,
              onJobId: (jobId) => {
                capturedJobId = jobId;
                set((s) => ({
                  items: s.items.map((x) => (x.id === next.id ? { ...x, serverJobId: jobId } : x)),
                }));
                useWorkbenchStore.getState().setStage({ liveJobId: jobId });
              },
              onProgress: (ev) => {
                const msg = ev.message || (ev.pct !== undefined ? `${Math.round(ev.pct)}%` : "推理中…");
                set((s) => ({
                  items: s.items.map((x) => (x.id === next.id ? { ...x, progressText: msg } : x)),
                }));
                useWorkbenchStore.getState().setStage({ liveStatus: msg });
              },
              onCompleted: (ev) => {
                if (ev.cached) {
                  showToast("样图缓存秒出（未消耗点数）；修改提示词或再次点击生成将实机重绘", "info", 4200);
                }
                if (ev.url) {
                  const url = ev.url;
                  set((s) => ({
                    items: s.items.map((x) =>
                      x.id === next.id ? { ...x, outputUrls: [...x.outputUrls, url] } : x
                    ),
                  }));
                  useWorkbenchStore.getState().setStage({
                    activeImageUrl: url,
                    activeRecordId: ev.history_id ?? null,
                  });
                }
              },
            });

            if (res.historyId) capturedJobId = res.historyId;
            const expectedCount = Math.max(1, next.payload.n ?? 1);
            if (!controller.signal.aborted && res.items.length < expectedCount && capturedJobId) {
              await recoverInBackground("连接提前结束，正在后台核对结果");
              return;
            }
            const completedUrls = res.items.map((it) => it.url).filter((u): u is string => Boolean(u));
            markDone(res.historyId ?? capturedJobId, completedUrls);
          } catch (err) {
            const msg = err instanceof Error ? err.message : String(err);
            const aborted = controller.signal.aborted;
            if (isRecoverableStreamDisconnect(err, aborted)) {
              await recoverInBackground(msg);
              return;
            }
            markFailed(aborted, msg);
          } finally {
            activeAbortController = null;
            queueMicrotask(() => get().pump());
          }
        })();
      },
    }),
    {
      name: "ncnn-studio-queue-v2",
      partialize: (s) => ({
        paused: s.paused,
        // Never persist an orphan `running` state across browser refresh
        items: s.items.map((x) => (x.status === "running" ? { ...x, status: "queued" as const } : x)),
      }),
    }
  )
);
