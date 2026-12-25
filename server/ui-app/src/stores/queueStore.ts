import { create } from "zustand";
import { persist } from "zustand/middleware";
import { api } from "../api/client";
import type { GenerateRequestPayload, HistoryRecord } from "../api/types";
import { showToast } from "./toastStore";
import { useWorkbenchStore } from "./workbenchStore";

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

        activeAbortController = new AbortController();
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

        void api
          .streamGenerate(next.payload, {
            signal: activeAbortController.signal,
            onJobId: (jobId) => {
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
          })
          .then((res) => {
            set((s) => ({
              runningId: null,
              items: s.items.map((x) =>
                x.id === next.id
                  ? {
                      ...x,
                      status: "done",
                      serverJobId: res.historyId ?? x.serverJobId,
                      progressText: "完成",
                      finishedAt: Date.now(),
                    }
                  : x
              ),
            }));
            useWorkbenchStore.getState().setStage({ liveStatus: null, liveJobId: null });
            window.dispatchEvent(new CustomEvent("studio:history-refresh"));
          })
          .catch((err) => {
            const msg = err instanceof Error ? err.message : String(err);
            const aborted = activeAbortController?.signal.aborted;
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
          })
          .finally(() => {
            activeAbortController = null;
            queueMicrotask(() => get().pump());
          });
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
