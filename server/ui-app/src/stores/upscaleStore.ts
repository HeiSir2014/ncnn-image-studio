import { create } from "zustand";
import { persist } from "zustand/middleware";
import { api } from "../api/client";
import { showToast } from "./toastStore";

export interface UpscaleQueueItem {
  id: string;
  sourceRecordId?: string;
  sourceUrl: string;
  scale: 1 | 2;
  creativity: number;
  prompt?: string;
  status: "queued" | "running" | "done" | "error";
  resultUrl?: string;
  resultHistoryId?: string;
  error?: string;
  createdAt: number;
  finishedAt?: number;
}

export interface UpscaleRunnerAdapter {
  upscaleImage: (payload: {
    image_url: string;
    scale: 1 | 2 | 4;
    creativity: number;
    parent_id?: string;
    prompt?: string;
  }) => Promise<{ data?: Array<{ url?: string }>; history_id?: string }>;
}

const defaultUpscaleRunner: UpscaleRunnerAdapter = {
  upscaleImage: (payload) => api.upscaleImage(payload),
};

export interface UpscaleStoreState {
  items: UpscaleQueueItem[];
  runningId: string | null;

  enqueue: (
    params: {
      sourceRecordId?: string;
      sourceUrl: string;
      scale: 1 | 2;
      creativity: number;
      prompt?: string;
    },
    runner?: UpscaleRunnerAdapter
  ) => { status: "enqueued" | "duplicate"; item: UpscaleQueueItem; position: number };

  removeItem: (id: string) => void;
  retryItem: (id: string, runner?: UpscaleRunnerAdapter) => void;
  clearCompleted: () => void;
  pump: (runner?: UpscaleRunnerAdapter) => void;
}

function dispatchHistoryRefresh() {
  if (typeof window !== "undefined") {
    window.dispatchEvent(new CustomEvent("studio:history-refresh"));
  }
}

export function normalizeUpscaleSourceKey(url: string): string {
  const trimmed = url.trim();
  if (!trimmed) return "";
  try {
    if (/^https?:\/\//i.test(trimmed)) {
      const u = new URL(trimmed);
      if (u.pathname.startsWith("/files/")) return u.pathname;
    }
  } catch {
    // keep raw trimmed string
  }
  const qIdx = trimmed.indexOf("?");
  if (qIdx >= 0 && trimmed.startsWith("/files/")) {
    return trimmed.slice(0, qIdx);
  }
  return trimmed;
}

const RAPID_ERROR_COOLDOWN_MS = 1_500;
const CLUSTER_BACKOFF_RE = /no\s+(?:online\s+)?gpu\s+worker|sufficient free ram\/vram|temporarily busy|service unavailable/i;

export const useUpscaleStore = create<UpscaleStoreState>()(
  persist(
    (set, get) => ({
      items: [],
      runningId: null,

      enqueue: (params, runner = defaultUpscaleRunner) => {
        const cleanUrl = normalizeUpscaleSourceKey(params.sourceUrl);
        const now = Date.now();
        const matchesParams = (x: UpscaleQueueItem) =>
          (normalizeUpscaleSourceKey(x.sourceUrl) === cleanUrl ||
            (Boolean(params.sourceRecordId) && x.sourceRecordId === params.sourceRecordId)) &&
          x.scale === params.scale &&
          x.creativity === params.creativity;
        const existingActive = get().items.find(
          (x) => (x.status === "queued" || x.status === "running") && matchesParams(x)
        );
        if (existingActive) {
          const activeList = [...get().items]
            .reverse()
            .filter((x) => x.status === "running" || x.status === "queued");
          const pos = activeList.findIndex((x) => x.id === existingActive.id) + 1;
          showToast(
            existingActive.status === "running"
              ? "当前图片正在超分中，无需重复提交"
              : `当前图片已在超分队列第 ${Math.max(1, pos)} 位`,
            "info",
            2200
          );
          return { status: "duplicate", item: existingActive, position: Math.max(1, pos) };
        }

        // Prevent accidental double-clicks right after a fast server-side rejection (e.g. <10ms admission reject)
        const recentError = get().items.find(
          (x) =>
            x.status === "error" &&
            typeof x.finishedAt === "number" &&
            now - x.finishedAt < RAPID_ERROR_COOLDOWN_MS &&
            matchesParams(x)
        );
        if (recentError) {
          return { status: "duplicate", item: recentError, position: 0 };
        }

        const item: UpscaleQueueItem = {
          id: crypto.randomUUID(),
          sourceRecordId: params.sourceRecordId,
          sourceUrl: cleanUrl,
          scale: params.scale,
          creativity: params.creativity,
          prompt: params.prompt,
          status: "queued",
          createdAt: Date.now(),
        };

        const activeAhead = get().items.filter((x) => x.status === "running" || x.status === "queued").length;
        set((s) => ({ items: [item, ...s.items].slice(0, 60) }));

        if (activeAhead > 0) {
          showToast(`已加入超分队列（前方还有 ${activeAhead} 项，可继续切图排队）`, "ok", 2600);
        } else {
          showToast(`已开始 Kandinsky-SR ×${params.scale} 超分，可自由切图继续排队`, "info", 2200);
        }

        queueMicrotask(() => get().pump(runner));
        return { status: "enqueued", item, position: activeAhead + 1 };
      },

      removeItem: (id) => {
        set((s) => ({
          items: s.items.filter((x) => !(x.id === id && x.status !== "running")),
        }));
      },

      retryItem: (id, runner = defaultUpscaleRunner) => {
        const src = get().items.find((x) => x.id === id);
        if (!src || src.status === "running") return;
        set((s) => ({
          items: s.items.map((x) =>
            x.id === id
              ? { ...x, status: "queued", error: undefined, finishedAt: undefined }
              : x
          ),
        }));
        queueMicrotask(() => get().pump(runner));
      },

      clearCompleted: () => {
        set((s) => ({
          items: s.items.filter((x) => x.status === "queued" || x.status === "running"),
        }));
      },

      pump: (runner = defaultUpscaleRunner) => {
        const state = get();
        if (state.runningId) return;
        // FIFO: pick oldest queued item
        const next = [...state.items].reverse().find((x) => x.status === "queued");
        if (!next) return;

        set((s) => ({
          runningId: next.id,
          items: s.items.map((x) => (x.id === next.id ? { ...x, status: "running", error: undefined } : x)),
        }));

        let stopPumpingQueue = false;
        void (async () => {
          try {
            const res = await runner.upscaleImage({
              image_url: next.sourceUrl,
              scale: next.scale,
              creativity: next.creativity,
              parent_id: next.sourceRecordId,
              prompt: next.prompt,
            });
            const outUrl = res.data?.[0]?.url;
            if (!outUrl) {
              throw new Error("超分接口未返回图像 URL");
            }
            set((s) => ({
              runningId: null,
              items: s.items.map((x) =>
                x.id === next.id
                  ? {
                      ...x,
                      status: "done",
                      resultUrl: outUrl,
                      resultHistoryId: res.history_id,
                      error: undefined,
                      finishedAt: Date.now(),
                    }
                  : x
              ),
            }));
            dispatchHistoryRefresh();
            showToast(`Kandinsky-SR ×${next.scale} 超分完成，已写入画廊`, "ok", 2600);
          } catch (err) {
            const msg = err instanceof Error ? err.message : String(err);
            stopPumpingQueue = CLUSTER_BACKOFF_RE.test(msg);
            set((s) => ({
              runningId: null,
              items: s.items.map((x) =>
                x.id === next.id
                  ? {
                      ...x,
                      status: "error",
                      error: msg,
                      finishedAt: Date.now(),
                    }
                  : x
              ),
            }));
            showToast(`超分失败：${msg}`, "error", 3200);
          } finally {
            if (!stopPumpingQueue) {
              queueMicrotask(() => get().pump(runner));
            }
          }
        })();
      },
    }),
    {
      name: "ncnn-studio-upscale-queue-v1",
      partialize: (s) => ({
        items: s.items
          .slice(0, 30)
          .map((x) =>
            x.status === "running" || x.status === "queued"
              ? {
                  ...x,
                  status: "error" as const,
                  error: "页面刷新，未完成的超分任务已暂停，可手动重试",
                  finishedAt: x.finishedAt ?? Date.now(),
                }
              : x
          ),
      }),
    }
  )
);

/**
 * Helper selector to query per-image upscale state without bleeding status
 * from other images currently being upscaled in the background queue.
 */
export function selectUpscaleStateForImage(
  items: UpscaleQueueItem[],
  sourceUrl: string | null | undefined,
  sourceRecordId?: string | null
): {
  activeItem: UpscaleQueueItem | null;
  queuePosition: number;
  latestDoneItem: UpscaleQueueItem | null;
  totalActiveCount: number;
} {
  const activeFifo = [...items].reverse().filter((x) => x.status === "running" || x.status === "queued");
  const totalActiveCount = activeFifo.length;
  if (!sourceUrl && !sourceRecordId) {
    return { activeItem: null, queuePosition: 0, latestDoneItem: null, totalActiveCount };
  }
  const matches = (x: UpscaleQueueItem) =>
    (sourceUrl ? x.sourceUrl === sourceUrl : false) ||
    (sourceRecordId ? x.sourceRecordId === sourceRecordId : false);

  const activeIdx = activeFifo.findIndex(matches);
  const activeItem = activeIdx >= 0 ? activeFifo[activeIdx] : null;
  const latestDoneItem = items.find((x) => x.status === "done" && Boolean(x.resultUrl) && matches(x)) ?? null;

  return {
    activeItem,
    queuePosition: activeIdx >= 0 ? activeIdx + 1 : 0,
    latestDoneItem,
    totalActiveCount,
  };
}
