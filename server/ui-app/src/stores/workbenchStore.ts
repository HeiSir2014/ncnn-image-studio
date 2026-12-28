import { create } from "zustand";
import { persist } from "zustand/middleware";
import type { HistoryRecord, ParsedPngInfo, RecipeRecord, RefImageSlot } from "../api/types";
import { showToast } from "./toastStore";

export type StudioRoute =
  | "workbench"
  | "gallery"
  | "assets"
  | "faces"
  | "video"
  | "storyboard"
  | "tts"
  | "cutout"
  | "matrix"
  | "queue"
  | "nodes"
  | "settings"
  | "docs"
  | "legacy-3dbox";

export interface PromptHistoryEntry {
  id: string;
  text: string;
  ts: number;
  favorite?: boolean;
}

export interface OptimizeDiffState {
  before: string;
  after: string;
  negativeAfter?: string;
  reasoning?: string;
  searchUsed?: boolean;
  costCny?: number;
  durationMs?: number;
}

export interface StageState {
  activeRecordId: string | null;
  activeImageUrl: string | null;
  compareBeforeUrl: string | null;
  compareMode: boolean;
  zoom2x: boolean;
  liveStatus: string | null;
  liveJobId: string | null;
}

interface WorkbenchStoreState {
  route: StudioRoute;
  model: string;
  prompt: string;
  negativePrompt: string;
  aspectRatio: string;
  resolution: "512" | "1K" | "2K";
  useCustomSize: boolean;
  customWidth: number;
  customHeight: number;
  steps: number | null;
  cfg: number | null;
  seed: string;
  batch: number;
  loraPath: string | null;
  loraScale: number;
  srScale: 0 | 1 | 2 | 4;
  srCreativity: number;
  transparent: boolean;
  outputFormat: "png" | "jpeg" | "webp";
  refImages: RefImageSlot[];
  controlImageUrl: string | null;
  controlScale: number;
  parentId: string | null;

  promptHistory: PromptHistoryEntry[];
  lastOptimizeDiff: OptimizeDiffState | null;
  stage: StageState;
  leftPaneWidth: number;
  rightPaneWidth: number;
  rightPaneCollapsed: boolean;
  videoDraftFirstFrame: string | null;
  videoDraftPrompt: string;
  cutoutDraftImage: string | null;

  setRoute: (route: StudioRoute) => void;
  patch: (partial: Partial<WorkbenchStoreState>) => void;
  clearDraft: () => void;
  setStage: (partial: Partial<StageState>) => void;
  addRefImage: (slot: RefImageSlot) => void;
  removeRefImage: (id: string) => void;
  moveRefImage: (fromIndex: number, toIndex: number) => void;
  clearRefImages: () => void;
  pushPromptHistory: (prompt: string) => void;
  togglePromptFavorite: (id: string) => void;
  applyHistoryRecord: (rec: HistoryRecord) => void;
  sendToEdit: (imageUrl: string, parentId?: string, promptHint?: string) => void;
  sendToVideo: (imageUrl: string, promptHint?: string) => void;
  sendToCutout: (imageUrl: string) => void;
  applyRecipe: (recipe: RecipeRecord) => void;
  applyPngInfo: (info: ParsedPngInfo) => void;
}

export function routeFromPathname(pathname?: string): StudioRoute {
  const p = pathname ?? (typeof window !== "undefined" ? window.location.pathname : "/");
  if (p === "/gallery") return "gallery";
  if (p === "/assets") return "assets";
  if (p === "/faces") return "faces";
  if (p === "/video") return "video";
  if (p === "/storyboard") return "storyboard";
  if (p === "/tts") return "tts";
  if (p === "/cutout") return "cutout";
  if (p === "/matrix") return "matrix";
  if (p === "/queue") return "queue";
  if (p === "/nodes" || p === "/dashboard") return "nodes";
  if (p === "/settings" || p === "/models") return "settings";
  if (p === "/docs") return "docs";
  return "workbench";
}

const MAX_PERSISTED_DATA_URL_LEN = 65_536;

/**
 * Only persist URLs that survive a page reload (server /files/* paths, http(s) URLs,
 * or small inline data URLs). Ephemeral blob: URLs and huge data: blobs are excluded
 * so localStorage never overflows or shows broken images after refresh.
 */
export function isPersistableMediaUrl(url: string | null | undefined): url is string {
  if (!url || typeof url !== "string") return false;
  const trimmed = url.trim();
  if (!trimmed || trimmed.startsWith("blob:")) return false;
  if (trimmed.startsWith("data:") && trimmed.length > MAX_PERSISTED_DATA_URL_LEN) return false;
  return true;
}

export function sanitizePersistedRefImages(refs: RefImageSlot[]): RefImageSlot[] {
  return refs.filter((r) => isPersistableMediaUrl(r?.url)).slice(0, 10);
}

export const useWorkbenchStore = create<WorkbenchStoreState>()(
  persist(
    (set, get) => ({
      route: routeFromPathname(),
      model: "qwen-image-2.1-turbo",
      prompt: "",
      negativePrompt: "",
      aspectRatio: "3:4",
      resolution: "1K",
      useCustomSize: false,
      customWidth: 864,
      customHeight: 1152,
      steps: null,
      cfg: null,
      seed: "",
      batch: 1,
      loraPath: null,
      loraScale: 0.85,
      srScale: 0,
      srCreativity: 4,
      transparent: false,
      outputFormat: "png",
      refImages: [],
      controlImageUrl: null,
      controlScale: 1.0,
      parentId: null,

      promptHistory: [],
      lastOptimizeDiff: null,
      stage: {
        activeRecordId: null,
        activeImageUrl: null,
        compareBeforeUrl: null,
        compareMode: false,
        zoom2x: false,
        liveStatus: null,
        liveJobId: null,
      },
      leftPaneWidth: 320,
      rightPaneWidth: 288,
      rightPaneCollapsed: false,
      videoDraftFirstFrame: null,
      videoDraftPrompt: "",
      cutoutDraftImage: null,

      setRoute: (route) => {
        set({ route });
        if (typeof window !== "undefined") {
          const urlMap: Partial<Record<StudioRoute, string>> = {
            workbench: "/",
            gallery: "/gallery",
            assets: "/assets",
            faces: "/faces",
            video: "/video",
            storyboard: "/storyboard",
            tts: "/tts",
            cutout: "/cutout",
            matrix: "/matrix",
            queue: "/queue",
            nodes: "/nodes",
            settings: "/settings",
            docs: "/docs",
          };
          const nextPath = urlMap[route];
          if (nextPath && window.location.pathname !== nextPath) {
            window.history.pushState(null, "", nextPath);
          }
        }
      },

      patch: (partial) => set(partial),

      clearDraft: () => {
        set({
          prompt: "",
          negativePrompt: "",
          refImages: [],
          controlImageUrl: null,
          parentId: null,
          lastOptimizeDiff: null,
        });
        showToast("已清空工作台草稿与参考图", "info");
      },

      setStage: (partial) =>
        set((s) => ({
          stage: { ...s.stage, ...partial },
        })),

      addRefImage: (slot) =>
        set((s) => {
          if (s.refImages.length >= 10) return s;
          return { refImages: [...s.refImages, slot] };
        }),

      removeRefImage: (id) =>
        set((s) => ({
          refImages: s.refImages.filter((r) => r.id !== id),
        })),

      moveRefImage: (fromIndex, toIndex) =>
        set((s) => {
          if (fromIndex === toIndex || fromIndex < 0 || toIndex < 0 || fromIndex >= s.refImages.length || toIndex >= s.refImages.length) {
            return s;
          }
          const copy = [...s.refImages];
          const [item] = copy.splice(fromIndex, 1);
          copy.splice(toIndex, 0, item);
          return { refImages: copy };
        }),

      clearRefImages: () => set({ refImages: [], parentId: null }),

      pushPromptHistory: (prompt) => {
        const clean = prompt.trim();
        if (!clean) return;
        set((s) => {
          const existing = s.promptHistory.find((p) => p.text === clean);
          const rest = s.promptHistory.filter((p) => p.text !== clean);
          const entry: PromptHistoryEntry = existing
            ? { ...existing, ts: Date.now() }
            : { id: crypto.randomUUID(), text: clean, ts: Date.now(), favorite: false };
          return { promptHistory: [entry, ...rest].slice(0, 60) };
        });
      },

      togglePromptFavorite: (id) =>
        set((s) => ({
          promptHistory: s.promptHistory.map((p) => (p.id === id ? { ...p, favorite: !p.favorite } : p)),
        })),

      applyHistoryRecord: (rec) => {
        const cleanPrompt = rec.prompt.replace(/^\[超分[^\]]*\]\s*/g, "").trim();
        const isImageModel = rec.source !== "upscale" && rec.source !== "cutout" && rec.source !== "video" && rec.source !== "tts";
        set((s) => ({
          route: "workbench",
          model: isImageModel ? rec.model : s.model,
          prompt: cleanPrompt,
          negativePrompt: rec.negativePrompt ?? "",
          useCustomSize: rec.width > 0 && rec.height > 0,
          customWidth: rec.width > 0 ? Math.min(2048, rec.width) : s.customWidth,
          customHeight: rec.height > 0 ? Math.min(2048, rec.height) : s.customHeight,
          steps: rec.steps ?? null,
          seed: rec.seed ? String(rec.seed) : "",
          loraPath: rec.loraPath ?? null,
          loraScale: rec.loraScale ?? 0.85,
          refImages: rec.refFiles.map((f, idx) => ({
            id: `ref-${idx}-${f}`,
            url: `/files/refs/${f}`,
            name: f,
          })),
          parentId: null,
          stage: rec.files[0]
            ? {
                ...s.stage,
                activeRecordId: rec.id,
                activeImageUrl: `/files/${rec.files[0]}`,
                compareMode: false,
              }
            : s.stage,
        }));
        get().setRoute("workbench");
        showToast(`已复用参数与参考图（${rec.model}）`, "ok");
      },

      sendToEdit: (imageUrl, parentId, promptHint) => {
        const name = imageUrl.slice(imageUrl.lastIndexOf("/") + 1) || "ref.png";
        set((s) => ({
          refImages: [{ id: crypto.randomUUID(), url: imageUrl, name }],
          parentId: parentId ?? null,
          prompt: promptHint !== undefined ? promptHint : s.prompt,
          stage: {
            ...s.stage,
            compareBeforeUrl: imageUrl,
          },
        }));
        get().setRoute("workbench");
        showToast("已送入工作台参考槽，可直接输入编辑指令", "info");
      },

      sendToVideo: (imageUrl, promptHint) => {
        set((s) => ({
          videoDraftFirstFrame: imageUrl,
          videoDraftPrompt: promptHint !== undefined ? promptHint : s.videoDraftPrompt,
        }));
        get().setRoute("video");
        showToast("已设为 H3 视频首帧", "info");
      },

      sendToCutout: (imageUrl) => {
        set({ cutoutDraftImage: imageUrl });
        get().setRoute("cutout");
        showToast("已送入 BiRefNet 智能抠图", "info");
      },

      applyRecipe: (recipe) => {
        const sizeMatch = recipe.size.match(/^(\d+)\s*x\s*(\d+)$/i);
        set({
          model: recipe.model,
          prompt: recipe.prompt,
          negativePrompt: recipe.negativePrompt,
          useCustomSize: Boolean(sizeMatch),
          customWidth: sizeMatch ? Number(sizeMatch[1]) : 1024,
          customHeight: sizeMatch ? Number(sizeMatch[2]) : 1024,
          steps: recipe.steps,
          cfg: recipe.cfg,
          loraPath: recipe.loraPath,
          loraScale: recipe.loraScale ?? 0.85,
          srScale: (recipe.srScale === 1 || recipe.srScale === 2 || recipe.srScale === 4 ? recipe.srScale : 0) as 0 | 1 | 2 | 4,
          srCreativity: recipe.srCreativity,
          transparent: recipe.transparent,
        });
        get().setRoute("workbench");
        showToast(`已载入配方：${recipe.name}`, "ok");
      },

      applyPngInfo: (info) => {
        set((s) => ({
          prompt: info.prompt || s.prompt,
          negativePrompt: info.negativePrompt ?? s.negativePrompt,
          model: info.model || s.model,
          useCustomSize: Boolean(info.width && info.height),
          customWidth: info.width ?? s.customWidth,
          customHeight: info.height ?? s.customHeight,
          steps: info.steps ?? s.steps,
          cfg: info.cfg ?? s.cfg,
          seed: info.seed !== undefined ? String(info.seed) : s.seed,
          loraPath: info.loraPath ?? s.loraPath,
          loraScale: info.loraScale ?? s.loraScale,
          srScale: (info.srScale === 1 || info.srScale === 2 || info.srScale === 4 ? info.srScale : s.srScale) as 0 | 1 | 2 | 4,
          srCreativity: info.srCreativity ?? s.srCreativity,
        }));
      },
    }),
    {
      name: "ncnn-studio-workbench-v2",
      partialize: (s) => ({
        model: s.model,
        prompt: s.prompt,
        negativePrompt: s.negativePrompt,
        aspectRatio: s.aspectRatio,
        resolution: s.resolution,
        useCustomSize: s.useCustomSize,
        customWidth: s.customWidth,
        customHeight: s.customHeight,
        steps: s.steps,
        cfg: s.cfg,
        seed: s.seed,
        batch: s.batch,
        loraPath: s.loraPath,
        loraScale: s.loraScale,
        srScale: s.srScale,
        srCreativity: s.srCreativity,
        transparent: s.transparent,
        outputFormat: s.outputFormat,
        refImages: sanitizePersistedRefImages(s.refImages),
        controlImageUrl: isPersistableMediaUrl(s.controlImageUrl) ? s.controlImageUrl : null,
        controlScale: s.controlScale,
        promptHistory: s.promptHistory,
        leftPaneWidth: s.leftPaneWidth,
        rightPaneWidth: s.rightPaneWidth,
      }),
    }
  )
);
