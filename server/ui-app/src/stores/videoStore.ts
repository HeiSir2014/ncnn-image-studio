import { create } from "zustand";
import { persist } from "zustand/middleware";
import { api } from "../api/client";
import type { HistoryRecord } from "../api/types";
import {
  computeVideoRequestSignature,
  inferVideoSpecFromDimensions,
} from "../lib/generationGuard";
import { showToast } from "./toastStore";

export interface VideoRunnerAdapter {
  generateVideo: (payload: Record<string, unknown>) => Promise<{
    url?: string;
    filename?: string;
    history_id?: string;
    duration_ms?: number;
    data?: Array<{ url?: string }>;
  }>;
}

const defaultVideoRunner: VideoRunnerAdapter = {
  generateVideo: (payload) => api.generateVideo(payload),
};

export interface VideoStoreState {
  mode: "t2va" | "fl2va" | "ref2va";
  model: string;
  resolution: "360P" | "480P" | "720P" | "1080P";
  aspectRatio: string;
  useCustomSize: boolean;
  customWidth: number;
  customHeight: number;
  durationSec: number;
  prompt: string;
  seed: string;
  firstFrameUrl: string | null;
  lastFrameUrl: string | null;
  refImages: string[];
  refAudioUrl: string | null;

  activeVideoUrl: string | null;
  activeRecordId: string | null;
  generating: boolean;
  error: string | null;
  lastCompletedSignature: string | null;
  lastGeneratedAt: number | null;

  patch: (
    partial: Partial<
      Pick<
        VideoStoreState,
        | "mode"
        | "model"
        | "resolution"
        | "aspectRatio"
        | "useCustomSize"
        | "customWidth"
        | "customHeight"
        | "durationSec"
        | "prompt"
        | "seed"
        | "firstFrameUrl"
        | "lastFrameUrl"
        | "refImages"
        | "refAudioUrl"
        | "activeVideoUrl"
        | "activeRecordId"
        | "error"
      >
    >
  ) => void;

  getCurrentSignature: () => string;
  isDuplicateOfLastRun: () => boolean;
  loadFromHistoryRecord: (rec: HistoryRecord, opts?: { applyParams?: boolean }) => void;
  generate: (opts?: { forceDuplicate?: boolean; runner?: VideoRunnerAdapter }) => Promise<{
    status: "started_and_done" | "blocked_busy" | "blocked_duplicate" | "blocked_empty" | "error";
    url?: string;
    error?: string;
  }>;
}

function dispatchHistoryRefresh() {
  if (typeof window !== "undefined") {
    window.dispatchEvent(new CustomEvent("studio:history-refresh"));
  }
}

export const useVideoStore = create<VideoStoreState>()(
  persist(
    (set, get) => ({
      mode: "t2va",
      model: "minimax-h3-video",
      resolution: "720P",
      aspectRatio: "16:9",
      useCustomSize: false,
      customWidth: 1280,
      customHeight: 720,
      durationSec: 5.2,
      prompt: "",
      seed: "",
      firstFrameUrl: null,
      lastFrameUrl: null,
      refImages: [],
      refAudioUrl: null,

      activeVideoUrl: null,
      activeRecordId: null,
      generating: false,
      error: null,
      lastCompletedSignature: null,
      lastGeneratedAt: null,

      patch: (partial) => set(partial),

      getCurrentSignature: () => {
        const s = get();
        return computeVideoRequestSignature({
          model: s.model,
          mode: s.mode,
          prompt: s.prompt,
          resolution: s.resolution,
          aspectRatio: s.aspectRatio,
          useCustomSize: s.useCustomSize,
          customWidth: s.customWidth,
          customHeight: s.customHeight,
          durationSec: s.durationSec,
          seed: s.seed,
          firstFrameUrl: s.firstFrameUrl,
          lastFrameUrl: s.lastFrameUrl,
          refImages: s.refImages,
          refAudioUrl: s.refAudioUrl,
        });
      },

      isDuplicateOfLastRun: () => {
        const s = get();
        if (!s.lastCompletedSignature || !s.prompt.trim()) return false;
        return s.getCurrentSignature() === s.lastCompletedSignature;
      },

      loadFromHistoryRecord: (rec, opts = { applyParams: true }) => {
        const url = rec.files[0] ? `/files/${rec.files[0]}` : null;
        if (!opts.applyParams) {
          set({ activeVideoUrl: url, activeRecordId: rec.id, error: null });
          return;
        }
        const inferred = inferVideoSpecFromDimensions(rec.width, rec.height);
        const nextModel =
          rec.model === "minimax-h3-video-pika6" ? "minimax-h3-video-pika6" : "minimax-h3-video";
        const nextSeed = rec.seed && rec.seed > 0 ? String(rec.seed) : "";
        const nextPrompt = rec.prompt.trim();
        const cur = get();
        const nextSig = computeVideoRequestSignature({
          model: nextModel,
          mode: cur.mode,
          prompt: nextPrompt,
          resolution: inferred.resolution,
          aspectRatio: inferred.aspectRatio,
          useCustomSize: false,
          customWidth: rec.width > 0 ? rec.width : cur.customWidth,
          customHeight: rec.height > 0 ? rec.height : cur.customHeight,
          durationSec: cur.durationSec,
          seed: nextSeed,
          firstFrameUrl: cur.firstFrameUrl,
          lastFrameUrl: cur.lastFrameUrl,
          refImages: cur.refImages,
          refAudioUrl: cur.refAudioUrl,
        });
        set({
          activeVideoUrl: url,
          activeRecordId: rec.id,
          prompt: nextPrompt,
          model: nextModel,
          resolution: inferred.resolution,
          aspectRatio: inferred.aspectRatio,
          useCustomSize: false,
          customWidth: rec.width > 0 ? rec.width : 1280,
          customHeight: rec.height > 0 ? rec.height : 720,
          seed: nextSeed,
          error: null,
          lastCompletedSignature: nextSig,
        });
        showToast("已载入该视频的提示词与分辨率参数，可直接修改后再生成", "ok", 2600);
      },

      generate: async (opts) => {
        const s = get();
        if (!s.prompt.trim()) return { status: "blocked_empty" };
        if (s.generating) return { status: "blocked_busy" };

        const sig = s.getCurrentSignature();
        if (!opts?.forceDuplicate && s.lastCompletedSignature && sig === s.lastCompletedSignature) {
          return { status: "blocked_duplicate" };
        }

        const runner = opts?.runner ?? defaultVideoRunner;
        set({ generating: true, error: null });

        try {
          const payload: Record<string, unknown> = {
            model: s.model,
            mode: s.mode,
            prompt: s.prompt.trim(),
            resolution: s.resolution,
            aspect_ratio: s.aspectRatio,
            duration: s.durationSec,
          };
          if (s.useCustomSize && s.customWidth >= 256 && s.customHeight >= 256) {
            payload.size = `${Math.round(s.customWidth / 16) * 16}x${Math.round(s.customHeight / 16) * 16}`;
          }
          if (s.seed.trim()) payload.seed = Number(s.seed.trim());
          if (s.mode === "fl2va") {
            if (s.firstFrameUrl) payload.first_frame_url = s.firstFrameUrl;
            if (s.lastFrameUrl) payload.last_frame_url = s.lastFrameUrl;
          } else if (s.mode === "ref2va") {
            if (s.refImages.length > 0) payload.ref_image_urls = s.refImages;
            if (s.refAudioUrl) payload.ref_audio_url = s.refAudioUrl;
          }

          const res = await runner.generateVideo(payload);
          const url = res.url || res.data?.[0]?.url;
          set({
            activeVideoUrl: url ?? get().activeVideoUrl,
            activeRecordId: res.history_id ?? get().activeRecordId,
            lastCompletedSignature: sig,
            lastGeneratedAt: Date.now(),
            generating: false,
          });
          dispatchHistoryRefresh();
          showToast("H3 音画视频生成完成", "ok", 2600);
          return { status: "started_and_done", url };
        } catch (err) {
          const msg = err instanceof Error ? err.message : String(err);
          set({ generating: false, error: msg });
          return { status: "error", error: msg };
        }
      },
    }),
    {
      name: "ncnn-studio-video-v1",
      partialize: (s) => ({
        mode: s.mode,
        model: s.model,
        resolution: s.resolution,
        aspectRatio: s.aspectRatio,
        useCustomSize: s.useCustomSize,
        customWidth: s.customWidth,
        customHeight: s.customHeight,
        durationSec: s.durationSec,
        prompt: s.prompt,
        seed: s.seed,
        firstFrameUrl: s.firstFrameUrl,
        lastFrameUrl: s.lastFrameUrl,
        refImages: s.refImages,
        refAudioUrl: s.refAudioUrl,
        lastCompletedSignature: s.lastCompletedSignature,
      }),
    }
  )
);
