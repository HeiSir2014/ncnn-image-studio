import { useEffect, useMemo, useRef, useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import {
  AlertTriangle,
  CheckSquare,
  Dices,
  Download,
  Film,
  ImagePlus,
  Layers,
  PencilLine,
  Play,
  Scissors,
  SlidersHorizontal,
  Sparkles,
  Square,
  Upload,
  Wand2,
  X,
} from "lucide-react";
import { api, resolveMediaUrl, resolveThumbUrl } from "../api/client";
import type { HealthResponse, HistoryRecord } from "../api/types";
import { SmartImage } from "../components/SmartImage";
import { StudioVideoPlayer } from "../components/StudioVideoPlayer";
import { estimateVideoOutputDimensions } from "../lib/generationGuard";
import { formatRecordDimensionMeta } from "../lib/mediaMeta";
import {
  clampDimensionsToPixelBudget,
  computeVideoTrialClamp,
  getTrialMaxVideoPixels,
  isVideoDurationAllowed,
  isVideoResolutionAllowed,
  useTrialPolicyStore,
} from "../lib/trialPolicy";
import { showToast } from "../stores/toastStore";
import { useVideoStore } from "../stores/videoStore";
import { useWorkbenchStore } from "../stores/workbenchStore";

interface VideoPageProps {
  health?: HealthResponse;
  recentHistory: HistoryRecord[];
}

const DURATIONS = [
  { label: "2.3s (56f)", sec: 2.3 },
  { label: "3.0s (73f)", sec: 3.0 },
  { label: "3.7s (88f)", sec: 3.7 },
  { label: "5.2s (124f)", sec: 5.2 },
  { label: "6.6s (158f)", sec: 6.6 },
  { label: "10s (DPB)", sec: 10 },
  { label: "20s (DPB)", sec: 20 },
  { label: "30s (DPB)", sec: 30 },
  { label: "60s (DPB)", sec: 60 },
];

export function VideoPage({ health, recentHistory }: VideoPageProps) {
  const qc = useQueryClient();
  const wb = useWorkbenchStore();
  const video = useVideoStore();
  const trialPolicy = useTrialPolicyStore((s) => s.policy);

  // Proactively clamp persisted/default 720P & 5.2s to trial limits before user ever clicks Generate
  useEffect(() => {
    if (!trialPolicy) return;
    const clamp = computeVideoTrialClamp(
      {
        resolution: video.resolution,
        useCustomSize: video.useCustomSize,
        customWidth: video.customWidth,
        customHeight: video.customHeight,
        durationSec: video.durationSec,
      },
      trialPolicy,
      DURATIONS
    );
    if (clamp) {
      video.patch(clamp.patch);
    }
  }, [trialPolicy, video.resolution, video.durationSec, video.useCustomSize]);

  const firstInputRef = useRef<HTMLInputElement>(null);
  const lastInputRef = useRef<HTMLInputElement>(null);
  const refImgInputRef = useRef<HTMLInputElement>(null);
  const audioInputRef = useRef<HTMLInputElement>(null);

  const [optimizing, setOptimizing] = useState(false);
  const [concatSelected, setConcatSelected] = useState<string[]>([]);
  const [concatBusy, setConcatBusy] = useState(false);

  const { data: assetsData } = useQuery({
    queryKey: ["studio-assets"],
    queryFn: () => api.listStudioAssets(),
    staleTime: 30_000,
  });

  // Sync incoming Send-to-Video draft from Workbench/Assets/FloatingDirector
  useEffect(() => {
    if (wb.videoDraftFirstFrame || wb.videoDraftPrompt) {
      const updates: Partial<Parameters<typeof video.patch>[0]> = {};
      if (wb.videoDraftFirstFrame) {
        updates.firstFrameUrl = wb.videoDraftFirstFrame;
        updates.mode = "fl2va";
      }
      if (wb.videoDraftPrompt) {
        updates.prompt = wb.videoDraftPrompt;
      }
      video.patch(updates);
      wb.patch({ videoDraftFirstFrame: null, videoDraftPrompt: "" });
    }
  }, [wb.videoDraftFirstFrame, wb.videoDraftPrompt]);

  const videoHistory = useMemo(
    () => recentHistory.filter((r) => r.source === "video" && r.files.length > 0),
    [recentHistory]
  );

  const displayVideoUrl = video.activeVideoUrl;
  const activeHistoryRecord = useMemo(() => {
    if (video.activeRecordId) {
      const byId = videoHistory.find((r) => r.id === video.activeRecordId);
      if (byId) return byId;
    }
    if (displayVideoUrl) {
      const fname = displayVideoUrl.slice(displayVideoUrl.lastIndexOf("/") + 1);
      return videoHistory.find((r) => r.files.includes(fname)) ?? null;
    }
    return null;
  }, [video.activeRecordId, displayVideoUrl, videoHistory]);

  const videoAvailable = Boolean(health?.videoAvailable ?? health?.cluster?.videoAvailable);
  const estimatedDims = useMemo(
    () => estimateVideoOutputDimensions(video.resolution, video.aspectRatio),
    [video.resolution, video.aspectRatio]
  );
  const isDuplicateParams = video.isDuplicateOfLastRun();

  const uploadMedia = async (file: File): Promise<string> => {
    const res = await api.uploadRefFile(file);
    return res.url;
  };

  const handleOptimize = async () => {
    if (!video.prompt.trim() || optimizing) return;
    setOptimizing(true);
    video.patch({ error: null });
    try {
      const res = await api.optimizeVideoPrompt({
        prompt: video.prompt.trim(),
        model: video.model,
        mode: video.mode,
        resolution: video.resolution,
        language: "zh",
        first_frame_url: video.firstFrameUrl ?? undefined,
        last_frame_url: video.lastFrameUrl ?? undefined,
        ref_image_urls: video.refImages.length > 0 ? video.refImages : undefined,
      });
      if (!res.prompt.trim()) {
        throw new Error("DeepSeek 未返回有效的视频提示词");
      }
      video.patch({ prompt: res.prompt });
      const summary = [res.camera_move, res.audio_summary].filter(Boolean).join(" · ");
      showToast(summary ? `视频词润色完成（${summary}）` : "DeepSeek 视频提示词润色完成", "ok", 2800);
    } catch (err) {
      video.patch({ error: err instanceof Error ? err.message : String(err) });
    } finally {
      setOptimizing(false);
    }
  };

  const handleGenerate = async () => {
    if (!video.prompt.trim() || video.generating) return;
    if (trialPolicy) {
      const clamp = computeVideoTrialClamp(
        {
          resolution: video.resolution,
          useCustomSize: video.useCustomSize,
          customWidth: video.customWidth,
          customHeight: video.customHeight,
          durationSec: video.durationSec,
        },
        trialPolicy,
        DURATIONS
      );
      if (clamp) {
        video.patch(clamp.patch);
        showToast(`公网试用已自动适配：${clamp.reasons.join("；")}`, "info", 3200);
      }
    }
    if (isDuplicateParams) {
      const ok = confirm(
        "当前提示词、分辨率与参数与上一条已生成视频完全一致。\n\n如需微调请先修改提示词 / 清晰度 / 随机种子；确定仍要重复生成吗？"
      );
      if (!ok) return;
      const res = await video.generate({ forceDuplicate: true });
      if (res.status === "started_and_done") {
        void qc.invalidateQueries({ queryKey: ["history"] });
      }
      return;
    }
    const res = await video.generate();
    if (res.status === "started_and_done") {
      void qc.invalidateQueries({ queryKey: ["history"] });
    }
  };

  /**
   * Client-side zero-ffmpeg last-frame extraction fallback via hidden HTML5 <video> + <canvas>.
   * Ensures seamless shot chaining works even when the gateway has no ffmpeg installed.
   */
  const extractLastFrameClientSide = async (videoUrl: string): Promise<string | null> => {
    const el = document.createElement("video");
    el.crossOrigin = "anonymous";
    el.muted = true;
    el.preload = "auto";
    el.src = resolveMediaUrl(videoUrl);

    await new Promise<void>((resolve, reject) => {
      const cleanup = () => {
        el.onloadedmetadata = null;
        el.onerror = null;
      };
      el.onloadedmetadata = () => {
        cleanup();
        resolve();
      };
      el.onerror = () => {
        cleanup();
        reject(new Error("浏览器加载视频元数据失败"));
      };
    });

    const targetTime = Number.isFinite(el.duration) && el.duration > 0.15 ? Math.max(0, el.duration - 0.12) : 0;
    await new Promise<void>((resolve) => {
      el.onseeked = () => {
        el.onseeked = null;
        resolve();
      };
      el.currentTime = targetTime;
    });

    const w = el.videoWidth || 1280;
    const h = el.videoHeight || 720;
    const canvas = document.createElement("canvas");
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext("2d");
    if (!ctx) return null;
    ctx.drawImage(el, 0, 0, w, h);
    const blob = await new Promise<Blob | null>((resolve) => canvas.toBlob(resolve, "image/png"));
    if (!blob) return null;
    const file = new File([blob], `last_frame_${Date.now()}.png`, { type: "image/png" });
    const uploaded = await api.uploadRefFile(file);
    return uploaded.url;
  };

  const handleExtractLastFrame = async () => {
    if (!displayVideoUrl) return;
    video.patch({ error: null });
    try {
      // Prefer zero-server-CPU browser-native extraction first; fall back to server endpoint if browser codec fails
      let frameUrl: string | null = null;
      try {
        frameUrl = await extractLastFrameClientSide(displayVideoUrl);
      } catch {
        const res = await api.extractVideoLastFrame(displayVideoUrl);
        frameUrl = res.url ?? null;
      }
      if (frameUrl) {
        video.patch({ firstFrameUrl: frameUrl, mode: "fl2va" });
        showToast("已提取尾帧并载入首尾帧续拍模式", "ok");
      }
    } catch (err) {
      video.patch({ error: err instanceof Error ? err.message : String(err) });
    }
  };

  const handleConcat = async () => {
    if (concatSelected.length < 2 || concatBusy) return;
    setConcatBusy(true);
    video.patch({ error: null });
    try {
      const res = await api.concatVideos(concatSelected);
      if (res.url) {
        video.patch({ activeVideoUrl: res.url, activeRecordId: null });
        setConcatSelected([]);
        showToast(`已无损拼接 ${concatSelected.length} 段视频`, "ok");
      }
    } catch (err) {
      video.patch({ error: err instanceof Error ? err.message : String(err) });
    } finally {
      setConcatBusy(false);
    }
  };

  return (
    <div className="flex min-h-0 flex-1 flex-col overflow-y-auto lg:flex-row lg:overflow-hidden">
      {/* Left Video Control Inspector */}
      <aside className="order-2 w-full shrink-0 space-y-4 border-t border-[var(--border-hairline)] bg-[var(--bg-panel)] p-4 lg:order-none lg:w-84 lg:overflow-y-auto lg:border-r lg:border-t-0">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-2">
            <Film className="h-4 w-4 text-[var(--accent)]" />
            <h1 className="text-sm font-semibold">H3 音画同步视频工坊</h1>
          </div>
          <span
            className={`font-mono-num rounded px-1.5 py-0.5 text-[10px] font-medium ${
              videoAvailable
                ? "bg-[var(--ok-soft)] text-[var(--ok)]"
                : "bg-[var(--warn-soft)] text-[var(--warn)]"
            }`}
          >
            {videoAvailable ? "H3 在线" : "节点离线"}
          </span>
        </div>

        {/* Mode Tabs */}
        <div className="grid grid-cols-3 gap-1 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-1 text-xs">
          {(
            [
              { id: "t2va", label: "文生音画" },
              { id: "fl2va", label: "首尾帧" },
              { id: "ref2va", label: "角色参考" },
            ] as const
          ).map((m) => (
            <button
              key={m.id}
              type="button"
              onClick={() => video.patch({ mode: m.id })}
              className={`rounded-md py-1.5 font-medium transition-colors ${
                video.mode === m.id
                  ? "bg-[var(--accent)] text-white"
                  : "text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
              }`}
            >
              {m.label}
            </button>
          ))}
        </div>

        {/* Model & Specs */}
        <div className="grid grid-cols-2 gap-2 text-xs">
          <label className="col-span-2 space-y-1">
            <span className="text-[11px] text-[var(--ink-secondary)]">视频引擎</span>
            <select
              value={video.model}
              onChange={(e) => video.patch({ model: e.target.value })}
              className="w-full rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2.5 py-1.5 text-xs"
            >
              <option value="minimax-h3-video">H3 标准（8步全模式）</option>
              <option value="minimax-h3-video-pika6">H3 Pika6（6步极速 · Ref2VA）</option>
            </select>
          </label>
          <label className="col-span-2 space-y-1">
            <span className="text-[11px] text-[var(--ink-secondary)]">时长 / 帧数</span>
            <select
              value={video.durationSec}
              onChange={(e) => video.patch({ durationSec: Number(e.target.value) })}
              className="font-mono-num w-full rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2.5 py-1.5 text-xs"
            >
              {DURATIONS.map((d) => {
                const allowed = isVideoDurationAllowed(d.sec, trialPolicy);
                return (
                  <option key={d.sec} value={d.sec} disabled={!allowed}>
                    {d.label}
                    {!allowed ? "（超出试用上限）" : ""}
                  </option>
                );
              })}
            </select>
          </label>
        </div>

        {/* Resolution, Aspect Ratio & Optional Exact Custom Pixel Dimensions */}
        <div className="space-y-2">
          <div className="flex items-center justify-between gap-2">
            <span className="text-[11px] font-medium text-[var(--ink-secondary)]">
              {trialPolicy
                ? `输出清晰度（试用最高 ${trialPolicy.maxVideoRes} · ≤ ${trialPolicy.maxVideoFrames} 帧）`
                : "输出清晰度（720P/1080P 自动 RelayVSR 2x）"}
            </span>
            <span className="font-mono-num text-[10px] text-[var(--accent)]">
              {video.useCustomSize
                ? `${video.customWidth}×${video.customHeight}`
                : `${estimatedDims.width}×${estimatedDims.height}`}
            </span>
          </div>
          <div className="grid grid-cols-4 gap-1">
            {(["360P", "480P", "720P", "1080P"] as const).map((r) => {
              const allowed = isVideoResolutionAllowed(r, trialPolicy);
              return (
                <button
                  key={r}
                  type="button"
                  disabled={!allowed}
                  title={allowed ? undefined : `公网试用最高支持 ${trialPolicy?.maxVideoRes ?? "480P"}（暂不启用 2x 超分）`}
                  onClick={() => {
                    if (!allowed) return;
                    video.patch({ resolution: r, useCustomSize: false });
                  }}
                  className={`font-mono-num rounded border py-1 text-[11px] font-medium disabled:cursor-not-allowed disabled:opacity-40 ${
                    !video.useCustomSize && video.resolution === r
                      ? "border-[var(--accent)] bg-[var(--accent)] text-white"
                      : "border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--ink-secondary)]"
                  }`}
                >
                  {r}
                </button>
              );
            })}
          </div>
          <div className="grid grid-cols-5 gap-1">
            {["16:9", "9:16", "4:3", "3:4", "1:1"].map((ar) => (
              <button
                key={ar}
                type="button"
                onClick={() => video.patch({ aspectRatio: ar, useCustomSize: false })}
                className={`font-mono-num rounded border py-1 text-[10px] font-medium ${
                  !video.useCustomSize && video.aspectRatio === ar
                    ? "border-[var(--accent-border)] bg-[var(--accent-soft)] text-[var(--accent)]"
                    : "border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--ink-secondary)]"
                }`}
              >
                {ar}
              </button>
            ))}
          </div>

          <div className="rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-2">
            <label className="flex cursor-pointer items-center justify-between text-[11px]">
              <span className="inline-flex items-center gap-1.5 text-[var(--ink-secondary)]">
                <SlidersHorizontal className="h-3 w-3" />
                自定义输出分辨率（宽×高）
              </span>
              <input
                type="checkbox"
                checked={video.useCustomSize}
                onChange={(e) => video.patch({ useCustomSize: e.target.checked })}
                className="accent-[var(--accent)]"
              />
            </label>
            {video.useCustomSize && (
              <div className="mt-2 space-y-2">
                <div className="grid grid-cols-2 gap-2">
                  <label className="space-y-0.5 text-[10px] text-[var(--ink-muted)]">
                    <span>宽度 W (16 倍数)</span>
                    <input
                      type="number"
                      min={256}
                      max={trialPolicy ? 896 : 1920}
                      step={16}
                      value={video.customWidth}
                      onChange={(e) => video.patch({ customWidth: Number(e.target.value) || 832 })}
                      className="font-mono-num w-full rounded border border-[var(--border-hairline)] bg-[var(--bg-panel)] px-2 py-1 text-xs text-[var(--ink-primary)]"
                    />
                  </label>
                  <label className="space-y-0.5 text-[10px] text-[var(--ink-muted)]">
                    <span>高度 H (16 倍数)</span>
                    <input
                      type="number"
                      min={256}
                      max={trialPolicy ? 896 : 1920}
                      step={16}
                      value={video.customHeight}
                      onChange={(e) => video.patch({ customHeight: Number(e.target.value) || 480 })}
                      className="font-mono-num w-full rounded border border-[var(--border-hairline)] bg-[var(--bg-panel)] px-2 py-1 text-xs text-[var(--ink-primary)]"
                    />
                  </label>
                </div>
                {trialPolicy && video.customWidth * video.customHeight > getTrialMaxVideoPixels(trialPolicy) && (() => {
                  const [cw, ch] = clampDimensionsToPixelBudget(
                    video.customWidth,
                    video.customHeight,
                    getTrialMaxVideoPixels(trialPolicy),
                    16
                  );
                  return (
                    <div className="flex items-center justify-between gap-2 rounded border border-[var(--warn)]/45 bg-[var(--warn-soft)] px-2 py-1 text-[10px] text-[var(--ink-primary)]">
                      <span>超出试用 {trialPolicy.maxVideoRes} 上限</span>
                      <button
                        type="button"
                        onClick={() => video.patch({ customWidth: cw, customHeight: ch })}
                        className="rounded bg-[var(--accent)] px-1.5 py-0.5 font-medium text-white"
                      >
                        适配为 {cw}×{ch}
                      </button>
                    </div>
                  );
                })()}
              </div>
            )}
          </div>
        </div>

        {/* Mode-specific Media Inputs */}
        {video.mode === "fl2va" && (
          <div className="grid grid-cols-2 gap-2 border-t border-[var(--border-hairline)] pt-3">
            <div className="space-y-1">
              <div className="flex items-center justify-between text-[11px]">
                <span className="text-[var(--ink-secondary)]">首帧图</span>
                {video.firstFrameUrl && (
                  <button
                    type="button"
                    onClick={() => video.patch({ firstFrameUrl: null })}
                    className="text-[var(--danger)]"
                  >
                    清除
                  </button>
                )}
              </div>
              <button
                type="button"
                onClick={() => firstInputRef.current?.click()}
                onDragOver={(e) => {
                  if (e.dataTransfer.types.includes("Files")) e.preventDefault();
                }}
                onDrop={(e) => {
                  e.preventDefault();
                  const f = Array.from(e.dataTransfer.files ?? []).find((x) => x.type.startsWith("image/"));
                  if (f) void uploadMedia(f).then((url) => video.patch({ firstFrameUrl: url }));
                }}
                className="flex aspect-video w-full items-center justify-center overflow-hidden rounded-md border border-dashed border-[var(--border-strong)] bg-[var(--bg-stage)] hover:border-[var(--accent)]"
              >
                {video.firstFrameUrl ? (
                  <SmartImage
                    src={resolveThumbUrl(video.firstFrameUrl)}
                    fallbackSrc={resolveMediaUrl(video.firstFrameUrl)}
                    alt="First frame"
                    className="h-full w-full object-cover"
                  />
                ) : (
                  <Upload className="h-4 w-4 text-[var(--ink-muted)]" />
                )}
              </button>
              <input
                ref={firstInputRef}
                type="file"
                accept="image/*"
                className="hidden"
                onChange={(e) => {
                  const f = e.target.files?.[0];
                  if (f) void uploadMedia(f).then((url) => video.patch({ firstFrameUrl: url }));
                }}
              />
            </div>

            <div className="space-y-1">
              <div className="flex items-center justify-between text-[11px]">
                <span className="text-[var(--ink-secondary)]">尾帧图（可选）</span>
                {video.lastFrameUrl && (
                  <button
                    type="button"
                    onClick={() => video.patch({ lastFrameUrl: null })}
                    className="text-[var(--danger)]"
                  >
                    清除
                  </button>
                )}
              </div>
              <button
                type="button"
                onClick={() => lastInputRef.current?.click()}
                onDragOver={(e) => {
                  if (e.dataTransfer.types.includes("Files")) e.preventDefault();
                }}
                onDrop={(e) => {
                  e.preventDefault();
                  const f = Array.from(e.dataTransfer.files ?? []).find((x) => x.type.startsWith("image/"));
                  if (f) void uploadMedia(f).then((url) => video.patch({ lastFrameUrl: url }));
                }}
                className="flex aspect-video w-full items-center justify-center overflow-hidden rounded-md border border-dashed border-[var(--border-strong)] bg-[var(--bg-stage)] hover:border-[var(--accent)]"
              >
                {video.lastFrameUrl ? (
                  <SmartImage
                    src={resolveThumbUrl(video.lastFrameUrl)}
                    fallbackSrc={resolveMediaUrl(video.lastFrameUrl)}
                    alt="Last frame"
                    className="h-full w-full object-cover"
                  />
                ) : (
                  <Upload className="h-4 w-4 text-[var(--ink-muted)]" />
                )}
              </button>
              <input
                ref={lastInputRef}
                type="file"
                accept="image/*"
                className="hidden"
                onChange={(e) => {
                  const f = e.target.files?.[0];
                  if (f) void uploadMedia(f).then((url) => video.patch({ lastFrameUrl: url }));
                }}
              />
            </div>
          </div>
        )}

        {video.mode === "ref2va" && (
          <div className="space-y-2 border-t border-[var(--border-hairline)] pt-3">
            <div className="flex items-center justify-between text-xs">
              <span className="font-medium text-[var(--ink-primary)]">
                角色 / 场景参考图 ({video.refImages.length}/5)
              </span>
              <button
                type="button"
                onClick={() => refImgInputRef.current?.click()}
                className="text-[11px] text-[var(--accent)] hover:underline"
              >
                + 上传
              </button>
              <input
                ref={refImgInputRef}
                type="file"
                accept="image/*"
                multiple
                className="hidden"
                onChange={(e) => {
                  const files = Array.from(e.target.files ?? []).slice(0, 5 - video.refImages.length);
                  void Promise.all(files.map(uploadMedia)).then((urls) =>
                    video.patch({ refImages: [...video.refImages, ...urls] })
                  );
                }}
              />
            </div>
            {(assetsData?.items ?? []).length > 0 && (
              <div className="flex flex-wrap gap-1">
                {(assetsData?.items ?? []).slice(0, 6).map((a) => (
                  <button
                    key={a.id}
                    type="button"
                    onClick={() => {
                      if (!video.refImages.includes(a.imageUrl) && video.refImages.length < 5) {
                        video.patch({ refImages: [...video.refImages, a.imageUrl] });
                      }
                    }}
                    className="rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 py-0.5 text-[10px] text-[var(--ink-secondary)] hover:border-[var(--accent)] hover:text-[var(--accent)]"
                  >
                    + @{a.name}
                  </button>
                ))}
              </div>
            )}
            {video.refImages.length > 0 && (
              <div className="grid grid-cols-3 gap-1.5">
                {video.refImages.map((u, idx) => (
                  <div
                    key={u}
                    className="relative aspect-square overflow-hidden rounded border border-[var(--border-hairline)]"
                  >
                    <SmartImage
                      src={resolveThumbUrl(u)}
                      fallbackSrc={resolveMediaUrl(u)}
                      alt={`Ref ${idx + 1}`}
                      className="h-full w-full object-cover"
                    />
                    <button
                      type="button"
                      onClick={() => video.patch({ refImages: video.refImages.filter((x) => x !== u) })}
                      className="absolute right-1 top-1 rounded bg-black/75 p-0.5 text-white"
                      aria-label="移除参考图"
                    >
                      <X className="h-2.5 w-2.5" />
                    </button>
                  </div>
                ))}
              </div>
            )}
            <div className="flex items-center justify-between rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2.5 py-1.5 text-[11px]">
              <span className="truncate text-[var(--ink-secondary)]">
                {video.refAudioUrl ? `参考音色已挂载` : "参考音频（可选声纹克隆）"}
              </span>
              <input
                ref={audioInputRef}
                type="file"
                accept="audio/*"
                className="hidden"
                onChange={(e) => {
                  const f = e.target.files?.[0];
                  if (f) void uploadMedia(f).then((url) => video.patch({ refAudioUrl: url }));
                }}
              />
              <button
                type="button"
                onClick={() => audioInputRef.current?.click()}
                className="text-[var(--accent)] hover:underline"
              >
                {video.refAudioUrl ? "更换" : "上传音频"}
              </button>
            </div>
          </div>
        )}

        <div className="space-y-1 text-xs">
          <div className="flex items-center justify-between">
            <span className="text-[11px] text-[var(--ink-secondary)]">随机种子 Seed（留空随机）</span>
            <button
              type="button"
              onClick={() => video.patch({ seed: String(Math.floor(Math.random() * 899999 + 100000)) })}
              className="inline-flex items-center gap-1 text-[10px] text-[var(--accent)] hover:underline"
            >
              <Dices className="h-3 w-3" />
              随机换一个
            </button>
          </div>
          <input
            type="text"
            value={video.seed}
            onChange={(e) => video.patch({ seed: e.target.value.replace(/[^\d]/g, "") })}
            placeholder="自动随机"
            className="font-mono-num w-full rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2.5 py-1.5 text-xs"
          />
        </div>
      </aside>

      {/* Center Video Player + Director Prompt */}
      <main className="order-1 flex min-w-0 shrink-0 flex-col lg:order-none lg:flex-1 lg:overflow-hidden">
        <div className="relative flex min-h-[34dvh] flex-1 flex-col items-center justify-center bg-[var(--bg-stage)] p-4 lg:min-h-0">
          {video.generating && (
            <div className="mb-3 inline-flex items-center gap-2 rounded-full border border-[var(--accent-border)] bg-[var(--accent-soft)] px-3.5 py-1 text-xs font-medium text-[var(--accent)]">
              <span className="h-2 w-2 animate-pulse rounded-full bg-[var(--accent)]" />
              H3 视频正在后台渲染中（已锁定防重复提交，可切换页面浏览）…
            </div>
          )}

          {displayVideoUrl ? (
            <StudioVideoPlayer
              key={displayVideoUrl}
              src={displayVideoUrl}
              className="max-h-full w-full max-w-4xl"
              onCaptureFrameToEdit={(uploadedUrl) => {
                wb.appendRefImage(uploadedUrl, { navigate: true });
              }}
              captureFrameLabel="抽帧送工作台"
            />
          ) : (
            <div className="flex max-w-md flex-col items-center gap-2 text-center">
              <Film className="h-9 w-9 text-[var(--ink-muted)]" />
              <p className="text-sm font-semibold text-[var(--ink-primary)]">H3 原生音画视频舞台</p>
              <p className="text-xs text-[var(--ink-secondary)]">
                支持 2.3s ~ 60s Codec-Native DPB 长视频、原生环境音与中文对白、RelayVSR 2x 1080P 超清直出。
              </p>
            </div>
          )}

          {displayVideoUrl && (
            <div className="mt-3 flex flex-wrap items-center justify-center gap-2">
              {activeHistoryRecord && (
                <button
                  type="button"
                  onClick={() => video.loadFromHistoryRecord(activeHistoryRecord, { applyParams: true })}
                  className="inline-flex items-center gap-1.5 rounded-md border border-[var(--accent-border)] bg-[var(--accent-soft)] px-3 py-1.5 text-xs font-medium text-[var(--accent)] hover:bg-[var(--accent)] hover:text-white"
                >
                  <PencilLine className="h-3.5 w-3.5" />
                  载入此成片提示词与参数编辑
                </button>
              )}
              <button
                type="button"
                onClick={() => void handleExtractLastFrame()}
                className="inline-flex items-center gap-1.5 rounded-md border border-[var(--border-strong)] bg-[var(--bg-panel)] px-3 py-1.5 text-xs font-medium text-[var(--ink-primary)] hover:border-[var(--accent)] hover:text-[var(--accent)]"
              >
                <ImagePlus className="h-3.5 w-3.5" />
                提取尾帧继续拍（无缝续镜）
              </button>
              <a
                href={resolveMediaUrl(displayVideoUrl)}
                download
                className="inline-flex items-center gap-1.5 rounded-md border border-[var(--border-hairline)] bg-[var(--bg-panel)] px-3 py-1.5 text-xs text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
              >
                <Download className="h-3.5 w-3.5" />
                下载视频
              </a>
            </div>
          )}
        </div>

        {/* Bottom Director Prompt Composer */}
        <div className="shrink-0 space-y-2 border-t border-[var(--border-hairline)] bg-[var(--bg-panel)] p-3">
          {video.error && (
            <div className="rounded-md border border-[var(--danger)]/40 bg-[var(--danger-soft)] px-3 py-1.5 text-xs text-[var(--danger)]">
              {video.error}
            </div>
          )}

          {isDuplicateParams && !video.generating && (
            <div
              data-testid="video-duplicate-guard"
              className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-amber-500/35 bg-amber-500/10 px-3 py-1.5 text-[11px] text-amber-600 dark:text-amber-300"
            >
              <span className="inline-flex items-center gap-1.5">
                <AlertTriangle className="h-3.5 w-3.5 shrink-0" />
                当前提示词与参数与上一条已生成视频完全一致（已开启防误点重复生成保护）
              </span>
              <button
                type="button"
                onClick={() => video.patch({ seed: String(Math.floor(Math.random() * 899999 + 100000)) })}
                className="inline-flex items-center gap-1 rounded-md border border-amber-500/40 bg-amber-500/15 px-2 py-0.5 text-[11px] font-medium hover:bg-amber-500/25"
              >
                <Dices className="h-3 w-3" />
                换随机 Seed 再拍
              </button>
            </div>
          )}

          <div className="flex flex-wrap items-center justify-between gap-2 text-[11px]">
            <div className="flex items-center gap-1.5">
              <button
                type="button"
                onClick={() => video.patch({ prompt: `${video.prompt}${video.prompt ? " || " : ""}` })}
                className="font-mono-num rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 py-0.5 text-[var(--ink-secondary)] hover:text-[var(--accent)]"
              >
                + 插入 || 多镜节拍
              </button>
              <button
                type="button"
                onClick={() => video.patch({ prompt: `${video.prompt}${video.prompt ? " " : ""}1w: ` })}
                className="font-mono-num rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 py-0.5 text-[var(--ink-secondary)] hover:text-[var(--accent)]"
              >
                + 1w: 切镜前缀
              </button>
            </div>
            <span className="text-[var(--ink-muted)]">支持中/英镜头运镜、环境音与角色对白描述</span>
          </div>

          <div className="flex flex-col gap-2 sm:flex-row">
            <textarea
              rows={3}
              value={video.prompt}
              onChange={(e) => video.patch({ prompt: e.target.value })}
              placeholder="描述镜头运动、人物动作、环境声效与对白… 长视频可用 || 分隔不同时间窗口镜头"
              className="flex-1 resize-none rounded-lg border border-[var(--border-strong)] bg-[var(--bg-surface)] px-3 py-2 text-xs text-[var(--ink-primary)] outline-none focus:border-[var(--accent)]"
            />
            <div className="flex shrink-0 flex-row gap-1.5 sm:w-40 sm:flex-col">
              <button
                type="button"
                disabled={!video.prompt.trim() || optimizing || !health?.deepseekConfigured}
                onClick={() => void handleOptimize()}
                className="inline-flex flex-1 items-center justify-center gap-1.5 rounded-lg border border-[var(--border-strong)] bg-[var(--bg-surface)] px-3 py-2 text-xs font-medium text-[var(--ink-primary)] hover:border-[var(--accent)] disabled:opacity-40 sm:flex-none"
              >
                <Wand2 className={`h-3.5 w-3.5 ${optimizing ? "animate-spin" : ""}`} />
                {optimizing ? "润色中…" : "导演润色"}
              </button>
              <button
                type="button"
                disabled={!video.prompt.trim() || video.generating || !videoAvailable}
                onClick={() => void handleGenerate()}
                className={`inline-flex flex-1 items-center justify-center gap-1.5 rounded-lg px-3 py-2.5 text-xs font-semibold transition-colors disabled:opacity-40 ${
                  isDuplicateParams && !video.generating
                    ? "border border-amber-500/50 bg-amber-500/15 text-amber-600 hover:bg-amber-500/25 dark:text-amber-300"
                    : "bg-[var(--accent)] text-white hover:bg-[var(--accent-hover)]"
                }`}
              >
                <Sparkles className="h-3.5 w-3.5" />
                {video.generating
                  ? "渲染中…"
                  : isDuplicateParams
                    ? "参数未改 · 再次生成"
                    : "生成音画视频"}
              </button>
            </div>
          </div>
        </div>
      </main>

      {/* Right Video Clips & Lossless Concat Strip */}
      <aside className="order-3 flex w-full shrink-0 flex-col border-t border-[var(--border-hairline)] bg-[var(--bg-panel)] xl:order-none xl:w-72 xl:border-l xl:border-t-0">
        <div className="flex items-center justify-between border-b border-[var(--border-hairline)] px-3 py-2">
          <span className="text-xs font-semibold">视频成片与拼接 ({videoHistory.length})</span>
          {concatSelected.length >= 2 && (
            <button
              type="button"
              disabled={concatBusy}
              onClick={() => void handleConcat()}
              className="inline-flex items-center gap-1 rounded bg-[var(--accent)] px-2 py-0.5 text-[10px] font-semibold text-white disabled:opacity-40"
            >
              <Scissors className="h-3 w-3" />
              {concatBusy ? "拼接中…" : `拼接 ${concatSelected.length} 段`}
            </button>
          )}
        </div>
        <div className="min-h-0 flex-1 space-y-2 overflow-y-auto p-2.5">
          {videoHistory.length === 0 ? (
            <div className="py-10 text-center text-xs text-[var(--ink-muted)]">
              <Layers className="mx-auto mb-2 h-6 w-6 opacity-40" />
              暂无历史视频片段
            </div>
          ) : (
            videoHistory.map((rec) => {
              const url = `/files/${rec.files[0]}`;
              const checked = concatSelected.includes(url);
              return (
                <div
                  key={rec.id}
                  onClick={() => {
                    // Auto-populate prompt & params if composer is currently blank; otherwise preview without wiping draft
                    video.loadFromHistoryRecord(rec, { applyParams: !video.prompt.trim() });
                  }}
                  className={`group cursor-pointer overflow-hidden rounded-xl border transition-colors ${
                    displayVideoUrl === url
                      ? "border-[var(--accent)] bg-[var(--accent-soft)] ring-1 ring-[var(--accent)]"
                      : "border-[var(--border-hairline)] bg-[var(--bg-surface)] hover:border-[var(--border-strong)]"
                  }`}
                >
                  <div className="relative aspect-video bg-[var(--bg-stage)]">
                    <SmartImage
                      src={resolveThumbUrl(url)}
                      alt={rec.prompt}
                      className="h-full w-full object-cover transition-transform duration-200 group-hover:scale-[1.02]"
                      fallbackIcon={<Film className="h-5 w-5 opacity-40" />}
                    />
                    <span
                      aria-hidden="true"
                      className="pointer-events-none absolute inset-0 flex items-center justify-center bg-black/15"
                    >
                      <span className="flex h-8 w-8 items-center justify-center rounded-full bg-black/65 text-white shadow backdrop-blur-sm">
                        <Play className="ml-0.5 h-3.5 w-3.5 fill-current" />
                      </span>
                    </span>
                    <div className="absolute right-1.5 top-1.5 flex items-center gap-1">
                      <button
                        type="button"
                        onClick={(e) => {
                          e.stopPropagation();
                          video.loadFromHistoryRecord(rec, { applyParams: true });
                        }}
                        title="载入该视频的提示词与分辨率参数进行编辑"
                        className="inline-flex items-center gap-0.5 rounded bg-black/75 px-1.5 py-0.5 text-[10px] font-medium text-white backdrop-blur hover:bg-[var(--accent)]"
                      >
                        <PencilLine className="h-2.5 w-2.5" />
                        编辑
                      </button>
                      <button
                        type="button"
                        onClick={(e) => {
                          e.stopPropagation();
                          setConcatSelected((prev) =>
                            prev.includes(url) ? prev.filter((x) => x !== url) : [...prev, url]
                          );
                        }}
                        className="inline-flex items-center gap-1 rounded bg-black/75 px-1.5 py-0.5 text-[10px] font-medium text-white backdrop-blur hover:bg-[var(--accent)]"
                      >
                        {checked ? <CheckSquare className="h-3 w-3 text-emerald-300" /> : <Square className="h-3 w-3" />}
                        拼接
                      </button>
                    </div>
                    {formatRecordDimensionMeta(rec) && (
                      <span className="font-mono-num absolute bottom-1 left-1.5 rounded bg-black/75 px-1.5 py-0.5 text-[10px] text-white">
                        {formatRecordDimensionMeta(rec)}
                      </span>
                    )}
                  </div>
                  <div className="p-2">
                    <p className="line-clamp-2 text-[11px] text-[var(--ink-primary)]">{rec.prompt}</p>
                  </div>
                </div>
              );
            })
          )}
        </div>
      </aside>
    </div>
  );
}
