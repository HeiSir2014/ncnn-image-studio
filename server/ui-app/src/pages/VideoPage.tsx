import { useEffect, useMemo, useRef, useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import {
  CheckSquare,
  Download,
  Film,
  ImagePlus,
  Layers,
  Scissors,
  Sparkles,
  Square,
  Upload,
  Wand2,
  X,
} from "lucide-react";
import { api, resolveMediaUrl } from "../api/client";
import type { HealthResponse, HistoryRecord } from "../api/types";
import { showToast } from "../stores/toastStore";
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
  const firstInputRef = useRef<HTMLInputElement>(null);
  const lastInputRef = useRef<HTMLInputElement>(null);
  const refImgInputRef = useRef<HTMLInputElement>(null);
  const audioInputRef = useRef<HTMLInputElement>(null);

  const [mode, setMode] = useState<"t2va" | "fl2va" | "ref2va">(wb.videoDraftFirstFrame ? "fl2va" : "t2va");
  const [model, setModel] = useState("minimax-h3-video");
  const [resolution, setResolution] = useState<"360P" | "480P" | "720P" | "1080P">("720P");
  const [aspectRatio, setAspectRatio] = useState("16:9");
  const [durationSec, setDurationSec] = useState(5.2);
  const [prompt, setPrompt] = useState(wb.videoDraftPrompt || "");
  const [seed, setSeed] = useState("");
  const [firstFrameUrl, setFirstFrameUrl] = useState<string | null>(wb.videoDraftFirstFrame);
  const [lastFrameUrl, setLastFrameUrl] = useState<string | null>(null);
  const [refImages, setRefImages] = useState<string[]>([]);
  const [refAudioUrl, setRefAudioUrl] = useState<string | null>(null);

  const [generating, setGenerating] = useState(false);
  const [optimizing, setOptimizing] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [activeVideoUrl, setActiveVideoUrl] = useState<string | null>(null);
  const [concatSelected, setConcatSelected] = useState<string[]>([]);
  const [concatBusy, setConcatBusy] = useState(false);

  const { data: assetsData } = useQuery({
    queryKey: ["studio-assets"],
    queryFn: () => api.listStudioAssets(),
    staleTime: 30_000,
  });

  // Sync incoming Send-to-Video draft from Workbench/Assets
  useEffect(() => {
    if (wb.videoDraftFirstFrame) {
      setFirstFrameUrl(wb.videoDraftFirstFrame);
      setMode("fl2va");
      if (wb.videoDraftPrompt) setPrompt(wb.videoDraftPrompt);
      wb.patch({ videoDraftFirstFrame: null, videoDraftPrompt: "" });
    }
  }, [wb]);

  const videoHistory = useMemo(
    () => recentHistory.filter((r) => r.source === "video" && r.files.length > 0),
    [recentHistory]
  );

  // Keep video stage clean on fresh visit (matches Workbench Option A); show video only when generated or clicked from strip
  const displayVideoUrl = activeVideoUrl;
  const videoAvailable = Boolean(health?.videoAvailable ?? health?.cluster?.videoAvailable);

  const uploadMedia = async (file: File): Promise<string> => {
    const res = await api.uploadRefFile(file);
    return res.url;
  };

  const handleOptimize = async () => {
    if (!prompt.trim() || optimizing) return;
    setOptimizing(true);
    setError(null);
    try {
      const res = await api.optimizeVideoPrompt({
        prompt: prompt.trim(),
        model,
        mode,
        resolution,
        language: "zh",
        first_frame_url: firstFrameUrl ?? undefined,
        last_frame_url: lastFrameUrl ?? undefined,
        ref_image_urls: refImages.length > 0 ? refImages : undefined,
      });
      if (!res.prompt.trim()) {
        throw new Error("DeepSeek 未返回有效的视频提示词");
      }
      setPrompt(res.prompt);
      const summary = [res.camera_move, res.audio_summary].filter(Boolean).join(" · ");
      showToast(summary ? `视频词润色完成（${summary}）` : "DeepSeek 视频提示词润色完成", "ok", 2800);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setOptimizing(false);
    }
  };

  const handleGenerate = async () => {
    if (!prompt.trim() || generating) return;
    setGenerating(true);
    setError(null);
    try {
      const payload: Record<string, unknown> = {
        model,
        mode,
        prompt: prompt.trim(),
        resolution,
        aspect_ratio: aspectRatio,
        duration: durationSec,
      };
      if (seed.trim()) payload.seed = Number(seed.trim());
      if (mode === "fl2va") {
        if (firstFrameUrl) payload.first_frame_url = firstFrameUrl;
        if (lastFrameUrl) payload.last_frame_url = lastFrameUrl;
      } else if (mode === "ref2va") {
        if (refImages.length > 0) payload.ref_image_urls = refImages;
        if (refAudioUrl) payload.ref_audio_url = refAudioUrl;
      }
      const res = await api.generateVideo(payload);
      const url = res.url || res.data?.[0]?.url;
      if (url) setActiveVideoUrl(url);
      void qc.invalidateQueries({ queryKey: ["history"] });
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setGenerating(false);
    }
  };

  const handleExtractLastFrame = async () => {
    if (!displayVideoUrl) return;
    setError(null);
    try {
      const res = await api.extractVideoLastFrame(displayVideoUrl);
      if (res.url) {
        setFirstFrameUrl(res.url);
        setMode("fl2va");
        showToast("已提取尾帧并载入首尾帧续拍模式", "ok");
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  const handleConcat = async () => {
    if (concatSelected.length < 2 || concatBusy) return;
    setConcatBusy(true);
    setError(null);
    try {
      const res = await api.concatVideos(concatSelected);
      if (res.url) {
        setActiveVideoUrl(res.url);
        setConcatSelected([]);
        showToast(`已无损拼接 ${concatSelected.length} 段视频`, "ok");
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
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
              onClick={() => setMode(m.id)}
              className={`rounded-md py-1.5 font-medium transition-colors ${
                mode === m.id ? "bg-[var(--accent)] text-white" : "text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
              }`}
            >
              {m.label}
            </button>
          ))}
        </div>

        {/* Model & Specs */}
        <div className="grid grid-cols-2 gap-2 text-xs">
          <label className="space-y-1">
            <span className="text-[11px] text-[var(--ink-secondary)]">视频引擎</span>
            <select
              value={model}
              onChange={(e) => setModel(e.target.value)}
              className="w-full rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 py-1.5 text-xs"
            >
              <option value="minimax-h3-video">H3 标准 (8步全模式)</option>
              <option value="minimax-h3-video-pika6">H3 Pika6 (6步极速 · Ref2VA)</option>
            </select>
          </label>
          <label className="space-y-1">
            <span className="text-[11px] text-[var(--ink-secondary)]">时长 / 帧数</span>
            <select
              value={durationSec}
              onChange={(e) => setDurationSec(Number(e.target.value))}
              className="font-mono-num w-full rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 py-1.5 text-xs"
            >
              {DURATIONS.map((d) => (
                <option key={d.sec} value={d.sec}>
                  {d.label}
                </option>
              ))}
            </select>
          </label>
        </div>

        <div className="space-y-2">
          <span className="text-[11px] font-medium text-[var(--ink-secondary)]">清晰度（720P/1080P 自动启用 RelayVSR 2x）</span>
          <div className="grid grid-cols-4 gap-1">
            {(["360P", "480P", "720P", "1080P"] as const).map((r) => (
              <button
                key={r}
                type="button"
                onClick={() => setResolution(r)}
                className={`font-mono-num rounded border py-1 text-[11px] font-medium ${
                  resolution === r
                    ? "border-[var(--accent)] bg-[var(--accent)] text-white"
                    : "border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--ink-secondary)]"
                }`}
              >
                {r}
              </button>
            ))}
          </div>
          <div className="grid grid-cols-5 gap-1">
            {["16:9", "9:16", "4:3", "3:4", "1:1"].map((ar) => (
              <button
                key={ar}
                type="button"
                onClick={() => setAspectRatio(ar)}
                className={`font-mono-num rounded border py-1 text-[10px] font-medium ${
                  aspectRatio === ar
                    ? "border-[var(--accent-border)] bg-[var(--accent-soft)] text-[var(--accent)]"
                    : "border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--ink-secondary)]"
                }`}
              >
                {ar}
              </button>
            ))}
          </div>
        </div>

        {/* Mode-specific Media Inputs */}
        {mode === "fl2va" && (
          <div className="grid grid-cols-2 gap-2 border-t border-[var(--border-hairline)] pt-3">
            <div className="space-y-1">
              <div className="flex items-center justify-between text-[11px]">
                <span className="text-[var(--ink-secondary)]">首帧图</span>
                {firstFrameUrl && (
                  <button type="button" onClick={() => setFirstFrameUrl(null)} className="text-[var(--danger)]">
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
                  if (f) void uploadMedia(f).then(setFirstFrameUrl);
                }}
                className="flex aspect-video w-full items-center justify-center overflow-hidden rounded-md border border-dashed border-[var(--border-strong)] bg-[var(--bg-stage)] hover:border-[var(--accent)]"
              >
                {firstFrameUrl ? (
                  <img src={resolveMediaUrl(firstFrameUrl)} alt="First frame" className="h-full w-full object-cover" />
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
                  if (f) void uploadMedia(f).then(setFirstFrameUrl);
                }}
              />
            </div>

            <div className="space-y-1">
              <div className="flex items-center justify-between text-[11px]">
                <span className="text-[var(--ink-secondary)]">尾帧图（可选）</span>
                {lastFrameUrl && (
                  <button type="button" onClick={() => setLastFrameUrl(null)} className="text-[var(--danger)]">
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
                  if (f) void uploadMedia(f).then(setLastFrameUrl);
                }}
                className="flex aspect-video w-full items-center justify-center overflow-hidden rounded-md border border-dashed border-[var(--border-strong)] bg-[var(--bg-stage)] hover:border-[var(--accent)]"
              >
                {lastFrameUrl ? (
                  <img src={resolveMediaUrl(lastFrameUrl)} alt="Last frame" className="h-full w-full object-cover" />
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
                  if (f) void uploadMedia(f).then(setLastFrameUrl);
                }}
              />
            </div>
          </div>
        )}

        {mode === "ref2va" && (
          <div className="space-y-2 border-t border-[var(--border-hairline)] pt-3">
            <div className="flex items-center justify-between text-xs">
              <span className="font-medium text-[var(--ink-primary)]">角色 / 场景参考图 ({refImages.length}/5)</span>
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
                  const files = Array.from(e.target.files ?? []).slice(0, 5 - refImages.length);
                  void Promise.all(files.map(uploadMedia)).then((urls) => setRefImages((prev) => [...prev, ...urls]));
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
                      if (!refImages.includes(a.imageUrl) && refImages.length < 5) {
                        setRefImages((p) => [...p, a.imageUrl]);
                      }
                    }}
                    className="rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 py-0.5 text-[10px] text-[var(--ink-secondary)] hover:border-[var(--accent)] hover:text-[var(--accent)]"
                  >
                    + @{a.name}
                  </button>
                ))}
              </div>
            )}
            {refImages.length > 0 && (
              <div className="grid grid-cols-3 gap-1.5">
                {refImages.map((u, idx) => (
                  <div key={u} className="relative aspect-square overflow-hidden rounded border border-[var(--border-hairline)]">
                    <img src={resolveMediaUrl(u)} alt={`Ref ${idx + 1}`} className="h-full w-full object-cover" />
                    <button
                      type="button"
                      onClick={() => setRefImages((p) => p.filter((x) => x !== u))}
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
                {refAudioUrl ? `参考音色已挂载` : "参考音频（可选声纹克隆）"}
              </span>
              <input
                ref={audioInputRef}
                type="file"
                accept="audio/*"
                className="hidden"
                onChange={(e) => {
                  const f = e.target.files?.[0];
                  if (f) void uploadMedia(f).then(setRefAudioUrl);
                }}
              />
              <button
                type="button"
                onClick={() => audioInputRef.current?.click()}
                className="text-[var(--accent)] hover:underline"
              >
                {refAudioUrl ? "更换" : "上传音频"}
              </button>
            </div>
          </div>
        )}

        <label className="block space-y-1 text-xs">
          <span className="text-[11px] text-[var(--ink-secondary)]">随机种子 Seed（留空随机）</span>
          <input
            type="text"
            value={seed}
            onChange={(e) => setSeed(e.target.value.replace(/[^\d]/g, ""))}
            placeholder="自动随机"
            className="font-mono-num w-full rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2.5 py-1.5 text-xs"
          />
        </label>
      </aside>

      {/* Center Video Player + Director Prompt */}
      <main className="order-1 flex min-w-0 shrink-0 flex-col lg:order-none lg:flex-1 lg:overflow-hidden">
        <div className="relative flex min-h-[32dvh] flex-1 flex-col items-center justify-center bg-[var(--bg-stage)] p-4 lg:min-h-0">
          {displayVideoUrl ? (
            <video
              key={displayVideoUrl}
              src={resolveMediaUrl(displayVideoUrl)}
              controls
              playsInline
              className="max-h-full max-w-full rounded-lg border border-[var(--border-hairline)] bg-black shadow-2xl"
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
            <div className="mt-3 flex flex-wrap items-center gap-2">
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
          {error && (
            <div className="rounded-md border border-[var(--danger)]/40 bg-[var(--danger-soft)] px-3 py-1.5 text-xs text-[var(--danger)]">
              {error}
            </div>
          )}
          <div className="flex flex-wrap items-center justify-between gap-2 text-[11px]">
            <div className="flex items-center gap-1.5">
              <button
                type="button"
                onClick={() => setPrompt((p) => `${p}${p ? " || " : ""}`)}
                className="font-mono-num rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 py-0.5 text-[var(--ink-secondary)] hover:text-[var(--accent)]"
              >
                + 插入 || 多镜节拍
              </button>
              <button
                type="button"
                onClick={() => setPrompt((p) => `${p}${p ? " " : ""}1w: `)}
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
              value={prompt}
              onChange={(e) => setPrompt(e.target.value)}
              placeholder="描述镜头运动、人物动作、环境声效与对白… 长视频可用 || 分隔不同时间窗口镜头"
              className="flex-1 resize-none rounded-lg border border-[var(--border-strong)] bg-[var(--bg-surface)] px-3 py-2 text-xs text-[var(--ink-primary)] outline-none focus:border-[var(--accent)]"
            />
            <div className="flex shrink-0 flex-row gap-1.5 sm:w-36 sm:flex-col">
              <button
                type="button"
                disabled={!prompt.trim() || optimizing || !health?.deepseekConfigured}
                onClick={() => void handleOptimize()}
                className="inline-flex flex-1 items-center justify-center gap-1.5 rounded-lg border border-[var(--border-strong)] bg-[var(--bg-surface)] px-3 py-2 text-xs font-medium text-[var(--ink-primary)] hover:border-[var(--accent)] disabled:opacity-40 sm:flex-none"
              >
                <Wand2 className={`h-3.5 w-3.5 ${optimizing ? "animate-spin" : ""}`} />
                {optimizing ? "润色中…" : "导演润色"}
              </button>
              <button
                type="button"
                disabled={!prompt.trim() || generating || !videoAvailable}
                onClick={() => void handleGenerate()}
                className="inline-flex flex-1 items-center justify-center gap-1.5 rounded-lg bg-[var(--accent)] px-3 py-2.5 text-xs font-semibold text-white hover:bg-[var(--accent-hover)] disabled:opacity-40"
              >
                <Sparkles className="h-3.5 w-3.5" />
                {generating ? "渲染中…" : "生成音画视频"}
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
              className="inline-flex items-center gap-1 rounded bg-[var(--accent)] px-2 py-0.5 text-[10px] font-semibold text-white"
            >
              <Scissors className="h-3 w-3" />
              拼接 {concatSelected.length} 段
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
                  onClick={() => setActiveVideoUrl(url)}
                  className={`cursor-pointer rounded-lg border p-2 transition-colors ${
                    displayVideoUrl === url
                      ? "border-[var(--accent)] bg-[var(--accent-soft)]"
                      : "border-[var(--border-hairline)] bg-[var(--bg-surface)] hover:border-[var(--border-strong)]"
                  }`}
                >
                  <div className="mb-1 flex items-center justify-between gap-1">
                    <span className="font-mono-num text-[10px] text-[var(--ink-secondary)]">
                      {rec.width}×{rec.height}
                    </span>
                    <button
                      type="button"
                      onClick={(e) => {
                        e.stopPropagation();
                        setConcatSelected((prev) =>
                          prev.includes(url) ? prev.filter((x) => x !== url) : [...prev, url]
                        );
                      }}
                      className="inline-flex items-center gap-1 text-[10px] text-[var(--ink-secondary)] hover:text-[var(--accent)]"
                    >
                      {checked ? <CheckSquare className="h-3 w-3 text-[var(--accent)]" /> : <Square className="h-3 w-3" />}
                      拼接
                    </button>
                  </div>
                  <p className="line-clamp-2 text-[11px] text-[var(--ink-primary)]">{rec.prompt}</p>
                </div>
              );
            })
          )}
        </div>
      </aside>
    </div>
  );
}
