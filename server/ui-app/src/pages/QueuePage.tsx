import { useEffect, useMemo, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import {
  ArrowDown,
  ArrowUp,
  Copy,
  Download,
  Image as ImageIcon,
  ImagePlus,
  Link2,
  Pause,
  PencilLine,
  Play,
  RotateCcw,
  Sparkles,
  Square,
  Trash2,
  Volume2,
} from "lucide-react";
import { api, resolveMediaUrl, resolvePublicMediaUrl, resolveThumbUrl } from "../api/client";
import type { HealthResponse, HistoryRecord } from "../api/types";
import { LightboxModal } from "../components/LightboxModal";
import { ModalDialog } from "../components/ModalDialog";
import { SmartImage } from "../components/SmartImage";
import { StudioVideoPlayer } from "../components/StudioVideoPlayer";
import { ThumbnailHoverZoom } from "../components/ThumbnailHoverZoom";
import { copyText } from "../lib/clipboard";
import { formatRecordDimensionMeta } from "../lib/mediaMeta";
import { useQueueStore, type LocalQueueItem } from "../stores/queueStore";
import { showToast } from "../stores/toastStore";
import { useUpscaleStore } from "../stores/upscaleStore";
import { useWorkbenchStore } from "../stores/workbenchStore";

interface QueuePageProps {
  health?: HealthResponse;
  recentHistory: HistoryRecord[];
}

const SOURCE_BADGES: Record<string, { label: string; cls: string }> = {
  studio: { label: "生图", cls: "bg-[var(--accent-soft)] text-[var(--accent)]" },
  openai_gen: { label: "API 生图", cls: "bg-[var(--accent-soft)] text-[var(--accent)]" },
  openai_edit: { label: "编辑", cls: "bg-violet-500/15 text-violet-400" },
  upscale: { label: "超分 SR", cls: "bg-[var(--ok-soft)] text-[var(--ok)]" },
  cutout: { label: "抠图", cls: "bg-teal-500/15 text-teal-400" },
  video: { label: "视频", cls: "bg-amber-500/15 text-amber-400" },
  tts: { label: "语音", cls: "bg-pink-500/15 text-pink-400" },
};

export function QueuePage({ health, recentHistory }: QueuePageProps) {
  const queue = useQueueStore();
  const upscale = useUpscaleStore();
  const wb = useWorkbenchStore();
  const [livePreviewUrl, setLivePreviewUrl] = useState<string | null>(null);
  const [statusFilter, setStatusFilter] = useState<"all" | "running" | "done" | "error">("all");
  const [lightboxRecord, setLightboxRecord] = useState<HistoryRecord | null>(null);
  const [mediaPreviewRecord, setMediaPreviewRecord] = useState<HistoryRecord | null>(null);

  const { data: boardsData } = useQuery({
    queryKey: ["boards"],
    queryFn: () => api.listBoards(),
    staleTime: 30_000,
  });

  const hasRunning = Boolean(queue.runningId) || recentHistory.some((r) => r.status === "running");

  // Fetch /api/live-preview cleanly (HTTP 200 blob only) instead of binding <img> directly to a 204 URL
  useEffect(() => {
    if (!hasRunning) {
      setLivePreviewUrl((prev) => {
        if (prev) URL.revokeObjectURL(prev);
        return null;
      });
      return;
    }
    let alive = true;
    let lastSize = -1;
    let activeBlobUrl: string | null = null;
    const poll = async () => {
      try {
        const res = await fetch(resolveMediaUrl(`/api/live-preview?t=${Date.now()}`), { credentials: "include" });
        if (!alive) return;
        if (res.status === 200) {
          const blob = await res.blob();
          if (alive && blob.size > 0 && blob.size !== lastSize) {
            lastSize = blob.size;
            const nextUrl = URL.createObjectURL(blob);
            const prevUrl = activeBlobUrl;
            activeBlobUrl = nextUrl;
            setLivePreviewUrl(nextUrl);
            if (prevUrl) URL.revokeObjectURL(prevUrl);
          }
        }
      } catch {
        // transient preview poll failure is harmless
      }
    };
    void poll();
    const timer = setInterval(poll, 1100);
    return () => {
      alive = false;
      clearInterval(timer);
      if (activeBlobUrl) URL.revokeObjectURL(activeBlobUrl);
    };
  }, [hasRunning]);

  const filteredHistory = useMemo(
    () =>
      recentHistory
        .filter((r) => (statusFilter === "all" ? true : r.status === statusFilter))
        .slice(0, 60),
    [recentHistory, statusFilter]
  );

  const previewableImages = useMemo(
    () =>
      filteredHistory.filter(
        (r) => r.status === "done" && r.files.length > 0 && r.source !== "video" && r.source !== "tts"
      ),
    [filteredHistory]
  );

  const openLocalQueuePreview = (item: LocalQueueItem) => {
    if (!item.outputUrls[0]) return;
    const byId = item.serverJobId ? recentHistory.find((r) => r.id === item.serverJobId) : undefined;
    const fname = item.outputUrls[0].slice(item.outputUrls[0].lastIndexOf("/") + 1);
    const byFile = recentHistory.find((r) => r.files.includes(fname));
    if (byId || byFile) {
      setLightboxRecord(byId ?? byFile!);
      return;
    }
    // Fallback ephemeral preview record before history SSE refreshes
    const sizeMatch = item.payload.size?.match(/^(\d+)\s*x\s*(\d+)$/i);
    setLightboxRecord({
      id: item.serverJobId ?? item.id,
      source: "studio",
      model: item.payload.model,
      backend: "cluster",
      prompt: item.payload.prompt,
      negativePrompt: item.payload.negative_prompt ?? null,
      width: sizeMatch ? Number(sizeMatch[1]) : 1024,
      height: sizeMatch ? Number(sizeMatch[2]) : 1024,
      steps: item.payload.steps ?? null,
      batch: item.payload.n ?? 1,
      seed: item.payload.seed ?? null,
      loraPath: item.payload.lora_path ?? null,
      loraScale: item.payload.lora_scale ?? null,
      refCount: item.payload.images?.length ?? 0,
      refFiles: [],
      status: "done",
      favorite: false,
      parentId: null,
      boardIds: [],
      workerId: null,
      timings: null,
      errorMessage: null,
      files: item.outputUrls.map((u) => u.replace(/^\/files\//, "")),
      items: item.outputUrls.map((u) => ({
        file: u.replace(/^\/files\//, ""),
        seed: item.payload.seed ?? 0,
        timings: { visionMs: 0, textEncoderMs: 0, transformerMs: 0, vaeEncoderMs: 0, vaeDecoderMs: 0, totalMs: 0 },
      })),
      createdAt: item.createdAt,
      finishedAt: item.finishedAt ?? item.createdAt,
    });
  };

  const openClusterRecordPreview = (rec: HistoryRecord) => {
    if (!rec.files[0]) return;
    if (rec.source === "video" || rec.source === "tts") {
      setMediaPreviewRecord(rec);
    } else {
      setLightboxRecord(rec);
    }
  };

  return (
    <div className="flex min-h-0 flex-1 flex-col gap-4 overflow-y-auto p-3 sm:gap-5 sm:p-5">
      {/* Queued Kandinsky-SR Upscale Tasks (when any exist) */}
      {upscale.items.length > 0 && (
        <section className="rounded-2xl border border-[var(--border-hairline)] bg-[var(--bg-panel)] p-3.5 shadow-sm sm:p-5">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-sm font-semibold text-[var(--ink-primary)]">
                Kandinsky-SR 超分队列 ({upscale.items.length})
              </h2>
              <p className="mt-0.5 text-xs text-[var(--ink-secondary)]">
                按提交顺序依次执行，可在画廊/大图检视中连续切图追加超分而不互相阻塞。
              </p>
            </div>
            <button
              type="button"
              onClick={() => upscale.clearCompleted()}
              className="rounded-lg border border-[var(--border-hairline)] px-3 py-1.5 text-xs text-[var(--ink-secondary)] hover:bg-[var(--bg-hover)] hover:text-[var(--ink-primary)]"
            >
              清理已完成
            </button>
          </div>
          <div className="grid grid-cols-1 gap-2.5 lg:grid-cols-2">
            {upscale.items.map((item) => {
              const previewUrl = item.resultUrl || item.sourceUrl;
              return (
                <div
                  key={item.id}
                  className="flex items-center gap-3 rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-2.5"
                >
                  <div className="relative h-16 w-16 shrink-0 overflow-hidden rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-stage)]">
                    <SmartImage
                      src={resolveThumbUrl(previewUrl)}
                      fallbackSrc={resolveMediaUrl(previewUrl)}
                      alt={item.prompt || "Upscale item"}
                      className="h-full w-full object-cover"
                    />
                  </div>
                  <div className="min-w-0 flex-1 space-y-1">
                    <div className="flex items-center gap-1.5 text-xs">
                      <span className="font-mono-num rounded bg-[var(--accent-soft)] px-1.5 py-0.5 text-[10px] font-semibold text-[var(--accent)]">
                        SR ×{item.scale} · 强度 {item.creativity}
                      </span>
                      <span
                        className={`rounded-full px-2 py-0.5 text-[10px] font-medium ${
                          item.status === "done"
                            ? "bg-[var(--ok-soft)] text-[var(--ok)]"
                            : item.status === "running"
                              ? "bg-[var(--accent-soft)] text-[var(--accent)]"
                              : item.status === "error"
                                ? "bg-[var(--danger-soft)] text-[var(--danger)]"
                                : "bg-[var(--bg-panel)] text-[var(--ink-secondary)]"
                        }`}
                      >
                        {item.status === "running"
                          ? "超分中…"
                          : item.status === "queued"
                            ? "排队等待"
                            : item.status === "done"
                              ? "已完成"
                              : "失败"}
                      </span>
                    </div>
                    <p className="truncate text-[11px] text-[var(--ink-secondary)]">
                      {item.error || item.prompt || item.sourceUrl}
                    </p>
                  </div>
                  <div className="flex shrink-0 items-center gap-1">
                    {item.status === "error" && (
                      <button
                        type="button"
                        onClick={() => upscale.retryItem(item.id)}
                        title="重试超分"
                        className="rounded-md border border-[var(--border-hairline)] p-1.5 text-[var(--ink-secondary)] hover:border-[var(--accent)] hover:text-[var(--accent)]"
                      >
                        <RotateCcw className="h-3.5 w-3.5" />
                      </button>
                    )}
                    {item.status !== "running" && (
                      <button
                        type="button"
                        onClick={() => upscale.removeItem(item.id)}
                        title="移除任务"
                        className="rounded-md border border-[var(--border-hairline)] p-1.5 text-[var(--ink-muted)] hover:border-[var(--danger)] hover:text-[var(--danger)]"
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                      </button>
                    )}
                  </div>
                </div>
              );
            })}
          </div>
        </section>
      )}

      {/* Local Persistent Queue with Visual Thumbnails */}
      <section className="rounded-2xl border border-[var(--border-hairline)] bg-[var(--bg-panel)] p-3.5 shadow-sm sm:p-5">
        <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
          <div>
            <h1 className="text-base font-semibold text-[var(--ink-primary)]">本地可控生成队列</h1>
            <p className="mt-0.5 text-xs text-[var(--ink-secondary)]">
              实时展示去噪预览图与成品缩略图，支持暂停/恢复、上下调序、载回修改与保留 LoRA/超分参数重试。
            </p>
          </div>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => queue.togglePause()}
              className="inline-flex items-center gap-1.5 rounded-lg border border-[var(--border-strong)] bg-[var(--bg-surface)] px-3.5 py-2 text-xs font-medium text-[var(--ink-primary)] hover:bg-[var(--bg-hover)]"
            >
              {queue.paused ? <Play className="h-4 w-4 text-[var(--ok)]" /> : <Pause className="h-4 w-4" />}
              {queue.paused ? "恢复队列" : "暂停队列"}
            </button>
            {queue.runningId && (
              <button
                type="button"
                onClick={() => void queue.cancelRunning()}
                className="inline-flex items-center gap-1.5 rounded-lg bg-[var(--danger)] px-3.5 py-2 text-xs font-semibold text-white"
              >
                <Square className="h-3.5 w-3.5 fill-current" />
                中止当前
              </button>
            )}
            <button
              type="button"
              onClick={() => queue.clearCompleted()}
              className="rounded-lg border border-[var(--border-hairline)] px-3 py-2 text-xs text-[var(--ink-secondary)] hover:bg-[var(--bg-hover)] hover:text-[var(--ink-primary)]"
            >
              清理已完成
            </button>
          </div>
        </div>

        {queue.items.length === 0 ? (
          <div className="rounded-xl border border-dashed border-[var(--border-strong)] bg-[var(--bg-surface)]/50 py-10 text-center text-sm text-[var(--ink-muted)]">
            本地队列为空。在工作台提交生图或批量任务后，将在此实时显示进度与预览图。
          </div>
        ) : (
          <div className="grid grid-cols-1 gap-3 lg:grid-cols-2">
            {queue.items.map((item, idx) => {
              const rawPreviewUrl =
                item.outputUrls[0] ||
                (item.status === "running"
                  ? livePreviewUrl || item.payload.images?.[0] || null
                  : item.payload.images?.[0] || null);
              const thumbSrc = rawPreviewUrl ? resolveThumbUrl(rawPreviewUrl) : null;
              const fallbackSrc = rawPreviewUrl ? resolveMediaUrl(rawPreviewUrl) : null;
              return (
                <div
                  key={item.id}
                  className="flex items-center gap-3.5 rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-3 transition-colors hover:border-[var(--border-strong)]"
                >
                  {/* Visual Preview Thumbnail (Hover-intent zoom original image on desktop) */}
                  <ThumbnailHoverZoom
                    src={rawPreviewUrl}
                    thumbSrc={thumbSrc}
                    alt={item.label}
                    caption={item.payload.prompt}
                    meta={item.payload.model}
                  >
                    <button
                      type="button"
                      onClick={() => openLocalQueuePreview(item)}
                      className="relative h-22 w-22 shrink-0 overflow-hidden rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)]"
                    >
                      <SmartImage
                        src={thumbSrc}
                        fallbackSrc={fallbackSrc}
                        alt={item.label}
                        className="h-full w-full object-cover transition-transform duration-200 hover:scale-105"
                        fallbackIcon={
                          item.status === "running" ? (
                            <Sparkles className="h-5 w-5 animate-pulse text-[var(--accent)]" />
                          ) : (
                            <ImageIcon className="h-6 w-6 opacity-40" />
                          )
                        }
                      />
                      {item.status === "running" && (
                        <span className="absolute inset-x-0 bottom-0 bg-[var(--accent)]/90 py-0.5 text-center text-[10px] font-semibold text-white">
                          实时推理
                        </span>
                      )}
                    </button>
                  </ThumbnailHoverZoom>

                  <div className="min-w-0 flex-1 space-y-1.5">
                    <div className="flex flex-wrap items-center gap-1.5">
                      <span
                        className={`rounded-md px-2 py-0.5 text-[11px] font-semibold ${
                          item.status === "running"
                            ? "bg-[var(--accent)] text-white"
                            : item.status === "done"
                              ? "bg-[var(--ok-soft)] text-[var(--ok)]"
                              : item.status === "error"
                                ? "bg-[var(--danger-soft)] text-[var(--danger)]"
                                : "bg-[var(--bg-panel)] text-[var(--ink-secondary)]"
                        }`}
                      >
                        {item.status === "running"
                          ? "运行中"
                          : item.status === "queued"
                            ? "排队中"
                            : item.status === "done"
                              ? "已完成"
                              : item.status === "cancelled"
                                ? "已取消"
                                : "失败"}
                      </span>
                      <span className="font-mono-num text-xs font-medium text-[var(--ink-primary)]">
                        {item.payload.model}
                      </span>
                      {item.payload.lora_path && (
                        <span className="font-mono-num rounded bg-[var(--accent-soft)] px-1.5 py-0.5 text-[11px] text-[var(--accent)]">
                          {item.payload.lora_path.replace(/\.safetensors$/i, "")} · {item.payload.lora_scale ?? 0.85}
                        </span>
                      )}
                      {item.payload.sr_scale ? (
                        <span className="font-mono-num rounded bg-[var(--ok-soft)] px-1.5 py-0.5 text-[11px] text-[var(--ok)]">
                          KSR ×{item.payload.sr_scale}
                        </span>
                      ) : null}
                    </div>
                    <p className="line-clamp-2 text-xs leading-snug text-[var(--ink-primary)]">
                      {item.payload.prompt}
                    </p>
                    {(item.progressText || item.errorMessage) && (
                      <p
                        className={`text-xs ${
                          item.errorMessage ? "text-[var(--danger)]" : "text-[var(--ink-secondary)]"
                        }`}
                      >
                        {item.errorMessage || item.progressText}
                      </p>
                    )}
                  </div>

                  <div className="flex shrink-0 flex-col gap-1">
                    <div className="flex items-center gap-1">
                      {item.status === "queued" && (
                        <>
                          <button
                            type="button"
                            disabled={idx === 0}
                            onClick={() => queue.moveItem(item.id, -1)}
                            aria-label="上移"
                            className="rounded-md border border-[var(--border-hairline)] p-1.5 text-[var(--ink-secondary)] hover:bg-[var(--bg-hover)] disabled:opacity-30"
                          >
                            <ArrowUp className="h-3.5 w-3.5" />
                          </button>
                          <button
                            type="button"
                            disabled={idx === queue.items.length - 1}
                            onClick={() => queue.moveItem(item.id, 1)}
                            aria-label="下移"
                            className="rounded-md border border-[var(--border-hairline)] p-1.5 text-[var(--ink-secondary)] hover:bg-[var(--bg-hover)] disabled:opacity-30"
                          >
                            <ArrowDown className="h-3.5 w-3.5" />
                          </button>
                        </>
                      )}
                      <button
                        type="button"
                        onClick={() => {
                          const p = item.payload;
                          const sizeMatch = p.size?.match(/^(\d+)\s*x\s*(\d+)$/i);
                          wb.patch({
                            model: p.model,
                            prompt: p.prompt,
                            negativePrompt: p.negative_prompt ?? "",
                            useCustomSize: Boolean(sizeMatch),
                            customWidth: sizeMatch ? Number(sizeMatch[1]) : wb.customWidth,
                            customHeight: sizeMatch ? Number(sizeMatch[2]) : wb.customHeight,
                            aspectRatio: p.aspect_ratio ?? wb.aspectRatio,
                            resolution: (p.resolution as "512" | "1K" | "2K") ?? wb.resolution,
                            seed: p.seed ? String(p.seed) : "",
                            loraPath: p.lora_path ?? null,
                            loraScale: p.lora_scale ?? 0.85,
                            srScale: (p.sr_scale ?? 0) as 0 | 1 | 2 | 4,
                            srCreativity: p.sr_creativity ?? 4,
                          });
                          wb.setRoute("workbench");
                        }}
                        title="载回工作台修改参数"
                        className="rounded-md border border-[var(--border-hairline)] p-1.5 text-[var(--ink-secondary)] hover:bg-[var(--bg-hover)] hover:text-[var(--accent)]"
                      >
                        <PencilLine className="h-3.5 w-3.5" />
                      </button>
                      <button
                        type="button"
                        onClick={() => queue.duplicateItem(item.id)}
                        title="复制并重新排队"
                        className="rounded-md border border-[var(--border-hairline)] p-1.5 text-[var(--ink-secondary)] hover:bg-[var(--bg-hover)]"
                      >
                        <Copy className="h-3.5 w-3.5" />
                      </button>
                      {(item.status === "error" || item.status === "cancelled" || item.status === "done") && (
                        <button
                          type="button"
                          onClick={() => queue.retryItem(item.id)}
                          title="原参数重试"
                          className="rounded-md border border-[var(--border-hairline)] p-1.5 text-[var(--ink-secondary)] hover:bg-[var(--bg-hover)] hover:text-[var(--accent)]"
                        >
                          <RotateCcw className="h-3.5 w-3.5" />
                        </button>
                      )}
                      {item.status !== "running" && (
                        <button
                          type="button"
                          onClick={() => queue.removeItem(item.id)}
                          title="删除条目"
                          className="rounded-md border border-[var(--border-hairline)] p-1.5 text-[var(--ink-muted)] hover:bg-[var(--danger-soft)] hover:text-[var(--danger)]"
                        >
                          <Trash2 className="h-3.5 w-3.5" />
                        </button>
                      )}
                    </div>
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </section>

      {/* Server Cluster Visual Task Feed (with Thumbnails & Live Preview!) */}
      <section className="rounded-2xl border border-[var(--border-hairline)] bg-[var(--bg-panel)] p-3.5 shadow-sm sm:p-5">
        <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-base font-semibold text-[var(--ink-primary)]">集群任务实况流（含缩略图 · SSE 实时同步）</h2>
            <p className="mt-0.5 text-xs text-[var(--ink-secondary)]">
              点击缩略图即刻在当前页弹出大图/视频/音频检视（悬停快速看原图），需要改图时再点「复用参数」返回工作台。
            </p>
          </div>
          <div className="inline-flex rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-0.5 text-xs">
            {(
              [
                { id: "all", label: "全部" },
                { id: "running", label: "运行中" },
                { id: "done", label: "已完成" },
                { id: "error", label: "失败" },
              ] as const
            ).map((f) => (
              <button
                key={f.id}
                type="button"
                onClick={() => setStatusFilter(f.id)}
                className={`rounded-md px-3 py-1 font-medium transition-colors ${
                  statusFilter === f.id ? "bg-[var(--accent)] text-white" : "text-[var(--ink-secondary)]"
                }`}
              >
                {f.label}
              </button>
            ))}
          </div>
        </div>

        <div className="grid grid-cols-1 gap-3 xl:grid-cols-2">
          {filteredHistory.map((rec) => {
            const firstFile = rec.files[0];
            const isVideo = rec.source === "video";
            const isTts = rec.source === "tts";
            const fullMediaUrl =
              firstFile && !isTts
                ? `/files/${firstFile}`
                : rec.status === "running"
                  ? livePreviewUrl || (rec.refFiles[0] ? `/files/refs/${rec.refFiles[0]}` : null)
                  : rec.refFiles[0]
                    ? `/files/refs/${rec.refFiles[0]}`
                    : null;
            const thumbSrc =
              firstFile && !isTts
                ? resolveThumbUrl(`/files/${firstFile}`)
                : fullMediaUrl
                  ? resolveThumbUrl(fullMediaUrl)
                  : null;
            const fallbackSrc = !isVideo && fullMediaUrl ? resolveMediaUrl(fullMediaUrl) : null;
            const dimMeta = formatRecordDimensionMeta(rec);
            const hoverFullUrl = isTts ? null : isVideo ? thumbSrc : fullMediaUrl;
            const badge = SOURCE_BADGES[rec.source] ?? {
              label: rec.source,
              cls: "bg-[var(--bg-panel)] text-[var(--ink-secondary)]",
            };

            return (
              <div
                key={rec.id}
                className="flex items-center gap-3.5 rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-3 transition-all hover:border-[var(--border-strong)]"
              >
                {/* Visual Preview Thumbnail (Hover-intent zoom original image on desktop; disabled for audio) */}
                <ThumbnailHoverZoom
                  src={hoverFullUrl}
                  thumbSrc={isTts ? null : thumbSrc}
                  alt={rec.prompt}
                  caption={rec.prompt}
                  meta={`${dimMeta ? `${dimMeta} · ` : ""}${rec.model}`}
                >
                  <button
                    type="button"
                    onClick={() => openClusterRecordPreview(rec)}
                    className="relative h-24 w-24 shrink-0 overflow-hidden rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)]"
                  >
                    {isTts ? (
                      <div className="flex h-full w-full flex-col items-center justify-center gap-1 bg-pink-500/10 text-pink-400">
                        <Volume2 className="h-6 w-6" />
                        <span className="font-mono-num text-[10px] font-medium">
                          {dimMeta || "音频"}
                        </span>
                      </div>
                    ) : (
                      <SmartImage
                        src={thumbSrc}
                        fallbackSrc={fallbackSrc}
                        alt={rec.prompt}
                        className="h-full w-full object-cover transition-transform duration-200 hover:scale-105"
                        fallbackIcon={
                          <Sparkles
                            className={`h-6 w-6 ${
                              rec.status === "running" ? "animate-pulse text-[var(--accent)]" : "opacity-40"
                            }`}
                          />
                        }
                      />
                    )}
                    {isVideo && firstFile && (
                      <span
                        aria-hidden="true"
                        className="pointer-events-none absolute inset-0 flex items-center justify-center bg-black/20"
                      >
                        <span className="flex h-8 w-8 items-center justify-center rounded-full bg-black/65 text-white shadow backdrop-blur-sm">
                          <Play className="ml-0.5 h-3.5 w-3.5 fill-current" />
                        </span>
                      </span>
                    )}
                    {rec.files.length > 1 && (
                      <span className="font-mono-num absolute bottom-1 right-1 rounded bg-black/75 px-1.5 py-0.5 text-[10px] font-semibold text-white">
                        {rec.files.length}P
                      </span>
                    )}
                    {rec.status === "running" && (
                      <span className="absolute inset-x-0 top-0 bg-[var(--accent)]/90 py-0.5 text-center text-[10px] font-semibold text-white">
                        生成中…
                      </span>
                    )}
                  </button>
                </ThumbnailHoverZoom>

                {/* Metadata & Prompt */}
                <div className="min-w-0 flex-1 space-y-1.5">
                  <div className="flex flex-wrap items-center gap-1.5">
                    <span className={`rounded-md px-2 py-0.5 text-[11px] font-semibold ${badge.cls}`}>
                      {badge.label}
                    </span>
                    <span
                      className={`rounded-md px-1.5 py-0.5 text-[11px] font-semibold ${
                        rec.status === "done"
                          ? "bg-[var(--ok-soft)] text-[var(--ok)]"
                          : rec.status === "running"
                            ? "bg-[var(--accent-soft)] text-[var(--accent)]"
                            : "bg-[var(--danger-soft)] text-[var(--danger)]"
                      }`}
                    >
                      {rec.status === "done" ? "完成" : rec.status === "running" ? "推理中" : "失败"}
                    </span>
                    <span className="font-mono-num truncate text-xs font-medium text-[var(--ink-primary)]">
                      {rec.model}
                    </span>
                    <button
                      type="button"
                      onClick={() => {
                        void copyText(rec.id).then((ok) => {
                          showToast(ok ? `已复制 Task ID：${rec.id}` : "复制失败，请手动选中复制", ok ? "ok" : "warn", 1800);
                        });
                      }}
                      title={`点击复制完整 Task ID：${rec.id}`}
                      className="font-mono-num inline-flex items-center gap-1 rounded border border-[var(--border-hairline)] bg-[var(--bg-panel)] px-1.5 py-0.5 text-[10px] text-[var(--ink-muted)] hover:border-[var(--accent)] hover:text-[var(--accent)]"
                    >
                      <Copy className="h-2.5 w-2.5" />
                      #{rec.id.slice(0, 8)}
                    </button>
                    {rec.loraPath && (
                      <span className="font-mono-num rounded bg-[var(--accent-soft)] px-1.5 py-0.5 text-[11px] text-[var(--accent)]">
                        {rec.loraPath.replace(/\.safetensors$/i, "")} · {rec.loraScale ?? "-"}
                      </span>
                    )}
                  </div>

                  <p className="line-clamp-2 text-xs leading-snug text-[var(--ink-primary)]">{rec.prompt}</p>
                  {rec.errorMessage && (
                    <p className="line-clamp-1 text-xs text-[var(--danger)]">{rec.errorMessage}</p>
                  )}

                  <div className="flex flex-wrap items-center justify-between gap-2 pt-0.5">
                    <div className="flex flex-wrap items-center gap-2.5 font-mono-num text-[11px] text-[var(--ink-muted)]">
                      {dimMeta && <span>{dimMeta}</span>}
                      <span>{rec.workerId || rec.backend}</span>
                      {rec.timings?.totalMs ? (
                        <span className="text-[var(--ok)]">{(rec.timings.totalMs / 1000).toFixed(1)}s</span>
                      ) : null}
                      <span>{new Date(rec.createdAt).toLocaleTimeString("zh-CN", { hour: "2-digit", minute: "2-digit" })}</span>
                    </div>

                    <div className="flex flex-wrap items-center gap-1.5">
                      {rec.status === "running" && (
                        <button
                          type="button"
                          onClick={() => {
                            void api.cancelJob(rec.id).then(() => showToast("已发送取消任务指令", "warn"));
                          }}
                          className="rounded-md border border-[var(--danger)]/40 px-2.5 py-1 text-xs font-medium text-[var(--danger)] hover:bg-[var(--danger-soft)]"
                        >
                          取消
                        </button>
                      )}
                      {rec.status === "done" && firstFile && (
                        <button
                          type="button"
                          onClick={() => {
                            const fullUrl = resolvePublicMediaUrl(`/files/${firstFile}`);
                            void copyText(fullUrl).then((ok) => {
                              showToast(ok ? "已复制唯一文件链接" : "复制失败，请手动选中复制", ok ? "ok" : "warn", 1800);
                            });
                          }}
                          title={`复制完整链接：${resolvePublicMediaUrl(`/files/${firstFile}`)}`}
                          className="inline-flex items-center gap-1 rounded-md border border-[var(--border-hairline)] bg-[var(--bg-panel)] px-2 py-1 text-xs font-medium text-[var(--ink-secondary)] hover:border-[var(--accent)] hover:text-[var(--accent)]"
                        >
                          <Link2 className="h-3.5 w-3.5" />
                          复制链接
                        </button>
                      )}
                      {rec.status === "done" && firstFile && !isVideo && !isTts && (
                        <button
                          type="button"
                          onClick={() => wb.appendRefImage(`/files/${firstFile}`)}
                          title="追加为工作台参考图（保留现有参考图）"
                          className="inline-flex items-center gap-1 rounded-md border border-[var(--border-hairline)] bg-[var(--bg-panel)] px-2 py-1 text-xs font-medium text-[var(--ink-secondary)] hover:border-[var(--accent)] hover:text-[var(--accent)]"
                        >
                          <ImagePlus className="h-3.5 w-3.5" />
                          +参考
                        </button>
                      )}
                      {rec.status !== "running" &&
                        rec.source !== "video" &&
                        rec.source !== "tts" &&
                        rec.source !== "upscale" &&
                        rec.source !== "cutout" && (
                          <button
                            type="button"
                            onClick={() => queue.enqueueFromHistory(rec)}
                            title="直接原参数重新排队生成（无需跳回工作台）"
                            className="inline-flex items-center gap-1 rounded-md border border-[var(--accent-border)] bg-[var(--accent-soft)] px-2.5 py-1 text-xs font-medium text-[var(--accent)] hover:bg-[var(--accent)] hover:text-white"
                          >
                            <RotateCcw className="h-3.5 w-3.5" />
                            重试
                          </button>
                        )}
                      {isTts ? (
                        <button
                          type="button"
                          onClick={() => openClusterRecordPreview(rec)}
                          className="inline-flex items-center gap-1 rounded-md border border-[var(--border-strong)] bg-[var(--bg-panel)] px-2.5 py-1 text-xs font-medium text-[var(--ink-primary)] hover:border-[var(--accent)] hover:text-[var(--accent)]"
                        >
                          <Volume2 className="h-3.5 w-3.5" />
                          试听
                        </button>
                      ) : isVideo ? (
                        <button
                          type="button"
                          onClick={() => openClusterRecordPreview(rec)}
                          className="inline-flex items-center gap-1 rounded-md border border-[var(--border-strong)] bg-[var(--bg-panel)] px-2.5 py-1 text-xs font-medium text-[var(--ink-primary)] hover:border-[var(--accent)] hover:text-[var(--accent)]"
                        >
                          <Play className="h-3.5 w-3.5" />
                          播放
                        </button>
                      ) : (
                        <button
                          type="button"
                          onClick={() => wb.applyHistoryRecord(rec)}
                          className="rounded-md border border-[var(--border-strong)] bg-[var(--bg-panel)] px-2.5 py-1 text-xs font-medium text-[var(--ink-primary)] hover:border-[var(--accent)] hover:text-[var(--accent)]"
                        >
                          复用参数
                        </button>
                      )}
                    </div>
                  </div>
                </div>
              </div>
            );
          })}
        </div>
      </section>

      {/* In-Place Lightbox Preview (stays right in Queue, never jumps away to Workbench) */}
      <LightboxModal
        record={lightboxRecord}
        currentIndex={(() => {
          if (!lightboxRecord) return undefined;
          const idx = previewableImages.findIndex((x) => x.id === lightboxRecord.id);
          return idx >= 0 ? idx + 1 : undefined;
        })()}
        totalCount={previewableImages.length > 0 ? previewableImages.length : undefined}
        adjacentUrls={(() => {
          if (!lightboxRecord || previewableImages.length < 2) return undefined;
          const idx = previewableImages.findIndex((x) => x.id === lightboxRecord.id);
          if (idx < 0) return undefined;
          const prev = previewableImages[(idx - 1 + previewableImages.length) % previewableImages.length];
          const next = previewableImages[(idx + 1) % previewableImages.length];
          return [
            prev?.files[0] ? `/files/${prev.files[0]}` : null,
            next?.files[0] ? `/files/${next.files[0]}` : null,
          ];
        })()}
        onClose={() => setLightboxRecord(null)}
        onSelectRecord={(rec) => setLightboxRecord(rec)}
        onNavigate={
          previewableImages.length > 1
            ? (dir) => {
                if (!lightboxRecord) return;
                const idx = previewableImages.findIndex((x) => x.id === lightboxRecord.id);
                if (idx < 0) return;
                const next = (idx + dir + previewableImages.length) % previewableImages.length;
                setLightboxRecord(previewableImages[next]);
              }
            : undefined
        }
        boards={boardsData?.items ?? []}
        upscaleAvailable={Boolean(health?.upscaleAvailable ?? health?.cluster?.upscaleAvailable)}
      />

      {/* In-Place Video / TTS Media Preview Modal for Queue */}
      <ModalDialog
        open={Boolean(mediaPreviewRecord)}
        onClose={() => setMediaPreviewRecord(null)}
        title={mediaPreviewRecord?.source === "video" ? "视频任务预览" : "语音任务预览"}
        subtitle={
          mediaPreviewRecord
            ? `${mediaPreviewRecord.model}${formatRecordDimensionMeta(mediaPreviewRecord) ? ` · ${formatRecordDimensionMeta(mediaPreviewRecord)}` : ""}`
            : undefined
        }
        widthClass="w-[min(94vw,860px)]"
      >
        {mediaPreviewRecord && mediaPreviewRecord.files[0] && (
          <div className="space-y-3 p-4">
            {mediaPreviewRecord.source === "video" ? (
              <StudioVideoPlayer
                src={`/files/${mediaPreviewRecord.files[0]}`}
                width={mediaPreviewRecord.width || 1280}
                height={mediaPreviewRecord.height || 720}
                autoPlay
                className="max-h-[62dvh] w-full"
                onCaptureFrameToEdit={(uploadedUrl) => {
                  wb.appendRefImage(uploadedUrl, { navigate: true });
                  setMediaPreviewRecord(null);
                }}
                captureFrameLabel="抽帧送参考"
              />
            ) : (
              <audio
                src={resolveMediaUrl(`/files/${mediaPreviewRecord.files[0]}`)}
                controls
                autoPlay
                className="w-full"
              />
            )}
            <p className="rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-3 text-xs leading-relaxed text-[var(--ink-primary)]">
              {mediaPreviewRecord.prompt}
            </p>
            <div className="flex items-center justify-end gap-2">
              {mediaPreviewRecord.source === "video" && (
                <button
                  type="button"
                  onClick={() => {
                    wb.applyHistoryRecord(mediaPreviewRecord);
                    setMediaPreviewRecord(null);
                  }}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-[var(--accent-border)] bg-[var(--accent-soft)] px-3 py-1.5 text-xs font-medium text-[var(--accent)] hover:bg-[var(--accent)] hover:text-white"
                >
                  前往视频工坊复用
                </button>
              )}
              <a
                href={resolveMediaUrl(`/files/${mediaPreviewRecord.files[0]}`)}
                download
                className="inline-flex items-center gap-1.5 rounded-lg border border-[var(--border-strong)] px-3 py-1.5 text-xs font-medium text-[var(--ink-primary)] hover:bg-[var(--bg-hover)]"
              >
                <Download className="h-3.5 w-3.5" />
                下载文件
              </a>
            </div>
          </div>
        )}
      </ModalDialog>
    </div>
  );
}
