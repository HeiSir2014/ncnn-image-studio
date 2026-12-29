import { useEffect, useRef, useState } from "react";
import {
  BookmarkPlus,
  Columns2,
  Copy,
  Download,
  ExternalLink,
  FileSearch,
  Film,
  Grid2x2,
  ImagePlus,
  Maximize2,
  Paintbrush,
  Scissors,
  Share2,
  Sparkles,
  Square,
  UserPlus,
  X,
  ZoomIn,
} from "lucide-react";
import { api, resolveMediaUrl, resolveThumbUrl } from "../api/client";
import type { HistoryRecord } from "../api/types";
import { copyText } from "../lib/clipboard";
import { SmartImage } from "./SmartImage";
import { SplitCompareStage } from "./SplitCompareStage";
import { useQueueStore } from "../stores/queueStore";
import { showToast } from "../stores/toastStore";
import { selectUpscaleStateForImage, useUpscaleStore } from "../stores/upscaleStore";
import { useWorkbenchStore } from "../stores/workbenchStore";

interface HeroStageProps {
  activeRecord: HistoryRecord | null;
  upscaleAvailable: boolean;
  cutoutAvailable: boolean;
  onOpenRecipes: () => void;
  onInspectPngInfo: (url: string) => void;
  onOpenCanvasEditor: (url: string) => void;
  onQuickSaveAsset: (url: string, promptHint: string) => void;
  onOpenLightbox: () => void;
  onClearStage: () => void;
}

export function HeroStage({
  activeRecord,
  upscaleAvailable,
  cutoutAvailable,
  onOpenRecipes,
  onInspectPngInfo,
  onOpenCanvasEditor,
  onQuickSaveAsset,
  onOpenLightbox,
  onClearStage,
}: HeroStageProps) {
  const wb = useWorkbenchStore();
  const queue = useQueueStore();
  const upscale = useUpscaleStore();
  const [checker, setChecker] = useState(false);
  const seenStageSrDoneIdRef = useRef<string | null>(null);
  const [loupePos, setLoupePos] = useState<{ x: number; y: number } | null>(null);
  const [livePreviewUrl, setLivePreviewUrl] = useState<string | null>(null);
  const [exposureFrames, setExposureFrames] = useState<string[]>([]);
  const [selectedExposureIdx, setSelectedExposureIdx] = useState<number | null>(null);
  const [postOpStatus, setPostOpStatus] = useState<string | null>(null);
  const [postOpError, setPostOpError] = useState<string | null>(null);
  const [srCreativity, setSrCreativity] = useState<number>(4);
  const [sharing, setSharing] = useState(false);
  const [shareResultUrl, setShareResultUrl] = useState<string | null>(null);

  const handleShareCurrent = async () => {
    const recId = activeRecord?.id ?? wb.stage.activeRecordId;
    if (!recId || sharing) return;
    setSharing(true);
    try {
      const res = await api.createShare(recId, 0);
      setShareResultUrl(res.share_url);
      const copied = await copyText(res.share_url);
      if (copied) {
        showToast("已生成公开分享页并复制链接（7 天有效，免登录可看图与做同款）", "ok", 3600);
      } else {
        showToast("公开分享页已生成，请点击下方「复制链接」或「系统分享」", "info", 3800);
      }
    } catch (err) {
      showToast(`生成分享链接失败：${err instanceof Error ? err.message : String(err)}`, "error");
    } finally {
      setSharing(false);
    }
  };

  const isRunning = Boolean(queue.runningId);

  // Poll /api/live-preview at 650ms while a job runs & capture Exposure Sheet step filmstrip
  useEffect(() => {
    if (!isRunning) {
      setLivePreviewUrl(null);
      return;
    }
    setExposureFrames([]);
    setSelectedExposureIdx(null);
    let alive = true;
    let lastSize = -1;
    const poll = async () => {
      try {
        const res = await fetch(resolveMediaUrl(`/api/live-preview?t=${Date.now()}`), { credentials: "include" });
        if (!alive) return;
        if (res.status === 200) {
          const blob = await res.blob();
          if (blob.size !== lastSize && blob.size > 0) {
            lastSize = blob.size;
            const url = URL.createObjectURL(blob);
            setLivePreviewUrl(url);
            setExposureFrames((prev) => [...prev.slice(-11), url]);
          }
        }
      } catch {
        // transient preview poll failure is harmless
      }
    };
    void poll();
    const timer = setInterval(poll, 700);
    return () => {
      alive = false;
      clearInterval(timer);
    };
  }, [isRunning]);

  const currentUrl =
    wb.stage.activeImageUrl || (activeRecord?.files[0] ? `/files/${activeRecord.files[0]}` : null);
  const compareBefore = wb.stage.compareBeforeUrl;
  const canCompare = Boolean(wb.stage.compareMode && currentUrl && compareBefore && compareBefore !== currentUrl);
  const stageSrState = selectUpscaleStateForImage(
    upscale.items,
    currentUrl,
    activeRecord?.id ?? wb.stage.activeRecordId
  );

  useEffect(() => {
    seenStageSrDoneIdRef.current = stageSrState.latestDoneItem?.id ?? null;
    setShareResultUrl(null);
  }, [currentUrl]);

  useEffect(() => {
    const done = stageSrState.latestDoneItem;
    if (!done || !done.resultUrl || done.id === seenStageSrDoneIdRef.current || !currentUrl) return;
    seenStageSrDoneIdRef.current = done.id;
    wb.setStage({
      compareBeforeUrl: currentUrl,
      activeImageUrl: done.resultUrl,
      activeRecordId: done.resultHistoryId ?? wb.stage.activeRecordId,
      compareMode: true,
    });
  }, [stageSrState.latestDoneItem, currentUrl]);

  const runInPlaceUpscale = (scale: 1 | 2) => {
    if (!currentUrl) return;
    setPostOpError(null);
    upscale.enqueue({
      sourceRecordId: activeRecord?.id ?? wb.stage.activeRecordId ?? undefined,
      sourceUrl: currentUrl,
      scale,
      creativity: srCreativity,
      prompt: activeRecord?.prompt || wb.prompt || undefined,
    });
  };

  const runInPlaceCutout = async () => {
    if (!currentUrl || postOpStatus) return;
    setPostOpError(null);
    setPostOpStatus("BiRefNet 高精度抠图中…");
    try {
      const res = await api.cutoutImage({ image_url: currentUrl });
      const outUrl = res.data?.[0]?.url || res.url;
      if (outUrl) {
        setChecker(true);
        wb.setStage({
          compareBeforeUrl: currentUrl,
          activeImageUrl: outUrl,
          activeRecordId: res.history_id ?? wb.stage.activeRecordId,
          compareMode: true,
        });
        window.dispatchEvent(new CustomEvent("studio:history-refresh"));
      }
    } catch (err) {
      setPostOpError(err instanceof Error ? err.message : String(err));
    } finally {
      setPostOpStatus(null);
    }
  };

  return (
    <div className="relative flex shrink-0 flex-col bg-[var(--bg-stage)] md:min-h-0 md:flex-1 md:overflow-hidden">
      {/* Top micro telemetry strip over stage (metadata scrolls/truncates left, key actions stay pinned right) */}
      <div className="flex shrink-0 items-center justify-between gap-2 border-b border-[var(--border-hairline)] bg-[var(--bg-panel)]/90 px-2.5 py-1.5 text-[11px] backdrop-blur sm:px-3">
        <div className="no-scrollbar flex min-w-0 flex-1 items-center gap-1.5 overflow-x-auto whitespace-nowrap sm:gap-2">
          {activeRecord ? (
            <>
              <span className="font-mono-num max-w-[125px] truncate rounded bg-[var(--bg-surface)] px-1.5 py-0.5 font-medium text-[var(--ink-primary)] sm:max-w-none">
                {activeRecord.model}
              </span>
              {activeRecord.width > 0 && (
                <span className="font-mono-num shrink-0 text-[var(--ink-secondary)]">
                  {activeRecord.width}×{activeRecord.height}
                </span>
              )}
              {activeRecord.seed != null && activeRecord.seed > 0 && (
                <span className="font-mono-num hidden shrink-0 text-[var(--ink-muted)] md:inline">
                  Seed {activeRecord.seed}
                </span>
              )}
              {activeRecord.loraPath && (
                <span className="font-mono-num hidden shrink-0 rounded bg-[var(--accent-soft)] px-1.5 py-0.5 text-[var(--accent)] sm:inline">
                  {activeRecord.loraPath.replace(/\.safetensors$/i, "")} · {activeRecord.loraScale ?? 0.85}
                </span>
              )}
              {activeRecord.timings?.totalMs ? (
                <span
                  title={`TE ${Math.round(activeRecord.timings.textEncoderMs)}ms · DiT ${Math.round(activeRecord.timings.transformerMs)}ms · VAE ${Math.round(activeRecord.timings.vaeDecoderMs)}ms`}
                  className="font-mono-num hidden shrink-0 text-[var(--ok)] sm:inline"
                >
                  {(activeRecord.timings.totalMs / 1000).toFixed(1)}s
                  <span className="ml-1 hidden text-[10px] text-[var(--ink-muted)] xl:inline">
                    (TE {(activeRecord.timings.textEncoderMs / 1000).toFixed(1)}s · DiT{" "}
                    {(activeRecord.timings.transformerMs / 1000).toFixed(1)}s)
                  </span>
                </span>
              ) : null}
            </>
          ) : (
            <span className="truncate text-[var(--ink-muted)]">光学暗房舞台 · 实时去噪预览</span>
          )}
        </div>

        <div className="flex shrink-0 items-center gap-1 whitespace-nowrap sm:gap-1.5">
          {compareBefore && currentUrl && compareBefore !== currentUrl && (
            <button
              type="button"
              onClick={() => wb.setStage({ compareMode: !wb.stage.compareMode })}
              className={`inline-flex items-center gap-1 rounded px-2 py-0.5 text-[11px] font-medium transition-colors ${
                wb.stage.compareMode
                  ? "bg-[var(--accent)] text-white"
                  : "border border-[var(--border-hairline)] text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
              }`}
            >
              <Columns2 className="h-3 w-3" />
              <span className="hidden sm:inline">前后卷帘</span>
            </button>
          )}
          {currentUrl && (
            <button
              type="button"
              onClick={onOpenLightbox}
              title="全屏放大检视（支持滚轮/双指缩放与左右切换）"
              className="inline-flex items-center gap-1 rounded border border-[var(--border-hairline)] px-2 py-0.5 text-[11px] font-medium text-[var(--ink-secondary)] transition-colors hover:border-[var(--accent)] hover:text-[var(--accent)]"
            >
              <Maximize2 className="h-3 w-3" />
              <span className="hidden sm:inline">全屏放大</span>
            </button>
          )}
          <button
            type="button"
            onClick={() => wb.setStage({ zoom2x: !wb.stage.zoom2x })}
            className={`hidden items-center gap-1 rounded px-2 py-0.5 text-[11px] font-medium transition-colors sm:inline-flex ${
              wb.stage.zoom2x
                ? "bg-[var(--accent)] text-white"
                : "border border-[var(--border-hairline)] text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
            }`}
          >
            <ZoomIn className="h-3 w-3" />
            2× 放大镜
          </button>
          <button
            type="button"
            onClick={() => setChecker((c) => !c)}
            title="切换透明底棋盘格背景"
            className={`inline-flex items-center gap-1 rounded px-2 py-0.5 text-[11px] font-medium transition-colors ${
              checker
                ? "bg-[var(--accent-soft)] text-[var(--accent)]"
                : "border border-[var(--border-hairline)] text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
            }`}
          >
            <Grid2x2 className="h-3 w-3" />
            <span className="hidden sm:inline">透明底</span>
          </button>
          {currentUrl && !isRunning && (
            <button
              type="button"
              onClick={onClearStage}
              aria-label="回到新创作"
              title="收起当前舞台预览，回到极简创作页"
              className="inline-flex items-center gap-1 rounded border border-[var(--border-hairline)] px-2 py-0.5 text-[11px] font-medium text-[var(--ink-primary)] transition-colors hover:border-[var(--accent)] hover:text-[var(--accent)]"
            >
              <X className="h-3 w-3" />
              <span>新创作</span>
            </button>
          )}
        </div>
      </div>

      {/* Main optical viewport */}
      <div
        className={`relative flex h-[38dvh] min-h-[220px] max-h-[420px] items-center justify-center overflow-hidden p-3 sm:p-4 md:h-auto md:min-h-0 md:max-h-none md:flex-1 ${checker ? "bg-checker" : ""}`}
        onMouseMove={(e) => {
          if (!wb.stage.zoom2x) return;
          const rect = e.currentTarget.getBoundingClientRect();
          setLoupePos({
            x: ((e.clientX - rect.left) / rect.width) * 100,
            y: ((e.clientY - rect.top) / rect.height) * 100,
          });
        }}
        onMouseLeave={() => setLoupePos(null)}
      >
        {isRunning && livePreviewUrl ? (
          <div className="relative flex max-h-full max-w-full flex-col items-center">
            <img
              src={livePreviewUrl}
              alt="Live denoising preview"
              className="max-h-[calc(100%-24px)] max-w-full rounded-lg border border-[var(--accent-border)] object-contain shadow-2xl"
            />
            <span className="mt-2 font-mono-num text-[11px] text-[var(--accent)]">
              实时去噪预览 · {wb.stage.liveStatus || "推理中…"}
            </span>
          </div>
        ) : canCompare && compareBefore && currentUrl ? (
          <SplitCompareStage
            beforeSrc={resolveMediaUrl(compareBefore)}
            afterSrc={resolveMediaUrl(currentUrl)}
            beforeAlt="Before"
            afterAlt="After"
            beforeLabel="处理前"
            afterLabel="处理后"
            ariaLabel="前后对比卷帘位置"
            className="h-full w-full shadow-2xl"
          />
        ) : currentUrl ? (
          <img
            src={resolveMediaUrl(currentUrl)}
            alt={activeRecord?.prompt || "Generated preview"}
            fetchPriority="high"
            decoding="async"
            draggable
            onDragStart={(e) => {
              const name = activeRecord?.files[0] || currentUrl.slice(currentUrl.lastIndexOf("/") + 1) || "stage.png";
              e.dataTransfer.setData("application/x-studio-image-url", JSON.stringify({ url: currentUrl, name }));
              e.dataTransfer.setData("text/uri-list", resolveMediaUrl(currentUrl));
              e.dataTransfer.effectAllowed = "copy";
            }}
            onClick={() => {
              if (!wb.stage.zoom2x) onOpenLightbox();
            }}
            title="点击全屏放大检视细节，或直接拖入下方参考图区域"
            className="max-h-full max-w-full cursor-zoom-in rounded-lg border border-[var(--border-hairline)] object-contain shadow-2xl transition-transform duration-150"
            style={
              wb.stage.zoom2x && loupePos
                ? { transform: "scale(2)", transformOrigin: `${loupePos.x}% ${loupePos.y}%` }
                : undefined
            }
          />
        ) : (
          <div className="flex max-w-sm flex-col items-center gap-2.5 text-center">
            <div className="flex h-12 w-12 items-center justify-center rounded-2xl border border-[var(--accent-border)] bg-[var(--accent-soft)] text-[var(--accent)]">
              <Sparkles className="h-5 w-5 animate-pulse" />
            </div>
            <div className="space-y-1">
              <p className="text-sm font-semibold text-[var(--ink-primary)]">
                {wb.stage.liveStatus || "正在准备模型与显存…"}
              </p>
              <p className="text-xs text-[var(--ink-secondary)]">
                推理启动后将自动显示实时去噪画面，期间可继续在下方编辑新提示词加入队列
              </p>
            </div>
          </div>
        )}

        {/* Running / Post-op overlay badge */}
        {(isRunning || postOpStatus || stageSrState.activeItem) && (
          <div className="absolute left-1/2 top-3 flex -translate-x-1/2 items-center gap-2.5 rounded-full border border-[var(--accent-border)] bg-[var(--bg-panel)]/95 px-3.5 py-1.5 text-xs shadow-lg backdrop-blur">
            <span className="h-2 w-2 animate-pulse rounded-full bg-[var(--accent)]" />
            <span className="font-medium text-[var(--ink-primary)]">
              {postOpStatus ||
                (stageSrState.activeItem
                  ? stageSrState.activeItem.status === "running"
                    ? `Kandinsky-SR ×${stageSrState.activeItem.scale} 处理中…`
                    : `当前图超分排队 #${stageSrState.queuePosition}`
                  : wb.stage.liveStatus || "GPU 节点推理中…")}
            </span>
            {isRunning && !postOpStatus && !stageSrState.activeItem && (
              <button
                type="button"
                onClick={() => void queue.cancelRunning()}
                className="inline-flex items-center gap-1 rounded-full bg-[var(--danger-soft)] px-2 py-0.5 text-[11px] font-medium text-[var(--danger)] hover:bg-[var(--danger)] hover:text-white"
              >
                <Square className="h-2.5 w-2.5 fill-current" />
                停止
              </button>
            )}
          </div>
        )}

        {postOpError && (
          <div className="absolute bottom-14 left-1/2 -translate-x-1/2 rounded-md border border-[var(--danger)]/40 bg-[var(--bg-panel)] px-3 py-1.5 text-xs text-[var(--danger)] shadow-lg">
            {postOpError}
          </div>
        )}
      </div>

      {/* Live Denoising Exposure Sheet (forge-neo-remi pattern) */}
      {exposureFrames.length > 1 && (
        <div className="flex items-center gap-2 overflow-x-auto border-t border-[var(--border-hairline)] bg-[var(--bg-panel)]/95 px-3 py-2">
          <span className="font-mono-num shrink-0 text-[11px] font-medium text-[var(--ink-secondary)]">
            去噪曝光表 ({exposureFrames.length} 步)
          </span>
          <div className="flex items-center gap-1.5">
            {exposureFrames.map((frameUrl, idx) => (
              <button
                key={`${frameUrl}-${idx}`}
                type="button"
                onClick={() => {
                  setSelectedExposureIdx(idx);
                  wb.setStage({ activeImageUrl: frameUrl, compareMode: false });
                }}
                className={`relative h-11 w-11 shrink-0 overflow-hidden rounded border transition-all ${
                  selectedExposureIdx === idx
                    ? "border-[var(--accent)] ring-2 ring-[var(--accent)]"
                    : "border-[var(--border-hairline)] opacity-80 hover:opacity-100"
                }`}
              >
                <img src={frameUrl} alt={`Step ${idx + 1}`} className="h-full w-full object-cover" />
                <span className="font-mono-num absolute bottom-0 right-0 bg-black/75 px-1 text-[9px] text-white">
                  S{idx + 1}
                </span>
              </button>
            ))}
          </div>
        </div>
      )}

      {/* Multi-image Batch Switcher Strip when active record has n > 1 outputs */}
      {activeRecord && activeRecord.files.length > 1 && (
        <div className="flex items-center justify-center gap-1.5 border-t border-[var(--border-hairline)] bg-[var(--bg-panel)]/95 px-3 py-1.5">
          <span className="font-mono-num mr-1 text-[10px] text-[var(--ink-muted)]">
            批次 {activeRecord.files.length} 张
          </span>
          {activeRecord.files.map((fname, idx) => {
            const url = `/files/${fname}`;
            const isCurrent = currentUrl === url;
            const itemSeed = activeRecord.items[idx]?.seed;
            return (
              <button
                key={fname}
                type="button"
                onClick={() => wb.setStage({ activeImageUrl: url, compareMode: false })}
                title={itemSeed ? `第 ${idx + 1} 张 · Seed ${itemSeed}` : `第 ${idx + 1} 张`}
                className={`relative h-10 w-10 overflow-hidden rounded border transition-all ${
                  isCurrent
                    ? "border-[var(--accent)] ring-2 ring-[var(--accent)]"
                    : "border-[var(--border-hairline)] opacity-75 hover:opacity-100"
                }`}
              >
                <SmartImage
                  src={resolveThumbUrl(url)}
                  fallbackSrc={resolveMediaUrl(url)}
                  alt={`Batch ${idx + 1}`}
                  className="h-full w-full object-cover"
                />
                <span className="font-mono-num absolute bottom-0 right-0 bg-black/75 px-1 text-[9px] text-white">
                  {idx + 1}
                </span>
              </button>
            );
          })}
        </div>
      )}

      {/* Inline Share Link Bar (guaranteed synchronous 1-tap copy & native share on iOS Safari / WeChat) */}
      {shareResultUrl && (
        <div className="flex flex-wrap items-center justify-between gap-2 border-t border-[var(--accent-border)] bg-[var(--bg-panel)] px-3 py-1.5 text-xs text-[var(--ink-primary)]">
          <div className="flex min-w-0 flex-1 items-center gap-1.5 rounded-md bg-[var(--accent-soft)] px-2 py-1">
            <Share2 className="h-3.5 w-3.5 shrink-0 text-[var(--accent)]" />
            <span className="font-mono-num min-w-0 truncate text-[11px] font-medium text-[var(--ink-primary)]" title={shareResultUrl}>
              {shareResultUrl}
            </span>
          </div>
          <div className="flex shrink-0 items-center gap-1.5">
            <button
              type="button"
              onClick={() => {
                void copyText(shareResultUrl).then((ok) => {
                  showToast(ok ? "已复制公开分享链接（7 天有效）" : "复制受限，请点击「打开」后从浏览器分享", ok ? "ok" : "warn", 2200);
                });
              }}
              className="inline-flex shrink-0 items-center gap-1 whitespace-nowrap rounded-md bg-[var(--accent)] px-2.5 py-1 text-[11px] font-medium text-white hover:bg-[var(--accent-hover)]"
            >
              <Copy className="h-3 w-3" />
              复制链接
            </button>
            {typeof navigator !== "undefined" && typeof navigator.share === "function" && (
              <button
                type="button"
                onClick={() => {
                  void navigator.share({ title: activeRecord?.model || "YtAGI", url: shareResultUrl }).catch(() => {});
                }}
                className="inline-flex shrink-0 items-center gap-1 whitespace-nowrap rounded-md border border-[var(--accent-border)] bg-[var(--bg-panel)] px-2 py-1 text-[11px] font-medium text-[var(--accent)] hover:bg-[var(--bg-hover)]"
              >
                系统分享
              </button>
            )}
            <a
              href={shareResultUrl}
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex shrink-0 items-center gap-1 whitespace-nowrap rounded-md border border-[var(--border-hairline)] bg-[var(--bg-panel)] px-2 py-1 text-[11px] font-medium text-[var(--ink-primary)] hover:bg-[var(--bg-hover)]"
            >
              <ExternalLink className="h-3 w-3" />
              打开
            </a>
            <button
              type="button"
              aria-label="关闭分享链接栏"
              onClick={() => setShareResultUrl(null)}
              className="inline-flex h-6 w-6 shrink-0 items-center justify-center rounded-md text-[var(--ink-secondary)] hover:bg-[var(--bg-hover)]"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          </div>
        </div>
      )}

      {/* Bottom Floating Action Dock when an image is on stage (single horizontal swipe row on mobile) */}
      {currentUrl && (
        <div className="no-scrollbar flex shrink-0 items-center justify-between gap-2 overflow-x-auto border-t border-[var(--border-hairline)] bg-[var(--bg-panel)] px-3 py-2 md:flex-wrap">
          <div className="flex shrink-0 items-center gap-1.5 whitespace-nowrap md:flex-wrap">
            {upscaleAvailable && (
              <div className="inline-flex items-center gap-1 rounded-md border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-0.5">
                <button
                  type="button"
                  disabled={Boolean(stageSrState.activeItem)}
                  onClick={() => runInPlaceUpscale(1)}
                  className="inline-flex items-center gap-1 rounded px-2 py-1 text-[11px] font-medium text-[var(--ink-primary)] hover:bg-[var(--bg-hover)] disabled:opacity-50"
                >
                  <Sparkles className="h-3 w-3 text-[var(--accent)]" />
                  {stageSrState.activeItem?.scale === 1
                    ? stageSrState.activeItem.status === "running"
                      ? "精修中…"
                      : `排队 #${stageSrState.queuePosition}`
                    : "精修 ×1"}
                </button>
                <button
                  type="button"
                  disabled={Boolean(stageSrState.activeItem)}
                  onClick={() => runInPlaceUpscale(2)}
                  className="inline-flex items-center gap-1 rounded bg-[var(--accent)] px-2 py-1 text-[11px] font-medium text-white hover:bg-[var(--accent-hover)] disabled:opacity-50"
                >
                  {stageSrState.activeItem?.scale === 2
                    ? stageSrState.activeItem.status === "running"
                      ? "超清中…"
                      : `排队 #${stageSrState.queuePosition}`
                    : "超清 ×2"}
                </button>
                <select
                  aria-label="超分重绘强度"
                  value={srCreativity}
                  onChange={(e) => setSrCreativity(Number(e.target.value))}
                  className="font-mono-num rounded bg-transparent px-1 py-0.5 text-[11px] text-[var(--ink-secondary)] outline-none"
                >
                  <option value={2}>强度2(动漫/字)</option>
                  <option value={4}>强度4(人像)</option>
                  <option value={5}>强度5(微距)</option>
                  <option value={6}>强度6(强纹理)</option>
                </select>
              </div>
            )}

            {cutoutAvailable && (
              <button
                type="button"
                disabled={Boolean(postOpStatus)}
                onClick={() => void runInPlaceCutout()}
                className="inline-flex items-center gap-1 rounded-md border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2.5 py-1 text-[11px] font-medium text-[var(--ink-primary)] hover:bg-[var(--bg-hover)] disabled:opacity-50"
              >
                <Scissors className="h-3 w-3" />
                抠图
              </button>
            )}

            <button
              type="button"
              onClick={() => wb.appendRefImage(currentUrl)}
              title="追加当前舞台成图到参考图槽位（不清空现有参考图）"
              className="inline-flex items-center gap-1 rounded-md border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2.5 py-1 text-[11px] font-medium text-[var(--ink-primary)] hover:border-[var(--accent)] hover:text-[var(--accent)]"
            >
              <ImagePlus className="h-3 w-3" />
              +参考
            </button>
            <button
              type="button"
              onClick={() => wb.sendToEdit(currentUrl, activeRecord?.id)}
              title="设为唯一编辑底图（#1）"
              className="inline-flex items-center gap-1 rounded-md border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2.5 py-1 text-[11px] font-medium text-[var(--ink-primary)] hover:bg-[var(--bg-hover)]"
            >
              <ImagePlus className="h-3 w-3" />
              送去编辑
            </button>
            <button
              type="button"
              onClick={() => onOpenCanvasEditor(currentUrl)}
              className="inline-flex items-center gap-1 rounded-md border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2.5 py-1 text-[11px] font-medium text-[var(--ink-primary)] hover:bg-[var(--bg-hover)]"
            >
              <Paintbrush className="h-3 w-3 text-[var(--accent)]" />
              画布标注
            </button>
            <button
              type="button"
              onClick={() => wb.sendToVideo(currentUrl, activeRecord?.prompt)}
              className="inline-flex items-center gap-1 rounded-md border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2.5 py-1 text-[11px] font-medium text-[var(--ink-primary)] hover:bg-[var(--bg-hover)]"
            >
              <Film className="h-3 w-3" />
              送去视频
            </button>
          </div>

          <div className="flex shrink-0 items-center gap-1.5 whitespace-nowrap">
            <button
              type="button"
              onClick={() => onQuickSaveAsset(currentUrl, activeRecord?.prompt || wb.prompt)}
              className="inline-flex items-center gap-1 rounded-md border border-[var(--border-hairline)] px-2 py-1 text-[11px] text-[var(--ink-secondary)] hover:bg-[var(--bg-hover)] hover:text-[var(--ink-primary)]"
            >
              <UserPlus className="h-3 w-3" />
              存资产
            </button>
            <button
              type="button"
              onClick={onOpenRecipes}
              className="inline-flex items-center gap-1 rounded-md border border-[var(--border-hairline)] px-2 py-1 text-[11px] text-[var(--ink-secondary)] hover:bg-[var(--bg-hover)] hover:text-[var(--ink-primary)]"
            >
              <BookmarkPlus className="h-3 w-3" />
              存配方
            </button>
            <button
              type="button"
              onClick={() => onInspectPngInfo(currentUrl)}
              className="inline-flex items-center gap-1 rounded-md border border-[var(--border-hairline)] px-2 py-1 text-[11px] text-[var(--ink-secondary)] hover:bg-[var(--bg-hover)] hover:text-[var(--ink-primary)]"
            >
              <FileSearch className="h-3 w-3" />
              PNG 信息
            </button>
            {(activeRecord?.id || wb.stage.activeRecordId) && (
              <button
                type="button"
                disabled={sharing}
                onClick={() => void handleShareCurrent()}
                title="生成免登录公开分享页链接（7 天有效，仅公开成品图）"
                className="inline-flex items-center gap-1 rounded-md border border-[var(--accent-border)] bg-[var(--accent-soft)] px-2 py-1 text-[11px] font-medium text-[var(--accent)] hover:bg-[var(--accent)] hover:text-white disabled:opacity-50"
              >
                <Share2 className="h-3 w-3" />
                {sharing ? "分享中…" : "分享"}
              </button>
            )}
            <a
              href={resolveMediaUrl(currentUrl)}
              download
              className="inline-flex items-center gap-1 rounded-md border border-[var(--border-hairline)] px-2 py-1 text-[11px] text-[var(--ink-secondary)] hover:bg-[var(--bg-hover)] hover:text-[var(--ink-primary)]"
            >
              <Download className="h-3 w-3" />
              下载
            </a>
          </div>
        </div>
      )}
    </div>
  );
}
