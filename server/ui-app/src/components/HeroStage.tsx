import { useEffect, useState } from "react";
import {
  BookmarkPlus,
  Columns2,
  Download,
  FileSearch,
  Film,
  Grid2x2,
  ImagePlus,
  Maximize2,
  Paintbrush,
  Scissors,
  Sparkles,
  Square,
  UserPlus,
  X,
  ZoomIn,
} from "lucide-react";
import { api, resolveMediaUrl } from "../api/client";
import type { HistoryRecord } from "../api/types";
import { useQueueStore } from "../stores/queueStore";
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
  const [splitPct, setSplitPct] = useState(50);
  const [checker, setChecker] = useState(false);
  const [loupePos, setLoupePos] = useState<{ x: number; y: number } | null>(null);
  const [livePreviewUrl, setLivePreviewUrl] = useState<string | null>(null);
  const [exposureFrames, setExposureFrames] = useState<string[]>([]);
  const [selectedExposureIdx, setSelectedExposureIdx] = useState<number | null>(null);
  const [postOpStatus, setPostOpStatus] = useState<string | null>(null);
  const [postOpError, setPostOpError] = useState<string | null>(null);
  const [srCreativity, setSrCreativity] = useState<number>(4);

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

  const runInPlaceUpscale = async (scale: 1 | 2) => {
    if (!currentUrl || postOpStatus) return;
    setPostOpError(null);
    setPostOpStatus(`Kandinsky-SR ×${scale} (强度 ${srCreativity}) 处理中…`);
    try {
      const res = await api.upscaleImage({
        image_url: currentUrl,
        scale,
        creativity: srCreativity,
        parent_id: activeRecord?.id ?? wb.stage.activeRecordId ?? undefined,
        prompt: activeRecord?.prompt || wb.prompt || undefined,
      });
      const outUrl = res.data?.[0]?.url;
      if (outUrl) {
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
    <div className="relative flex min-h-0 flex-1 flex-col bg-[var(--bg-stage)] md:overflow-hidden">
      {/* Top micro telemetry strip over stage */}
      <div className="no-scrollbar flex shrink-0 items-center justify-between gap-2 overflow-x-auto border-b border-[var(--border-hairline)] bg-[var(--bg-panel)]/90 px-3 py-1.5 text-[11px] backdrop-blur">
        <div className="flex shrink-0 items-center gap-2 whitespace-nowrap">
          {activeRecord ? (
            <>
              <span className="font-mono-num rounded bg-[var(--bg-surface)] px-1.5 py-0.5 font-medium text-[var(--ink-primary)]">
                {activeRecord.model}
              </span>
              {activeRecord.width > 0 && (
                <span className="font-mono-num text-[var(--ink-secondary)]">
                  {activeRecord.width}×{activeRecord.height}
                </span>
              )}
              {activeRecord.seed != null && activeRecord.seed > 0 && (
                <span className="font-mono-num hidden text-[var(--ink-muted)] sm:inline">
                  Seed {activeRecord.seed}
                </span>
              )}
              {activeRecord.loraPath && (
                <span className="font-mono-num rounded bg-[var(--accent-soft)] px-1.5 py-0.5 text-[var(--accent)]">
                  {activeRecord.loraPath.replace(/\.safetensors$/i, "")} · {activeRecord.loraScale ?? 0.85}
                </span>
              )}
              {activeRecord.timings?.totalMs ? (
                <span
                  title={`TE ${Math.round(activeRecord.timings.textEncoderMs)}ms · DiT ${Math.round(activeRecord.timings.transformerMs)}ms · VAE ${Math.round(activeRecord.timings.vaeDecoderMs)}ms`}
                  className="font-mono-num text-[var(--ok)]"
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
            <span className="text-[var(--ink-muted)]">光学暗房舞台 · 支持拖放 PNG 自动读取配方</span>
          )}
        </div>

        <div className="flex shrink-0 items-center gap-1.5 whitespace-nowrap">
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
              前后卷帘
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
              全屏放大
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
            className={`inline-flex items-center gap-1 rounded px-2 py-0.5 text-[11px] font-medium transition-colors ${
              checker
                ? "bg-[var(--accent-soft)] text-[var(--accent)]"
                : "border border-[var(--border-hairline)] text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
            }`}
          >
            <Grid2x2 className="h-3 w-3" />
            透明底
          </button>
          {currentUrl && !isRunning && (
            <button
              type="button"
              onClick={onClearStage}
              aria-label="清空舞台"
              title="清空当前舞台预览，回到干净创作状态"
              className="inline-flex items-center gap-1 rounded border border-[var(--border-hairline)] px-2 py-0.5 text-[11px] text-[var(--ink-muted)] transition-colors hover:border-[var(--danger)]/40 hover:text-[var(--danger)]"
            >
              <X className="h-3 w-3" />
              清空
            </button>
          )}
        </div>
      </div>

      {/* Main optical viewport (compact on mobile when clean/empty so prompt composer sits front-and-center) */}
      <div
        className={`relative flex items-center justify-center overflow-hidden p-3 sm:p-4 md:min-h-0 md:max-h-none md:flex-1 ${
          currentUrl || isRunning
            ? "min-h-[38dvh] max-h-[54dvh] flex-1"
            : "min-h-[150px] py-6 flex-1"
        } ${checker ? "bg-checker" : ""}`}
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
          <div className="relative flex h-full w-full items-center justify-center select-none">
            <div className="relative max-h-full max-w-full overflow-hidden rounded-lg shadow-2xl">
              <img
                src={currentUrl}
                alt="After"
                className="block max-h-[60vh] max-w-full object-contain"
                style={
                  wb.stage.zoom2x && loupePos
                    ? { transform: "scale(2)", transformOrigin: `${loupePos.x}% ${loupePos.y}%` }
                    : undefined
                }
              />
              <div
                className="pointer-events-none absolute inset-0 overflow-hidden"
                style={{ clipPath: `inset(0 ${100 - splitPct}% 0 0)` }}
              >
                <img
                  src={compareBefore}
                  alt="Before"
                  className="block h-full w-full object-contain"
                  style={
                    wb.stage.zoom2x && loupePos
                      ? { transform: "scale(2)", transformOrigin: `${loupePos.x}% ${loupePos.y}%` }
                      : undefined
                  }
                />
              </div>
              <div
                className="pointer-events-none absolute inset-y-0 w-0.5 bg-white shadow-[0_0_8px_rgba(0,0,0,0.8)]"
                style={{ left: `${splitPct}%` }}
              />
              <span className="pointer-events-none absolute left-2 top-2 rounded bg-black/65 px-2 py-0.5 text-[10px] font-medium text-white">
                处理前
              </span>
              <span className="pointer-events-none absolute right-2 top-2 rounded bg-[var(--accent)]/90 px-2 py-0.5 text-[10px] font-medium text-white">
                处理后
              </span>
              <input
                type="range"
                min={0}
                max={100}
                value={splitPct}
                aria-label="前后对比卷帘位置"
                onChange={(e) => setSplitPct(Number(e.target.value))}
                className="absolute inset-0 h-full w-full cursor-ew-resize opacity-0"
              />
            </div>
          </div>
        ) : currentUrl ? (
          <img
            src={resolveMediaUrl(currentUrl)}
            alt={activeRecord?.prompt || "Generated preview"}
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
            title="点击全屏放大检视细节，或直接拖入左侧参考图区域"
            className="max-h-full max-w-full cursor-zoom-in rounded-lg border border-[var(--border-hairline)] object-contain shadow-2xl transition-transform duration-150"
            style={
              wb.stage.zoom2x && loupePos
                ? { transform: "scale(2)", transformOrigin: `${loupePos.x}% ${loupePos.y}%` }
                : undefined
            }
          />
        ) : (
          <div className="flex max-w-md flex-col items-center gap-3 text-center">
            <div className="flex h-14 w-14 items-center justify-center rounded-2xl border border-[var(--border-hairline)] bg-[var(--bg-panel)] text-[var(--accent)]">
              <Sparkles className="h-6 w-6" />
            </div>
            <div className="space-y-1">
              <p className="text-sm font-semibold text-[var(--ink-primary)]">准备就绪 · 输入提示词开始创作</p>
              <p className="text-xs text-[var(--ink-secondary)]">
                支持 Qwen-Image-2.1 · FLUX.3 Klein · Z-Image · Kandinsky-SR 一体化流水线，按{" "}
                <kbd className="font-mono-num rounded border border-[var(--border-strong)] px-1 py-0.5 text-[10px]">
                  ⌘K
                </kbd>{" "}
                快速调用全局命令与配方。
              </p>
            </div>
          </div>
        )}

        {/* Running / Post-op overlay badge */}
        {(isRunning || postOpStatus) && (
          <div className="absolute left-1/2 top-3 flex -translate-x-1/2 items-center gap-2.5 rounded-full border border-[var(--accent-border)] bg-[var(--bg-panel)]/95 px-3.5 py-1.5 text-xs shadow-lg backdrop-blur">
            <span className="h-2 w-2 animate-pulse rounded-full bg-[var(--accent)]" />
            <span className="font-medium text-[var(--ink-primary)]">
              {postOpStatus || wb.stage.liveStatus || "GPU 节点推理中…"}
            </span>
            {isRunning && !postOpStatus && (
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
                <img src={resolveMediaUrl(url)} alt={`Batch ${idx + 1}`} className="h-full w-full object-cover" />
                <span className="font-mono-num absolute bottom-0 right-0 bg-black/75 px-1 text-[9px] text-white">
                  {idx + 1}
                </span>
              </button>
            );
          })}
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
                  disabled={Boolean(postOpStatus)}
                  onClick={() => void runInPlaceUpscale(1)}
                  className="inline-flex items-center gap-1 rounded px-2 py-1 text-[11px] font-medium text-[var(--ink-primary)] hover:bg-[var(--bg-hover)] disabled:opacity-50"
                >
                  <Sparkles className="h-3 w-3 text-[var(--accent)]" />
                  精修 ×1
                </button>
                <button
                  type="button"
                  disabled={Boolean(postOpStatus)}
                  onClick={() => void runInPlaceUpscale(2)}
                  className="inline-flex items-center gap-1 rounded bg-[var(--accent)] px-2 py-1 text-[11px] font-medium text-white hover:bg-[var(--accent-hover)] disabled:opacity-50"
                >
                  超清 ×2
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
              onClick={() => wb.sendToEdit(currentUrl, activeRecord?.id)}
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
            <a
              href={currentUrl}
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
