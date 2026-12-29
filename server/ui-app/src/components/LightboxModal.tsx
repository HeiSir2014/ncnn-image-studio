import { useEffect, useRef, useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import {
  Check,
  ChevronLeft,
  ChevronRight,
  Columns2,
  Copy,
  Crop,
  Download,
  ExternalLink,
  Eye,
  FolderPlus,
  GitBranch,
  Heart,
  Image as ImageIcon,
  ImagePlus,
  Link2,
  Maximize2,
  Minimize2,
  RefreshCw,
  RotateCcw,
  Scissors,
  Share2,
  Sparkles,
  Trash2,
  X,
  ZoomIn,
  ZoomOut,
} from "lucide-react";
import { api, resolveMediaUrl, resolvePublicMediaUrl, resolveThumbUrl } from "../api/client";
import type { BoardRecord, HistoryRecord } from "../api/types";
import { copyText } from "../lib/clipboard";
import { formatRecordDimensionMeta } from "../lib/mediaMeta";
import {
  clampPan,
  clampZoom,
  computeDoubleTapZoom,
  computeFittedRect,
  computeFocalZoom,
  computeWheelNextZoom,
  MAX_ZOOM,
} from "../lib/zoomMath";
import { useQueueStore } from "../stores/queueStore";
import { showToast } from "../stores/toastStore";
import { selectUpscaleStateForImage, useUpscaleStore } from "../stores/upscaleStore";
import { useWorkbenchStore } from "../stores/workbenchStore";
import { CanvasEditorModal } from "./CanvasEditorModal";
import { ModalDialog } from "./ModalDialog";
import { SmartImage } from "./SmartImage";
import { SplitCompareStage } from "./SplitCompareStage";

interface LightboxModalProps {
  record: HistoryRecord | null;
  currentIndex?: number;
  totalCount?: number;
  adjacentUrls?: Array<string | null | undefined>;
  onClose: () => void;
  onSelectRecord: (rec: HistoryRecord) => void;
  onNavigate?: (dir: -1 | 1) => void;
  boards: BoardRecord[];
  upscaleAvailable: boolean;
}

type BackdropTone = "dark" | "gray" | "light" | "checker";

const BACKDROP_STYLES: Record<BackdropTone, string> = {
  dark: "bg-[#07090e]",
  gray: "bg-[#7f838a]",
  light: "bg-[#f3f4f6]",
  checker: "bg-checker",
};

const SOURCE_LABELS: Record<HistoryRecord["source"], string> = {
  studio: "工作台",
  openai_gen: "API 文生图",
  openai_edit: "API 编辑",
  upscale: "超分精修",
  cutout: "智能抠图",
  video: "视频工坊",
  tts: "语音工坊",
};

function formatLightboxTimestamp(ts: number): string {
  if (!Number.isFinite(ts) || ts <= 0) return "-";
  const d = new Date(ts);
  const pad = (n: number) => String(n).padStart(2, "0");
  return `${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}`;
}

export function LightboxModal({
  record,
  currentIndex,
  totalCount,
  adjacentUrls,
  onClose,
  onSelectRecord,
  onNavigate,
  boards,
  upscaleAvailable,
}: LightboxModalProps) {
  const qc = useQueryClient();
  const wb = useWorkbenchStore();
  const queue = useQueueStore();
  const upscale = useUpscaleStore();
  const [srCreativity, setSrCreativity] = useState(4);
  const [srResultUrl, setSrResultUrl] = useState<string | null>(null);
  const seenSrDoneIdRef = useRef<string | null>(null);
  const [copiedSeed, setCopiedSeed] = useState(false);
  const [sharingLink, setSharingLink] = useState(false);
  const [sharedCopied, setSharedCopied] = useState(false);
  const [shareResultUrl, setShareResultUrl] = useState<string | null>(null);
  const [copiedPrompt, setCopiedPrompt] = useState(false);
  const [copiedNegPrompt, setCopiedNegPrompt] = useState(false);
  const [copiedTaskId, setCopiedTaskId] = useState(false);
  const [copiedImageUrl, setCopiedImageUrl] = useState(false);
  const [immersive, setImmersive] = useState(false);
  const [compareRefIdx, setCompareRefIdx] = useState<number | null>(null);
  const [showRawRef, setShowRawRef] = useState(false);
  const [activeFileIdx, setActiveFileIdx] = useState(0);
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [dragging, setDragging] = useState(false);
  const [swipeX, setSwipeX] = useState(0);
  const [swipePhase, setSwipePhase] = useState<
    "idle" | "dragging" | "snap-back" | "exiting-left" | "exiting-right" | "entering-from-right" | "entering-from-left"
  >("idle");
  const [pinching, setPinching] = useState(false);
  const [backdrop, setBackdrop] = useState<BackdropTone>("dark");
  const [coverSaved, setCoverSaved] = useState(false);
  const [canvasOpen, setCanvasOpen] = useState(false);

  // Multi-pointer refs for 2-finger pinch-to-zoom, 1-finger pan, directional swipe prev/next, and focal double-tap zoom
  const stageBoxRef = useRef<HTMLDivElement | null>(null);
  const singleNaturalRef = useRef<{ width: number; height: number } | null>(null);
  const zoomRef = useRef(zoom);
  zoomRef.current = zoom;
  const panRef = useRef(pan);
  panRef.current = pan;
  const pointersRef = useRef<Map<number, { x: number; y: number }>>(new Map());
  const pinchStartRef = useRef<{
    dist: number;
    zoom: number;
    panX: number;
    panY: number;
    midOffsetX: number;
    midOffsetY: number;
  } | null>(null);
  const panOriginRef = useRef<{ x: number; y: number }>({ x: 0, y: 0 });
  const swipeStartRef = useRef<{ x: number; y: number; t: number } | null>(null);
  const hadPinchRef = useRef(false);
  const lastTapRef = useRef<{ x: number; y: number; t: number } | null>(null);
  const lastTouchTimeRef = useRef(0);
  const pendingEnterRef = useRef<"entering-from-right" | "entering-from-left" | null>(null);
  const exitTimerRef = useRef<number | null>(null);

  useEffect(() => {
    return () => {
      if (exitTimerRef.current !== null) window.clearTimeout(exitTimerRef.current);
    };
  }, []);

  // Preload adjacent prev/next full images so swipe transitions display instantaneously with zero flash
  useEffect(() => {
    if (!adjacentUrls || adjacentUrls.length === 0) return;
    for (const url of adjacentUrls) {
      if (!url) continue;
      const img = new Image();
      img.src = resolveMediaUrl(url);
    }
  }, [adjacentUrls]);

  // Reset zoom/pan when switching record, and run smooth directional enter if arrived via swipe
  useEffect(() => {
    if (exitTimerRef.current !== null) {
      window.clearTimeout(exitTimerRef.current);
      exitTimerRef.current = null;
    }
    setZoom(1);
    setPan({ x: 0, y: 0 });
    setDragging(false);
    setPinching(false);
    pointersRef.current.clear();
    pinchStartRef.current = null;
    swipeStartRef.current = null;
    setActiveFileIdx(0);
    setSrResultUrl(null);
    setShareResultUrl(null);
    setCompareRefIdx(null);
    setShowRawRef(false);
    setCoverSaved(false);

    const enterDir = pendingEnterRef.current;
    pendingEnterRef.current = null;
    if (enterDir) {
      setSwipePhase(enterDir);
      setSwipeX(enterDir === "entering-from-right" ? 42 : -42);
      const raf = requestAnimationFrame(() => {
        setSwipePhase("snap-back");
        setSwipeX(0);
      });
      return () => cancelAnimationFrame(raf);
    } else {
      setSwipePhase("idle");
      setSwipeX(0);
    }
  }, [record?.id]);

  // Keyboard navigation & zoom inside Lightbox (ArrowLeft / ArrowRight / + / - / 0)
  useEffect(() => {
    if (!record) return;
    const onKey = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName ?? "";
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      if (e.key === "ArrowLeft" && onNavigate) {
        e.preventDefault();
        onNavigate(-1);
      } else if (e.key === "ArrowRight" && onNavigate) {
        e.preventDefault();
        onNavigate(1);
      } else if (e.key === "+" || e.key === "=") {
        e.preventDefault();
        setZoom((z) => clampZoom(z + 0.5));
      } else if (e.key === "-" || e.key === "_") {
        e.preventDefault();
        setZoom((z) => {
          const next = clampZoom(z - 0.5);
          if (next <= 1.001) setPan({ x: 0, y: 0 });
          return next;
        });
      } else if (e.key === "0") {
        setZoom(1);
        setPan({ x: 0, y: 0 });
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [record, onNavigate]);

  const compareActiveForWheel = Boolean(
    srResultUrl || (record && compareRefIdx != null && record.refFiles[compareRefIdx])
  );

  // Non-passive cursor-anchored wheel zoom for single-image inspection mode
  useEffect(() => {
    const el = stageBoxRef.current;
    if (!el || !record || compareActiveForWheel) return;
    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      const rect = el.getBoundingClientRect();
      const viewport = { width: rect.width, height: rect.height };
      const content = computeFittedRect(viewport, singleNaturalRef.current);
      const nextZoom = computeWheelNextZoom(zoomRef.current, e.deltaY, e.ctrlKey);
      const res = computeFocalZoom({
        currentZoom: zoomRef.current,
        targetZoom: nextZoom,
        pan: panRef.current,
        pointerOffset: {
          x: e.clientX - (rect.left + rect.width / 2),
          y: e.clientY - (rect.top + rect.height / 2),
        },
        viewport,
        content,
      });
      setZoom(res.zoom);
      setPan(res.pan);
    };
    el.addEventListener("wheel", onWheel, { passive: false });
    return () => el.removeEventListener("wheel", onWheel);
  }, [record, compareActiveForWheel]);

  const { data: lineage } = useQuery({
    queryKey: ["lineage", record?.id],
    queryFn: () => api.getLineage(record!.id),
    enabled: Boolean(record?.id),
  });

  const safeIdxForHook = record && activeFileIdx < record.files.length ? activeFileIdx : 0;
  const baseUrlForHook = record && record.files[safeIdxForHook] ? `/files/${record.files[safeIdxForHook]}` : "";
  const srState = selectUpscaleStateForImage(upscale.items, baseUrlForHook || null, record?.id ?? null);

  // Track already-finished upscale id when switching images so we only auto-open compare for newly finished jobs
  useEffect(() => {
    seenSrDoneIdRef.current = srState.latestDoneItem?.id ?? null;
  }, [record?.id, baseUrlForHook]);

  useEffect(() => {
    const done = srState.latestDoneItem;
    if (!done || !done.resultUrl || done.id === seenSrDoneIdRef.current) return;
    seenSrDoneIdRef.current = done.id;
    setSrResultUrl(done.resultUrl);
    if (record?.id) {
      void qc.invalidateQueries({ queryKey: ["lineage", record.id] });
    }
  }, [srState.latestDoneItem, record?.id, qc]);

  if (!record) return null;

  const safeIdx = safeIdxForHook;
  const baseUrl = baseUrlForHook;
  const rawRefUrl = record.refFiles[0] ? `/files/refs/${record.refFiles[0]}` : null;
  const stageUrl = showRawRef && rawRefUrl ? rawRefUrl : baseUrl;
  const activeUrl = srResultUrl || baseUrl;
  const publicImageUrl = activeUrl ? resolvePublicMediaUrl(activeUrl) : "";
  const compareBeforeUrl =
    srResultUrl
      ? baseUrl
      : compareRefIdx != null && record.refFiles[compareRefIdx]
        ? `/files/refs/${record.refFiles[compareRefIdx]}`
        : null;
  const activeSeed = record.items[safeIdx]?.seed ?? record.seed;
  const activeTimings = record.items[safeIdx]?.timings ?? record.timings;
  const activeWorkerId = record.items[safeIdx]?.workerId ?? record.workerId;
  const activeBackend = record.items[safeIdx]?.backend ?? record.backend;
  const activeBatchCount = Math.max(record.batch || 0, record.files.length || 0, 1);
  const activeRefCount = Math.max(record.refCount || 0, record.refFiles.length || 0);
  const isSuspiciousOneStep =
    record.steps === 1 && record.source !== "upscale" && record.source !== "cutout" && record.source !== "tts";

  const currentSrActive = srState.activeItem;

  const handleInPlaceUpscale = (scale: 1 | 2) => {
    if (!baseUrl) return;
    upscale.enqueue({
      sourceRecordId: record.id,
      sourceUrl: baseUrl,
      scale,
      creativity: srCreativity,
      prompt: record.prompt,
    });
  };

  const toggleBoardMembership = async (boardId: string) => {
    const inBoard = record.boardIds.includes(boardId);
    if (inBoard) {
      await api.removeFromBoard(boardId, record.id);
    } else {
      await api.addToBoard(boardId, record.id);
    }
    void qc.invalidateQueries({ queryKey: ["history"] });
    void qc.invalidateQueries({ queryKey: ["boards"] });
    onSelectRecord({
      ...record,
      boardIds: inBoard ? record.boardIds.filter((b) => b !== boardId) : [...record.boardIds, boardId],
    });
  };

  const lineageChain: HistoryRecord[] = lineage
    ? [...lineage.ancestors, ...(lineage.current ? [lineage.current] : []), ...lineage.descendants]
    : [record];

  return (
    <ModalDialog
      open={Boolean(record)}
      onClose={() => {
        setSrResultUrl(null);
        setShareResultUrl(null);
        onClose();
      }}
      title={record.source === "upscale" ? "超分作品详情" : "作品检视与血缘追踪"}
      subtitle={`${record.model}${formatRecordDimensionMeta(record) ? ` · ${formatRecordDimensionMeta(record)}` : ""}${record.steps != null && record.steps > 0 ? ` · ${record.steps}步` : ""}${activeSeed ? ` · Seed ${activeSeed}` : ""}`}
      widthClass="w-[min(95vw,1180px)]"
      headerExtra={
        <div className="flex shrink-0 items-center gap-1.5">
          <button
            type="button"
            onClick={() => {
              void api.toggleFavorite(record.id).then((r) => {
                onSelectRecord({ ...record, favorite: r.favorite });
                void qc.invalidateQueries({ queryKey: ["history"] });
                showToast(r.favorite ? "已加入收藏" : "已取消收藏", "info", 1600);
              });
            }}
            className={`inline-flex shrink-0 items-center gap-1 whitespace-nowrap rounded-md border border-[var(--border-hairline)] px-2.5 py-1 text-xs ${
              record.favorite ? "text-rose-500" : "text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
            }`}
          >
            <Heart className={`h-3.5 w-3.5 ${record.favorite ? "fill-current" : ""}`} />
            {record.favorite ? "已收藏" : "收藏"}
          </button>
          {record.status === "done" && record.files.length > 0 && (
            <button
              type="button"
              disabled={sharingLink}
              onClick={async () => {
                setSharingLink(true);
                try {
                  const res = await api.createShare(record.id, activeFileIdx);
                  setShareResultUrl(res.share_url);
                  const copied = await copyText(res.share_url);
                  if (copied) {
                    setSharedCopied(true);
                    showToast("已生成公开分享页并复制链接（7 天有效，免登录可看图与做同款）", "ok", 3400);
                    setTimeout(() => setSharedCopied(false), 1600);
                  } else {
                    showToast("公开分享页已生成，请点击下方「复制」或「系统分享」", "info", 3800);
                  }
                } catch (err) {
                  showToast(`生成分享失败：${err instanceof Error ? err.message : String(err)}`, "error");
                } finally {
                  setSharingLink(false);
                }
              }}
              title="生成免登录公开分享页链接（7 天有效，仅公开成品图）"
              className="inline-flex shrink-0 items-center gap-1 whitespace-nowrap rounded-md border border-[var(--accent-border)] bg-[var(--accent-soft)] px-2.5 py-1 text-xs font-medium text-[var(--accent)] hover:bg-[var(--accent)] hover:text-white disabled:opacity-50"
            >
              {sharedCopied ? <Check className="h-3.5 w-3.5" /> : <Share2 className="h-3.5 w-3.5" />}
              {sharedCopied ? "已复制分享页" : sharingLink ? "生成中…" : "分享"}
            </button>
          )}
          {publicImageUrl && (
            <button
              type="button"
              onClick={() => {
                void copyText(publicImageUrl).then((ok) => {
                  if (ok) {
                    setCopiedImageUrl(true);
                    showToast("已复制图片唯一链接（可直接喂给 Agent / API）", "ok", 1800);
                    setTimeout(() => setCopiedImageUrl(false), 1200);
                  } else {
                    showToast("复制失败，请手动复制", "warn", 2000);
                  }
                });
              }}
              className="inline-flex shrink-0 items-center gap-1 whitespace-nowrap rounded-md border border-[var(--border-hairline)] px-2.5 py-1 text-xs text-[var(--ink-primary)] hover:bg-[var(--bg-hover)]"
            >
              {copiedImageUrl ? <Check className="h-3.5 w-3.5 text-[var(--ok)]" /> : <Link2 className="h-3.5 w-3.5" />}
              {copiedImageUrl ? "已复制" : "复制链接"}
            </button>
          )}
          {activeUrl && (
            <a
              href={resolveMediaUrl(activeUrl)}
              download
              className="inline-flex shrink-0 items-center gap-1 whitespace-nowrap rounded-md border border-[var(--border-hairline)] px-2.5 py-1 text-xs text-[var(--ink-primary)] hover:bg-[var(--bg-hover)]"
            >
              <Download className="h-3.5 w-3.5" />
              下载
            </a>
          )}
        </div>
      }
    >
      <div
        className={
          immersive
            ? "grid grid-cols-1 lg:h-[min(82dvh,780px)] lg:overflow-hidden"
            : "grid grid-cols-1 lg:h-[min(82dvh,780px)] lg:grid-cols-[1fr_340px] lg:overflow-hidden"
        }
      >
        {/* Left: Optical Stage with wheel zoom, drag pan, backdrop tones & zero-jump in-place SR */}
        <div className={`flex min-h-0 flex-col ${BACKDROP_STYLES[backdrop]}`}>
          {shareResultUrl && (
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--accent-border)] bg-[var(--bg-panel)] px-3 py-2 text-xs text-[var(--ink-primary)]">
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
                      if (ok) {
                        setSharedCopied(true);
                        showToast("已复制公开分享链接（7 天有效）", "ok", 2200);
                        setTimeout(() => setSharedCopied(false), 1600);
                      } else {
                        showToast("复制受限，请点击「打开」后从浏览器分享", "warn", 2400);
                      }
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
                      void navigator.share({ title: record.model, url: shareResultUrl }).catch(() => {});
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
                  aria-label="收起分享链接栏"
                  onClick={() => setShareResultUrl(null)}
                  className="inline-flex h-6 w-6 shrink-0 items-center justify-center rounded-md text-[var(--ink-secondary)] hover:bg-[var(--bg-hover)]"
                >
                  <X className="h-3.5 w-3.5" />
                </button>
              </div>
            </div>
          )}
          {/* Optical Controls Strip */}
          <div className="no-scrollbar flex flex-wrap items-center justify-between gap-x-2 gap-y-1.5 border-b border-[var(--border-hairline)] bg-[var(--bg-panel)]/90 px-3 py-1.5 text-xs backdrop-blur sm:flex-nowrap sm:overflow-x-auto">
            <div className="flex flex-wrap items-center gap-1 sm:shrink-0 sm:flex-nowrap">
              {(
                [
                  { id: "dark", label: "深黑" },
                  { id: "gray", label: "18%灰" },
                  { id: "light", label: "纯白" },
                  { id: "checker", label: "棋盘" },
                ] as const
              ).map((t) => (
                <button
                  key={t.id}
                  type="button"
                  onClick={() => setBackdrop(t.id)}
                  className={`rounded px-2 py-0.5 text-[11px] font-medium ${
                    backdrop === t.id
                      ? "bg-[var(--accent)] text-white"
                      : "text-[var(--ink-secondary)] hover:bg-[var(--bg-hover)]"
                  }`}
                >
                  {t.label}
                </button>
              ))}
              {record.refFiles.length > 0 && !srResultUrl && (
                <>
                  <button
                    type="button"
                    onClick={() => {
                      setShowRawRef(false);
                      setCompareRefIdx((cur) => (cur === null ? 0 : null));
                    }}
                    className={`ml-1 inline-flex items-center gap-1 rounded border px-2 py-0.5 text-[11px] font-medium ${
                      compareRefIdx !== null
                        ? "border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--accent)]"
                        : "border-[var(--border-hairline)] text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
                    }`}
                  >
                    <Columns2 className="h-3 w-3" />
                    {compareRefIdx !== null ? "退出原图对比" : "对比原图"}
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      setCompareRefIdx(null);
                      setShowRawRef((v) => !v);
                    }}
                    className={`inline-flex items-center gap-1 rounded border px-2 py-0.5 text-[11px] font-medium ${
                      showRawRef
                        ? "border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--accent)]"
                        : "border-[var(--border-hairline)] text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
                    }`}
                  >
                    <Eye className="h-3 w-3" />
                    {showRawRef ? "返回成品" : "仅看原图"}
                  </button>
                </>
              )}
            </div>
            <div className="flex shrink-0 items-center gap-1">
              <button
                type="button"
                onClick={() =>
                  setZoom((z) => {
                    const next = clampZoom(z - 0.5);
                    if (next <= 1.001) setPan({ x: 0, y: 0 });
                    return next;
                  })
                }
                aria-label="缩小"
                className="rounded p-1 text-[var(--ink-secondary)] hover:bg-[var(--bg-hover)]"
              >
                <ZoomOut className="h-3.5 w-3.5" />
              </button>
              <button
                type="button"
                onClick={() => {
                  setZoom(1);
                  setPan({ x: 0, y: 0 });
                }}
                title="点击还原适应默认大小 (100%)"
                className="font-mono-num rounded px-1.5 py-0.5 text-[11px] text-[var(--ink-primary)] hover:bg-[var(--bg-hover)]"
              >
                {Math.round(zoom * 100)}%
              </button>
              <button
                type="button"
                onClick={() => setZoom((z) => clampZoom(z + 0.5))}
                aria-label="放大"
                className="rounded p-1 text-[var(--ink-secondary)] hover:bg-[var(--bg-hover)]"
              >
                <ZoomIn className="h-3.5 w-3.5" />
              </button>
              {onNavigate && (
                <>
                  <div className="mx-1 h-3.5 w-px bg-[var(--border-hairline)]" />
                  <button
                    type="button"
                    onClick={() => onNavigate(-1)}
                    aria-label="上一张"
                    className="rounded p-1 text-[var(--ink-secondary)] hover:bg-[var(--bg-hover)]"
                  >
                    <ChevronLeft className="h-4 w-4" />
                  </button>
                  <button
                    type="button"
                    onClick={() => onNavigate(1)}
                    aria-label="下一张"
                    className="rounded p-1 text-[var(--ink-secondary)] hover:bg-[var(--bg-hover)]"
                  >
                    <ChevronRight className="h-4 w-4" />
                  </button>
                </>
              )}
              <div className="mx-1 hidden h-3.5 w-px bg-[var(--border-hairline)] lg:block" />
              <button
                type="button"
                onClick={() => setImmersive((v) => !v)}
                title={immersive ? "显示作品详情栏" : "沉浸看图（隐藏右侧详情栏）"}
                className="hidden items-center gap-1 rounded px-2 py-0.5 text-[11px] text-[var(--ink-secondary)] hover:bg-[var(--bg-hover)] hover:text-[var(--ink-primary)] lg:inline-flex"
              >
                {immersive ? <Minimize2 className="h-3.5 w-3.5" /> : <Maximize2 className="h-3.5 w-3.5" />}
                {immersive ? "显示详情" : "沉浸看图"}
              </button>
            </div>
          </div>

          <div
            ref={stageBoxRef}
            data-testid="lightbox-stage"
            data-zoom={zoom.toFixed(2)}
            className={`relative flex h-[46dvh] min-h-[300px] flex-1 select-none items-center justify-center overflow-hidden p-3 sm:h-[52dvh] sm:p-4 lg:h-auto lg:min-h-0 ${
              zoom > 1.01 || pinching || swipePhase === "dragging" ? "touch-none" : "touch-pan-y"
            }`}
            onDoubleClick={(e) => {
              if (compareBeforeUrl) return;
              if ((e.target as HTMLElement).closest("button")) return;
              if (Date.now() - lastTouchTimeRef.current < 450) return;
              const box = stageBoxRef.current;
              if (!box) return;
              const rect = box.getBoundingClientRect();
              const viewport = { width: rect.width, height: rect.height };
              const content = computeFittedRect(viewport, singleNaturalRef.current);
              const res = computeDoubleTapZoom({
                currentZoom: zoomRef.current,
                pan: panRef.current,
                pointerOffset: {
                  x: e.clientX - (rect.left + rect.width / 2),
                  y: e.clientY - (rect.top + rect.height / 2),
                },
                viewport,
                content,
              });
              setZoom(res.zoom);
              setPan(res.pan);
            }}
            onPointerDown={(e) => {
              if (compareBeforeUrl) return;
              // Ignore clicks on overlay buttons (e.g., filmstrip thumbnails)
              if ((e.target as HTMLElement).closest("button")) return;
              if (e.pointerType === "touch") {
                lastTouchTimeRef.current = Date.now();
              }
              // Allow native vertical scroll on mobile when 1-finger touching at 1x zoom;
              // only capture pointer immediately for mouse/pen, zoomed pan, or 2-finger pinch.
              if (e.pointerType !== "touch" || zoomRef.current > 1.01 || pointersRef.current.size >= 1) {
                try {
                  e.currentTarget.setPointerCapture(e.pointerId);
                } catch {
                  // synthetic pointer events may not support capture
                }
              }
              pointersRef.current.set(e.pointerId, { x: e.clientX, y: e.clientY });

              if (pointersRef.current.size === 2) {
                const [p1, p2] = Array.from(pointersRef.current.values());
                const rect = e.currentTarget.getBoundingClientRect();
                const dist = Math.hypot(p2.x - p1.x, p2.y - p1.y) || 1;
                pinchStartRef.current = {
                  dist,
                  zoom: zoomRef.current,
                  panX: panRef.current.x,
                  panY: panRef.current.y,
                  midOffsetX: (p1.x + p2.x) / 2 - (rect.left + rect.width / 2),
                  midOffsetY: (p1.y + p2.y) / 2 - (rect.top + rect.height / 2),
                };
                hadPinchRef.current = true;
                swipeStartRef.current = null;
                setSwipeX(0);
                setDragging(false);
                setPinching(true);
              } else if (pointersRef.current.size === 1) {
                hadPinchRef.current = false;
                swipeStartRef.current = { x: e.clientX, y: e.clientY, t: Date.now() };
                if (zoomRef.current > 1.01) {
                  setDragging(true);
                  panOriginRef.current = { x: e.clientX - panRef.current.x, y: e.clientY - panRef.current.y };
                }
              }
            }}
            onPointerMove={(e) => {
              if (!pointersRef.current.has(e.pointerId)) return;
              pointersRef.current.set(e.pointerId, { x: e.clientX, y: e.clientY });

              if (pointersRef.current.size === 2 && pinchStartRef.current) {
                const [p1, p2] = Array.from(pointersRef.current.values());
                const rect = e.currentTarget.getBoundingClientRect();
                const viewport = { width: rect.width, height: rect.height };
                const content = computeFittedRect(viewport, singleNaturalRef.current);
                const curDist = Math.hypot(p2.x - p1.x, p2.y - p1.y) || 1;
                const curMidX = (p1.x + p2.x) / 2 - (rect.left + rect.width / 2);
                const curMidY = (p1.y + p2.y) / 2 - (rect.top + rect.height / 2);
                const st = pinchStartRef.current;
                const nextZoom = clampZoom(st.zoom * (curDist / st.dist), 1, MAX_ZOOM);
                setZoom(nextZoom);
                if (nextZoom <= 1.02) {
                  setPan({ x: 0, y: 0 });
                } else {
                  const ratio = nextZoom / Math.max(0.01, st.zoom);
                  setPan(
                    clampPan(
                      {
                        x: curMidX - (st.midOffsetX - st.panX) * ratio,
                        y: curMidY - (st.midOffsetY - st.panY) * ratio,
                      },
                      nextZoom,
                      viewport,
                      content
                    )
                  );
                }
                return;
              }

              if (pointersRef.current.size === 1) {
                if (zoomRef.current > 1.01 && dragging) {
                  const rect = e.currentTarget.getBoundingClientRect();
                  const viewport = { width: rect.width, height: rect.height };
                  const content = computeFittedRect(viewport, singleNaturalRef.current);
                  setPan(
                    clampPan(
                      {
                        x: e.clientX - panOriginRef.current.x,
                        y: e.clientY - panOriginRef.current.y,
                      },
                      zoomRef.current,
                      viewport,
                      content
                    )
                  );
                } else if (swipeStartRef.current && onNavigate) {
                  const dx = e.clientX - swipeStartRef.current.x;
                  const dy = e.clientY - swipeStartRef.current.y;
                  if (Math.abs(dx) > 8 && Math.abs(dx) > Math.abs(dy)) {
                    try {
                      e.currentTarget.setPointerCapture(e.pointerId);
                    } catch {
                      // synthetic pointer events may not support capture
                    }
                    setSwipePhase("dragging");
                    setSwipeX(dx);
                  }
                }
              }
            }}
            onPointerUp={(e) => {
              if (!pointersRef.current.has(e.pointerId)) return;
              pointersRef.current.delete(e.pointerId);

              if (pointersRef.current.size === 1 && pinchStartRef.current) {
                // Smoothly hand off from 2-finger pinch to 1-finger pan if still zoomed
                pinchStartRef.current = null;
                setPinching(false);
                const remaining = Array.from(pointersRef.current.values())[0];
                if (remaining && zoomRef.current > 1.01) {
                  setDragging(true);
                  panOriginRef.current = { x: remaining.x - panRef.current.x, y: remaining.y - panRef.current.y };
                }
                return;
              }

              if (pointersRef.current.size === 0) {
                pinchStartRef.current = null;
                setPinching(false);
                setDragging(false);

                const sw = swipeStartRef.current;
                swipeStartRef.current = null;
                if (sw && !hadPinchRef.current) {
                  const dx = e.clientX - sw.x;
                  const dy = e.clientY - sw.y;
                  const dt = Date.now() - sw.t;
                  if (
                    zoomRef.current <= 1.01 &&
                    onNavigate &&
                    Math.abs(dx) > Math.abs(dy) &&
                    (Math.abs(dx) > 54 || (Math.abs(dx) > 28 && dt < 240))
                  ) {
                    const dir: -1 | 1 = dx < 0 ? 1 : -1;
                    // Animate current photo OUT in the exact swipe direction (never snap back to center!)
                    setSwipePhase(dir === 1 ? "exiting-left" : "exiting-right");
                    setSwipeX(dir === 1 ? -320 : 320);
                    pendingEnterRef.current = dir === 1 ? "entering-from-right" : "entering-from-left";
                    if (exitTimerRef.current !== null) window.clearTimeout(exitTimerRef.current);
                    exitTimerRef.current = window.setTimeout(() => {
                      exitTimerRef.current = null;
                      onNavigate(dir);
                    }, 110);
                    return;
                  }
                  // Touch double-tap focal zoom toggle (1x <-> 2.5x anchored at tapped detail)
                  if (e.pointerType === "touch" && Math.abs(dx) < 14 && Math.abs(dy) < 14 && dt < 280) {
                    const now = Date.now();
                    const prev = lastTapRef.current;
                    if (prev && now - prev.t < 300 && Math.hypot(e.clientX - prev.x, e.clientY - prev.y) < 36) {
                      lastTapRef.current = null;
                      const rect = e.currentTarget.getBoundingClientRect();
                      const viewport = { width: rect.width, height: rect.height };
                      const content = computeFittedRect(viewport, singleNaturalRef.current);
                      const res = computeDoubleTapZoom({
                        currentZoom: zoomRef.current,
                        pan: panRef.current,
                        pointerOffset: {
                          x: e.clientX - (rect.left + rect.width / 2),
                          y: e.clientY - (rect.top + rect.height / 2),
                        },
                        viewport,
                        content,
                      });
                      setZoom(res.zoom);
                      setPan(res.pan);
                    } else {
                      lastTapRef.current = { x: e.clientX, y: e.clientY, t: now };
                    }
                  }
                }
                setSwipePhase("snap-back");
                setSwipeX(0);
              }
            }}
            onPointerCancel={(e) => {
              pointersRef.current.delete(e.pointerId);
              if (pointersRef.current.size < 2) {
                pinchStartRef.current = null;
                setPinching(false);
              }
              if (pointersRef.current.size === 0) {
                swipeStartRef.current = null;
                setDragging(false);
                setSwipePhase("snap-back");
                setSwipeX(0);
              }
            }}
          >
            {compareBeforeUrl && activeUrl ? (
              <SplitCompareStage
                beforeSrc={resolveMediaUrl(compareBeforeUrl)}
                afterSrc={resolveMediaUrl(activeUrl)}
                beforeAlt="原图"
                afterAlt={srResultUrl ? "超分结果" : "成品"}
                beforeLabel="原图 Before"
                afterLabel={srResultUrl ? "超分结果" : "成品 After"}
                ariaLabel="原图与成品对比"
                zoom={zoom}
                onZoomChange={setZoom}
                className="h-full w-full shadow-2xl"
              />
            ) : (
              <img
                key={`${record.id}:${safeIdx}:${showRawRef ? "raw" : "out"}`}
                src={resolveMediaUrl(stageUrl)}
                alt={showRawRef ? "参考原图" : record.prompt}
                draggable={false}
                onLoad={(e) => {
                  const img = e.currentTarget;
                  if (img.naturalWidth > 0 && img.naturalHeight > 0) {
                    singleNaturalRef.current = { width: img.naturalWidth, height: img.naturalHeight };
                  }
                }}
                style={{
                  transform: `translate3d(${pan.x + swipeX}px, ${pan.y}px, 0) scale(${zoom})`,
                  opacity:
                    swipePhase === "exiting-left" ||
                    swipePhase === "exiting-right" ||
                    swipePhase === "entering-from-right" ||
                    swipePhase === "entering-from-left"
                      ? 0
                      : swipePhase === "dragging"
                        ? Math.max(0.55, 1 - Math.abs(swipeX) / 480)
                        : 1,
                  cursor: zoom > 1.01 ? (dragging ? "grabbing" : "grab") : "zoom-in",
                  WebkitTouchCallout: "default",
                }}
                className={`max-h-full max-w-full select-auto rounded-lg border border-[var(--border-hairline)] object-contain shadow-2xl will-change-transform ${
                  dragging ||
                  pinching ||
                  swipePhase === "dragging" ||
                  swipePhase === "entering-from-right" ||
                  swipePhase === "entering-from-left"
                    ? ""
                    : swipePhase === "exiting-left" || swipePhase === "exiting-right"
                      ? "transition-[transform,opacity] duration-110 ease-out"
                      : "transition-[transform,opacity] duration-200 ease-out"
                }`}
              />
            )}

            {/* Gallery Counter Pill & Raw Ref Indicator (centered in compare mode to never overlap Before/After badges) */}
            {((currentIndex != null && totalCount != null && totalCount > 0) || showRawRef) && (
              <div
                className={`pointer-events-none absolute top-3 z-20 flex items-center gap-1.5 ${
                  compareBeforeUrl ? "left-1/2 -translate-x-1/2" : "left-3"
                }`}
              >
                {currentIndex != null && totalCount != null && totalCount > 0 && (
                  <span className="font-mono-num rounded-full border border-white/15 bg-black/65 px-2.5 py-0.5 text-[11px] font-semibold text-white backdrop-blur">
                    {currentIndex} / {totalCount}
                  </span>
                )}
                {showRawRef && (
                  <span className="rounded-full bg-[var(--accent)]/90 px-2.5 py-0.5 text-[11px] font-semibold text-white backdrop-blur">
                    参考原图
                  </span>
                )}
              </div>
            )}

            {/* Floating Edge Navigation Chevrons (Legacy parity) */}
            {onNavigate && zoom <= 1 && !compareBeforeUrl && (
              <>
                <button
                  type="button"
                  aria-label="上一张作品"
                  onClick={() => onNavigate(-1)}
                  className="absolute left-2.5 top-1/2 z-10 inline-flex h-10 w-10 -translate-y-1/2 items-center justify-center rounded-full border border-white/15 bg-black/45 text-white shadow-lg backdrop-blur transition-all hover:bg-black/75 active:scale-95"
                >
                  <ChevronLeft className="h-5 w-5" />
                </button>
                <button
                  type="button"
                  aria-label="下一张作品"
                  onClick={() => onNavigate(1)}
                  className="absolute right-2.5 top-1/2 z-10 inline-flex h-10 w-10 -translate-y-1/2 items-center justify-center rounded-full border border-white/15 bg-black/45 text-white shadow-lg backdrop-blur transition-all hover:bg-black/75 active:scale-95"
                >
                  <ChevronRight className="h-5 w-5" />
                </button>
              </>
            )}

            {record.files.length > 1 && (
              <div className="absolute bottom-3 left-1/2 flex -translate-x-1/2 items-center gap-1.5 rounded-lg border border-[var(--border-strong)] bg-[var(--bg-panel)]/95 p-1.5 shadow-lg backdrop-blur">
                {record.files.map((fname, idx) => (
                  <button
                    key={fname}
                    type="button"
                    onClick={() => {
                      setSrResultUrl(null);
                      setShareResultUrl(null);
                      setActiveFileIdx(idx);
                    }}
                    className={`h-10 w-10 overflow-hidden rounded border ${
                      safeIdx === idx
                        ? "border-[var(--accent)] ring-1 ring-[var(--accent)]"
                        : "border-[var(--border-hairline)] opacity-75 hover:opacity-100"
                    }`}
                  >
                    <SmartImage
                      src={resolveThumbUrl(`/files/${fname}`)}
                      fallbackSrc={resolveMediaUrl(`/files/${fname}`)}
                      alt={`Item ${idx + 1}`}
                      className="h-full w-full object-cover"
                    />
                  </button>
                ))}
              </div>
            )}

            {currentSrActive && (
              <div
                data-testid="lightbox-sr-status"
                className="absolute left-1/2 top-12 z-20 flex -translate-x-1/2 items-center gap-2 whitespace-nowrap rounded-full border border-[var(--accent-border)] bg-[var(--bg-panel)]/95 px-4 py-1.5 text-xs font-medium shadow-lg backdrop-blur"
              >
                <span className="h-2 w-2 animate-pulse rounded-full bg-[var(--accent)]" />
                {currentSrActive.status === "running"
                  ? `当前图 Kandinsky-SR ×${currentSrActive.scale} 超分中…（可切其他图继续排队）`
                  : `当前图已加入超分队列 #${srState.queuePosition}（等待顺序执行）`}
              </div>
            )}
          </div>

          {/* Zero-jump In-Place Upscale Bar (Per-image queued; never blocks switching to other images!) */}
          {upscaleAvailable && (
            <div className="flex flex-wrap items-center justify-between gap-2 border-t border-[var(--border-hairline)] bg-[var(--bg-panel)] px-4 py-2.5">
              <div className="flex flex-wrap items-center gap-2 text-xs">
                <Sparkles className="h-3.5 w-3.5 text-[var(--accent)]" />
                <span className="font-medium text-[var(--ink-primary)]">就地超分（队列化）</span>
                {srState.totalActiveCount > 0 && (
                  <span className="font-mono-num rounded-full border border-[var(--accent-border)] bg-[var(--accent-soft)] px-2 py-0.5 text-[10px] font-semibold text-[var(--accent)]">
                    超分队列 {srState.totalActiveCount} 项
                  </span>
                )}
                {srResultUrl ? (
                  <button
                    type="button"
                    onClick={() => setSrResultUrl(null)}
                    className="inline-flex items-center gap-1 rounded border border-[var(--border-hairline)] px-2 py-0.5 text-[11px] text-[var(--ink-secondary)]"
                  >
                    <Columns2 className="h-3 w-3" />
                    退出对比
                  </button>
                ) : srState.latestDoneItem?.resultUrl ? (
                  <button
                    type="button"
                    onClick={() => setSrResultUrl(srState.latestDoneItem!.resultUrl!)}
                    className="inline-flex items-center gap-1 rounded border border-[var(--ok)]/40 bg-[var(--ok-soft)] px-2 py-0.5 text-[11px] font-medium text-[var(--ok)]"
                  >
                    <Columns2 className="h-3 w-3" />
                    查看本次超分对比
                  </button>
                ) : null}
              </div>
              <div className="flex items-center gap-1.5">
                <select
                  aria-label="超分重绘强度"
                  value={srCreativity}
                  onChange={(e) => setSrCreativity(Number(e.target.value))}
                  className="font-mono-num rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 py-1 text-[11px]"
                >
                  <option value={2}>强度 2 (动漫/文字)</option>
                  <option value={4}>强度 4 (人像均衡)</option>
                  <option value={5}>强度 5 (珠宝微距)</option>
                  <option value={6}>强度 6 (强细节)</option>
                </select>
                <button
                  type="button"
                  disabled={Boolean(currentSrActive)}
                  onClick={() => handleInPlaceUpscale(1)}
                  className="rounded-md border border-[var(--border-strong)] bg-[var(--bg-surface)] px-2.5 py-1 text-xs font-medium text-[var(--ink-primary)] hover:bg-[var(--bg-hover)] disabled:opacity-40"
                >
                  {currentSrActive?.scale === 1
                    ? currentSrActive.status === "running"
                      ? "精修中…"
                      : `排队 #${srState.queuePosition}`
                    : srState.totalActiveCount > 0 && !currentSrActive
                      ? "加入队列 ×1"
                      : "精修 ×1"}
                </button>
                <button
                  type="button"
                  disabled={Boolean(currentSrActive)}
                  onClick={() => handleInPlaceUpscale(2)}
                  className="rounded-md bg-[var(--accent)] px-3 py-1 text-xs font-medium text-white hover:bg-[var(--accent-hover)] disabled:opacity-40"
                >
                  {currentSrActive?.scale === 2
                    ? currentSrActive.status === "running"
                      ? "超清中…"
                      : `排队 #${srState.queuePosition}`
                    : srState.totalActiveCount > 0 && !currentSrActive
                      ? "加入队列 ×2"
                      : "超清 ×2"}
                </button>
              </div>
            </div>
          )}
        </div>

        {/* Right: Metadata, Boards, Lineage Tree & Actions (Hidden when Immersive mode is active) */}
        {!immersive && (
        <div className="flex min-h-0 flex-col justify-between gap-3 border-t border-[var(--border-hairline)] bg-[var(--bg-panel)] p-3.5 lg:border-l lg:border-t-0 lg:overflow-hidden">
          <div className="min-h-0 flex-1 space-y-3.5 lg:overflow-y-auto lg:pr-0.5">
            {/* Prompt + 1-click Copy (Legacy parity) */}
            <div className="space-y-1">
              <div className="flex items-center justify-between">
                <span className="text-[11px] font-semibold text-[var(--ink-secondary)]">提示词</span>
                <button
                  type="button"
                  onClick={() => {
                    void copyText(record.prompt).then((ok) => {
                      if (ok) {
                        setCopiedPrompt(true);
                        showToast("已复制提示词", "ok", 1800);
                        setTimeout(() => setCopiedPrompt(false), 1200);
                      } else {
                        showToast("复制失败，请手动选中复制", "warn", 2000);
                      }
                    });
                  }}
                  className="inline-flex items-center gap-1 text-[11px] text-[var(--accent)] hover:underline"
                >
                  {copiedPrompt ? <Check className="h-3 w-3 text-[var(--ok)]" /> : <Copy className="h-3 w-3" />}
                  {copiedPrompt ? "已复制" : "复制"}
                </button>
              </div>
              <p className="max-h-36 overflow-y-auto rounded-md border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-2.5 text-xs leading-relaxed text-[var(--ink-primary)]">
                {record.prompt}
              </p>
            </div>

            {/* Negative Prompt (when present) */}
            {record.negativePrompt && record.negativePrompt.trim() && (
              <div className="space-y-1">
                <div className="flex items-center justify-between">
                  <span className="text-[11px] font-semibold text-[var(--ink-secondary)]">负向提示词</span>
                  <button
                    type="button"
                    onClick={() => {
                      void copyText(record.negativePrompt ?? "").then((ok) => {
                        if (ok) {
                          setCopiedNegPrompt(true);
                          showToast("已复制负向提示词", "ok", 1800);
                          setTimeout(() => setCopiedNegPrompt(false), 1200);
                        } else {
                          showToast("复制失败，请手动选中复制", "warn", 2000);
                        }
                      });
                    }}
                    className="inline-flex items-center gap-1 text-[11px] text-[var(--accent)] hover:underline"
                  >
                    {copiedNegPrompt ? <Check className="h-3 w-3 text-[var(--ok)]" /> : <Copy className="h-3 w-3" />}
                    {copiedNegPrompt ? "已复制" : "复制"}
                  </button>
                </div>
                <p className="max-h-24 overflow-y-auto rounded-md border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-2 text-[11px] leading-relaxed text-[var(--ink-secondary)]">
                  {record.negativePrompt}
                </p>
              </div>
            )}

            {/* Reference Source Thumbnails (Click to compare before/after) */}
            {record.refFiles.length > 0 && (
              <div className="space-y-1.5">
                <div className="text-[11px] font-semibold text-[var(--ink-secondary)]">
                  参考原图 ({record.refFiles.length} · 点击拉帘对比)
                </div>
                <div className="flex flex-wrap gap-1.5">
                  {record.refFiles.map((rf, idx) => (
                    <button
                      key={rf}
                      type="button"
                      onClick={() => setCompareRefIdx((cur) => (cur === idx ? null : idx))}
                      className={`h-12 w-12 overflow-hidden rounded-md border ${
                        compareRefIdx === idx
                          ? "border-[var(--accent)] ring-2 ring-[var(--accent)]"
                          : "border-[var(--border-hairline)]"
                      }`}
                    >
                      <SmartImage
                        src={resolveThumbUrl(`/files/refs/${rf}`)}
                        fallbackSrc={resolveMediaUrl(`/files/refs/${rf}`)}
                        alt={`参考图 ${idx + 1}`}
                        className="h-full w-full object-cover"
                      />
                    </button>
                  ))}
                </div>
              </div>
            )}

            {/* Agent Reference IDs (Task ID & Unique Online Image URL) */}
            <div className="space-y-1.5 rounded-md border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-2 text-[11px]">
              <div className="flex items-center justify-between gap-2">
                <div className="min-w-0">
                  <div className="text-[10px] text-[var(--ink-muted)]">Task ID（Agent 查询 /v1/tasks/:id）</div>
                  <div className="font-mono-num truncate font-medium text-[var(--ink-primary)]" title={record.id}>
                    {record.id}
                  </div>
                </div>
                <button
                  type="button"
                  onClick={() => {
                    void copyText(record.id).then((ok) => {
                      if (ok) {
                        setCopiedTaskId(true);
                        showToast(`已复制 Task ID：${record.id}`, "ok", 1800);
                        setTimeout(() => setCopiedTaskId(false), 1200);
                      } else {
                        showToast("复制失败，请手动选中复制", "warn", 2000);
                      }
                    });
                  }}
                  aria-label="复制 Task ID"
                  className="inline-flex shrink-0 items-center gap-1 rounded border border-[var(--border-hairline)] px-2 py-0.5 text-[10px] text-[var(--ink-secondary)] hover:border-[var(--accent)] hover:text-[var(--accent)]"
                >
                  {copiedTaskId ? <Check className="h-3 w-3 text-[var(--ok)]" /> : <Copy className="h-3 w-3" />}
                  {copiedTaskId ? "已复制" : "复制"}
                </button>
              </div>
              {publicImageUrl && (
                <div className="flex items-center justify-between gap-2 border-t border-[var(--border-hairline)] pt-1.5">
                  <div className="min-w-0">
                    <div className="text-[10px] text-[var(--ink-muted)]">图片唯一链接（可直接用于参考图 / Agent）</div>
                    <div className="font-mono-num truncate font-medium text-[var(--accent)]" title={publicImageUrl}>
                      {publicImageUrl}
                    </div>
                  </div>
                  <button
                    type="button"
                    onClick={() => {
                      void copyText(publicImageUrl).then((ok) => {
                        if (ok) {
                          setCopiedImageUrl(true);
                          showToast("已复制图片唯一链接", "ok", 1800);
                          setTimeout(() => setCopiedImageUrl(false), 1200);
                        } else {
                          showToast("复制失败，请手动选中复制", "warn", 2000);
                        }
                      });
                    }}
                    aria-label="复制图片链接"
                    className="inline-flex shrink-0 items-center gap-1 rounded border border-[var(--border-hairline)] px-2 py-0.5 text-[10px] text-[var(--ink-secondary)] hover:border-[var(--accent)] hover:text-[var(--accent)]"
                  >
                    {copiedImageUrl ? <Check className="h-3 w-3 text-[var(--ok)]" /> : <Link2 className="h-3 w-3" />}
                    {copiedImageUrl ? "已复制" : "复制"}
                  </button>
                </div>
              )}
            </div>

            {/* Structured Params */}
            <div className="grid grid-cols-2 gap-1.5 text-[11px]">
              <div className="rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-2">
                <div className="text-[10px] text-[var(--ink-muted)]">模型</div>
                <div className="font-mono-num truncate font-medium" title={record.model}>
                  {record.model}
                </div>
              </div>
              <div
                className={`rounded border p-2 ${
                  isSuspiciousOneStep
                    ? "border-amber-500/50 bg-amber-500/10"
                    : "border-[var(--border-hairline)] bg-[var(--bg-surface)]"
                }`}
              >
                <div className="text-[10px] text-[var(--ink-muted)]">推理步数 (Steps)</div>
                <div className={`font-mono-num truncate font-medium ${isSuspiciousOneStep ? "text-amber-400" : ""}`}>
                  {record.steps != null && record.steps > 0 ? `${record.steps} 步` : "默认"}
                  {isSuspiciousOneStep ? "（偏低）" : ""}
                </div>
              </div>
              <div className="rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-2">
                <div className="text-[10px] text-[var(--ink-muted)]">
                  {record.source === "tts" ? "时长 / 采样率" : "分辨率 / 耗时"}
                </div>
                <div className="font-mono-num truncate font-medium">
                  {formatRecordDimensionMeta(record) || "-"}
                  {activeTimings?.totalMs ? ` · ${(activeTimings.totalMs / 1000).toFixed(1)}s` : ""}
                </div>
              </div>
              <div className="flex items-center justify-between rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-2">
                <div className="min-w-0">
                  <div className="text-[10px] text-[var(--ink-muted)]">Seed</div>
                  <div className="font-mono-num truncate font-medium">{activeSeed ?? "-"}</div>
                </div>
                {activeSeed != null && activeSeed > 0 && (
                  <button
                    type="button"
                    onClick={() => {
                      void copyText(String(activeSeed)).then((ok) => {
                        if (ok) {
                          setCopiedSeed(true);
                          showToast(`已复制 Seed：${activeSeed}`, "ok", 1800);
                          setTimeout(() => setCopiedSeed(false), 1200);
                        } else {
                          showToast("复制失败，请手动选中复制", "warn", 2000);
                        }
                      });
                    }}
                    aria-label="复制 Seed"
                    className="text-[var(--ink-muted)] hover:text-[var(--accent)]"
                  >
                    {copiedSeed ? <Check className="h-3.5 w-3.5 text-[var(--ok)]" /> : <Copy className="h-3.5 w-3.5" />}
                  </button>
                )}
              </div>
              <div className="rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-2">
                <div className="text-[10px] text-[var(--ink-muted)]">LoRA</div>
                <div
                  className="font-mono-num truncate font-medium"
                  title={record.loraPath ? `${record.loraPath} (${record.loraScale ?? "-"})` : "无"}
                >
                  {record.loraPath ? `${record.loraPath.replace(/\.safetensors$/i, "")} (${record.loraScale ?? "-"})` : "无"}
                </div>
              </div>
              <div className="rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-2">
                <div className="text-[10px] text-[var(--ink-muted)]">批次 / 参考图</div>
                <div className="font-mono-num truncate font-medium">
                  {activeBatchCount} 张 · {activeRefCount} 参考图
                </div>
              </div>
              <div className="rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-2">
                <div className="text-[10px] text-[var(--ink-muted)]">算力节点 / 后端</div>
                <div
                  className="font-mono-num truncate font-medium"
                  title={`${activeWorkerId ?? "local"} · ${activeBackend || "-"}`}
                >
                  {activeWorkerId || "local"} · {activeBackend || "-"}
                </div>
              </div>
              <div className="rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-2">
                <div className="text-[10px] text-[var(--ink-muted)]">来源 / 生成时间</div>
                <div className="font-mono-num truncate font-medium">
                  {SOURCE_LABELS[record.source] ?? record.source} · {formatLightboxTimestamp(record.createdAt)}
                </div>
              </div>
            </div>

            {/* Boards Assignment */}
            {boards.length > 0 && (
              <div className="space-y-1.5">
                <div className="flex items-center gap-1 text-[11px] font-semibold text-[var(--ink-secondary)]">
                  <FolderPlus className="h-3.5 w-3.5" />
                  归类到画板 (Boards)
                </div>
                <div className="flex flex-wrap gap-1.5">
                  {boards.map((b) => {
                    const active = record.boardIds.includes(b.id);
                    return (
                      <button
                        key={b.id}
                        type="button"
                        onClick={() => void toggleBoardMembership(b.id)}
                        className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-[11px] font-medium transition-colors ${
                          active
                            ? "border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--accent)]"
                            : "border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
                        }`}
                      >
                        <span className="h-2 w-2 rounded-full" style={{ backgroundColor: b.color }} />
                        {b.name}
                      </button>
                    );
                  })}
                </div>
              </div>
            )}

            {/* Lineage Derivation Tree */}
            <div className="space-y-1.5">
              <div className="flex items-center gap-1 text-[11px] font-semibold text-[var(--ink-secondary)]">
                <GitBranch className="h-3.5 w-3.5 text-[var(--accent)]" />
                作品派生血缘 ({lineageChain.length})
              </div>
              <div className="flex items-center gap-1.5 overflow-x-auto pb-1">
                {lineageChain.map((node, idx) => {
                  const isCurrent = node.id === record.id;
                  const thumb = node.files[0] ? `/files/${node.files[0]}` : null;
                  return (
                    <div key={node.id} className="flex shrink-0 items-center gap-1.5">
                      {idx > 0 && <span className="text-[var(--ink-muted)]">→</span>}
                      <button
                        type="button"
                        onClick={() => {
                          setSrResultUrl(null);
                          onSelectRecord(node);
                        }}
                        className={`flex w-16 flex-col overflow-hidden rounded-md border text-left ${
                          isCurrent
                            ? "border-[var(--accent)] ring-1 ring-[var(--accent)]"
                            : "border-[var(--border-hairline)] opacity-80 hover:opacity-100"
                        }`}
                      >
                        <div className="aspect-square bg-[var(--bg-surface)]">
                          {thumb && (
                            <SmartImage
                              src={resolveThumbUrl(thumb)}
                              fallbackSrc={resolveMediaUrl(thumb)}
                              alt={node.source}
                              className="h-full w-full object-cover"
                            />
                          )}
                        </div>
                        <span className="truncate bg-[var(--bg-surface)] px-1 py-0.5 text-center text-[9px] font-medium">
                          {node.source === "upscale" ? "SR超分" : node.refCount > 0 ? "编辑" : "原图"}
                        </span>
                      </button>
                    </div>
                  );
                })}
              </div>
            </div>
            {/* Stage Timings Breakdown (Legacy parity) */}
            {activeTimings && (
              <details className="rounded-md border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2.5 py-1.5 text-[11px]">
                <summary className="cursor-pointer font-medium text-[var(--ink-secondary)]">
                  推理耗时拆解（总计 {(activeTimings.totalMs / 1000).toFixed(2)}s
                  {record.steps && record.steps > 0 && activeTimings.transformerMs > 0
                    ? ` · ${Math.round(activeTimings.transformerMs / record.steps)}ms/步`
                    : ""}
                  ）
                </summary>
                <div className="font-mono-num mt-1.5 grid grid-cols-2 gap-1 text-[11px] text-[var(--ink-muted)]">
                  <span>TE: {Math.round(activeTimings.textEncoderMs)}ms</span>
                  <span>DiT: {Math.round(activeTimings.transformerMs)}ms</span>
                  <span>VAE Enc: {Math.round(activeTimings.vaeEncoderMs)}ms</span>
                  <span>VAE Dec: {Math.round(activeTimings.vaeDecoderMs)}ms</span>
                  {activeTimings.visionMs > 0 && <span>Vision: {Math.round(activeTimings.visionMs)}ms</span>}
                </div>
              </details>
            )}
          </div>

          {/* Bottom Actions */}
          <div className="shrink-0 space-y-1.5 border-t border-[var(--border-hairline)] pt-2.5">
            {record.loraPath && (
              <button
                type="button"
                onClick={() => {
                  void api
                    .saveLoraOverride({ loraId: record.loraPath!, coverUrl: activeUrl })
                    .then(() => {
                      setCoverSaved(true);
                      void qc.invalidateQueries({ queryKey: ["lora-overrides"] });
                      showToast(`已设为 ${record.loraPath!.replace(/\.safetensors$/i, "")} 样张封面`, "ok");
                    });
                }}
                className="inline-flex w-full items-center justify-center gap-1.5 rounded-md border border-[var(--accent-border)] bg-[var(--accent-soft)] py-1.5 text-xs font-medium text-[var(--accent)] hover:bg-[var(--accent)] hover:text-white"
              >
                <ImageIcon className="h-3.5 w-3.5" />
                {coverSaved
                  ? `已设为 ${record.loraPath.replace(/\.safetensors$/i, "")} 样张封面`
                  : `设为 ${record.loraPath.replace(/\.safetensors$/i, "")} LoRA 样张封面`}
              </button>
            )}
            <div className="grid grid-cols-2 gap-2">
              <button
                type="button"
                onClick={() => {
                  wb.applyHistoryRecord(record);
                  onClose();
                }}
                className="inline-flex items-center justify-center gap-1.5 rounded-md bg-[var(--accent)] px-3 py-2 text-xs font-medium text-white hover:bg-[var(--accent-hover)]"
              >
                <RotateCcw className="h-3.5 w-3.5" />
                复用全套参数
              </button>
              <button
                type="button"
                onClick={() => {
                  wb.sendToEdit(activeUrl, record.id);
                  onClose();
                }}
                className="inline-flex items-center justify-center gap-1.5 rounded-md border border-[var(--border-strong)] bg-[var(--bg-surface)] px-3 py-2 text-xs font-medium text-[var(--ink-primary)] hover:bg-[var(--bg-hover)]"
              >
                <ImagePlus className="h-3.5 w-3.5" />
                送去编辑
              </button>
              <button
                type="button"
                onClick={() => {
                  wb.appendRefImage(activeUrl, { navigate: true });
                  onClose();
                }}
                className="inline-flex items-center justify-center gap-1.5 rounded-md border border-[var(--border-strong)] bg-[var(--bg-surface)] px-3 py-1.5 text-xs font-medium text-[var(--ink-primary)] hover:border-[var(--accent)] hover:text-[var(--accent)]"
              >
                <ImagePlus className="h-3.5 w-3.5" />
                +追加参考图
              </button>
              <button
                type="button"
                onClick={() => setCanvasOpen(true)}
                className="inline-flex items-center justify-center gap-1.5 rounded-md border border-[var(--border-strong)] bg-[var(--bg-surface)] px-3 py-1.5 text-xs font-medium text-[var(--ink-primary)] hover:border-[var(--accent)] hover:text-[var(--accent)]"
              >
                <Crop className="h-3.5 w-3.5" />
                裁切 / 标注
              </button>
            </div>
            <div className="grid grid-cols-2 gap-2">
              {record.source !== "video" &&
                record.source !== "tts" &&
                record.source !== "upscale" &&
                record.source !== "cutout" && (
                  <button
                    type="button"
                    onClick={() => {
                      queue.enqueueFromHistory(record);
                    }}
                    className="col-span-2 inline-flex items-center justify-center gap-1.5 rounded-md border border-[var(--accent-border)] bg-[var(--accent-soft)] py-1.5 text-xs font-medium text-[var(--accent)] hover:bg-[var(--accent)] hover:text-white"
                  >
                    <RefreshCw className="h-3.5 w-3.5" />
                    原参数重试排队
                  </button>
                )}
              <button
                type="button"
                onClick={() => {
                  wb.sendToCutout(activeUrl);
                  onClose();
                }}
                className="inline-flex items-center justify-center gap-1.5 rounded-md border border-[var(--border-hairline)] py-1.5 text-xs text-[var(--ink-secondary)] hover:bg-[var(--bg-hover)] hover:text-[var(--ink-primary)]"
              >
                <Scissors className="h-3.5 w-3.5" />
                智能抠图
              </button>
              <button
                type="button"
                onClick={() => {
                  if (!confirm("确认永久删除该作品记录及其文件？")) return;
                  void api.deleteHistory(record.id).then(() => {
                    void qc.invalidateQueries({ queryKey: ["history"] });
                    showToast("作品已删除", "warn");
                    onClose();
                  });
                }}
                className="inline-flex items-center justify-center gap-1.5 rounded-md border border-[var(--border-hairline)] py-1.5 text-xs text-[var(--danger)] hover:bg-[var(--danger-soft)]"
              >
                <Trash2 className="h-3.5 w-3.5" />
                删除作品
              </button>
            </div>
          </div>
        </div>
        )}
      </div>
      <CanvasEditorModal
        open={canvasOpen}
        onClose={() => setCanvasOpen(false)}
        sourceImageUrl={activeUrl}
        onExportAsRef={(uploadedUrl) => {
          wb.appendRefImage(uploadedUrl, { navigate: true });
          onClose();
        }}
        onExportAsControl={(uploadedUrl) => {
          wb.patch({ controlImageUrl: uploadedUrl });
          wb.setRoute("workbench");
          onClose();
        }}
      />
    </ModalDialog>
  );
}
