import { useEffect, useRef, useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import {
  Check,
  ChevronLeft,
  ChevronRight,
  Columns2,
  Copy,
  Download,
  Eye,
  FolderPlus,
  GitBranch,
  Heart,
  Image as ImageIcon,
  ImagePlus,
  Maximize2,
  Minimize2,
  RefreshCw,
  RotateCcw,
  Scissors,
  Sparkles,
  Trash2,
  ZoomIn,
  ZoomOut,
} from "lucide-react";
import { api, resolveMediaUrl } from "../api/client";
import type { BoardRecord, HistoryRecord } from "../api/types";
import { useQueueStore } from "../stores/queueStore";
import { showToast } from "../stores/toastStore";
import { useWorkbenchStore } from "../stores/workbenchStore";
import { ModalDialog } from "./ModalDialog";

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
  const [srCreativity, setSrCreativity] = useState(4);
  const [srBusy, setSrBusy] = useState<string | null>(null);
  const [srResultUrl, setSrResultUrl] = useState<string | null>(null);
  const [splitPct, setSplitPct] = useState(50);
  const [copiedSeed, setCopiedSeed] = useState(false);
  const [copiedPrompt, setCopiedPrompt] = useState(false);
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

  // Multi-pointer refs for 2-finger pinch-to-zoom, 1-finger pan, directional swipe prev/next, and double-tap zoom
  const pointersRef = useRef<Map<number, { x: number; y: number }>>(new Map());
  const pinchStartRef = useRef<{
    dist: number;
    zoom: number;
    panX: number;
    panY: number;
    midX: number;
    midY: number;
  } | null>(null);
  const panOriginRef = useRef<{ x: number; y: number }>({ x: 0, y: 0 });
  const swipeStartRef = useRef<{ x: number; y: number; t: number } | null>(null);
  const hadPinchRef = useRef(false);
  const lastTapRef = useRef<{ x: number; y: number; t: number } | null>(null);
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
        setZoom((z) => Math.min(4, Number((z + 0.25).toFixed(2))));
      } else if (e.key === "-" || e.key === "_") {
        e.preventDefault();
        setZoom((z) => {
          const next = Math.max(1, Number((z - 0.25).toFixed(2)));
          if (next <= 1) setPan({ x: 0, y: 0 });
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

  const { data: lineage } = useQuery({
    queryKey: ["lineage", record?.id],
    queryFn: () => api.getLineage(record!.id),
    enabled: Boolean(record?.id),
  });

  if (!record) return null;

  const safeIdx = activeFileIdx < record.files.length ? activeFileIdx : 0;
  const baseUrl = record.files[safeIdx] ? `/files/${record.files[safeIdx]}` : "";
  const rawRefUrl = record.refFiles[0] ? `/files/refs/${record.refFiles[0]}` : null;
  const stageUrl = showRawRef && rawRefUrl ? rawRefUrl : baseUrl;
  const activeUrl = srResultUrl || baseUrl;
  const compareBeforeUrl =
    srResultUrl
      ? baseUrl
      : compareRefIdx != null && record.refFiles[compareRefIdx]
        ? `/files/refs/${record.refFiles[compareRefIdx]}`
        : null;
  const activeSeed = record.items[safeIdx]?.seed ?? record.seed;

  const handleInPlaceUpscale = async (scale: 1 | 2) => {
    if (!baseUrl || srBusy) return;
    setSrBusy(`Kandinsky-SR ×${scale} 处理中…`);
    try {
      const res = await api.upscaleImage({
        image_url: baseUrl,
        scale,
        creativity: srCreativity,
        parent_id: record.id,
        prompt: record.prompt,
      });
      const out = res.data?.[0]?.url;
      if (out) {
        setSrResultUrl(out);
        void qc.invalidateQueries({ queryKey: ["history"] });
        void qc.invalidateQueries({ queryKey: ["lineage", record.id] });
      }
    } finally {
      setSrBusy(null);
    }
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
        onClose();
      }}
      title={record.source === "upscale" ? "超分作品详情" : "作品检视与血缘追踪"}
      subtitle={`${record.model} · ${record.width}×${record.height}${record.seed ? ` · Seed ${record.seed}` : ""}`}
      widthClass="w-[min(95vw,1180px)]"
      headerExtra={
        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={() => {
              void api.toggleFavorite(record.id).then((r) => {
                onSelectRecord({ ...record, favorite: r.favorite });
                void qc.invalidateQueries({ queryKey: ["history"] });
                showToast(r.favorite ? "已加入收藏" : "已取消收藏", "info", 1600);
              });
            }}
            className={`inline-flex items-center gap-1 rounded-md border border-[var(--border-hairline)] px-2.5 py-1 text-xs ${
              record.favorite ? "text-rose-500" : "text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
            }`}
          >
            <Heart className={`h-3.5 w-3.5 ${record.favorite ? "fill-current" : ""}`} />
            {record.favorite ? "已收藏" : "收藏"}
          </button>
          <a
            href={activeUrl}
            download
            className="inline-flex items-center gap-1 rounded-md border border-[var(--border-hairline)] px-2.5 py-1 text-xs text-[var(--ink-primary)] hover:bg-[var(--bg-hover)]"
          >
            <Download className="h-3.5 w-3.5" />
            下载
          </a>
        </div>
      }
    >
      <div className={immersive ? "grid grid-cols-1" : "grid grid-cols-1 lg:grid-cols-[1fr_340px]"}>
        {/* Left: Optical Stage with wheel zoom, drag pan, backdrop tones & zero-jump in-place SR */}
        <div className={`flex flex-col ${BACKDROP_STYLES[backdrop]}`}>
          {/* Optical Controls Strip */}
          <div className="no-scrollbar flex items-center justify-between gap-2 overflow-x-auto border-b border-[var(--border-hairline)] bg-[var(--bg-panel)]/90 px-3 py-1.5 text-xs backdrop-blur">
            <div className="flex shrink-0 items-center gap-1">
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
                onClick={() => setZoom((z) => Math.max(0.5, Number((z - 0.25).toFixed(2))))}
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
                className="font-mono-num rounded px-1.5 py-0.5 text-[11px] text-[var(--ink-primary)] hover:bg-[var(--bg-hover)]"
              >
                {Math.round(zoom * 100)}%
              </button>
              <button
                type="button"
                onClick={() => setZoom((z) => Math.min(4, Number((z + 0.25).toFixed(2))))}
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
            className="relative flex min-h-[36dvh] max-h-[54dvh] flex-1 touch-none select-none items-center justify-center overflow-hidden p-3 sm:p-4 lg:min-h-[460px] lg:max-h-none"
            onWheel={(e) => {
              e.preventDefault();
              const delta = e.deltaY < 0 ? 0.2 : -0.2;
              setZoom((z) => {
                const next = Math.max(1, Math.min(4, Number((z + delta).toFixed(2))));
                if (next <= 1) setPan({ x: 0, y: 0 });
                return next;
              });
            }}
            onPointerDown={(e) => {
              if (compareBeforeUrl) return;
              // Ignore clicks on overlay buttons (e.g., filmstrip thumbnails)
              if ((e.target as HTMLElement).closest("button")) return;
              try {
                e.currentTarget.setPointerCapture(e.pointerId);
              } catch {
                // synthetic pointer events may not support capture
              }
              pointersRef.current.set(e.pointerId, { x: e.clientX, y: e.clientY });

              if (pointersRef.current.size === 2) {
                const [p1, p2] = Array.from(pointersRef.current.values());
                const dist = Math.hypot(p2.x - p1.x, p2.y - p1.y) || 1;
                pinchStartRef.current = {
                  dist,
                  zoom,
                  panX: pan.x,
                  panY: pan.y,
                  midX: (p1.x + p2.x) / 2,
                  midY: (p1.y + p2.y) / 2,
                };
                hadPinchRef.current = true;
                swipeStartRef.current = null;
                setSwipeX(0);
                setDragging(false);
                setPinching(true);
              } else if (pointersRef.current.size === 1) {
                hadPinchRef.current = false;
                swipeStartRef.current = { x: e.clientX, y: e.clientY, t: Date.now() };
                if (zoom > 1) {
                  setDragging(true);
                  panOriginRef.current = { x: e.clientX - pan.x, y: e.clientY - pan.y };
                }
              }
            }}
            onPointerMove={(e) => {
              if (!pointersRef.current.has(e.pointerId)) return;
              pointersRef.current.set(e.pointerId, { x: e.clientX, y: e.clientY });

              if (pointersRef.current.size === 2 && pinchStartRef.current) {
                const [p1, p2] = Array.from(pointersRef.current.values());
                const curDist = Math.hypot(p2.x - p1.x, p2.y - p1.y) || 1;
                const curMidX = (p1.x + p2.x) / 2;
                const curMidY = (p1.y + p2.y) / 2;
                const st = pinchStartRef.current;
                const nextZoom = Math.max(1, Math.min(4, Number((st.zoom * (curDist / st.dist)).toFixed(3))));
                setZoom(nextZoom);
                if (nextZoom <= 1.02) {
                  setPan({ x: 0, y: 0 });
                } else {
                  setPan({
                    x: st.panX + (curMidX - st.midX),
                    y: st.panY + (curMidY - st.midY),
                  });
                }
                return;
              }

              if (pointersRef.current.size === 1) {
                if (zoom > 1 && dragging) {
                  setPan({
                    x: e.clientX - panOriginRef.current.x,
                    y: e.clientY - panOriginRef.current.y,
                  });
                } else if (swipeStartRef.current && onNavigate) {
                  const dx = e.clientX - swipeStartRef.current.x;
                  const dy = e.clientY - swipeStartRef.current.y;
                  if (Math.abs(dx) > 8 && Math.abs(dx) > Math.abs(dy)) {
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
                if (remaining && zoom > 1) {
                  setDragging(true);
                  panOriginRef.current = { x: remaining.x - pan.x, y: remaining.y - pan.y };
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
                    zoom <= 1 &&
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
                  // Touch double-tap zoom toggle (1x <-> 2x) at any zoom level
                  if (e.pointerType === "touch" && Math.abs(dx) < 14 && Math.abs(dy) < 14 && dt < 260) {
                    const now = Date.now();
                    const prev = lastTapRef.current;
                    if (prev && now - prev.t < 280 && Math.hypot(e.clientX - prev.x, e.clientY - prev.y) < 32) {
                      lastTapRef.current = null;
                      setZoom((z) => (z > 1 ? 1 : 2));
                      setPan({ x: 0, y: 0 });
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
              <div className="relative inline-block max-h-[64dvh] overflow-hidden rounded-lg select-none shadow-2xl">
                <img
                  src={resolveMediaUrl(activeUrl)}
                  alt={srResultUrl ? "超分结果" : "成品"}
                  className="block max-h-[62dvh] max-w-full object-contain"
                />
                <div
                  className="pointer-events-none absolute inset-0 overflow-hidden"
                  style={{ clipPath: `inset(0 ${100 - splitPct}% 0 0)` }}
                >
                  <img src={resolveMediaUrl(compareBeforeUrl)} alt="原图" className="block h-full w-full object-contain" />
                </div>
                <div
                  className="pointer-events-none absolute inset-y-0 w-0.5 bg-white shadow"
                  style={{ left: `${splitPct}%` }}
                />
                <span className="pointer-events-none absolute left-2 top-2 rounded bg-black/70 px-2 py-0.5 text-[11px] text-white">
                  原图 Before
                </span>
                <span className="pointer-events-none absolute right-2 top-2 rounded bg-[var(--accent)] px-2 py-0.5 text-[11px] text-white">
                  {srResultUrl ? "超分结果" : "成品 After"}
                </span>
                <input
                  type="range"
                  min={0}
                  max={100}
                  value={splitPct}
                  aria-label="原图与成品对比"
                  onChange={(e) => setSplitPct(Number(e.target.value))}
                  className="absolute inset-0 h-full w-full cursor-ew-resize opacity-0"
                />
              </div>
            ) : (
              <img
                key={`${record.id}:${safeIdx}:${showRawRef ? "raw" : "out"}`}
                src={resolveMediaUrl(stageUrl)}
                alt={showRawRef ? "参考原图" : record.prompt}
                draggable={false}
                style={{
                  transform: `translate(${pan.x + swipeX}px, ${pan.y}px) scale(${zoom})`,
                  opacity:
                    swipePhase === "exiting-left" ||
                    swipePhase === "exiting-right" ||
                    swipePhase === "entering-from-right" ||
                    swipePhase === "entering-from-left"
                      ? 0
                      : swipePhase === "dragging"
                        ? Math.max(0.55, 1 - Math.abs(swipeX) / 480)
                        : 1,
                  cursor: zoom > 1 ? (dragging ? "grabbing" : "grab") : "zoom-in",
                }}
                onDoubleClick={() => {
                  setZoom((z) => (z > 1 ? 1 : 2));
                  setPan({ x: 0, y: 0 });
                }}
                className={`max-h-[64dvh] max-w-full rounded-lg border border-[var(--border-hairline)] object-contain shadow-2xl ${
                  dragging ||
                  pinching ||
                  swipePhase === "dragging" ||
                  swipePhase === "entering-from-right" ||
                  swipePhase === "entering-from-left"
                    ? ""
                    : swipePhase === "exiting-left" || swipePhase === "exiting-right"
                      ? "transition-[transform,opacity] duration-110 ease-out"
                      : "transition-[transform,opacity] duration-150 ease-out"
                }`}
              />
            )}

            {/* Top-left Gallery Counter Pill & Raw Ref Indicator */}
            {((currentIndex != null && totalCount != null && totalCount > 0) || showRawRef) && (
              <div className="pointer-events-none absolute left-3 top-3 z-10 flex items-center gap-1.5">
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
                      setActiveFileIdx(idx);
                    }}
                    className={`h-10 w-10 overflow-hidden rounded border ${
                      safeIdx === idx
                        ? "border-[var(--accent)] ring-1 ring-[var(--accent)]"
                        : "border-[var(--border-hairline)] opacity-75 hover:opacity-100"
                    }`}
                  >
                    <img src={`/files/${fname}`} alt={`Item ${idx + 1}`} className="h-full w-full object-cover" />
                  </button>
                ))}
              </div>
            )}

            {srBusy && (
              <div className="absolute left-1/2 top-4 flex -translate-x-1/2 items-center gap-2 rounded-full border border-[var(--accent-border)] bg-[var(--bg-panel)]/95 px-4 py-1.5 text-xs font-medium shadow-lg">
                <span className="h-2 w-2 animate-pulse rounded-full bg-[var(--accent)]" />
                {srBusy}
              </div>
            )}
          </div>

          {/* Zero-jump In-Place Upscale Bar */}
          {upscaleAvailable && (
            <div className="flex flex-wrap items-center justify-between gap-2 border-t border-[var(--border-hairline)] bg-[var(--bg-panel)] px-4 py-2.5">
              <div className="flex items-center gap-2 text-xs">
                <Sparkles className="h-3.5 w-3.5 text-[var(--accent)]" />
                <span className="font-medium text-[var(--ink-primary)]">就地超分（不跳出画廊）</span>
                {srResultUrl && (
                  <button
                    type="button"
                    onClick={() => setSrResultUrl(null)}
                    className="inline-flex items-center gap-1 rounded border border-[var(--border-hairline)] px-2 py-0.5 text-[11px] text-[var(--ink-secondary)]"
                  >
                    <Columns2 className="h-3 w-3" />
                    退出对比
                  </button>
                )}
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
                  disabled={Boolean(srBusy)}
                  onClick={() => void handleInPlaceUpscale(1)}
                  className="rounded-md border border-[var(--border-strong)] bg-[var(--bg-surface)] px-2.5 py-1 text-xs font-medium text-[var(--ink-primary)] hover:bg-[var(--bg-hover)] disabled:opacity-40"
                >
                  精修 ×1
                </button>
                <button
                  type="button"
                  disabled={Boolean(srBusy)}
                  onClick={() => void handleInPlaceUpscale(2)}
                  className="rounded-md bg-[var(--accent)] px-3 py-1 text-xs font-medium text-white hover:bg-[var(--accent-hover)] disabled:opacity-40"
                >
                  超清 ×2
                </button>
              </div>
            </div>
          )}
        </div>

        {/* Right: Metadata, Boards, Lineage Tree & Actions (Hidden when Immersive mode is active) */}
        {!immersive && (
        <div className="flex flex-col justify-between gap-4 border-t border-[var(--border-hairline)] bg-[var(--bg-panel)] p-4 lg:border-l lg:border-t-0">
          <div className="space-y-4">
            {/* Prompt + 1-click Copy (Legacy parity) */}
            <div className="space-y-1">
              <div className="flex items-center justify-between">
                <span className="text-[11px] font-semibold text-[var(--ink-secondary)]">提示词</span>
                <button
                  type="button"
                  onClick={() => {
                    void navigator.clipboard.writeText(record.prompt);
                    setCopiedPrompt(true);
                    showToast("已复制提示词", "ok", 1800);
                    setTimeout(() => setCopiedPrompt(false), 1200);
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
                      <img src={`/files/refs/${rf}`} alt={`参考图 ${idx + 1}`} className="h-full w-full object-cover" />
                    </button>
                  ))}
                </div>
              </div>
            )}

            {/* Structured Params */}
            <div className="grid grid-cols-2 gap-1.5 text-[11px]">
              <div className="rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-2">
                <div className="text-[10px] text-[var(--ink-muted)]">模型</div>
                <div className="font-mono-num truncate font-medium">{record.model}</div>
              </div>
              <div className="rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-2">
                <div className="text-[10px] text-[var(--ink-muted)]">分辨率 / 耗时</div>
                <div className="font-mono-num truncate font-medium">
                  {record.width}×{record.height}
                  {record.timings?.totalMs ? ` · ${(record.timings.totalMs / 1000).toFixed(1)}s` : ""}
                </div>
              </div>
              <div className="rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-2">
                <div className="text-[10px] text-[var(--ink-muted)]">LoRA</div>
                <div className="font-mono-num truncate font-medium">
                  {record.loraPath ? `${record.loraPath.replace(/\.safetensors$/i, "")} (${record.loraScale ?? "-"})` : "无"}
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
                      void navigator.clipboard.writeText(String(activeSeed));
                      setCopiedSeed(true);
                      showToast(`已复制 Seed：${activeSeed}`, "ok", 1800);
                      setTimeout(() => setCopiedSeed(false), 1200);
                    }}
                    aria-label="复制 Seed"
                    className="text-[var(--ink-muted)] hover:text-[var(--accent)]"
                  >
                    {copiedSeed ? <Check className="h-3.5 w-3.5 text-[var(--ok)]" /> : <Copy className="h-3.5 w-3.5" />}
                  </button>
                )}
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
                        <div className="aspect-square bg-[var(--bg-stage)]">
                          {thumb && <img src={thumb} alt={node.source} className="h-full w-full object-cover" />}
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
            {record.timings && (
              <details className="rounded-md border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2.5 py-1.5 text-[11px]">
                <summary className="cursor-pointer font-medium text-[var(--ink-secondary)]">
                  推理耗时拆解（总计 {(record.timings.totalMs / 1000).toFixed(2)}s）
                </summary>
                <div className="font-mono-num mt-1.5 grid grid-cols-2 gap-1 text-[11px] text-[var(--ink-muted)]">
                  <span>TE: {Math.round(record.timings.textEncoderMs)}ms</span>
                  <span>DiT: {Math.round(record.timings.transformerMs)}ms</span>
                  <span>VAE Enc: {Math.round(record.timings.vaeEncoderMs)}ms</span>
                  <span>VAE Dec: {Math.round(record.timings.vaeDecoderMs)}ms</span>
                </div>
              </details>
            )}
          </div>

          {/* Bottom Actions */}
          <div className="space-y-2 border-t border-[var(--border-hairline)] pt-3">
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
    </ModalDialog>
  );
}
