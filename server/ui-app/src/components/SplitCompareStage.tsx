import { useCallback, useEffect, useRef, useState } from "react";
import { GripVertical, RotateCcw, ZoomIn, ZoomOut } from "lucide-react";
import {
  clampPan,
  clampZoom,
  computeDoubleTapZoom,
  computeFittedRect,
  computeFocalZoom,
  computeWheelNextZoom,
  MAX_ZOOM,
  MIN_ZOOM,
  type Point2D,
  type RectSize,
} from "../lib/zoomMath";

interface SplitCompareStageProps {
  beforeSrc: string;
  afterSrc: string;
  beforeAlt?: string;
  afterAlt?: string;
  beforeLabel?: string;
  afterLabel?: string;
  ariaLabel?: string;
  /** Initial split curtain percentage (0–100). */
  initialSplitPct?: number;
  /** Optional controlled/synced zoom scale (e.g. from Lightbox top toolbar). */
  zoom?: number;
  /** Called whenever zoom changes via wheel, pinch, double-click, or inline buttons. */
  onZoomChange?: (zoom: number) => void;
  /** Whether to show inline floating zoom controls & gesture hint. Defaults to true. */
  showHud?: boolean;
  /** Optional container sizing classes. */
  className?: string;
}

/**
 * Interactive Before/After split-curtain image comparator with full detail inspection:
 * - Mouse wheel cursor-anchored zoom (100%–600%)
 * - 2-finger pinch-to-zoom (touch) + 1-finger pan
 * - Double-click (desktop) & double-tap (touch) focal local zoom (250%) and second double-click/tap reset (100%)
 * - Pixel-locked curtain divider draggable at ANY zoom level (viewport-anchored hairline & handle)
 */
export function SplitCompareStage({
  beforeSrc,
  afterSrc,
  beforeAlt = "Before",
  afterAlt = "After",
  beforeLabel = "原图 Before",
  afterLabel = "成品 After",
  ariaLabel = "原图与生成图卷帘对比",
  initialSplitPct = 50,
  zoom: controlledZoom,
  onZoomChange,
  showHud = true,
  className = "h-full w-full",
}: SplitCompareStageProps) {
  const stageRef = useRef<HTMLDivElement | null>(null);
  const [splitPct, setSplitPct] = useState(initialSplitPct);
  const [internalZoom, setInternalZoom] = useState(controlledZoom ?? 1);
  const [pan, setPan] = useState<Point2D>({ x: 0, y: 0 });
  const [draggingPan, setDraggingPan] = useState(false);
  const [draggingSplit, setDraggingSplit] = useState(false);
  const [pinching, setPinching] = useState(false);
  const [naturalSize, setNaturalSize] = useState<RectSize | null>(null);

  const zoom = controlledZoom !== undefined ? controlledZoom : internalZoom;

  const zoomRef = useRef(zoom);
  zoomRef.current = zoom;
  const panRef = useRef(pan);
  panRef.current = pan;
  const naturalRef = useRef(naturalSize);
  naturalRef.current = naturalSize;

  // Multi-pointer tracking for pinch, pan, curtain drag, and touch double-tap
  const pointersRef = useRef<Map<number, Point2D>>(new Map());
  const pinchStartRef = useRef<{
    dist: number;
    zoom: number;
    pan: Point2D;
    midOffset: Point2D;
  } | null>(null);
  const singlePointerRef = useRef<{
    id: number;
    startX: number;
    startY: number;
    startTime: number;
    mode: "pending" | "pan" | "split";
    panOrigin: Point2D;
  } | null>(null);
  const hadPinchRef = useRef(false);
  const lastTapRef = useRef<{ x: number; y: number; t: number } | null>(null);
  const lastTouchTimeRef = useRef(0);
  const splitHandlePointerIdRef = useRef<number | null>(null);

  const setZoomValue = useCallback(
    (next: number) => {
      const clamped = clampZoom(next, MIN_ZOOM, MAX_ZOOM);
      setInternalZoom(clamped);
      onZoomChange?.(clamped);
    },
    [onZoomChange]
  );

  // Sync pan reset when parent externally resets zoom to 1x (e.g. clicking "100%" button in Lightbox)
  useEffect(() => {
    if (controlledZoom === undefined) return;
    setInternalZoom(controlledZoom);
    if (controlledZoom <= 1.001) {
      setPan({ x: 0, y: 0 });
    } else if (stageRef.current) {
      const rect = stageRef.current.getBoundingClientRect();
      const vp = { width: rect.width, height: rect.height };
      const content = computeFittedRect(vp, naturalRef.current);
      setPan((prev) => clampPan(prev, controlledZoom, vp, content));
    }
  }, [controlledZoom]);

  // Reset zoom/pan cleanly if image pair changes
  useEffect(() => {
    setZoomValue(1);
    setPan({ x: 0, y: 0 });
    setNaturalSize(null);
  }, [beforeSrc, afterSrc, setZoomValue]);

  const getViewportMetrics = useCallback(() => {
    const el = stageRef.current;
    if (!el) return null;
    const rect = el.getBoundingClientRect();
    const viewport: RectSize = { width: rect.width, height: rect.height };
    const content = computeFittedRect(viewport, naturalRef.current);
    return { rect, viewport, content };
  }, []);

  const updateSplitFromClientX = useCallback((clientX: number) => {
    const el = stageRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    if (rect.width <= 0) return;
    const pct = ((clientX - rect.left) / rect.width) * 100;
    setSplitPct(Math.max(0, Math.min(100, pct)));
  }, []);

  const applyDoubleTapAt = useCallback(
    (clientX: number, clientY: number) => {
      const m = getViewportMetrics();
      if (!m) return;
      const pointerOffset: Point2D = {
        x: clientX - (m.rect.left + m.rect.width / 2),
        y: clientY - (m.rect.top + m.rect.height / 2),
      };
      const res = computeDoubleTapZoom({
        currentZoom: zoomRef.current,
        pan: panRef.current,
        pointerOffset,
        viewport: m.viewport,
        content: m.content,
      });
      setZoomValue(res.zoom);
      setPan(res.pan);
    },
    [getViewportMetrics, setZoomValue]
  );

  // Non-passive wheel listener so wheel zoom never scrolls the parent modal/page or emits console warnings
  useEffect(() => {
    const el = stageRef.current;
    if (!el) return;
    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      e.stopPropagation();
      const m = getViewportMetrics();
      if (!m) return;
      const nextZoom = computeWheelNextZoom(zoomRef.current, e.deltaY, e.ctrlKey);
      const pointerOffset: Point2D = {
        x: e.clientX - (m.rect.left + m.rect.width / 2),
        y: e.clientY - (m.rect.top + m.rect.height / 2),
      };
      const res = computeFocalZoom({
        currentZoom: zoomRef.current,
        targetZoom: nextZoom,
        pan: panRef.current,
        pointerOffset,
        viewport: m.viewport,
        content: m.content,
      });
      setZoomValue(res.zoom);
      setPan(res.pan);
    };
    el.addEventListener("wheel", onWheel, { passive: false });
    return () => el.removeEventListener("wheel", onWheel);
  }, [getViewportMetrics, setZoomValue]);

  const stepZoom = useCallback(
    (delta: number) => {
      const m = getViewportMetrics();
      if (!m) {
        setZoomValue(zoomRef.current + delta);
        return;
      }
      const res = computeFocalZoom({
        currentZoom: zoomRef.current,
        targetZoom: zoomRef.current + delta,
        pan: panRef.current,
        pointerOffset: { x: 0, y: 0 },
        viewport: m.viewport,
        content: m.content,
      });
      setZoomValue(res.zoom);
      setPan(res.pan);
    },
    [getViewportMetrics, setZoomValue]
  );

  const resetView = useCallback(() => {
    setZoomValue(1);
    setPan({ x: 0, y: 0 });
  }, [setZoomValue]);

  // Dedicated divider rail pointer handlers (always scrub curtain at any zoom level)
  const onDividerPointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    e.stopPropagation();
    splitHandlePointerIdRef.current = e.pointerId;
    setDraggingSplit(true);
    try {
      e.currentTarget.setPointerCapture(e.pointerId);
    } catch {
      // synthetic events may not support pointer capture
    }
    updateSplitFromClientX(e.clientX);
  };

  const onDividerPointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (splitHandlePointerIdRef.current !== e.pointerId) return;
    e.stopPropagation();
    updateSplitFromClientX(e.clientX);
  };

  const onDividerPointerUp = (e: React.PointerEvent<HTMLDivElement>) => {
    if (splitHandlePointerIdRef.current !== e.pointerId) return;
    e.stopPropagation();
    splitHandlePointerIdRef.current = null;
    setDraggingSplit(false);
  };

  // Stage pointer handlers: 2-finger pinch, zoomed 1-finger/mouse pan, 1x horizontal drag curtain scrub, double-tap
  const onStagePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    const target = e.target as HTMLElement;
    if (target.closest("[data-split-handle='true']") || target.closest("[data-split-hud='true']")) {
      return;
    }
    if (e.pointerType === "touch") {
      lastTouchTimeRef.current = Date.now();
    }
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
      const m = getViewportMetrics();
      const dist = Math.hypot(p2.x - p1.x, p2.y - p1.y) || 1;
      const midOffset: Point2D = m
        ? {
            x: (p1.x + p2.x) / 2 - (m.rect.left + m.rect.width / 2),
            y: (p1.y + p2.y) / 2 - (m.rect.top + m.rect.height / 2),
          }
        : { x: 0, y: 0 };
      pinchStartRef.current = {
        dist,
        zoom: zoomRef.current,
        pan: panRef.current,
        midOffset,
      };
      hadPinchRef.current = true;
      singlePointerRef.current = null;
      setDraggingPan(false);
      setDraggingSplit(false);
      setPinching(true);
      return;
    }

    if (pointersRef.current.size === 1) {
      hadPinchRef.current = false;
      const mode = zoomRef.current > 1.01 ? "pan" : "pending";
      singlePointerRef.current = {
        id: e.pointerId,
        startX: e.clientX,
        startY: e.clientY,
        startTime: Date.now(),
        mode,
        panOrigin: { x: e.clientX - panRef.current.x, y: e.clientY - panRef.current.y },
      };
      if (mode === "pan") {
        setDraggingPan(true);
      }
    }
  };

  const onStagePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!pointersRef.current.has(e.pointerId)) return;
    pointersRef.current.set(e.pointerId, { x: e.clientX, y: e.clientY });

    if (pointersRef.current.size === 2 && pinchStartRef.current) {
      const [p1, p2] = Array.from(pointersRef.current.values());
      const m = getViewportMetrics();
      if (!m) return;
      const st = pinchStartRef.current;
      const curDist = Math.hypot(p2.x - p1.x, p2.y - p1.y) || 1;
      const curMidOffset: Point2D = {
        x: (p1.x + p2.x) / 2 - (m.rect.left + m.rect.width / 2),
        y: (p1.y + p2.y) / 2 - (m.rect.top + m.rect.height / 2),
      };
      const nextZoom = clampZoom(st.zoom * (curDist / st.dist));
      // Keep the pinch anchor point under the moving midpoint
      const ratio = nextZoom / Math.max(0.01, st.zoom);
      const rawPan: Point2D = {
        x: curMidOffset.x - (st.midOffset.x - st.pan.x) * ratio,
        y: curMidOffset.y - (st.midOffset.y - st.pan.y) * ratio,
      };
      setZoomValue(nextZoom);
      setPan(clampPan(rawPan, nextZoom, m.viewport, m.content));
      return;
    }

    const sp = singlePointerRef.current;
    if (!sp || sp.id !== e.pointerId) return;

    if (sp.mode === "pan") {
      const m = getViewportMetrics();
      const rawPan = { x: e.clientX - sp.panOrigin.x, y: e.clientY - sp.panOrigin.y };
      setPan(m ? clampPan(rawPan, zoomRef.current, m.viewport, m.content) : rawPan);
      return;
    }

    if (sp.mode === "pending") {
      const dx = Math.abs(e.clientX - sp.startX);
      const dy = Math.abs(e.clientY - sp.startY);
      if (dx > 5 && dx >= dy * 0.8) {
        sp.mode = "split";
        setDraggingSplit(true);
        try {
          e.currentTarget.setPointerCapture(e.pointerId);
        } catch {
          // synthetic pointer events may not support capture
        }
        updateSplitFromClientX(e.clientX);
      }
      return;
    }

    if (sp.mode === "split") {
      updateSplitFromClientX(e.clientX);
    }
  };

  const onStagePointerUp = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!pointersRef.current.has(e.pointerId)) return;
    pointersRef.current.delete(e.pointerId);

    if (pointersRef.current.size === 1 && pinchStartRef.current) {
      // Seamless handoff from 2-finger pinch to 1-finger pan
      pinchStartRef.current = null;
      setPinching(false);
      const entry = Array.from(pointersRef.current.entries())[0];
      if (entry && zoomRef.current > 1.01) {
        const [remId, remPt] = entry;
        singlePointerRef.current = {
          id: remId,
          startX: remPt.x,
          startY: remPt.y,
          startTime: Date.now(),
          mode: "pan",
          panOrigin: { x: remPt.x - panRef.current.x, y: remPt.y - panRef.current.y },
        };
        setDraggingPan(true);
      }
      return;
    }

    if (pointersRef.current.size === 0) {
      const sp = singlePointerRef.current;
      singlePointerRef.current = null;
      pinchStartRef.current = null;
      setPinching(false);
      setDraggingPan(false);
      setDraggingSplit(false);

      // Touch double-tap focal zoom toggle (1x <-> 2.5x)
      if (sp && e.pointerType === "touch" && !hadPinchRef.current && sp.mode !== "split") {
        const moveDist = Math.hypot(e.clientX - sp.startX, e.clientY - sp.startY);
        const dt = Date.now() - sp.startTime;
        if (moveDist < 14 && dt < 280) {
          const now = Date.now();
          const prev = lastTapRef.current;
          if (prev && now - prev.t < 300 && Math.hypot(e.clientX - prev.x, e.clientY - prev.y) < 36) {
            lastTapRef.current = null;
            applyDoubleTapAt(e.clientX, e.clientY);
          } else {
            lastTapRef.current = { x: e.clientX, y: e.clientY, t: now };
          }
        }
      }
    }
  };

  const onStagePointerCancel = (e: React.PointerEvent<HTMLDivElement>) => {
    pointersRef.current.delete(e.pointerId);
    if (pointersRef.current.size < 2) {
      pinchStartRef.current = null;
      setPinching(false);
    }
    if (pointersRef.current.size === 0) {
      singlePointerRef.current = null;
      setDraggingPan(false);
      setDraggingSplit(false);
    }
  };

  const onStageDoubleClick = (e: React.MouseEvent<HTMLDivElement>) => {
    const target = e.target as HTMLElement;
    if (target.closest("[data-split-handle='true']") || target.closest("[data-split-hud='true']")) {
      return;
    }
    // Avoid double-triggering right after a touch double-tap
    if (Date.now() - lastTouchTimeRef.current < 450) return;
    applyDoubleTapAt(e.clientX, e.clientY);
  };

  const isInteracting = draggingPan || pinching;
  const layerTransform = `translate3d(${pan.x}px, ${pan.y}px, 0) scale(${zoom})`;
  const transitionClass = isInteracting ? "" : "transition-transform duration-200 ease-out";

  return (
    <div
      ref={stageRef}
      data-testid="split-compare-stage"
      data-zoom={zoom.toFixed(2)}
      data-split={splitPct.toFixed(1)}
      onPointerDown={onStagePointerDown}
      onPointerMove={onStagePointerMove}
      onPointerUp={onStagePointerUp}
      onPointerCancel={onStagePointerCancel}
      onDoubleClick={onStageDoubleClick}
      className={`relative select-none overflow-hidden rounded-lg ${
        zoom > 1.01 || pinching || draggingSplit ? "touch-none" : "touch-pan-y"
      } ${
        draggingSplit
          ? "cursor-ew-resize"
          : zoom > 1.01
            ? draggingPan
              ? "cursor-grabbing"
              : "cursor-grab"
            : "cursor-zoom-in"
      } ${className}`}
    >
      {/* After layer (full viewport, synchronized transform) */}
      <div className="pointer-events-none absolute inset-0 flex items-center justify-center overflow-hidden">
        <img
          src={afterSrc}
          alt={afterAlt}
          draggable={false}
          onLoad={(e) => {
            const img = e.currentTarget;
            if (img.naturalWidth > 0 && img.naturalHeight > 0) {
              setNaturalSize({ width: img.naturalWidth, height: img.naturalHeight });
            }
          }}
          style={{ transform: layerTransform }}
          className={`h-full w-full object-contain will-change-transform ${transitionClass}`}
        />
      </div>

      {/* Before layer (viewport-clipped curtain over identically transformed image) */}
      <div
        className="pointer-events-none absolute inset-0 flex items-center justify-center overflow-hidden"
        style={{ clipPath: `inset(0 ${100 - splitPct}% 0 0)` }}
      >
        <img
          src={beforeSrc}
          alt={beforeAlt}
          draggable={false}
          style={{ transform: layerTransform }}
          className={`h-full w-full object-contain will-change-transform ${transitionClass}`}
        />
      </div>

      {/* Corner labels */}
      {beforeLabel && (
        <span className="pointer-events-none absolute left-2.5 top-2.5 z-10 rounded-md bg-black/70 px-2 py-0.5 text-[11px] font-medium text-white backdrop-blur-sm">
          {beforeLabel}
        </span>
      )}
      {afterLabel && (
        <span className="pointer-events-none absolute right-2.5 top-2.5 z-10 rounded-md bg-[var(--accent)]/90 px-2 py-0.5 text-[11px] font-medium text-white backdrop-blur-sm">
          {afterLabel}
        </span>
      )}

      {/* Draggable viewport-anchored split curtain rail & tactile handle (always reachable at any zoom!) */}
      <div
        role="slider"
        tabIndex={0}
        aria-label={ariaLabel}
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={Math.round(splitPct)}
        data-split-handle="true"
        onPointerDown={onDividerPointerDown}
        onPointerMove={onDividerPointerMove}
        onPointerUp={onDividerPointerUp}
        onPointerCancel={onDividerPointerUp}
        onKeyDown={(e) => {
          const step = e.shiftKey ? 10 : 2;
          if (e.key === "ArrowLeft") {
            e.preventDefault();
            setSplitPct((v) => Math.max(0, v - step));
          } else if (e.key === "ArrowRight") {
            e.preventDefault();
            setSplitPct((v) => Math.min(100, v + step));
          } else if (e.key === "Home") {
            e.preventDefault();
            setSplitPct(0);
          } else if (e.key === "End") {
            e.preventDefault();
            setSplitPct(100);
          }
        }}
        style={{ left: `${splitPct}%` }}
        className="group absolute inset-y-0 z-20 flex w-8 -translate-x-1/2 cursor-ew-resize touch-none items-center justify-center focus-visible:outline-none"
      >
        {/* Crisp vertical hairline */}
        <div className="h-full w-0.5 bg-white shadow-[0_0_8px_rgba(0,0,0,0.85)] transition-transform group-hover:scale-x-125 group-focus-visible:bg-[var(--accent)]" />
        {/* Centered circular drag grip */}
        <div
          className={`absolute flex h-9 w-9 items-center justify-center rounded-full border border-white/80 bg-black/70 text-white shadow-[0_2px_10px_rgba(0,0,0,0.65)] backdrop-blur-md transition-transform ${
            draggingSplit ? "scale-110 border-[var(--accent)] bg-[var(--accent)]" : "group-hover:scale-105"
          }`}
        >
          <GripVertical className="h-4 w-4" />
        </div>
      </div>

      {/* Bottom floating micro-HUD for zoom status, quick controls & gesture hint */}
      {showHud && (
        <div
          data-split-hud="true"
          className="absolute bottom-2.5 left-1/2 z-20 flex -translate-x-1/2 items-center gap-1 rounded-full border border-white/15 bg-black/70 px-2 py-1 text-[11px] text-white shadow-lg backdrop-blur-md"
        >
          <button
            type="button"
            onClick={() => stepZoom(-0.5)}
            disabled={zoom <= 1.01}
            aria-label="缩小对比视图"
            className="rounded-full p-1 text-white/85 transition-colors hover:bg-white/15 hover:text-white disabled:opacity-35"
          >
            <ZoomOut className="h-3.5 w-3.5" />
          </button>
          <button
            type="button"
            onClick={resetView}
            title="点击还原默认大小 (100%)"
            className="font-mono-num min-w-[44px] rounded-full px-1.5 py-0.5 text-center font-semibold text-white transition-colors hover:bg-white/15"
          >
            {Math.round(zoom * 100)}%
          </button>
          <button
            type="button"
            onClick={() => stepZoom(0.5)}
            disabled={zoom >= MAX_ZOOM - 0.01}
            aria-label="放大对比视图"
            className="rounded-full p-1 text-white/85 transition-colors hover:bg-white/15 hover:text-white disabled:opacity-35"
          >
            <ZoomIn className="h-3.5 w-3.5" />
          </button>
          {zoom > 1.05 ? (
            <button
              type="button"
              onClick={resetView}
              className="ml-0.5 inline-flex items-center gap-1 rounded-full border border-white/20 bg-white/10 px-2 py-0.5 text-[10px] font-medium text-white transition-colors hover:bg-white/20"
            >
              <RotateCcw className="h-3 w-3" />
              还原
            </button>
          ) : (
            <span className="hidden pl-1 pr-1.5 text-[10px] text-white/70 sm:inline">
              滚轮/双击局部放大 · 拖中线对比
            </span>
          )}
        </div>
      )}
    </div>
  );
}
