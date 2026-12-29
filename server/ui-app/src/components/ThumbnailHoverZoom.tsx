import { useEffect, useLayoutEffect, useRef, useState, type ReactNode } from "react";
import { createPortal } from "react-dom";
import { resolveMediaUrl } from "../api/client";

interface ThumbnailHoverZoomProps {
  /** Full-resolution image URL shown when hover-intent settles. */
  src: string | null;
  /** Optional already-cached thumbnail URL displayed immediately while full-res decodes (zero black flash). */
  thumbSrc?: string | null;
  alt: string;
  caption?: string;
  meta?: string;
  children: ReactNode;
}

export interface HoverAnchorRect {
  left: number;
  right: number;
  top: number;
  bottom: number;
  width: number;
  height: number;
}

export interface ClampedHoverGeometry {
  left: number;
  top: number;
  maxWidth: number;
  maxHeight: number;
  imageMaxHeight: number;
}

interface ActiveHoverPreview {
  ownerId: symbol;
  anchorRect: HoverAnchorRect;
  geometry: ClampedHoverGeometry;
  src: string;
  thumbSrc: string | null;
  alt: string;
  caption?: string;
  meta?: string;
}

// Legacy-parity hover-intent timing:
// - 320ms open delay prevents accidental popup flashing & wasted full-res downloads while sweeping the cursor
// - 60ms quick switch when intentionally gliding from one thumbnail to the next while a preview is open
// - 100ms close grace avoids flicker across small gaps between adjacent thumbnails
const HOVER_OPEN_DELAY_MS = 320;
const HOVER_SWITCH_DELAY_MS = 60;
const HOVER_CLOSE_DELAY_MS = 100;

const VIEWPORT_PAD = 12;
const ANCHOR_GAP = 14;
const FOOTER_CHROME_PX = 56;

interface SharedHoverState {
  active: ActiveHoverPreview | null;
  pendingOwner: symbol | null;
  openTimer: ReturnType<typeof setTimeout> | null;
  closeTimer: ReturnType<typeof setTimeout> | null;
  listeners: Set<(next: ActiveHoverPreview | null) => void>;
}

const sharedHover: SharedHoverState = {
  active: null,
  pendingOwner: null,
  openTimer: null,
  closeTimer: null,
  listeners: new Set(),
};

let globalDismissWired = false;

function notifyHoverListeners(): void {
  for (const fn of sharedHover.listeners) {
    fn(sharedHover.active);
  }
}

function clearHoverTimers(): void {
  if (sharedHover.openTimer) {
    clearTimeout(sharedHover.openTimer);
    sharedHover.openTimer = null;
  }
  if (sharedHover.closeTimer) {
    clearTimeout(sharedHover.closeTimer);
    sharedHover.closeTimer = null;
  }
}

export function hideAllThumbnailHoverZoom(): void {
  clearHoverTimers();
  sharedHover.pendingOwner = null;
  if (sharedHover.active !== null) {
    sharedHover.active = null;
    notifyHoverListeners();
  }
}

function ensureGlobalDismissListeners(): void {
  if (globalDismissWired || typeof window === "undefined") return;
  globalDismissWired = true;
  window.addEventListener("scroll", hideAllThumbnailHoverZoom, { passive: true, capture: true });
  window.addEventListener("wheel", hideAllThumbnailHoverZoom, { passive: true });
  window.addEventListener("pointerdown", hideAllThumbnailHoverZoom, { passive: true, capture: true });
  window.addEventListener("resize", hideAllThumbnailHoverZoom, { passive: true });
  window.addEventListener("keydown", (e) => {
    if (e.key === "Escape") hideAllThumbnailHoverZoom();
  });
}

function canDesktopHover(): boolean {
  if (typeof window === "undefined") return false;
  if (document.querySelector("dialog[open]")) return false;
  return window.matchMedia("(hover: hover) and (pointer: fine)").matches;
}

/**
 * Pure viewport-clamped placement solver for floating hover previews.
 * Guarantees the preview card stays strictly within `[VIEWPORT_PAD, vw - VIEWPORT_PAD]`
 * and `[VIEWPORT_PAD, vh - VIEWPORT_PAD]` both on initial open and after HD image resize.
 */
export function computeClampedHoverRect(
  anchor: HoverAnchorRect,
  vw: number,
  vh: number,
  measuredSize?: { width: number; height: number } | null
): ClampedHoverGeometry {
  const maxWidth = Math.max(180, Math.min(480, Math.round(vw * 0.46), vw - VIEWPORT_PAD * 2));
  const maxHeight = Math.max(180, Math.min(580, Math.round(vh * 0.74), vh - VIEWPORT_PAD * 2));
  const imageMaxHeight = Math.max(120, maxHeight - FOOTER_CHROME_PX);

  const cardW = Math.min(maxWidth, measuredSize && measuredSize.width > 0 ? measuredSize.width : maxWidth);
  const cardH = Math.min(maxHeight, measuredSize && measuredSize.height > 0 ? measuredSize.height : maxHeight);

  const clampX = (x: number) =>
    Math.round(Math.max(VIEWPORT_PAD, Math.min(vw - cardW - VIEWPORT_PAD, x)));
  const clampY = (y: number) =>
    Math.round(Math.max(VIEWPORT_PAD, Math.min(vh - cardH - VIEWPORT_PAD, y)));

  const spaceRight = vw - anchor.right - ANCHOR_GAP - VIEWPORT_PAD;
  const spaceLeft = anchor.left - ANCHOR_GAP - VIEWPORT_PAD;
  const spaceAbove = anchor.top - ANCHOR_GAP - VIEWPORT_PAD;
  const spaceBelow = vh - anchor.bottom - ANCHOR_GAP - VIEWPORT_PAD;

  const anchorCenterX = anchor.left + anchor.width / 2;
  const anchorCenterY = anchor.top + anchor.height / 2;

  let left: number;
  let top: number;

  if (spaceRight >= cardW) {
    left = anchor.right + ANCHOR_GAP;
    top = anchorCenterY - cardH / 2;
  } else if (spaceLeft >= cardW) {
    left = anchor.left - ANCHOR_GAP - cardW;
    top = anchorCenterY - cardH / 2;
  } else if (spaceAbove >= cardH) {
    left = anchorCenterX - cardW / 2;
    top = anchor.top - ANCHOR_GAP - cardH;
  } else if (spaceBelow >= cardH) {
    left = anchorCenterX - cardW / 2;
    top = anchor.bottom + ANCHOR_GAP;
  } else if (spaceRight >= spaceLeft) {
    left = anchor.right + ANCHOR_GAP;
    top = anchorCenterY - cardH / 2;
  } else {
    left = anchor.left - ANCHOR_GAP - cardW;
    top = anchorCenterY - cardH / 2;
  }

  return {
    left: clampX(left),
    top: clampY(top),
    maxWidth,
    maxHeight,
    imageMaxHeight,
  };
}

function readAnchorRect(el: HTMLElement): HoverAnchorRect {
  const r = el.getBoundingClientRect();
  return { left: r.left, right: r.right, top: r.top, bottom: r.bottom, width: r.width, height: r.height };
}

/**
 * Hover-intent desktop image preview portal:
 * - Waits 320ms before opening so casual mouse sweeps never flash popups or trigger
 *   unnecessary full-resolution image fetches.
 * - Switches smoothly in 60ms when moving across adjacent thumbnails while open.
 * - Progressively displays the cached thumbnail immediately with an optical vertical laser scan
 *   overlay while the full-res original downloads, fading cleanly into the HD frame on load.
 * - Dynamically re-clamps via ResizeObserver so previews never overflow any viewport boundary.
 */
export function ThumbnailHoverZoom({ src, thumbSrc = null, alt, caption, meta, children }: ThumbnailHoverZoomProps) {
  const ownerIdRef = useRef<symbol>(Symbol("thumb-hover"));
  const hostRef = useRef<HTMLDivElement | null>(null);
  const cardRef = useRef<HTMLDivElement | null>(null);
  const fullImgRef = useRef<HTMLImageElement | null>(null);
  const [activePreview, setActivePreview] = useState<ActiveHoverPreview | null>(null);
  const [clampedPos, setClampedPos] = useState<ClampedHoverGeometry | null>(null);
  const [fullLoaded, setFullLoaded] = useState(false);
  const [fullError, setFullError] = useState(false);

  useEffect(() => {
    ensureGlobalDismissListeners();
    const ownerId = ownerIdRef.current;
    const listener = (next: ActiveHoverPreview | null) => {
      if (next && next.ownerId === ownerId) {
        setActivePreview(next);
        setClampedPos(next.geometry);
      } else {
        setActivePreview(null);
        setClampedPos(null);
      }
    };
    sharedHover.listeners.add(listener);
    return () => {
      sharedHover.listeners.delete(listener);
      if (sharedHover.pendingOwner === ownerId || sharedHover.active?.ownerId === ownerId) {
        hideAllThumbnailHoverZoom();
      }
    };
  }, []);

  const previewThumbUrl = activePreview?.thumbSrc ? resolveMediaUrl(activePreview.thumbSrc) : null;
  const previewFullUrl = activePreview ? resolveMediaUrl(activePreview.src) : null;

  // Reveal already-cached full-res images immediately on subsequent hovers instead of
  // flashing the loading laser scan over an already-decoded browser cache hit.
  useEffect(() => {
    setFullError(false);
    const el = fullImgRef.current;
    if (el && previewFullUrl && el.complete && el.naturalWidth > 0) {
      setFullLoaded(true);
    } else {
      setFullLoaded(false);
    }
  }, [previewFullUrl]);

  // Re-clamp card position whenever actual card size settles (especially right after HD image decodes)
  useLayoutEffect(() => {
    if (!activePreview) return;
    const cardEl = cardRef.current;
    if (!cardEl) return;

    const recalc = () => {
      const rect = cardEl.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return;
      const anchor = hostRef.current?.isConnected ? readAnchorRect(hostRef.current) : activePreview.anchorRect;
      const next = computeClampedHoverRect(anchor, window.innerWidth, window.innerHeight, {
        width: rect.width,
        height: rect.height,
      });
      setClampedPos((prev) =>
        prev &&
        prev.left === next.left &&
        prev.top === next.top &&
        prev.maxWidth === next.maxWidth &&
        prev.maxHeight === next.maxHeight
          ? prev
          : next
      );
    };

    recalc();
    if (typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(recalc);
    ro.observe(cardEl);
    return () => ro.disconnect();
  }, [activePreview, fullLoaded]);

  useEffect(() => {
    const ownerId = ownerIdRef.current;
    if (!src && (sharedHover.pendingOwner === ownerId || sharedHover.active?.ownerId === ownerId)) {
      hideAllThumbnailHoverZoom();
    }
  }, [src]);

  const handlePointerEnter = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!src || (e.pointerType && e.pointerType !== "mouse") || !canDesktopHover()) return;
    const el = e.currentTarget;
    const ownerId = ownerIdRef.current;

    if (sharedHover.closeTimer) {
      clearTimeout(sharedHover.closeTimer);
      sharedHover.closeTimer = null;
    }
    if (sharedHover.active?.ownerId === ownerId) return;
    if (sharedHover.pendingOwner === ownerId && sharedHover.openTimer) return;
    if (sharedHover.openTimer) {
      clearTimeout(sharedHover.openTimer);
      sharedHover.openTimer = null;
    }

    sharedHover.pendingOwner = ownerId;
    const delay = sharedHover.active !== null ? HOVER_SWITCH_DELAY_MS : HOVER_OPEN_DELAY_MS;
    sharedHover.openTimer = setTimeout(() => {
      sharedHover.openTimer = null;
      if (sharedHover.pendingOwner !== ownerId || !el.isConnected || !el.matches(":hover") || !canDesktopHover()) {
        return;
      }
      const anchorRect = readAnchorRect(el);
      const geometry = computeClampedHoverRect(anchorRect, window.innerWidth, window.innerHeight);
      sharedHover.pendingOwner = null;
      sharedHover.active = {
        ownerId,
        anchorRect,
        geometry,
        src,
        thumbSrc,
        alt,
        caption,
        meta,
      };
      notifyHoverListeners();
    }, delay);
  };

  const handlePointerLeave = (e: React.PointerEvent<HTMLDivElement>) => {
    if (e.pointerType && e.pointerType !== "mouse") return;
    const ownerId = ownerIdRef.current;
    if (sharedHover.pendingOwner === ownerId) {
      if (sharedHover.openTimer) {
        clearTimeout(sharedHover.openTimer);
        sharedHover.openTimer = null;
      }
      sharedHover.pendingOwner = null;
    }
    if (sharedHover.active?.ownerId !== ownerId) return;
    if (sharedHover.closeTimer) clearTimeout(sharedHover.closeTimer);
    sharedHover.closeTimer = setTimeout(() => {
      sharedHover.closeTimer = null;
      if (sharedHover.active?.ownerId === ownerId) {
        sharedHover.active = null;
        notifyHoverListeners();
      }
    }, HOVER_CLOSE_DELAY_MS);
  };

  const geom = clampedPos ?? activePreview?.geometry ?? null;
  const showLaserScan = Boolean(activePreview && previewFullUrl && !fullLoaded && !fullError);

  return (
    <div
      ref={hostRef}
      className="relative inline-flex shrink-0"
      onPointerEnter={handlePointerEnter}
      onPointerLeave={handlePointerLeave}
      onClickCapture={() => hideAllThumbnailHoverZoom()}
    >
      {children}
      {activePreview &&
        previewFullUrl &&
        geom &&
        createPortal(
          <div
            ref={cardRef}
            role="tooltip"
            style={{
              left: geom.left,
              top: geom.top,
              maxWidth: geom.maxWidth,
              maxHeight: geom.maxHeight,
              width: geom.maxWidth,
            }}
            className="studio-hovercard-enter pointer-events-none fixed z-[90] flex flex-col overflow-hidden rounded-2xl border border-[var(--border-strong)] bg-[var(--bg-panel)]/98 shadow-2xl backdrop-blur-md"
          >
            <div className="relative flex min-h-[180px] flex-1 items-center justify-center overflow-hidden bg-[var(--bg-stage)] p-2">
              {/* Instant cached thumbnail base layer while full-res original downloads */}
              {previewThumbUrl && !fullLoaded && (
                <img
                  src={previewThumbUrl}
                  alt=""
                  aria-hidden="true"
                  style={{ maxHeight: geom.imageMaxHeight }}
                  className="max-w-full rounded-lg object-contain blur-[1px]"
                />
              )}
              <img
                ref={fullImgRef}
                src={previewFullUrl}
                alt={activePreview.alt}
                decoding="async"
                onLoad={() => setFullLoaded(true)}
                onError={() => setFullError(true)}
                style={{ maxHeight: geom.imageMaxHeight }}
                className={`max-w-full rounded-lg object-contain transition-opacity duration-200 ${
                  fullLoaded ? "relative opacity-100" : "absolute inset-2 m-auto opacity-0"
                }`}
              />
              {/* Optical vertical laser scan sweep while full-resolution original is still downloading */}
              {showLaserScan && (
                <div className="studio-laser-scan-track" aria-hidden="true">
                  <div className="studio-laser-scan-beam" />
                  <span className="absolute right-3 top-3 inline-flex items-center gap-1.5 rounded-full border border-[var(--accent-border)] bg-[var(--bg-panel)]/85 px-2.5 py-0.5 text-[11px] font-medium text-[var(--accent)] shadow-sm backdrop-blur-sm">
                    <span className="h-1.5 w-1.5 rounded-full bg-[var(--accent)]" />
                    加载高清原图…
                  </span>
                </div>
              )}
            </div>
            {(activePreview.caption || activePreview.meta) && (
              <div className="flex shrink-0 items-center justify-between gap-2 border-t border-[var(--border-hairline)] bg-[var(--bg-panel)] px-3 py-2 text-xs">
                <span className="truncate text-[var(--ink-primary)]">{activePreview.caption || activePreview.alt}</span>
                {activePreview.meta && (
                  <span className="font-mono-num shrink-0 text-[11px] text-[var(--ink-secondary)]">
                    {activePreview.meta}
                  </span>
                )}
              </div>
            )}
          </div>,
          document.body
        )}
    </div>
  );
}
