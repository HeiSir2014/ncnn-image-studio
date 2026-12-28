import { useEffect, useRef, useState, type ReactNode } from "react";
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

interface ActiveHoverPreview {
  ownerId: symbol;
  left: number;
  top: number;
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
  window.addEventListener("keydown", (e) => {
    if (e.key === "Escape") hideAllThumbnailHoverZoom();
  });
}

function canDesktopHover(): boolean {
  if (typeof window === "undefined") return false;
  if (document.querySelector("dialog[open]")) return false;
  return window.matchMedia("(hover: hover) and (pointer: fine)").matches;
}

function computePreviewPosition(el: HTMLElement): { left: number; top: number } {
  const rect = el.getBoundingClientRect();
  const vw = window.innerWidth;
  const vh = window.innerHeight;
  const estW = Math.min(480, Math.round(vw * 0.46));
  const estH = Math.min(540, Math.round(vh * 0.72));

  const spaceRight = vw - rect.right - 20;
  const spaceLeft = rect.left - 20;
  const placeRight = spaceRight >= estW || spaceRight >= spaceLeft;
  const left = placeRight
    ? Math.min(rect.right + 14, Math.max(16, vw - estW - 16))
    : Math.max(16, rect.left - estW - 14);
  const centerY = rect.top + rect.height / 2;
  const top = Math.max(16, Math.min(vh - estH - 16, Math.round(centerY - estH / 2)));
  return { left, top };
}

/**
 * Hover-intent desktop image preview portal (matches Legacy Studio hover ergonomics):
 * - Waits 320ms before opening so casual mouse sweeps never flash popups or trigger
 *   unnecessary full-resolution image fetches on low-CPU/low-RAM servers.
 * - Switches smoothly in 60ms when moving across adjacent thumbnails while open.
 * - Progressively displays the cached thumbnail immediately while the full-res image
 *   decodes on top, eliminating black flashes.
 * - Strictly disabled on touch devices and dismissed immediately on click/scroll/wheel/Escape.
 */
export function ThumbnailHoverZoom({ src, thumbSrc = null, alt, caption, meta, children }: ThumbnailHoverZoomProps) {
  const ownerIdRef = useRef<symbol>(Symbol("thumb-hover"));
  const hostRef = useRef<HTMLDivElement | null>(null);
  const fullImgRef = useRef<HTMLImageElement | null>(null);
  const [activePreview, setActivePreview] = useState<ActiveHoverPreview | null>(null);
  const [fullLoaded, setFullLoaded] = useState(false);

  useEffect(() => {
    ensureGlobalDismissListeners();
    const ownerId = ownerIdRef.current;
    const listener = (next: ActiveHoverPreview | null) => {
      setActivePreview(next && next.ownerId === ownerId ? next : null);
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
  // overwriting onLoad back to false (which previously trapped cached images behind the blurred thumb).
  useEffect(() => {
    const el = fullImgRef.current;
    if (el && previewFullUrl && el.complete && el.naturalWidth > 0) {
      setFullLoaded(true);
    } else {
      setFullLoaded(false);
    }
  }, [previewFullUrl]);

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
      const { left, top } = computePreviewPosition(el);
      sharedHover.pendingOwner = null;
      sharedHover.active = {
        ownerId,
        left,
        top,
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
        createPortal(
          <div
            role="tooltip"
            style={{ left: activePreview.left, top: activePreview.top }}
            className="studio-hovercard-enter pointer-events-none fixed z-[90] flex max-h-[74dvh] w-[min(480px,46dvw)] flex-col overflow-hidden rounded-2xl border border-[var(--border-strong)] bg-[var(--bg-panel)]/98 shadow-2xl backdrop-blur-md"
          >
            <div className="relative flex min-h-[180px] flex-1 items-center justify-center bg-[var(--bg-stage)] p-2">
              {/* Instant cached thumbnail base layer while full-res original decodes */}
              {previewThumbUrl && !fullLoaded && (
                <img
                  src={previewThumbUrl}
                  alt=""
                  aria-hidden="true"
                  className="max-h-[62dvh] max-w-full rounded-lg object-contain blur-[1px]"
                />
              )}
              <img
                ref={fullImgRef}
                src={previewFullUrl}
                alt={activePreview.alt}
                decoding="async"
                onLoad={() => setFullLoaded(true)}
                className={`max-h-[62dvh] max-w-full rounded-lg object-contain transition-opacity duration-150 ${
                  fullLoaded ? "relative opacity-100" : "absolute inset-2 m-auto opacity-0"
                }`}
              />
            </div>
            {(activePreview.caption || activePreview.meta) && (
              <div className="flex items-center justify-between gap-2 border-t border-[var(--border-hairline)] bg-[var(--bg-panel)] px-3 py-2 text-xs">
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
