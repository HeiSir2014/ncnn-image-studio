import { useEffect, useState, type ReactNode } from "react";
import { createPortal } from "react-dom";
import { resolveMediaUrl } from "../api/client";

interface ThumbnailHoverZoomProps {
  src: string | null;
  alt: string;
  caption?: string;
  meta?: string;
  children: ReactNode;
}

interface AnchorPos {
  left: number;
  top: number;
  place: "right" | "left";
}

/**
 * Desktop hover-to-zoom original image preview portal.
 * Automatically flips left/right and clamps vertically within the viewport;
 * disabled on touch-only (hover: none) devices so taps stay clean.
 */
export function ThumbnailHoverZoom({ src, alt, caption, meta, children }: ThumbnailHoverZoomProps) {
  const [anchor, setAnchor] = useState<AnchorPos | null>(null);

  useEffect(() => {
    if (!src) setAnchor(null);
  }, [src]);

  // Dismiss on scroll so stale floating previews never linger
  useEffect(() => {
    if (!anchor) return;
    const hide = () => setAnchor(null);
    window.addEventListener("scroll", hide, true);
    return () => window.removeEventListener("scroll", hide, true);
  }, [anchor]);

  const handleEnter = (el: HTMLElement) => {
    if (!src) return;
    if (typeof window === "undefined" || !window.matchMedia("(hover: hover)").matches) return;
    const rect = el.getBoundingClientRect();
    const vw = window.innerWidth;
    const vh = window.innerHeight;
    const estW = Math.min(540, Math.round(vw * 0.52));
    const estH = Math.min(620, Math.round(vh * 0.76));

    const spaceRight = vw - rect.right - 20;
    const spaceLeft = rect.left - 20;
    const place: "right" | "left" = spaceRight >= estW || spaceRight >= spaceLeft ? "right" : "left";
    const left =
      place === "right"
        ? Math.min(rect.right + 14, Math.max(16, vw - estW - 16))
        : Math.max(16, rect.left - estW - 14);
    const centerY = rect.top + rect.height / 2;
    const top = Math.max(16, Math.min(vh - estH - 16, Math.round(centerY - estH / 2)));
    setAnchor({ left, top, place });
  };

  return (
    <div
      className="relative inline-flex shrink-0"
      onMouseEnter={(e) => handleEnter(e.currentTarget)}
      onMouseLeave={() => setAnchor(null)}
    >
      {children}
      {anchor &&
        src &&
        createPortal(
          <div
            role="tooltip"
            style={{ left: anchor.left, top: anchor.top }}
            className="pointer-events-none fixed z-[90] flex max-h-[78dvh] w-[min(540px,52dvw)] flex-col overflow-hidden rounded-2xl border border-[var(--border-strong)] bg-[var(--bg-panel)]/98 shadow-2xl backdrop-blur-md"
          >
            <div className="flex min-h-0 flex-1 items-center justify-center bg-[var(--bg-stage)] p-2">
              <img
                src={resolveMediaUrl(src)}
                alt={alt}
                className="max-h-[68dvh] max-w-full rounded-lg object-contain"
              />
            </div>
            {(caption || meta) && (
              <div className="flex items-center justify-between gap-2 border-t border-[var(--border-hairline)] bg-[var(--bg-panel)] px-3 py-2 text-xs">
                <span className="truncate text-[var(--ink-primary)]">{caption || alt}</span>
                {meta && (
                  <span className="font-mono-num shrink-0 text-[11px] text-[var(--ink-secondary)]">
                    {meta}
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
