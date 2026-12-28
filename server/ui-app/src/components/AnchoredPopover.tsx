import { useEffect, useId, useRef, useState, type ReactNode } from "react";

interface AnchoredPopoverProps {
  /** Preferred block placement relative to trigger: "bottom" (navbar) or "top" (composer dock) */
  placement?: "bottom" | "top";
  /** Alignment along inline axis: "start" (span-inline-end) or "end" (span-inline-start) */
  align?: "start" | "end";
  /** Additional classes on the popover surface */
  panelClassName?: string;
  /** Accessible label for the popover region */
  ariaLabel?: string;
  /** Trigger button renderer: receives native popoverTarget id and live open state */
  renderTrigger: (props: {
    id: string;
    open: boolean;
    triggerRef: React.RefObject<HTMLButtonElement | null>;
  }) => ReactNode;
  /** Panel contents: receives a close() helper that invokes native hidePopover() */
  children: (controls: { close: () => void }) => ReactNode;
}

/**
 * Viewport-aware top-layer popover following modern-web-guidance `viewport-aware-dropdowns`:
 * - Uses native `popover="auto"` + `popoverTarget` so ancestors with `overflow-x-auto` or
 *   `overflow-hidden` never clip dropdowns or composer spec panels.
 * - Uses CSS Anchor Positioning (`position-area` + `position-try-fallbacks`) gated inside
 *   `@supports (position-area: block-end)` in tokens.css, with a JS `getBoundingClientRect()`
 *   viewport-clamped fallback for browsers lacking `position-area`.
 * - Intentionally omits `role="menu"` and `aria-haspopup` because panels hold mixed button groups
 *   and interactive form controls rather than an arrow-key ARIA menu.
 */
export function AnchoredPopover({
  placement = "bottom",
  align = "start",
  panelClassName = "",
  ariaLabel,
  renderTrigger,
  children,
}: AnchoredPopoverProps) {
  const reactId = useId();
  const popoverId = `studio-pop-${reactId.replace(/[^a-zA-Z0-9_-]/g, "")}`;
  const triggerRef = useRef<HTMLButtonElement | null>(null);
  const panelRef = useRef<HTMLDivElement | null>(null);
  const [open, setOpen] = useState(false);

  const close = () => {
    const el = panelRef.current;
    if (el && el.matches(":popover-open")) {
      el.hidePopover();
    }
  };

  useEffect(() => {
    const panel = panelRef.current;
    if (!panel) return;

    const positionFallback = () => {
      const trigger = triggerRef.current;
      if (!trigger || !panel) return;
      const supportsPositionArea =
        typeof CSS !== "undefined" &&
        typeof CSS.supports === "function" &&
        CSS.supports("position-area", "block-end");
      if (supportsPositionArea) {
        panel.style.top = "";
        panel.style.left = "";
        return;
      }

      const margin = 8;
      const gap = 6;
      const tr = trigger.getBoundingClientRect();
      const pr = panel.getBoundingClientRect();
      const vw = window.innerWidth;
      const vh = window.innerHeight;

      let top: number;
      if (placement === "top") {
        const above = tr.top - pr.height - gap;
        top = above >= margin ? above : Math.min(vh - pr.height - margin, tr.bottom + gap);
      } else {
        const below = tr.bottom + gap;
        top = below + pr.height <= vh - margin ? below : Math.max(margin, tr.top - pr.height - gap);
      }
      top = Math.max(margin, Math.min(top, vh - pr.height - margin));

      let left = align === "end" ? tr.right - pr.width : tr.left;
      left = Math.max(margin, Math.min(left, vw - pr.width - margin));

      panel.style.top = `${Math.round(top)}px`;
      panel.style.left = `${Math.round(left)}px`;
    };

    const handleToggle = (ev: Event) => {
      const nextOpen = "newState" in ev && (ev as ToggleEvent).newState === "open";
      setOpen(nextOpen);
      if (nextOpen) {
        positionFallback();
      }
    };

    const handleViewportChange = () => {
      if (panel.matches(":popover-open")) {
        positionFallback();
      }
    };

    panel.addEventListener("toggle", handleToggle);
    window.addEventListener("resize", handleViewportChange, { passive: true });
    window.addEventListener("scroll", handleViewportChange, { passive: true, capture: true });
    return () => {
      panel.removeEventListener("toggle", handleToggle);
      window.removeEventListener("resize", handleViewportChange);
      window.removeEventListener("scroll", handleViewportChange, true);
    };
  }, [placement, align]);

  const placementClass =
    placement === "top"
      ? align === "end"
        ? "studio-pop-top-end"
        : "studio-pop-top-start"
      : align === "end"
        ? "studio-pop-bottom-end"
        : "studio-pop-bottom-start";

  return (
    <>
      {renderTrigger({ id: popoverId, open, triggerRef })}
      <div
        ref={panelRef}
        id={popoverId}
        popover="auto"
        aria-label={ariaLabel}
        className={`studio-anchored-popover ${placementClass} ${panelClassName}`}
      >
        {children({ close })}
      </div>
    </>
  );
}
