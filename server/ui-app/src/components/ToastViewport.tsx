import { useEffect, useRef } from "react";
import { AlertTriangle, CheckCircle2, Info, X, XCircle } from "lucide-react";
import {
  pauseToastTimer,
  resumeToastTimer,
  useToastStore,
  type ToastKind,
} from "../stores/toastStore";

const KIND_STYLES: Record<ToastKind, { border: string; icon: React.ReactNode }> = {
  ok: {
    border: "border-[var(--ok)]/45",
    icon: <CheckCircle2 className="h-4 w-4 shrink-0 text-[var(--ok)]" />,
  },
  info: {
    border: "border-[var(--accent-border)]",
    icon: <Info className="h-4 w-4 shrink-0 text-[var(--accent)]" />,
  },
  warn: {
    border: "border-[var(--warn)]/45",
    icon: <AlertTriangle className="h-4 w-4 shrink-0 text-[var(--warn)]" />,
  },
  error: {
    border: "border-[var(--danger)]/50",
    icon: <XCircle className="h-4 w-4 shrink-0 text-[var(--danger)]" />,
  },
};

export function ToastViewport() {
  const items = useToastStore((s) => s.items);
  const lastAnnouncement = useToastStore((s) => s.lastAnnouncement);
  const dismiss = useToastStore((s) => s.dismiss);
  const popoverRef = useRef<HTMLDivElement>(null);

  const supportsPopover =
    typeof HTMLElement !== "undefined" && Object.hasOwn(HTMLElement.prototype, "popover");

  // Promote manual popover to Top Layer whenever notifications are active so it renders cleanly above modals/drawers
  useEffect(() => {
    const el = popoverRef.current;
    if (!el || !supportsPopover) return;
    try {
      if (items.length > 0) {
        if (el.matches(":popover-open")) {
          el.hidePopover();
        }
        el.showPopover();
      } else if (el.matches(":popover-open")) {
        el.hidePopover();
      }
    } catch {
      // ignore popover state transitions if element is detaching
    }
  }, [items, supportsPopover]);

  return (
    <>
      {/* Persistent polite live region fallback for screen readers lacking ariaNotify() */}
      <div className="sr-only" aria-live="polite" aria-atomic="true">
        {lastAnnouncement}
      </div>

      <div
        ref={popoverRef}
        role="region"
        aria-label="系统通知"
        {...(supportsPopover ? { popover: "manual" as const } : {})}
        className={
          supportsPopover
            ? "studio-toast-popover"
            : "pointer-events-none fixed left-1/2 top-16 z-90 flex w-[min(92vw,26rem)] -translate-x-1/2 flex-col items-center gap-2"
        }
      >
        {items.map((item) => {
          const style = KIND_STYLES[item.kind];
          return (
            <div
              key={item.id}
              onMouseEnter={() => pauseToastTimer(item.id)}
              onMouseLeave={() => resumeToastTimer(item.id)}
              onFocus={() => pauseToastTimer(item.id)}
              onBlur={() => resumeToastTimer(item.id)}
              className={`pointer-events-auto flex w-full max-w-md items-center gap-2.5 rounded-xl border bg-[var(--bg-elevated)]/95 px-3.5 py-2.5 text-xs font-medium text-[var(--ink-primary)] shadow-2xl backdrop-blur-md ${style.border}`}
            >
              {style.icon}
              <span className="min-w-0 flex-1 break-words leading-snug">{item.message}</span>
              <button
                type="button"
                onClick={() => dismiss(item.id)}
                aria-label="关闭通知"
                className="inline-flex h-6 w-6 shrink-0 items-center justify-center rounded-md text-[var(--ink-muted)] hover:bg-[var(--bg-hover)] hover:text-[var(--ink-primary)]"
              >
                <X className="h-3.5 w-3.5" />
              </button>
            </div>
          );
        })}
      </div>
    </>
  );
}
