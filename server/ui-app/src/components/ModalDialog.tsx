import { useEffect, useId, useRef, type ReactNode } from "react";
import { X } from "lucide-react";

interface ModalDialogProps {
  open: boolean;
  onClose: () => void;
  title: string;
  subtitle?: string;
  widthClass?: string;
  headerExtra?: ReactNode;
  children: ReactNode;
}

/**
 * Native <dialog> modal wrapper following modern-web-guidance `dialog`:
 * - Uses top-layer showModal() without redundant role="dialog"/aria-modal/focus-trap/Esc hacks.
 * - Uses closedby="any" with pointerdown/pointerup backdrop fallback for browsers lacking closedBy.
 */
export function ModalDialog({
  open,
  onClose,
  title,
  subtitle,
  widthClass = "w-[min(92vw,760px)]",
  headerExtra,
  children,
}: ModalDialogProps) {
  const ref = useRef<HTMLDialogElement>(null);
  const titleId = useId();
  const pointerDownOnBackdrop = useRef(false);

  const supportsClosedBy =
    typeof HTMLDialogElement !== "undefined" && "closedBy" in HTMLDialogElement.prototype;

  useEffect(() => {
    const dialog = ref.current;
    if (!dialog) return;
    if (supportsClosedBy) {
      dialog.setAttribute("closedby", "any");
    }
    if (open && !dialog.open) {
      dialog.showModal();
    } else if (!open && dialog.open) {
      dialog.close();
    }
  }, [open, supportsClosedBy]);

  useEffect(() => {
    const dialog = ref.current;
    if (!dialog) return;
    const handleClose = () => {
      onClose();
    };
    dialog.addEventListener("close", handleClose);
    return () => dialog.removeEventListener("close", handleClose);
  }, [onClose]);

  const isBackdropClick = (dialog: HTMLDialogElement, clientX: number, clientY: number): boolean => {
    const rect = dialog.getBoundingClientRect();
    return clientX < rect.left || clientX > rect.right || clientY < rect.top || clientY > rect.bottom;
  };

  return (
    <dialog
      ref={ref}
      aria-labelledby={titleId}
      className={widthClass}
      onPointerDown={(e) => {
        if (supportsClosedBy || !ref.current) return;
        pointerDownOnBackdrop.current = e.target === ref.current && isBackdropClick(ref.current, e.clientX, e.clientY);
      }}
      onPointerUp={(e) => {
        if (supportsClosedBy || !ref.current) return;
        const upOnBackdrop = e.target === ref.current && isBackdropClick(ref.current, e.clientX, e.clientY);
        if (pointerDownOnBackdrop.current && upOnBackdrop) {
          ref.current.close();
        }
        pointerDownOnBackdrop.current = false;
      }}
    >
      <div className="flex shrink-0 flex-col gap-2 border-b border-[var(--border-hairline)] bg-[var(--bg-panel)] px-3.5 py-2.5 sm:flex-row sm:items-center sm:justify-between sm:gap-3 sm:px-4 sm:py-3">
        <div className="flex min-w-0 items-center justify-between gap-2.5 sm:flex-1">
          <div className="min-w-0 flex-1">
            <h2 id={titleId} className="truncate text-sm font-semibold text-[var(--ink-primary)]">{title}</h2>
            {subtitle && <p className="truncate text-xs text-[var(--ink-secondary)]">{subtitle}</p>}
          </div>
          <button
            type="button"
            onClick={() => ref.current?.close()}
            aria-label="关闭弹窗"
            className="inline-flex h-9 w-9 shrink-0 items-center justify-center rounded-lg border border-[var(--border-hairline)] text-[var(--ink-secondary)] transition-colors hover:bg-[var(--bg-hover)] hover:text-[var(--ink-primary)] sm:hidden"
          >
            <X className="h-4 w-4" />
          </button>
        </div>
        <div
          className={`flex shrink-0 items-center gap-2 ${
            headerExtra
              ? "no-scrollbar max-w-full overflow-x-auto pb-0.5 sm:overflow-visible sm:pb-0"
              : "hidden sm:flex"
          }`}
        >
          {headerExtra}
          <button
            type="button"
            onClick={() => ref.current?.close()}
            aria-label="关闭弹窗"
            className="hidden h-8 w-8 shrink-0 items-center justify-center rounded-lg border border-[var(--border-hairline)] text-[var(--ink-secondary)] transition-colors hover:bg-[var(--bg-hover)] hover:text-[var(--ink-primary)] sm:inline-flex"
          >
            <X className="h-4 w-4" />
          </button>
        </div>
      </div>
      <div className="safe-bottom min-h-0 flex-1 overflow-y-auto overscroll-contain bg-[var(--bg-canvas)]">{children}</div>
    </dialog>
  );
}
