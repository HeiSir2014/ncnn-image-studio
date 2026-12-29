import { create } from "zustand";

export type ToastKind = "ok" | "info" | "warn" | "error";

export interface ToastItem {
  id: string;
  message: string;
  kind: ToastKind;
  createdAt: number;
  durationMs: number;
}

interface ToastStoreState {
  items: ToastItem[];
  lastAnnouncement: string;
  push: (message: string, kind?: ToastKind, durationMs?: number) => string;
  dismiss: (id: string) => void;
  clear: () => void;
}

const timers = new Map<string, ReturnType<typeof setTimeout>>();

function announceToAssistiveTech(message: string) {
  if (typeof document === "undefined") return;
  const doc = document as Document & { ariaNotify?: (text: string) => void };
  if (typeof doc.ariaNotify === "function") {
    try {
      doc.ariaNotify(message);
    } catch {
      // fallback live region in ToastViewport handles announcement
    }
  }
}

export const useToastStore = create<ToastStoreState>((set, get) => ({
  items: [],
  lastAnnouncement: "",

  push: (message, kind = "info", durationMs = 2600) => {
    const clean = message.trim();
    if (!clean) return "";
    // Deduplicate identical active toasts so rapid cascade errors do not stack duplicate banners
    const existing = get().items.find((t) => t.kind === kind && t.message === clean);
    if (existing) {
      const prevTimer = timers.get(existing.id);
      if (prevTimer) clearTimeout(prevTimer);
      const timer = setTimeout(() => {
        timers.delete(existing.id);
        get().dismiss(existing.id);
      }, durationMs);
      timers.set(existing.id, timer);
      return existing.id;
    }

    const id = crypto.randomUUID();
    const item: ToastItem = { id, message: clean, kind, createdAt: Date.now(), durationMs };

    set((s) => {
      const next = [...s.items, item].slice(-3);
      return { items: next, lastAnnouncement: clean };
    });

    announceToAssistiveTech(clean);

    const timer = setTimeout(() => {
      timers.delete(id);
      get().dismiss(id);
    }, durationMs);
    timers.set(id, timer);
    return id;
  },

  dismiss: (id) => {
    const existing = timers.get(id);
    if (existing) {
      clearTimeout(existing);
      timers.delete(id);
    }
    set((s) => ({ items: s.items.filter((t) => t.id !== id) }));
  },

  clear: () => {
    for (const timer of timers.values()) clearTimeout(timer);
    timers.clear();
    set({ items: [] });
  },
}));

export function showToast(message: string, kind: ToastKind = "info", durationMs?: number): string {
  return useToastStore.getState().push(message, kind, durationMs);
}

export function pauseToastTimer(id: string) {
  const existing = timers.get(id);
  if (existing) {
    clearTimeout(existing);
    timers.delete(id);
  }
}

export function resumeToastTimer(id: string, delayMs = 1800) {
  if (timers.has(id)) return;
  const timer = setTimeout(() => {
    timers.delete(id);
    useToastStore.getState().dismiss(id);
  }, delayMs);
  timers.set(id, timer);
}
