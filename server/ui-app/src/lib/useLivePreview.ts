import { useEffect, useRef, useState } from "react";
import { resolveMediaUrl } from "../api/client";

const BACKOFF_204_DELAYS_MS = [1400, 2200, 3500, 5000, 7000] as const;
const MAX_CONSECUTIVE_204 = 6;

interface UseLivePreviewOptions {
  /** Base interval between polls when live preview frames are actively arriving. */
  intervalMs?: number;
  /** Optional callback fired with each distinct new preview frame blob URL (caller owns lifecycle if retained). */
  onFrame?: (blobUrl: string) => void;
  /** When true, caller manages blob URL revocation (e.g. HeroStage exposure filmstrip). */
  retainBlobs?: boolean;
}

/**
 * Visibility-aware, chained-timeout /api/live-preview poller with adaptive 204 backoff.
 * - Sends zero requests when disabled (e.g. gateway cluster mode, trial/non-admin, or non-image jobs).
 * - Never overlaps in-flight fetches and pauses completely while the browser tab is hidden.
 * - Stops polling after repeated 204 No Content responses so unsupported backends never get spammed.
 */
export function useLivePreview(enabled: boolean, options: UseLivePreviewOptions = {}): string | null {
  const { intervalMs = 1200, retainBlobs = false } = options;
  const onFrameRef = useRef(options.onFrame);
  onFrameRef.current = options.onFrame;
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);

  useEffect(() => {
    if (!enabled) {
      setPreviewUrl((prev) => {
        if (prev && !retainBlobs) URL.revokeObjectURL(prev);
        return null;
      });
      return;
    }

    let alive = true;
    let timer: ReturnType<typeof setTimeout> | null = null;
    let inflight: AbortController | null = null;
    let lastSize = -1;
    let consecutive204 = 0;
    let activeBlobUrl: string | null = null;

    const clearPending = () => {
      if (timer) {
        clearTimeout(timer);
        timer = null;
      }
      if (inflight) {
        inflight.abort();
        inflight = null;
      }
    };

    const scheduleNext = (delayMs: number) => {
      if (!alive || document.visibilityState === "hidden") return;
      timer = setTimeout(() => {
        timer = null;
        void pollOnce();
      }, delayMs);
    };

    const pollOnce = async () => {
      if (!alive || document.visibilityState === "hidden") return;
      inflight = new AbortController();
      try {
        const res = await fetch(resolveMediaUrl(`/api/live-preview?t=${Date.now()}`), {
          credentials: "include",
          signal: inflight.signal,
        });
        inflight = null;
        if (!alive) return;

        if (res.status === 200) {
          consecutive204 = 0;
          const blob = await res.blob();
          if (alive && blob.size > 0 && blob.size !== lastSize) {
            lastSize = blob.size;
            const nextUrl = URL.createObjectURL(blob);
            const prevUrl = activeBlobUrl;
            activeBlobUrl = nextUrl;
            setPreviewUrl(nextUrl);
            onFrameRef.current?.(nextUrl);
            if (prevUrl && !retainBlobs) URL.revokeObjectURL(prevUrl);
          }
          scheduleNext(intervalMs);
          return;
        }

        if (res.status === 204 || res.status === 404 || res.status === 401 || res.status === 403) {
          consecutive204 += 1;
          if (consecutive204 >= MAX_CONSECUTIVE_204) {
            // Backend/worker does not emit live preview frames for this run — stop polling cleanly.
            return;
          }
          const nextDelay =
            BACKOFF_204_DELAYS_MS[Math.min(consecutive204 - 1, BACKOFF_204_DELAYS_MS.length - 1)]!;
          scheduleNext(nextDelay);
          return;
        }

        scheduleNext(Math.max(intervalMs * 2, 3000));
      } catch {
        inflight = null;
        if (!alive) return;
        // Transient abort or network hiccup — back off calmly rather than hammering
        scheduleNext(Math.max(intervalMs * 2, 3000));
      }
    };

    const onVisibilityChange = () => {
      if (!alive) return;
      if (document.visibilityState === "hidden") {
        clearPending();
      } else if (consecutive204 < MAX_CONSECUTIVE_204 && !timer && !inflight) {
        void pollOnce();
      }
    };

    document.addEventListener("visibilitychange", onVisibilityChange);
    if (document.visibilityState !== "hidden") {
      void pollOnce();
    }

    return () => {
      alive = false;
      document.removeEventListener("visibilitychange", onVisibilityChange);
      clearPending();
      if (activeBlobUrl && !retainBlobs) URL.revokeObjectURL(activeBlobUrl);
    };
  }, [enabled, intervalMs, retainBlobs]);

  return previewUrl;
}
