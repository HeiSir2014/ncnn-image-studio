import { useEffect, useRef, useState, type ReactNode } from "react";
import { ImageOff } from "lucide-react";

interface SmartImageProps {
  /** Primary image URL (usually a lightweight `/files/thumb/...` URL for cards). */
  src: string | null;
  /** Optional fallback URL (e.g. full original `/files/...` image) tried automatically if `src` fails. */
  fallbackSrc?: string | null;
  alt: string;
  className?: string;
  loading?: "lazy" | "eager";
  fetchPriority?: "high" | "low";
  /** Number of bounded retries on transient load failures (e.g. newly flushed file). Default 2. */
  maxRetries?: number;
  /** Custom fallback icon rendered when no image is available or all retries fail. */
  fallbackIcon?: ReactNode;
  draggable?: boolean;
  title?: string;
  onClick?: React.MouseEventHandler<HTMLImageElement>;
}

const RETRY_DELAYS_MS = [650, 1800];

function appendRetryParam(url: string, attempt: number): string {
  if (attempt <= 0 || url.startsWith("data:") || url.startsWith("blob:")) return url;
  const sep = url.includes("?") ? "&" : "?";
  return `${url}${sep}_r=${attempt}`;
}

/**
 * Resilient thumbnail/media image component that prevents permanent "black box" thumbnails:
 * - Never mutates `img.style.display = "none"` on DOM nodes; resets state cleanly whenever `src` changes
 *   (e.g. when a queue job finishes and transitions from running/empty to its generated output URL).
 * - Automatically retries transient load hiccups with bounded backoff, then falls back from thumbnail
 *   to `fallbackSrc` when provided.
 * - Uses `decoding="async"` and subtle surface skeleton while loading instead of a harsh black void.
 * - Honors modern-web-guidance `optimize-image-priority` (never combines `fetchPriority="high"` with
 *   `loading="lazy"`, and omits `fetchPriority` for normal below-the-fold lazy images).
 */
export function SmartImage({
  src,
  fallbackSrc = null,
  alt,
  className = "h-full w-full object-cover",
  loading = "lazy",
  fetchPriority,
  maxRetries = 2,
  fallbackIcon,
  draggable,
  title,
  onClick,
}: SmartImageProps) {
  const imgRef = useRef<HTMLImageElement | null>(null);
  const retryTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  const [attempt, setAttempt] = useState(0);
  const [useFallback, setUseFallback] = useState(false);
  const [loaded, setLoaded] = useState(false);
  const [failed, setFailed] = useState(false);

  // Cleanly reset all loading/error state whenever the source URL changes
  useEffect(() => {
    if (retryTimerRef.current) {
      clearTimeout(retryTimerRef.current);
      retryTimerRef.current = null;
    }
    setAttempt(0);
    setUseFallback(false);
    setLoaded(false);
    setFailed(false);
  }, [src, fallbackSrc]);

  useEffect(() => {
    return () => {
      if (retryTimerRef.current) clearTimeout(retryTimerRef.current);
    };
  }, []);

  const baseUrl = useFallback ? fallbackSrc : src;
  const effectiveUrl = baseUrl ? appendRetryParam(baseUrl, attempt) : null;

  // Immediately reveal cached images whose load event fired before React attached handlers
  useEffect(() => {
    const el = imgRef.current;
    if (el && effectiveUrl && el.complete && el.naturalWidth > 0) {
      setLoaded(true);
      setFailed(false);
    }
  }, [effectiveUrl]);

  const handleError = () => {
    if (!effectiveUrl) return;
    if (retryTimerRef.current) {
      clearTimeout(retryTimerRef.current);
      retryTimerRef.current = null;
    }

    // 1. If primary thumb failed and a distinct fallback image URL exists, switch immediately
    if (!useFallback && fallbackSrc && fallbackSrc !== src) {
      setUseFallback(true);
      setAttempt(0);
      return;
    }

    // 2. Otherwise retry with short bounded backoff for transient disk-flush / network blips
    if (attempt < maxRetries) {
      const delay = RETRY_DELAYS_MS[attempt] ?? 2000;
      retryTimerRef.current = setTimeout(() => {
        retryTimerRef.current = null;
        setAttempt((n) => n + 1);
      }, delay);
      return;
    }

    setFailed(true);
  };

  if (!effectiveUrl || failed) {
    return (
      <div className="flex h-full w-full items-center justify-center bg-[var(--bg-surface)] text-[var(--ink-muted)]">
        {fallbackIcon ?? <ImageOff className="h-5 w-5 opacity-40" />}
      </div>
    );
  }

  const safeLoading = fetchPriority === "high" ? "eager" : loading;

  return (
    <div className="relative h-full w-full overflow-hidden bg-[var(--bg-surface)]">
      {!loaded && (
        <div
          aria-hidden="true"
          className="absolute inset-0 animate-pulse bg-[var(--bg-hover)]/65"
        />
      )}
      <img
        ref={imgRef}
        src={effectiveUrl}
        alt={alt}
        loading={safeLoading}
        decoding="async"
        fetchPriority={fetchPriority}
        draggable={draggable}
        title={title}
        onClick={onClick}
        onLoad={() => {
          setLoaded(true);
          setFailed(false);
        }}
        onError={handleError}
        className={`${className} transition-opacity duration-200 ${loaded ? "opacity-100" : "opacity-0"}`}
      />
    </div>
  );
}
