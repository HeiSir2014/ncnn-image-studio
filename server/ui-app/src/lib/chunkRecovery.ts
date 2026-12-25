import { lazy, type LazyExoticComponent } from "react";

const RELOAD_GUARD_KEY = "ncnn-studio-chunk-reload-ts";
const RELOAD_COOLDOWN_MS = 15_000;

const CHUNK_ERROR_PATTERNS = [
  /Failed to fetch dynamically imported module/i,
  /Importing a module script failed/i,
  /error loading dynamically imported module/i,
  /Loading chunk [\w-]+ failed/i,
  /Unable to preload CSS/i,
];

/**
 * Returns true when an error is caused by a stale Vite lazy chunk hash after a new deployment.
 */
export function isChunkLoadError(err: unknown): boolean {
  const msg = err instanceof Error ? err.message : String(err ?? "");
  return CHUNK_ERROR_PATTERNS.some((re) => re.test(msg));
}

/**
 * Performs a one-shot page reload to pick up newly deployed chunk hashes.
 * Guarded by a 15-second sessionStorage cooldown so offline states never loop.
 */
export function tryRecoverFromChunkError(
  storage: Pick<Storage, "getItem" | "setItem"> | null = typeof sessionStorage !== "undefined" ? sessionStorage : null,
  reloadFn: () => void = () => window.location.reload(),
  now = Date.now()
): boolean {
  try {
    const lastTs = Number(storage?.getItem(RELOAD_GUARD_KEY) ?? 0);
    if (Number.isFinite(lastTs) && lastTs > 0 && now - lastTs < RELOAD_COOLDOWN_MS) {
      return false;
    }
    storage?.setItem(RELOAD_GUARD_KEY, String(now));
  } catch {
    // sessionStorage may be blocked in restricted private browsing modes; still reload once
  }
  reloadFn();
  return true;
}

/**
 * Drop-in replacement for React.lazy that auto-recovers once when a route's hashed chunk
 * disappears after a rolling gateway deployment.
 */
export function lazyWithRetry<T extends Parameters<typeof lazy>[0]>(
  factory: T
): LazyExoticComponent<Awaited<ReturnType<T>>["default"]> {
  type Comp = Awaited<ReturnType<T>>["default"];
  return lazy<Comp>(async (): Promise<{ default: Comp }> => {
    try {
      const mod = await factory();
      return { default: mod.default };
    } catch (err) {
      if (isChunkLoadError(err) && tryRecoverFromChunkError()) {
        // Keep Suspense pending while the browser reloads into the fresh build
        return new Promise<{ default: Comp }>(() => {});
      }
      throw err;
    }
  });
}
