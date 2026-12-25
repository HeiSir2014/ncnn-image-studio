import { describe, expect, test } from "bun:test";
import { isChunkLoadError, tryRecoverFromChunkError } from "../ui-app/src/lib/chunkRecovery";

describe("stale Vite chunk deployment recovery", () => {
  test("detects dynamic module import failures across Chrome, Safari, Firefox, and Vite CSS preload", () => {
    expect(isChunkLoadError(new Error("Failed to fetch dynamically imported module: https://example.com/ui-v2/NodesPage-BZ5antFi.js"))).toBe(true);
    expect(isChunkLoadError(new Error("Importing a module script failed."))).toBe(true);
    expect(isChunkLoadError(new Error("error loading dynamically imported module: /ui-v2/GalleryPage.js"))).toBe(true);
    expect(isChunkLoadError(new Error("Unable to preload CSS for /ui-v2/index.css"))).toBe(true);
    expect(isChunkLoadError(new Error("Cannot read properties of undefined (reading 'foo')"))).toBe(false);
  });

  test("reloads once and enforces 15s cooldown to prevent infinite reload loops", () => {
    const store = new Map<string, string>();
    const fakeStorage = {
      getItem: (k: string) => store.get(k) ?? null,
      setItem: (k: string, v: string) => {
        store.set(k, v);
      },
    };
    let reloads = 0;
    const reload = () => {
      reloads += 1;
    };

    expect(tryRecoverFromChunkError(fakeStorage, reload, 100_000)).toBe(true);
    expect(reloads).toBe(1);

    // Within 15s cooldown -> must NOT reload again
    expect(tryRecoverFromChunkError(fakeStorage, reload, 105_000)).toBe(false);
    expect(reloads).toBe(1);

    // After 15s cooldown -> allowed again
    expect(tryRecoverFromChunkError(fakeStorage, reload, 120_000)).toBe(true);
    expect(reloads).toBe(2);
  });
});
