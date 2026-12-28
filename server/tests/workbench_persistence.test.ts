import { describe, expect, test } from "bun:test";
import { normalizeIdeogramOptions } from "../src/engines/ideogram_driver";
import { validateSteps } from "../src/utils";
import {
  isPersistableMediaUrl,
  sanitizePersistedRefImages,
  useWorkbenchStore,
} from "../ui-app/src/stores/workbenchStore";

describe("workbench draft persistence sanitizer", () => {
  test("preserves server /files/refs/* and https URLs across reload", () => {
    const refs = [
      { id: "1", url: "/files/refs/ref_1.jpg", name: "boy-1.jpg" },
      { id: "2", url: "/files/gen_abc.png", name: "gen.png" },
      { id: "3", url: "https://example.com/anchor.png", name: "anchor.png" },
    ];
    expect(sanitizePersistedRefImages(refs)).toEqual(refs);
  });

  test("drops ephemeral blob: URLs and oversized data: URLs to protect localStorage", () => {
    const hugeData = "data:image/png;base64," + "A".repeat(80_000);
    const refs = [
      { id: "ok", url: "/files/refs/ref_1.jpg", name: "ok.jpg" },
      { id: "blob", url: "blob:http://localhost/1234", name: "temp.jpg" },
      { id: "huge", url: hugeData, name: "huge.png" },
    ];
    expect(sanitizePersistedRefImages(refs)).toEqual([refs[0]]);
    expect(isPersistableMediaUrl("blob:https://example.com/abc")).toBe(false);
    expect(isPersistableMediaUrl(hugeData)).toBe(false);
    expect(isPersistableMediaUrl("/files/refs/control_1.png")).toBe(true);
  });

  test("resets custom steps on model switch and ignores steps=1 from upscale records", () => {
    const store = useWorkbenchStore;
    store.setState({ model: "qwen-image-2.1-turbo", steps: 8 });
    store.getState().patch({ model: "ideogram-4.6" });
    expect(store.getState().model).toBe("ideogram-4.6");
    expect(store.getState().steps).toBeNull();

    store.getState().applyHistoryRecord({
      id: "up-1",
      source: "upscale",
      model: "kandinsky-sr-2b",
      backend: "kandinsky-sr",
      prompt: "[超分 ×2] portrait",
      negativePrompt: null,
      width: 1248,
      height: 1664,
      steps: 1,
      seed: 42,
      batch: 1,
      refCount: 1,
      refFiles: ["ref-1.png"],
      files: ["out-1.png"],
      loraPath: null,
      loraScale: null,
      parentId: null,
      status: "done",
      errorMessage: null,
      timings: null,
      favorite: false,
      workerId: null,
      createdAt: Date.now(),
      finishedAt: Date.now(),
    } as any);
    expect(store.getState().model).toBe("ideogram-4.6");
    expect(store.getState().steps).toBeNull();
  });
});

describe("Ideogram 4.6 step & ref-tag safeguards", () => {
  test("validateSteps rejects steps < 4 for ideogram while allowing 12", () => {
    expect(() => validateSteps(1, true, "ideogram", 12)).toThrow("steps >= 4");
    expect(validateSteps(12, true, "ideogram", 12)).toBe(12);
  });

  test("normalizeIdeogramOptions heals steps=1 to 12 and translates legacy ref tags", () => {
    const out = normalizeIdeogramOptions(
      {
        prompt: "以 <image1> 和 <Picture 2> 及 <ref_image_2> 为参考重打光",
        width: 1248,
        height: 1664,
        steps: 1,
        batch: 1,
        seed: 123,
      },
      12
    );
    expect(out.steps).toBe(12);
    expect(out.prompt).toBe("以 image 1 和 image 2 及 image 3 为参考重打光");
  });
});
