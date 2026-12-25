import { describe, expect, test } from "bun:test";
import {
  isPersistableMediaUrl,
  sanitizePersistedRefImages,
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
});
