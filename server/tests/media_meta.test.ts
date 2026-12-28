import { describe, expect, test } from "bun:test";
import { formatRecordDimensionMeta, formatTimecode } from "../ui-app/src/lib/mediaMeta";

describe("media metadata formatting", () => {
  test("formats TTS duration and sample rate cleanly instead of bogus pixel resolution", () => {
    expect(formatRecordDimensionMeta({ source: "tts", width: 12450, height: 24000 })).toBe("12.4s · 24kHz");
    expect(formatRecordDimensionMeta({ source: "tts", width: 3250, height: 24000 })).toBe("3.25s · 24kHz");
    expect(formatRecordDimensionMeta({ source: "tts", width: 0, height: 24000 })).toBe("24kHz");
    expect(formatRecordDimensionMeta({ source: "tts", width: 0, height: 0 })).toBe("");
  });

  test("formats image and video pixel dimensions and rejects out-of-range values", () => {
    expect(formatRecordDimensionMeta({ source: "studio", width: 1280, height: 736 })).toBe("1280×736");
    expect(formatRecordDimensionMeta({ source: "video", width: 1920, height: 1080 })).toBe("1920×1080");
    expect(formatRecordDimensionMeta({ source: "studio", width: 0, height: 0 })).toBe("");
    expect(formatRecordDimensionMeta({ source: "studio", width: 96000, height: 48000 })).toBe("");
  });

  test("formats playback timecode accurately", () => {
    expect(formatTimecode(0)).toBe("0:00.0");
    expect(formatTimecode(65.43)).toBe("1:05.4");
    expect(formatTimecode(-1)).toBe("0:00");
  });
});
