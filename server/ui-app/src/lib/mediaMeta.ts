import type { HistoryRecord } from "../api/types";

/**
 * Formats duration/sample-rate metadata for TTS audio or pixel dimensions for images/videos.
 * Prevents TTS records (which store `durationMs` in `width` and `sampleRate` in `height`)
 * from ever rendering bogus huge pixel dimensions like `12450×24000`.
 */
export function formatRecordDimensionMeta(rec: Pick<HistoryRecord, "source" | "width" | "height">): string {
  if (rec.source === "tts") {
    const parts: string[] = [];
    if (rec.width > 0) {
      const sec = rec.width / 1000;
      parts.push(sec >= 10 ? `${sec.toFixed(1)}s` : `${sec.toFixed(2)}s`);
    }
    if (rec.height > 0) {
      const khz = rec.height >= 1000 ? `${Math.round(rec.height / 100) / 10}kHz` : `${rec.height}Hz`;
      parts.push(khz);
    }
    return parts.join(" · ");
  }

  if (rec.width > 0 && rec.height > 0 && rec.width <= 16384 && rec.height <= 16384) {
    return `${rec.width}×${rec.height}`;
  }
  return "";
}

export function formatTimecode(sec: number): string {
  if (!Number.isFinite(sec) || sec < 0) return "0:00";
  const mins = Math.floor(sec / 60);
  const rem = sec - mins * 60;
  const whole = Math.floor(rem);
  const tenths = Math.floor((rem - whole) * 10);
  return `${mins}:${String(whole).padStart(2, "0")}.${tenths}`;
}
