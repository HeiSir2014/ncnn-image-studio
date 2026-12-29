import { describe, expect, test } from "bun:test";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { RotatingLogger } from "../src/logger";
import {
  extractLogTags,
  filterAndOrderLogs,
  formatLogLineForCopy,
  formatLogsForCopy,
  formatLogTimestamp,
  type SystemLogEntry,
} from "../ui-app/src/lib/logViewer";

describe("logViewer timezone conversion, reverse ordering, filtering & copy export", () => {
  const sampleLogs: SystemLogEntry[] = [
    {
      ts: "2026-12-29 07:11:14.404",
      tsMs: Date.parse("2026-12-29T07:11:14.404Z"),
      level: "info",
      source: "app",
      tag: "http",
      msg: "start stream generation jobId=aaa",
    },
    {
      ts: "2026-12-29 07:18:32.066",
      tsMs: Date.parse("2026-12-29T07:18:32.066Z"),
      level: "warn",
      source: "app",
      tag: "cluster",
      msg: "skipping worker due to pressure",
    },
    {
      ts: "2026-12-29 07:18:32.066",
      tsMs: Date.parse("2026-12-29T07:18:32.066Z"),
      level: "error",
      source: "app",
      tag: "upscale",
      msg: "upscale failed jobId=bbb",
    },
    {
      ts: "2026-12-29 16:30:05.009",
      tsMs: Date.parse("2026-12-29T16:30:05.009Z"),
      level: "info",
      source: "app",
      tag: "upscale",
      msg: "upscale completed jobId=ccc",
    },
  ];

  test("converts UTC epoch timestamps cleanly to Asia/Shanghai (including midnight date rollover) and UTC", () => {
    const shanghai = formatLogTimestamp(sampleLogs[2], "Asia/Shanghai");
    expect(shanghai.date).toBe("2026-12-29");
    expect(shanghai.time).toBe("15:18:32.066");
    expect(shanghai.full).toBe("2026-12-29 15:18:32.066");
    expect(shanghai.offsetLabel).toBe("+08:00");

    // 16:30:05.009Z => next day 00:30:05.009 +08:00 (must normalize midnight hour to 00, never 24)
    const rollover = formatLogTimestamp(sampleLogs[3], "Asia/Shanghai");
    expect(rollover.date).toBe("2026-12-30");
    expect(rollover.time).toBe("00:30:05.009");

    const utc = formatLogTimestamp(sampleLogs[2], "UTC");
    expect(utc.full).toBe("2026-12-29 07:18:32.066");
    expect(utc.offsetLabel).toBe("+00:00");

    // Offset-less legacy string without tsMs still converts cleanly as UTC
    const legacyOnly = formatLogTimestamp({ ts: "2026-12-29 07:18:32.066" }, "Asia/Shanghai");
    expect(legacyOnly.full).toBe("2026-12-29 15:18:32.066");
  });

  test("defaults to reverse chronological order (newest first) with stable same-millisecond tie-breaking", () => {
    const desc = filterAndOrderLogs(sampleLogs);
    expect(desc.map((e) => e.msg)).toEqual([
      "upscale completed jobId=ccc",
      "upscale failed jobId=bbb",
      "skipping worker due to pressure",
      "start stream generation jobId=aaa",
    ]);

    const asc = filterAndOrderLogs(sampleLogs, { order: "asc" });
    expect(asc.map((e) => e.msg)).toEqual([
      "start stream generation jobId=aaa",
      "skipping worker due to pressure",
      "upscale failed jobId=bbb",
      "upscale completed jobId=ccc",
    ]);
  });

  test("filters by level, tag, and keyword (including converted target-timezone clock time) and formats copy text", () => {
    expect(extractLogTags(sampleLogs)).toEqual(["cluster", "http", "upscale"]);

    const warnPlus = filterAndOrderLogs(sampleLogs, {
      minLevel: "warn",
      timeZone: "Asia/Shanghai",
    });
    expect(warnPlus).toHaveLength(2);
    expect(warnPlus[0].level).toBe("error");
    expect(warnPlus[1].level).toBe("warn");

    // Searching by Asia/Shanghai converted time "15:18" matches UTC 07:18 entries
    const byLocalClock = filterAndOrderLogs(sampleLogs, {
      tag: "upscale",
      search: "15:18",
      timeZone: "Asia/Shanghai",
    });
    expect(byLocalClock).toHaveLength(1);
    expect(byLocalClock[0].msg).toBe("upscale failed jobId=bbb");

    const copied = formatLogsForCopy(warnPlus, "Asia/Shanghai");
    expect(copied.split("\n")).toEqual([
      "2026-12-29 15:18:32.066 +08:00 [ERROR] [app:upscale] upscale failed jobId=bbb",
      "2026-12-29 15:18:32.066 +08:00 [WARN ] [app:cluster] skipping worker due to pressure",
    ]);
    expect(formatLogLineForCopy(sampleLogs[0], "UTC")).toBe(
      "2026-12-29 07:11:14.404 +00:00 [INFO ] [app:http] start stream generation jobId=aaa"
    );
  });

  test("RotatingLogger.readRecent returns ISO-8601 ts with offset and accurate epoch tsMs", () => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "studio-log-test-"));
    try {
      const logger = new RotatingLogger({ dir: tmpDir, consoleOutput: false });
      const t1 = Date.parse("2026-12-29T07:18:32.066Z");
      const t2 = Date.parse("2026-12-29T07:18:32.157Z");
      logger.write("warn", "app", "cluster", "first line", undefined, t1);
      logger.write("error", "app", "upscale", "second line", undefined, t2);

      const recent = logger.readRecent(10);
      expect(recent.items).toHaveLength(2);
      expect(recent.items[0].tsMs).toBe(t1);
      expect(recent.items[1].tsMs).toBe(t2);
      // Offset-qualified ISO-8601 timestamp string
      expect(recent.items[0].ts).toMatch(/^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}[+-]\d{2}:\d{2}$/);
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });
});
