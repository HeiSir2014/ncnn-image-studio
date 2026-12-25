import { describe, expect, test } from "bun:test";
import { ApiError } from "../ui-app/src/api/client";
import type { HistoryRecord } from "../ui-app/src/api/types";
import {
  isRecoverableStreamDisconnect,
  waitForServerJobCompletion,
} from "../ui-app/src/stores/queueStore";

function makeRecord(overrides: Partial<HistoryRecord>): HistoryRecord {
  return {
    id: "job-1",
    parentId: null,
    source: "studio",
    model: "qwen-image-2.1-turbo",
    backend: "c_api@HEISIRPC2020",
    workerId: "HEISIRPC2020",
    prompt: "test prompt",
    negativePrompt: null,
    width: 1152,
    height: 1728,
    steps: 8,
    seed: 123,
    batch: 1,
    loraPath: null,
    loraScale: null,
    refCount: 5,
    refFiles: [],
    favorite: false,
    boardIds: [],
    files: [],
    items: [],
    timings: null,
    status: "running",
    errorMessage: null,
    createdAt: Date.now(),
    finishedAt: null,
    ...overrides,
  };
}

describe("queue SSE stream disconnect background recovery", () => {
  test("treats transport network error as recoverable, while ApiError and user aborts fail immediately", () => {
    expect(isRecoverableStreamDisconnect(new TypeError("network error"), false)).toBe(true);
    expect(isRecoverableStreamDisconnect(new TypeError("Failed to fetch"), false)).toBe(true);
    expect(isRecoverableStreamDisconnect(new ApiError("No online GPU worker", 503), false)).toBe(false);
    expect(isRecoverableStreamDisconnect(new ApiError("Generation failed", 500, "generation_error"), false)).toBe(false);
    expect(isRecoverableStreamDisconnect(new TypeError("network error"), true)).toBe(false);
  });

  test("continues tracking a running server job after SSE drop until it reaches done with output files", async () => {
    let poll = 0;
    const settled = await waitForServerJobCompletion("job-1", {
      pollIntervalMs: 5,
      maxWaitMs: 500,
      fetchHistory: async () => {
        poll += 1;
        if (poll < 3) {
          return [makeRecord({ id: "job-1", status: "running" })];
        }
        return [makeRecord({ id: "job-1", status: "done", files: ["gen_final.png"], finishedAt: Date.now() })];
      },
    });

    expect(poll).toBe(3);
    expect(settled?.status).toBe("done");
    expect(settled?.files).toEqual(["gen_final.png"]);
  });

  test("surfaces real server error if background job ultimately fails", async () => {
    const settled = await waitForServerJobCompletion("job-2", {
      pollIntervalMs: 5,
      maxWaitMs: 500,
      fetchHistory: async () => [
        makeRecord({ id: "job-2", status: "error", errorMessage: "CUDA OOM" }),
      ],
    });

    expect(settled?.status).toBe("error");
    expect(settled?.errorMessage).toBe("CUDA OOM");
  });
});
