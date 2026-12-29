import { beforeEach, describe, expect, test } from "bun:test";
import {
  computeShotKeyframeSignature,
  computeShotVideoSignature,
  estimateVideoOutputDimensions,
  inferVideoSpecFromDimensions,
} from "../ui-app/src/lib/generationGuard";
import {
  selectUpscaleStateForImage,
  useUpscaleStore,
  type UpscaleRunnerAdapter,
} from "../ui-app/src/stores/upscaleStore";
import { useToastStore } from "../ui-app/src/stores/toastStore";
import { useVideoStore, type VideoRunnerAdapter } from "../ui-app/src/stores/videoStore";

describe("upscaleStore sequential FIFO queue & per-image isolation", () => {
  beforeEach(() => {
    useUpscaleStore.setState({ items: [], runningId: null });
  });

  test("enqueuing image A does NOT block switching to image B and queuing image B", async () => {
    let releaseFirst: (() => void) | null = null;
    const firstWait = new Promise<void>((resolve) => {
      releaseFirst = resolve;
    });
    const order: string[] = [];

    const runner: UpscaleRunnerAdapter = {
      async upscaleImage(payload) {
        order.push(payload.image_url);
        if (payload.image_url === "/files/a.png") {
          await firstWait;
        }
        return { data: [{ url: `${payload.image_url}.sr.png` }], history_id: `sr_${order.length}` };
      },
    };

    const resA = useUpscaleStore.getState().enqueue(
      { sourceRecordId: "rec_a", sourceUrl: "/files/a.png", scale: 2, creativity: 4, prompt: "A" },
      runner
    );
    expect(resA.status).toBe("enqueued");
    expect(resA.position).toBe(1);

    // Wait microtask so pump starts image A
    await Promise.resolve();
    await Promise.resolve();

    // Verify image A is running while image B is completely free (NOT busy!)
    const stateBeforeB = useUpscaleStore.getState();
    const selA = selectUpscaleStateForImage(stateBeforeB.items, "/files/a.png", "rec_a");
    const selB = selectUpscaleStateForImage(stateBeforeB.items, "/files/b.png", "rec_b");
    expect(selA.activeItem?.status).toBe("running");
    expect(selA.queuePosition).toBe(1);
    expect(selB.activeItem).toBeNull();
    expect(selB.totalActiveCount).toBe(1);

    // Duplicate enqueue for image A with identical params is rejected cleanly
    const dupA = useUpscaleStore.getState().enqueue(
      { sourceRecordId: "rec_a", sourceUrl: "/files/a.png", scale: 2, creativity: 4, prompt: "A" },
      runner
    );
    expect(dupA.status).toBe("duplicate");

    // Enqueue image B while image A is still running -> queued at position #2
    const resB = useUpscaleStore.getState().enqueue(
      { sourceRecordId: "rec_b", sourceUrl: "/files/b.png", scale: 2, creativity: 4, prompt: "B" },
      runner
    );
    expect(resB.status).toBe("enqueued");
    expect(resB.position).toBe(2);

    const selBQueued = selectUpscaleStateForImage(useUpscaleStore.getState().items, "/files/b.png", "rec_b");
    expect(selBQueued.activeItem?.status).toBe("queued");
    expect(selBQueued.queuePosition).toBe(2);
    expect(order).toEqual(["/files/a.png"]);

    // Finish image A -> image B automatically pumps next
    releaseFirst?.();
    await new Promise((r) => setTimeout(r, 25));

    const finalItems = useUpscaleStore.getState().items;
    expect(order).toEqual(["/files/a.png", "/files/b.png"]);
    expect(selectUpscaleStateForImage(finalItems, "/files/a.png").latestDoneItem?.resultUrl).toBe(
      "/files/a.png.sr.png"
    );
    expect(selectUpscaleStateForImage(finalItems, "/files/b.png").latestDoneItem?.resultUrl).toBe(
      "/files/b.png.sr.png"
    );
  });

  test("suppresses rapid double-submit after instant error and stops cascade-pumping on cluster exhaustion", async () => {
    useToastStore.getState().clear();
    let calls = 0;
    const failingRunner: UpscaleRunnerAdapter = {
      async upscaleImage() {
        calls += 1;
        throw new Error("No GPU worker with sufficient free RAM/VRAM for Kandinsky-SR upscale: node-a: insufficient");
      },
    };

    // Enqueue 2 distinct items while cluster is exhausted: item #1 fails, item #2 must NOT cascade-fail immediately
    useUpscaleStore.getState().enqueue(
      { sourceRecordId: "rec_1", sourceUrl: "/files/1.png", scale: 2, creativity: 4 },
      failingRunner
    );
    useUpscaleStore.getState().enqueue(
      { sourceRecordId: "rec_2", sourceUrl: "/files/2.png", scale: 2, creativity: 4 },
      failingRunner
    );

    await new Promise((r) => setTimeout(r, 25));
    expect(calls).toBe(1);

    // Accidental double-click on the same image within cooldown is ignored
    const doubleClick = useUpscaleStore.getState().enqueue(
      { sourceRecordId: "rec_1", sourceUrl: "/files/1.png", scale: 2, creativity: 4 },
      failingRunner
    );
    expect(doubleClick.status).toBe("duplicate");
    await new Promise((r) => setTimeout(r, 15));
    expect(calls).toBe(1);

    // Identical error toasts are deduplicated instead of stacking duplicates
    useToastStore.getState().push("超分失败：cluster busy", "error", 3000);
    useToastStore.getState().push("超分失败：cluster busy", "error", 3000);
    const matchingToasts = useToastStore
      .getState()
      .items.filter((t) => t.kind === "error" && t.message === "超分失败：cluster busy");
    expect(matchingToasts).toHaveLength(1);
    useToastStore.getState().clear();
  });
});

describe("videoStore & storyboard duplicate-generation guards", () => {
  beforeEach(() => {
    useVideoStore.setState({
      mode: "t2va",
      model: "minimax-h3-video",
      resolution: "720P",
      aspectRatio: "16:9",
      useCustomSize: false,
      customWidth: 1280,
      customHeight: 720,
      durationSec: 5.2,
      prompt: "雨夜霓虹街景缓慢推进",
      seed: "",
      firstFrameUrl: null,
      lastFrameUrl: null,
      refImages: [],
      refAudioUrl: null,
      activeVideoUrl: null,
      activeRecordId: null,
      generating: false,
      error: null,
      lastCompletedSignature: null,
      lastGeneratedAt: null,
    });
  });

  test("blocks identical repeat generation until prompt, resolution, or seed changes (or forceDuplicate)", async () => {
    let calls = 0;
    const runner: VideoRunnerAdapter = {
      async generateVideo() {
        calls += 1;
        return { url: `/files/vid_${calls}.mp4`, history_id: `h_${calls}` };
      },
    };

    const first = await useVideoStore.getState().generate({ runner });
    expect(first.status).toBe("started_and_done");
    expect(calls).toBe(1);
    expect(useVideoStore.getState().isDuplicateOfLastRun()).toBe(true);

    // Repeating with unchanged params is blocked by duplicate guard
    const dup = await useVideoStore.getState().generate({ runner });
    expect(dup.status).toBe("blocked_duplicate");
    expect(calls).toBe(1);

    // Changing output resolution unlocks clean re-generation
    useVideoStore.getState().patch({ resolution: "1080P" });
    expect(useVideoStore.getState().isDuplicateOfLastRun()).toBe(false);
    const second = await useVideoStore.getState().generate({ runner });
    expect(second.status).toBe("started_and_done");
    expect(calls).toBe(2);

    // Explicit forceDuplicate overrides guard when user confirms
    const forced = await useVideoStore.getState().generate({ forceDuplicate: true, runner });
    expect(forced.status).toBe("started_and_done");
    expect(calls).toBe(3);
  });

  test("inferVideoSpecFromDimensions & estimateVideoOutputDimensions round-trip cleanly", () => {
    expect(estimateVideoOutputDimensions("720P", "16:9")).toEqual({ width: 1280, height: 720 });
    expect(estimateVideoOutputDimensions("1080P", "9:16")).toEqual({ width: 1088, height: 1920 });
    expect(inferVideoSpecFromDimensions(1280, 720)).toEqual({ resolution: "720P", aspectRatio: "16:9" });
    expect(inferVideoSpecFromDimensions(480, 848)).toEqual({ resolution: "480P", aspectRatio: "9:16" });
  });

  test("storyboard shot signatures change when prompt or output resolution changes", () => {
    const project = { defaultModel: "qwen-image-2.1-turbo", aspectRatio: "16:9" };
    const shot = {
      id: "s1",
      title: "Shot 1",
      prompt: "清晨海边日出",
      durationSec: 5.2,
      assetIds: [],
      status: "keyframe" as const,
      firstFrameUrl: "/files/kf1.png",
    };

    const kf1 = computeShotKeyframeSignature(project, shot, "1K");
    const kf2 = computeShotKeyframeSignature(project, { ...shot, imageResolution: "2K" }, "1K");
    expect(kf1).not.toBe(kf2);

    const v1 = computeShotVideoSignature(project, shot, { videoResolution: "720P" });
    const v2 = computeShotVideoSignature(project, { ...shot, videoResolution: "1080P" }, { videoResolution: "720P" });
    expect(v1).not.toBe(v2);
  });
});
