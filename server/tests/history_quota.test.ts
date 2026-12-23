import { afterEach, describe, expect, test } from "bun:test";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { Database } from "bun:sqlite";
import { HistoryStore } from "../src/history";

const tmpDirs: string[] = [];

function makeTempEnv() {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), "qi-history-quota-"));
  tmpDirs.push(root);
  const dbPath = path.join(root, "studio_history.sqlite");
  const staticDir = path.join(root, "api");
  fs.mkdirSync(path.join(staticDir, "thumbs"), { recursive: true });
  return { root, dbPath, staticDir };
}

function writeSizedFile(filePath: string, bytes: number, fill = 0x41) {
  fs.mkdirSync(path.dirname(filePath), { recursive: true });
  fs.writeFileSync(filePath, Buffer.alloc(bytes, fill));
}

afterEach(() => {
  while (tmpDirs.length > 0) {
    const dir = tmpDirs.pop()!;
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

describe("HistoryStore storage quota pruning", () => {
  test("prunes disk media without erasing dashboard or cluster analytics", () => {
    const { dbPath, staticDir } = makeTempEnv();
    const store = new HistoryStore(dbPath, staticDir);

    const sharedRefBuf = Buffer.alloc(200 * 1024, 0x11);
    const soloRefBuf = Buffer.alloc(200 * 1024, 0x22);
    const [sharedRef] = store.saveRefBuffers([sharedRefBuf]);
    const [soloRef] = store.saveRefBuffers([soloRefBuf]);

    const addCompleted = (opts: {
      id: string;
      workerId: string;
      fileName: string;
      bytes: number;
      prompt: string;
      refFiles?: string[];
      favorite?: boolean;
    }) => {
      writeSizedFile(path.join(staticDir, opts.fileName), opts.bytes);
      writeSizedFile(path.join(staticDir, "thumbs", `${opts.fileName}.jpg`), 32 * 1024);
      store.startJob({
        id: opts.id,
        workerId: opts.workerId,
        source: opts.refFiles?.length ? "openai_edit" : "studio",
        model: "qwen-image-2.1-turbo",
        backend: `ncnn@${opts.workerId}`,
        prompt: opts.prompt,
        width: 1024,
        height: 1024,
        steps: 8,
        seed: 42,
        batch: 1,
        refCount: opts.refFiles?.length ?? 0,
        refFiles: opts.refFiles ?? [],
      });
      store.completeJob(
        opts.id,
        [opts.fileName],
        { visionMs: 100, textEncoderMs: 200, vaeEncoderMs: 50, transformerMs: 1000, vaeDecoderMs: 150, totalMs: 1500 },
        opts.workerId
      );
      if (opts.favorite) {
        store.toggleFavorite(opts.id);
      }
    };

    // Create 4 records (~512 KiB each + thumbs + refs -> ~2.6 MiB total)
    addCompleted({
      id: "job-1",
      workerId: "node-a",
      fileName: "img1.png",
      bytes: 512 * 1024,
      prompt: "old alpha cat",
      refFiles: [soloRef],
    });
    addCompleted({
      id: "job-2",
      workerId: "node-a",
      fileName: "img2.png",
      bytes: 512 * 1024,
      prompt: "old beta dog",
      refFiles: [sharedRef],
    });
    addCompleted({
      id: "job-3",
      workerId: "node-b",
      fileName: "img3.png",
      bytes: 512 * 1024,
      prompt: "favorite gamma fox",
      refFiles: [sharedRef],
      favorite: true,
    });
    addCompleted({
      id: "job-4",
      workerId: "node-b",
      fileName: "img4.png",
      bytes: 512 * 1024,
      prompt: "newest delta bird",
    });

    const beforeDash = store.getDashboardAnalytics({ range: "all" });
    expect(beforeDash.summary.totalJobs).toBe(4);
    expect(beforeDash.summary.totalImages).toBe(4);
    expect(beforeDash.summary.t2iImages).toBe(1);
    expect(beforeDash.summary.editImages).toBe(3);

    // Enforce a 1.5 MiB quota -> should prune oldest non-favorite media files
    const pruned = store.enforceStorageQuota(1.5);
    expect(pruned).toBeGreaterThanOrEqual(2);

    // Oldest non-favorite media, thumb, and unreferenced soloRef must be removed from disk
    expect(fs.existsSync(path.join(staticDir, "img1.png"))).toBe(false);
    expect(fs.existsSync(path.join(staticDir, "thumbs", "img1.png.jpg"))).toBe(false);
    expect(fs.existsSync(path.join(staticDir, "refs", soloRef))).toBe(false);

    // Favorite record media and sharedRef still referenced by favorite must survive
    expect(fs.existsSync(path.join(staticDir, "img3.png"))).toBe(true);
    expect(fs.existsSync(path.join(staticDir, "refs", sharedRef))).toBe(true);

    // Works gallery list & count hide pruned rows so UI shows no broken images
    const visible = store.list(50, 0);
    expect(visible.map((r) => r.id)).not.toContain("job-1");
    expect(visible.map((r) => r.id)).toContain("job-3");
    expect(store.count().total).toBe(visible.length);

    // Search query must also respect media_pruned = 0 (OR precedence guard)
    expect(store.list(50, 0, "alpha")).toHaveLength(0);
    expect(store.count("alpha").total).toBe(0);
    expect(store.list(50, 0, "qwen-image-2.1-turbo").map((r) => r.id)).not.toContain("job-1");

    // Dashboard analytics and cluster stats MUST preserve full historical totals
    const afterDash = store.getDashboardAnalytics({ range: "all" });
    expect(afterDash.summary.totalJobs).toBe(4);
    expect(afterDash.summary.doneJobs).toBe(4);
    expect(afterDash.summary.totalImages).toBe(4);
    expect(afterDash.summary.t2iImages).toBe(1);
    expect(afterDash.summary.editImages).toBe(3);
    const nodeA = afterDash.nodes.find((n: { nodeId: string }) => n.nodeId === "node-a");
    expect(nodeA?.images).toBe(2);

    const cluster = store.getClusterStats();
    expect(cluster.totalCompletedJobs).toBe(4);
    expect(cluster.totalImages).toBe(4);
    expect(cluster.perWorker["node-a"]?.totalImages).toBe(2);

    // Re-running quota enforcement when only favorites/unprunable files remain must terminate cleanly
    const secondRun = store.enforceStorageQuota(0.1);
    expect(secondRun).toBeLessThanOrEqual(2);
    expect(store.enforceStorageQuota(0.1)).toBe(0);
  });

  test("migrates legacy SQLite database without media_pruned column", () => {
    const { dbPath, staticDir } = makeTempEnv();
    const legacy = new Database(dbPath, { create: true });
    legacy.exec(`
      CREATE TABLE generations (
        id TEXT PRIMARY KEY,
        source TEXT NOT NULL,
        model TEXT NOT NULL,
        backend TEXT NOT NULL,
        worker_id TEXT,
        prompt TEXT NOT NULL,
        negative_prompt TEXT,
        width INTEGER NOT NULL,
        height INTEGER NOT NULL,
        steps INTEGER,
        seed INTEGER,
        batch INTEGER NOT NULL DEFAULT 1,
        ref_count INTEGER NOT NULL DEFAULT 0,
        ref_files_json TEXT NOT NULL DEFAULT '[]',
        favorite INTEGER NOT NULL DEFAULT 0,
        files_json TEXT NOT NULL DEFAULT '[]',
        items_json TEXT NOT NULL DEFAULT '[]',
        timings_json TEXT,
        status TEXT NOT NULL DEFAULT 'done',
        error_message TEXT,
        created_at INTEGER NOT NULL,
        finished_at INTEGER
      );
      INSERT INTO generations (id, source, model, backend, worker_id, prompt, width, height, files_json, status, created_at, finished_at)
      VALUES ('legacy-1', 'studio', 'qwen-image-2.1-turbo', 'ncnn@old', 'old-node', 'legacy art', 1024, 1024, '["legacy.png"]', 'done', 1700000000000, 1700000005000);
    `);
    legacy.close();
    writeSizedFile(path.join(staticDir, "legacy.png"), 1024 * 1024);

    const store = new HistoryStore(dbPath, staticDir);
    expect(store.list(10, 0)).toHaveLength(1);
    expect(store.enforceStorageQuota(0.1)).toBe(1);
    expect(fs.existsSync(path.join(staticDir, "legacy.png"))).toBe(false);
    expect(store.list(10, 0)).toHaveLength(0);
    expect(store.getDashboardAnalytics({ range: "all" }).summary.totalImages).toBe(1);
  });

  test("excludes synthetic and legacy local nodes from gateway per-node breakdown", () => {
    const { dbPath, staticDir } = makeTempEnv();
    const store = new HistoryStore(dbPath, staticDir);

    // 1. Real worker completed job
    store.startJob({
      id: "real-1",
      workerId: "gpu-worker-1",
      source: "studio",
      model: "qwen-image-2.1-turbo",
      backend: "ncnn@gpu-worker-1",
      prompt: "sunset",
      width: 1024,
      height: 1024,
      batch: 1,
      refCount: 0,
    });
    store.completeJob(
      "real-1",
      ["real1.png"],
      { visionMs: 0, textEncoderMs: 100, vaeEncoderMs: 0, transformerMs: 800, vaeDecoderMs: 100, totalMs: 1000 },
      "gpu-worker-1"
    );

    // 2. Unassigned failed job on gateway (worker_id = null, backend = c_api)
    store.startJob({
      id: "unassigned-err",
      source: "studio",
      model: "flux3-klein-q8",
      backend: "c_api",
      prompt: "no worker online",
      width: 1024,
      height: 1024,
      batch: 1,
      refCount: 0,
    });
    store.failJob("unassigned-err", "No online GPU worker available");

    // 3. Legacy dev/test record explicitly tagged with worker_id = "local"
    store.startJob({
      id: "legacy-local",
      workerId: "local",
      source: "studio",
      model: "qwen-image-2.1-turbo",
      backend: "c_api",
      prompt: "dev test",
      width: 512,
      height: 512,
      batch: 1,
      refCount: 0,
    });
    store.completeJob(
      "legacy-local",
      ["dev.png"],
      { visionMs: 0, textEncoderMs: 50, vaeEncoderMs: 0, transformerMs: 300, vaeDecoderMs: 50, totalMs: 400 },
      "local"
    );

    // 4. Cutout usage with null and explicit "local" workerId
    store.recordCutoutUsage({
      model: "birefnet-dynamic",
      width: 0,
      height: 0,
      inferMs: 0,
      wallMs: 20,
      status: "error",
    });
    store.recordCutoutUsage({
      workerId: "local",
      model: "birefnet-dynamic",
      width: 512,
      height: 512,
      inferMs: 120,
      wallMs: 150,
      status: "done",
    });

    // Gateway mode: "local" must not appear in nodes or availableNodes
    const gwDash = store.getDashboardAnalytics({ range: "all", excludeLocalNode: true });
    expect(gwDash.availableNodes).toEqual(["gpu-worker-1"]);
    expect(gwDash.nodes.map((n: { nodeId: string }) => n.nodeId)).toEqual(["gpu-worker-1"]);
    expect(gwDash.nodes[0].computeSharePct).toBe(100);

    // Standalone mode: "local" remains visible
    const standaloneDash = store.getDashboardAnalytics({ range: "all", excludeLocalNode: false });
    expect(standaloneDash.availableNodes).toContain("local");
    expect(standaloneDash.availableNodes).toContain("gpu-worker-1");
  });
});
