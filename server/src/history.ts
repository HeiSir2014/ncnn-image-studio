import fs from "node:fs";
import path from "node:path";
import crypto from "node:crypto";
import { Database } from "bun:sqlite";
import type { StageTimings } from "./types";

export interface HistoryItemMeta {
  file: string;
  seed: number;
  timings: StageTimings;
  workerId?: string;
  backend?: string;
}

export type HistoryChangeType =
  | "created"
  | "worker_assigned"
  | "progress"
  | "completed"
  | "failed"
  | "favorite"
  | "deleted";

export interface HistoryChangeEvent {
  type: HistoryChangeType;
  id: string;
  record?: HistoryRecord | null;
  ts: number;
}

export type HistoryChangeListener = (event: HistoryChangeEvent) => void;

export interface HistoryRecord {
  id: string;
  source: "openai_gen" | "openai_edit" | "studio";
  model: string;
  backend: string;
  workerId: string | null;
  prompt: string;
  negativePrompt: string | null;
  width: number;
  height: number;
  steps: number | null;
  seed: number | null;
  batch: number;
  refCount: number;
  refFiles: string[];
  favorite: boolean;
  files: string[];
  items: HistoryItemMeta[];
  timings: StageTimings | null;
  status: "running" | "done" | "error";
  errorMessage: string | null;
  createdAt: number;
  finishedAt: number | null;
}

export class HistoryStore {
  private db: Database;
  private staticDir: string;
  private refsDir: string;
  private readonly listeners = new Set<HistoryChangeListener>();

  subscribe(listener: HistoryChangeListener): () => void {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  }

  private emit(type: HistoryChangeType, id: string, includeRecord = true): void {
    if (this.listeners.size === 0) return;
    const record = includeRecord ? this.getById(id) : null;
    const event: HistoryChangeEvent = { type, id, record, ts: Date.now() };
    for (const fn of this.listeners) {
      try {
        fn(event);
      } catch {
        // isolate subscriber errors
      }
    }
  }

  constructor(dbPath: string, staticDir: string) {
    fs.mkdirSync(path.dirname(dbPath), { recursive: true });
    fs.mkdirSync(staticDir, { recursive: true });
    this.refsDir = path.join(staticDir, "refs");
    fs.mkdirSync(this.refsDir, { recursive: true });
    this.staticDir = staticDir;
    this.db = new Database(dbPath, { create: true });
    this.db.exec(`
      PRAGMA journal_mode = WAL;
      CREATE TABLE IF NOT EXISTS generations (
        id TEXT PRIMARY KEY,
        source TEXT NOT NULL,
        model TEXT NOT NULL,
        backend TEXT NOT NULL,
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
        timings_json TEXT,
        status TEXT NOT NULL DEFAULT 'running',
        error_message TEXT,
        created_at INTEGER NOT NULL,
        finished_at INTEGER
      );
      CREATE INDEX IF NOT EXISTS idx_generations_created ON generations(created_at DESC);
    `);
    // Safe migration for existing SQLite databases
    const cols = this.db.query(`PRAGMA table_info(generations)`).all() as Array<{ name: string }>;
    const colNames = new Set(cols.map((c) => c.name));
    if (!colNames.has("ref_files_json")) {
      this.db.exec(`ALTER TABLE generations ADD COLUMN ref_files_json TEXT NOT NULL DEFAULT '[]'`);
    }
    if (!colNames.has("favorite")) {
      this.db.exec(`ALTER TABLE generations ADD COLUMN favorite INTEGER NOT NULL DEFAULT 0`);
    }
    if (!colNames.has("worker_id")) {
      this.db.exec(`ALTER TABLE generations ADD COLUMN worker_id TEXT`);
    }
    if (!colNames.has("items_json")) {
      this.db.exec(`ALTER TABLE generations ADD COLUMN items_json TEXT NOT NULL DEFAULT '[]'`);
    }
    // Recover any stale running jobs left over from an unexpected process crash
    this.db
      .query(`UPDATE generations SET status = 'error', error_message = 'Interrupted by server restart', finished_at = ? WHERE status = 'running'`)
      .run(Date.now());
  }

  saveRefBuffers(buffers: Buffer[]): string[] {
    const names: string[] = [];
    for (const buf of buffers) {
      let ext = "png";
      if (buf.length >= 3 && buf[0] === 0xff && buf[1] === 0xd8 && buf[2] === 0xff) ext = "jpg";
      else if (buf.length >= 12 && buf.subarray(0, 4).toString("ascii") === "RIFF" && buf.subarray(8, 12).toString("ascii") === "WEBP") ext = "webp";
      const hash = crypto.createHash("sha256").update(buf).digest("hex").slice(0, 16);
      const name = `ref-${hash}.${ext}`;
      const fullPath = path.join(this.refsDir, name);
      if (!fs.existsSync(fullPath)) {
        fs.writeFileSync(fullPath, buf);
      }
      names.push(name);
    }
    return names;
  }

  startJob(input: {
    id?: string;
    workerId?: string;
    source: HistoryRecord["source"];
    model: string;
    backend: string;
    prompt: string;
    negativePrompt?: string;
    width: number;
    height: number;
    steps?: number;
    seed?: number;
    batch: number;
    refCount: number;
    refFiles?: string[];
  }): string {
    const id = input.id?.trim() || crypto.randomUUID();
    this.db
      .query(
        `INSERT OR REPLACE INTO generations
         (id, source, model, backend, worker_id, prompt, negative_prompt, width, height, steps, seed, batch, ref_count, ref_files_json, status, created_at)
         VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'running', ?)`
      )
      .run(
        id,
        input.source,
        input.model,
        input.backend,
        input.workerId ?? null,
        input.prompt,
        input.negativePrompt ?? null,
        input.width,
        input.height,
        input.steps ?? null,
        input.seed ?? null,
        input.batch,
        input.refCount,
        JSON.stringify(input.refFiles ?? []),
        Date.now()
      );
    this.emit("created", id);
    return id;
  }

  getById(id: string): HistoryRecord | null {
    const row = this.db.query(`SELECT * FROM generations WHERE id = ?`).get(id) as Record<string, unknown> | null;
    return row ? mapRow(row) : null;
  }

  enforceStorageQuota(maxMb: number): number {
    if (!Number.isFinite(maxMb) || maxMb <= 0) return 0;
    const maxBytes = maxMb * 1024 * 1024;
    const dirBytes = (dir: string): number => {
      let total = 0;
      try {
        for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
          const full = path.join(dir, entry.name);
          if (entry.isFile()) {
            try {
              total += fs.statSync(full).size;
            } catch {
              // ignore
            }
          } else if (entry.isDirectory()) {
            total += dirBytes(full);
          }
        }
      } catch {
        // ignore
      }
      return total;
    };

    let used = dirBytes(this.staticDir);
    if (used <= maxBytes) return 0;

    const targetBytes = Math.floor(maxBytes * 0.85);
    const candidates = this.db
      .query(
        `SELECT id, files_json FROM generations
         WHERE favorite = 0 AND status != 'running'
         ORDER BY created_at ASC LIMIT 200`
      )
      .all() as Array<{ id: string; files_json: string }>;

    let deletedCount = 0;
    for (const row of candidates) {
      if (used <= targetBytes) break;
      let freed = 0;
      try {
        const files = JSON.parse(row.files_json ?? "[]") as string[];
        for (const f of files) {
          const p = path.join(this.staticDir, path.basename(f));
          if (fs.existsSync(p)) {
            freed += fs.statSync(p).size;
          }
        }
      } catch {
        // ignore
      }
      if (this.delete(row.id)) {
        used = Math.max(0, used - freed);
        deletedCount++;
      }
    }
    return deletedCount;
  }

  toggleFavorite(id: string): boolean | null {
    const row = this.db.query(`SELECT favorite FROM generations WHERE id = ?`).get(id) as { favorite?: number } | null;
    if (!row) return null;
    const next = row.favorite ? 0 : 1;
    this.db.query(`UPDATE generations SET favorite = ? WHERE id = ?`).run(next, id);
    this.emit("favorite", id);
    return next === 1;
  }

  assignJobWorker(id: string, workerId: string): void {
    if (!id || !workerId) return;
    this.db
      .query(`UPDATE generations SET worker_id = ? WHERE id = ?`)
      .run(workerId, id);
    this.emit("worker_assigned", id);
  }

  getRecentWorkerAvgMs(limitPerWorker = 10): Record<string, number> {
    const rows = this.db
      .query(
        `SELECT worker_id, timings_json, created_at, finished_at, files_json
         FROM generations
         WHERE status = 'done' AND worker_id IS NOT NULL AND worker_id != ''
         ORDER BY created_at DESC
         LIMIT 200`
      )
      .all() as Array<{
        worker_id: string;
        timings_json: string | null;
        created_at: number;
        finished_at: number | null;
        files_json: string | null;
      }>;

    const buckets = new Map<string, number[]>();
    for (const r of rows) {
      const list = buckets.get(r.worker_id) ?? [];
      if (list.length >= limitPerWorker) continue;
      let totalMs = 0;
      let imgCount = 1;
      try {
        const files = JSON.parse(r.files_json ?? "[]") as string[];
        if (Array.isArray(files) && files.length > 0) imgCount = files.length;
      } catch {
        // ignore
      }
      try {
        const t = JSON.parse(r.timings_json ?? "{}") as { totalMs?: number };
        if (typeof t.totalMs === "number" && Number.isFinite(t.totalMs) && t.totalMs > 0) {
          totalMs = t.totalMs;
        }
      } catch {
        // ignore
      }
      if (totalMs <= 0 && r.finished_at && r.finished_at > r.created_at) {
        totalMs = r.finished_at - r.created_at;
      }
      if (totalMs > 0) {
        list.push(totalMs / imgCount);
        buckets.set(r.worker_id, list);
      }
    }

    const out: Record<string, number> = {};
    for (const [wid, samples] of buckets.entries()) {
      if (samples.length === 0) continue;
      // Exponential weighted average from oldest -> newest among the recent samples
      let ewma = samples[samples.length - 1];
      for (let i = samples.length - 2; i >= 0; i--) {
        ewma = 0.35 * samples[i] + 0.65 * ewma;
      }
      out[wid] = Math.round(ewma);
    }
    return out;
  }

  updateJobProgress(id: string, files: string[], timings: StageTimings, items?: HistoryItemMeta[]): void {
    const firstSeed = items && items.length > 0 && Number.isFinite(items[0].seed) ? items[0].seed : null;
    if (items) {
      this.db
        .query(
          `UPDATE generations
           SET files_json = ?, timings_json = ?, items_json = ?, seed = COALESCE(seed, ?)
           WHERE id = ?`
        )
        .run(JSON.stringify(files), JSON.stringify(timings), JSON.stringify(items), firstSeed, id);
    } else {
      this.db
        .query(
          `UPDATE generations
           SET files_json = ?, timings_json = ?
           WHERE id = ?`
        )
        .run(JSON.stringify(files), JSON.stringify(timings), id);
    }
    this.emit("progress", id);
  }

  completeJob(
    id: string,
    files: string[],
    timings: StageTimings,
    workerId?: string,
    items?: HistoryItemMeta[]
  ): void {
    const itemsJson = items ? JSON.stringify(items) : null;
    const firstSeed = items && items.length > 0 && Number.isFinite(items[0].seed) ? items[0].seed : null;
    if (workerId) {
      this.db
        .query(
          `UPDATE generations
           SET status = 'done', files_json = ?, timings_json = ?, worker_id = ?, finished_at = ?,
               items_json = COALESCE(?, items_json), seed = COALESCE(seed, ?)
           WHERE id = ?`
        )
        .run(JSON.stringify(files), JSON.stringify(timings), workerId, Date.now(), itemsJson, firstSeed, id);
    } else {
      this.db
        .query(
          `UPDATE generations
           SET status = 'done', files_json = ?, timings_json = ?, finished_at = ?,
               items_json = COALESCE(?, items_json), seed = COALESCE(seed, ?)
           WHERE id = ?`
        )
        .run(JSON.stringify(files), JSON.stringify(timings), Date.now(), itemsJson, firstSeed, id);
    }
    this.emit("completed", id);
  }

  getClusterStats(): {
    totalCompletedJobs: number;
    totalFailedJobs: number;
    totalImages: number;
    perWorker: Record<string, { completedJobs: number; failedJobs: number; totalImages: number; avgJobMs: number | null }>;
  } {
    const agg = this.db
      .query(
        `SELECT
           SUM(CASE WHEN status = 'done' THEN 1 ELSE 0 END) AS completed_jobs,
           SUM(CASE WHEN status = 'error' THEN 1 ELSE 0 END) AS failed_jobs,
           COALESCE(SUM(CASE WHEN status = 'done' THEN json_array_length(files_json) ELSE 0 END), 0) AS total_images
         FROM generations`
      )
      .get() as { completed_jobs?: number; failed_jobs?: number; total_images?: number } | null;

    const rows = this.db
      .query(
        `SELECT
           worker_id,
           SUM(CASE WHEN status = 'done' THEN 1 ELSE 0 END) AS completed_jobs,
           SUM(CASE WHEN status = 'error' THEN 1 ELSE 0 END) AS failed_jobs,
           COALESCE(SUM(CASE WHEN status = 'done' THEN json_array_length(files_json) ELSE 0 END), 0) AS total_images,
           AVG(CASE WHEN status = 'done' AND finished_at IS NOT NULL THEN (finished_at - created_at) ELSE NULL END) AS avg_ms
         FROM generations
         WHERE worker_id IS NOT NULL AND worker_id != ''
         GROUP BY worker_id`
      )
      .all() as Array<{
        worker_id: string;
        completed_jobs: number;
        failed_jobs: number;
        total_images: number;
        avg_ms: number | null;
      }>;

    const perWorker: Record<string, { completedJobs: number; failedJobs: number; totalImages: number; avgJobMs: number | null }> = {};
    for (const r of rows) {
      perWorker[r.worker_id] = {
        completedJobs: Number(r.completed_jobs ?? 0),
        failedJobs: Number(r.failed_jobs ?? 0),
        totalImages: Number(r.total_images ?? 0),
        avgJobMs: r.avg_ms != null ? Math.round(Number(r.avg_ms)) : null,
      };
    }

    return {
      totalCompletedJobs: Number(agg?.completed_jobs ?? 0),
      totalFailedJobs: Number(agg?.failed_jobs ?? 0),
      totalImages: Number(agg?.total_images ?? 0),
      perWorker,
    };
  }

  failJob(id: string, errorMessage: string): void {
    this.db
      .query(
        `UPDATE generations
         SET status = 'error', error_message = ?, finished_at = ?
         WHERE id = ?`
      )
      .run(errorMessage, Date.now(), id);
    this.emit("failed", id);
  }

  list(limit = 100, offset = 0, query?: string): HistoryRecord[] {
    const safeLimit = Math.max(1, Math.min(500, Number.isFinite(limit) ? Math.trunc(limit) : 100));
    const safeOffset = Math.max(0, Number.isFinite(offset) ? Math.trunc(offset) : 0);
    const rows = query?.trim()
      ? (this.db
          .query(
            `SELECT * FROM generations
             WHERE prompt LIKE ? OR model LIKE ? OR source LIKE ?
             ORDER BY created_at DESC LIMIT ? OFFSET ?`
          )
          .all(`%${query.trim()}%`, `%${query.trim()}%`, `%${query.trim()}%`, safeLimit, safeOffset) as Record<string, unknown>[])
      : (this.db
          .query(`SELECT * FROM generations ORDER BY created_at DESC LIMIT ? OFFSET ?`)
          .all(safeLimit, safeOffset) as Record<string, unknown>[]);
    return rows.map(mapRow);
  }

  count(query?: string): { total: number; totalImages: number } {
    const q = query?.trim();
    const row = q
      ? (this.db
          .query(
            `SELECT
               COUNT(*) AS total,
               COALESCE(SUM(CASE WHEN status = 'done' THEN json_array_length(files_json) ELSE 0 END), 0) AS total_images
             FROM generations
             WHERE prompt LIKE ? OR model LIKE ? OR source LIKE ?`
          )
          .get(`%${q}%`, `%${q}%`, `%${q}%`) as { total?: number; total_images?: number } | null)
      : (this.db
          .query(
            `SELECT
               COUNT(*) AS total,
               COALESCE(SUM(CASE WHEN status = 'done' THEN json_array_length(files_json) ELSE 0 END), 0) AS total_images
             FROM generations`
          )
          .get() as { total?: number; total_images?: number } | null);
    return {
      total: Number(row?.total ?? 0),
      totalImages: Number(row?.total_images ?? 0),
    };
  }

  delete(id: string): boolean {
    const row = this.db
      .query(`SELECT files_json, ref_files_json FROM generations WHERE id = ?`)
      .get(id) as { files_json?: string; ref_files_json?: string } | null;
    if (!row) return false;
    // Delete DB row first so a DB failure never leaves broken file links
    this.db.query(`DELETE FROM generations WHERE id = ?`).run(id);
    try {
      const files = JSON.parse(row.files_json ?? "[]") as string[];
      for (const f of files) {
        const p = path.join(this.staticDir, path.basename(f));
        if (fs.existsSync(p)) fs.unlinkSync(p);
      }
      const refFiles = JSON.parse(row.ref_files_json ?? "[]") as string[];
      for (const rf of refFiles) {
        const name = path.basename(rf);
        const stillUsed = this.db
          .query(`SELECT 1 FROM generations WHERE ref_files_json LIKE ? LIMIT 1`)
          .get(`%"${name}"%`);
        if (!stillUsed) {
          const rp = path.join(this.refsDir, name);
          if (fs.existsSync(rp)) fs.unlinkSync(rp);
        }
      }
    } catch {
      // ignore cleanup error
    }
    this.emit("deleted", id, false);
    return true;
  }
}

function mapRow(r: Record<string, unknown>): HistoryRecord {
  return {
    id: String(r.id),
    source: r.source as HistoryRecord["source"],
    model: String(r.model),
    backend: String(r.backend),
    workerId: r.worker_id ? String(r.worker_id) : null,
    prompt: String(r.prompt),
    negativePrompt: r.negative_prompt ? String(r.negative_prompt) : null,
    width: Number(r.width),
    height: Number(r.height),
    steps: r.steps !== null && r.steps !== undefined ? Number(r.steps) : null,
    seed: r.seed !== null && r.seed !== undefined ? Number(r.seed) : null,
    batch: Number(r.batch ?? 1),
    refCount: Number(r.ref_count ?? 0),
    refFiles: JSON.parse(String(r.ref_files_json ?? "[]")),
    favorite: Boolean(r.favorite),
    files: JSON.parse(String(r.files_json ?? "[]")),
    items: (() => {
      try {
        const parsed = JSON.parse(String(r.items_json ?? "[]"));
        return Array.isArray(parsed) ? (parsed as HistoryItemMeta[]) : [];
      } catch {
        return [];
      }
    })(),
    timings: r.timings_json ? (JSON.parse(String(r.timings_json)) as StageTimings) : null,
    status: r.status as HistoryRecord["status"],
    errorMessage: r.error_message ? String(r.error_message) : null,
    createdAt: Number(r.created_at),
    finishedAt: r.finished_at !== null && r.finished_at !== undefined ? Number(r.finished_at) : null,
  };
}
