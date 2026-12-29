import fs from "node:fs";
import path from "node:path";
import crypto from "node:crypto";
import { Database } from "bun:sqlite";
import { sharedThumbnailEngine } from "./thumb";
import { sanitizePublicError } from "./trial";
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
  ownerId: string;
  record?: HistoryRecord | null;
  ts: number;
}

export type HistoryChangeListener = (event: HistoryChangeEvent) => void;

export interface RecipeRecord {
  id: string;
  name: string;
  description: string;
  model: string;
  prompt: string;
  negativePrompt: string;
  size: string;
  steps: number | null;
  cfg: number | null;
  loraPath: string | null;
  loraScale: number | null;
  srScale: number;
  srCreativity: number;
  transparent: boolean;
  createdAt: number;
  updatedAt: number;
}

export interface BoardRecord {
  id: string;
  name: string;
  color: string;
  itemCount: number;
  createdAt: number;
}

export type StudioAssetKind = "character" | "scene" | "prop" | "style";

export interface StudioAssetRecord {
  id: string;
  name: string;
  kind: StudioAssetKind;
  description: string;
  imageUrl: string;
  extraImages: string[];
  voiceId: string | null;
  promptSnippet: string;
  tags: string[];
  createdAt: number;
  updatedAt: number;
}

export interface StoryboardShot {
  id: string;
  title: string;
  prompt: string;
  durationSec: number;
  assetIds: string[];
  voiceId?: string | null;
  dialogue?: string;
  firstFrameUrl?: string | null;
  videoUrl?: string | null;
  audioUrl?: string | null;
  status: "draft" | "keyframe" | "rendered";
}

export interface LoraOverrideRecord {
  loraId: string;
  coverUrl: string | null;
  customScale: number | null;
  notes: string;
  triggerWords: string[];
  updatedAt: number;
}

export interface ProjectRecord {
  id: string;
  name: string;
  series: string;
  description: string;
  aspectRatio: string;
  defaultModel: string;
  shots: StoryboardShot[];
  createdAt: number;
  updatedAt: number;
}

export interface HistoryListFilters {
  ownerId?: string;
  boardId?: string;
  favorite?: boolean;
  model?: string;
  source?: string;
  lora?: string;
}

export interface HistoryRecord {
  id: string;
  ownerId: string;
  parentId: string | null;
  source: "openai_gen" | "openai_edit" | "studio" | "video" | "cutout" | "upscale" | "tts";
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
  loraPath: string | null;
  loraScale: number | null;
  refCount: number;
  refFiles: string[];
  favorite: boolean;
  boardIds: string[];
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
  private readonly dashboardCache = new Map<string, { ts: number; data: unknown }>();

  get database(): Database {
    return this.db;
  }

  subscribe(listener: HistoryChangeListener): () => void {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  }

  private emit(type: HistoryChangeType, id: string, includeRecord = true, ownerIdOverride?: string): void {
    this.dashboardCache.clear();
    if (this.listeners.size === 0) return;
    const record = includeRecord ? this.getById(id) : null;
    const ownerId = ownerIdOverride ?? record?.ownerId ?? "admin";
    const event: HistoryChangeEvent = { type, id, ownerId, record, ts: Date.now() };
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
        media_pruned INTEGER NOT NULL DEFAULT 0,
        timings_json TEXT,
        status TEXT NOT NULL DEFAULT 'running',
        error_message TEXT,
        created_at INTEGER NOT NULL,
        finished_at INTEGER
      );
      CREATE INDEX IF NOT EXISTS idx_generations_created ON generations(created_at DESC);
      CREATE TABLE IF NOT EXISTS optimizer_usage (
        id TEXT PRIMARY KEY,
        model TEXT NOT NULL,
        prompt_tokens INTEGER NOT NULL DEFAULT 0,
        completion_tokens INTEGER NOT NULL DEFAULT 0,
        reasoning_tokens INTEGER NOT NULL DEFAULT 0,
        cache_hit_tokens INTEGER NOT NULL DEFAULT 0,
        cache_miss_tokens INTEGER NOT NULL DEFAULT 0,
        total_tokens INTEGER NOT NULL DEFAULT 0,
        ref_count INTEGER NOT NULL DEFAULT 0,
        duration_ms INTEGER NOT NULL DEFAULT 0,
        cost_cny REAL NOT NULL DEFAULT 0,
        status TEXT NOT NULL DEFAULT 'done',
        error_message TEXT,
        created_at INTEGER NOT NULL
      );
      CREATE INDEX IF NOT EXISTS idx_optimizer_usage_created ON optimizer_usage(created_at DESC);
      CREATE TABLE IF NOT EXISTS cutout_usage (
        id TEXT PRIMARY KEY,
        worker_id TEXT,
        model TEXT NOT NULL,
        width INTEGER NOT NULL DEFAULT 0,
        height INTEGER NOT NULL DEFAULT 0,
        infer_ms INTEGER NOT NULL DEFAULT 0,
        wall_ms INTEGER NOT NULL DEFAULT 0,
        status TEXT NOT NULL DEFAULT 'done',
        created_at INTEGER NOT NULL
      );
      CREATE INDEX IF NOT EXISTS idx_cutout_usage_created ON cutout_usage(created_at DESC);
      CREATE TABLE IF NOT EXISTS recipes (
        id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        description TEXT NOT NULL DEFAULT '',
        model TEXT NOT NULL,
        prompt TEXT NOT NULL DEFAULT '',
        negative_prompt TEXT NOT NULL DEFAULT '',
        size TEXT NOT NULL DEFAULT '1024x1024',
        steps INTEGER,
        cfg REAL,
        lora_path TEXT,
        lora_scale REAL,
        sr_scale INTEGER NOT NULL DEFAULT 0,
        sr_creativity INTEGER NOT NULL DEFAULT 4,
        transparent INTEGER NOT NULL DEFAULT 0,
        created_at INTEGER NOT NULL,
        updated_at INTEGER NOT NULL
      );
      CREATE INDEX IF NOT EXISTS idx_recipes_updated ON recipes(updated_at DESC);
      CREATE TABLE IF NOT EXISTS boards (
        id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        color TEXT NOT NULL DEFAULT '#4F6EF7',
        created_at INTEGER NOT NULL
      );
      CREATE TABLE IF NOT EXISTS board_items (
        board_id TEXT NOT NULL,
        generation_id TEXT NOT NULL,
        added_at INTEGER NOT NULL,
        PRIMARY KEY (board_id, generation_id)
      );
      CREATE INDEX IF NOT EXISTS idx_board_items_gen ON board_items(generation_id);
      CREATE TABLE IF NOT EXISTS studio_assets (
        id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        kind TEXT NOT NULL DEFAULT 'character',
        description TEXT NOT NULL DEFAULT '',
        image_url TEXT NOT NULL,
        extra_images_json TEXT NOT NULL DEFAULT '[]',
        voice_id TEXT,
        prompt_snippet TEXT NOT NULL DEFAULT '',
        tags_json TEXT NOT NULL DEFAULT '[]',
        created_at INTEGER NOT NULL,
        updated_at INTEGER NOT NULL
      );
      CREATE INDEX IF NOT EXISTS idx_studio_assets_updated ON studio_assets(updated_at DESC);
      CREATE TABLE IF NOT EXISTS studio_projects (
        id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        series TEXT NOT NULL DEFAULT '',
        description TEXT NOT NULL DEFAULT '',
        aspect_ratio TEXT NOT NULL DEFAULT '16:9',
        default_model TEXT NOT NULL DEFAULT 'qwen-image-2.1-turbo',
        shots_json TEXT NOT NULL DEFAULT '[]',
        created_at INTEGER NOT NULL,
        updated_at INTEGER NOT NULL
      );
      CREATE INDEX IF NOT EXISTS idx_studio_projects_updated ON studio_projects(updated_at DESC);
      CREATE TABLE IF NOT EXISTS lora_overrides (
        lora_id TEXT PRIMARY KEY,
        cover_url TEXT,
        custom_scale REAL,
        notes TEXT NOT NULL DEFAULT '',
        trigger_words_json TEXT NOT NULL DEFAULT '[]',
        updated_at INTEGER NOT NULL
      );
      CREATE TABLE IF NOT EXISTS media_files (
        bucket TEXT NOT NULL,
        filename TEXT NOT NULL,
        owner_id TEXT NOT NULL DEFAULT 'admin',
        created_at INTEGER NOT NULL,
        PRIMARY KEY (bucket, filename)
      );
      CREATE INDEX IF NOT EXISTS idx_media_files_owner ON media_files(owner_id);
    `);
    const ensureColumn = (table: string, colName: string, ddl: string) => {
      const info = this.db.query(`PRAGMA table_info(${table})`).all() as Array<{ name: string }>;
      if (!info.some((c) => c.name === colName)) {
        this.db.exec(`ALTER TABLE ${table} ADD COLUMN ${ddl}`);
      }
    };
    // Safe migration for existing SQLite databases
    ensureColumn("generations", "ref_files_json", "ref_files_json TEXT NOT NULL DEFAULT '[]'");
    ensureColumn("generations", "favorite", "favorite INTEGER NOT NULL DEFAULT 0");
    ensureColumn("generations", "worker_id", "worker_id TEXT");
    ensureColumn("generations", "items_json", "items_json TEXT NOT NULL DEFAULT '[]'");
    ensureColumn("generations", "media_pruned", "media_pruned INTEGER NOT NULL DEFAULT 0");
    ensureColumn("generations", "lora_path", "lora_path TEXT");
    ensureColumn("generations", "lora_scale", "lora_scale REAL");
    ensureColumn("generations", "parent_id", "parent_id TEXT");
    ensureColumn("generations", "owner_id", "owner_id TEXT NOT NULL DEFAULT 'admin'");
    ensureColumn("recipes", "owner_id", "owner_id TEXT NOT NULL DEFAULT 'admin'");
    ensureColumn("boards", "owner_id", "owner_id TEXT NOT NULL DEFAULT 'admin'");
    ensureColumn("studio_assets", "owner_id", "owner_id TEXT NOT NULL DEFAULT 'admin'");
    ensureColumn("studio_projects", "series", "series TEXT NOT NULL DEFAULT ''");
    ensureColumn("studio_projects", "owner_id", "owner_id TEXT NOT NULL DEFAULT 'admin'");
    this.db.exec(`CREATE INDEX IF NOT EXISTS idx_generations_parent ON generations(parent_id)`);
    this.db.exec(`CREATE INDEX IF NOT EXISTS idx_generations_owner_created ON generations(owner_id, created_at DESC)`);
    this.db.exec(`CREATE INDEX IF NOT EXISTS idx_recipes_owner ON recipes(owner_id, updated_at DESC)`);
    this.db.exec(`CREATE INDEX IF NOT EXISTS idx_boards_owner ON boards(owner_id, created_at ASC)`);
    this.db.exec(`CREATE INDEX IF NOT EXISTS idx_studio_assets_owner ON studio_assets(owner_id, updated_at DESC)`);
    this.db.exec(`CREATE INDEX IF NOT EXISTS idx_studio_projects_owner ON studio_projects(owner_id, updated_at DESC)`);
    // Recover any stale running jobs left over from an unexpected process crash
    this.db
      .query(`UPDATE generations SET status = 'error', error_message = 'Interrupted by server restart', finished_at = ? WHERE status = 'running'`)
      .run(Date.now());
  }

  registerMediaFile(bucket: "static" | "refs", filename: string, ownerId = "admin"): void {
    const base = path.basename(filename.trim());
    if (!base) return;
    this.db
      .query(
        `INSERT OR IGNORE INTO media_files (bucket, filename, owner_id, created_at)
         VALUES (?, ?, ?, ?)`
      )
      .run(bucket, base, ownerId || "admin", Date.now());
  }

  canAccessMediaFile(bucket: "static" | "refs", filename: string, ownerId: string, isAdmin: boolean): boolean {
    if (isAdmin) return true;
    const base = path.basename(filename.trim());
    if (!base || !ownerId) return false;
    const row = this.db
      .query(`SELECT owner_id FROM media_files WHERE bucket = ? AND filename = ?`)
      .get(bucket, base) as { owner_id: string } | null;
    if (row) {
      return row.owner_id === ownerId;
    }
    // Fallback for pre-migration records: allow only if an owned generation references this file
    const col = bucket === "refs" ? "ref_files_json" : "files_json";
    const owned = this.db
      .query(`SELECT 1 FROM generations WHERE owner_id = ? AND ${col} LIKE ? LIMIT 1`)
      .get(ownerId, `%"${base}"%`);
    return Boolean(owned);
  }

  saveRefBuffers(buffers: Buffer[], ownerId = "admin"): string[] {
    const names: string[] = [];
    const ownerTag =
      ownerId && ownerId !== "admin"
        ? `${crypto.createHash("sha256").update(ownerId, "utf8").digest("hex").slice(0, 8)}-`
        : "";
    for (const buf of buffers) {
      let ext = "png";
      if (buf.length >= 3 && buf[0] === 0xff && buf[1] === 0xd8 && buf[2] === 0xff) ext = "jpg";
      else if (buf.length >= 12 && buf.subarray(0, 4).toString("ascii") === "RIFF" && buf.subarray(8, 12).toString("ascii") === "WEBP") ext = "webp";
      const hash = crypto.createHash("sha256").update(buf).digest("hex").slice(0, 16);
      const name = `ref-${ownerTag}${hash}.${ext}`;
      const fullPath = path.join(this.refsDir, name);
      if (!fs.existsSync(fullPath)) {
        fs.writeFileSync(fullPath, buf);
      }
      this.registerMediaFile("refs", name, ownerId);
      names.push(name);
    }
    return names;
  }

  startJob(input: {
    id?: string;
    ownerId?: string;
    parentId?: string;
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
    loraPath?: string;
    loraScale?: number;
    refCount: number;
    refFiles?: string[];
  }): string {
    const id = input.id?.trim() || crypto.randomUUID();
    const ownerId = input.ownerId?.trim() || "admin";
    const storedLoraPath = input.loraPath ? path.basename(input.loraPath) : null;
    const storedLoraScale = storedLoraPath && typeof input.loraScale === "number" && Number.isFinite(input.loraScale)
      ? input.loraScale
      : null;
    const storedParentId = input.parentId?.trim() || null;
    this.db
      .query(
        `INSERT OR REPLACE INTO generations
         (id, owner_id, parent_id, source, model, backend, worker_id, prompt, negative_prompt, width, height, steps, seed, batch, lora_path, lora_scale, ref_count, ref_files_json, status, created_at)
         VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'running', ?)`
      )
      .run(
        id,
        ownerId,
        storedParentId,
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
        storedLoraPath,
        storedLoraScale,
        input.refCount,
        JSON.stringify(input.refFiles ?? []),
        Date.now()
      );
    for (const rf of input.refFiles ?? []) {
      this.registerMediaFile("refs", rf, ownerId);
    }
    this.emit("created", id, true, ownerId);
    return id;
  }

  private getBoardIdsForGeneration(generationId: string): string[] {
    const rows = this.db
      .query(`SELECT board_id FROM board_items WHERE generation_id = ?`)
      .all(generationId) as Array<{ board_id: string }>;
    return rows.map((r) => r.board_id);
  }

  private attachBoardIds(records: HistoryRecord[]): HistoryRecord[] {
    if (records.length === 0) return records;
    const ids = records.map((r) => r.id);
    const placeholders = ids.map(() => "?").join(",");
    const rows = this.db
      .query(`SELECT board_id, generation_id FROM board_items WHERE generation_id IN (${placeholders})`)
      .all(...ids) as Array<{ board_id: string; generation_id: string }>;
    const map = new Map<string, string[]>();
    for (const row of rows) {
      const arr = map.get(row.generation_id) ?? [];
      arr.push(row.board_id);
      map.set(row.generation_id, arr);
    }
    for (const rec of records) {
      rec.boardIds = map.get(rec.id) ?? [];
    }
    return records;
  }

  getById(id: string, ownerId?: string): HistoryRecord | null {
    const row = ownerId
      ? (this.db.query(`SELECT * FROM generations WHERE id = ? AND owner_id = ?`).get(id, ownerId) as Record<string, unknown> | null)
      : (this.db.query(`SELECT * FROM generations WHERE id = ?`).get(id) as Record<string, unknown> | null);
    if (!row) return null;
    const rec = mapRow(row);
    rec.boardIds = this.getBoardIdsForGeneration(rec.id);
    return rec;
  }

  findByOutputFile(filename: string): HistoryRecord | null {
    const base = path.basename(filename.trim());
    if (!base) return null;
    const row = this.db
      .query(`SELECT * FROM generations WHERE media_pruned = 0 AND files_json LIKE ? ORDER BY created_at DESC LIMIT 1`)
      .get(`%"${base}"%`) as Record<string, unknown> | null;
    if (!row) return null;
    const rec = mapRow(row);
    rec.boardIds = this.getBoardIdsForGeneration(rec.id);
    return rec;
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
    let prunedCount = 0;
    // Prune media files in batches while keeping SQLite rows intact so dashboard/cluster analytics never regress.
    while (used > targetBytes) {
      const candidates = this.db
        .query(
          `SELECT id, files_json, ref_files_json FROM generations
           WHERE media_pruned = 0 AND favorite = 0 AND status != 'running'
           ORDER BY created_at ASC LIMIT 200`
        )
        .all() as Array<{ id: string; files_json: string; ref_files_json: string }>;
      if (candidates.length === 0) break;

      for (const row of candidates) {
        if (used <= targetBytes) break;
        const freed = this.pruneRecordMedia(row.id, row.files_json, row.ref_files_json);
        used = Math.max(0, used - freed);
        prunedCount++;
      }
    }
    return prunedCount;
  }

  private unlinkWithSize(filePath: string): number {
    try {
      if (!fs.existsSync(filePath)) return 0;
      const size = fs.statSync(filePath).size;
      fs.unlinkSync(filePath);
      return size;
    } catch {
      return 0;
    }
  }

  private cleanupRecordFiles(filesJson?: string, refFilesJson?: string): number {
    let freed = 0;
    try {
      const files = JSON.parse(filesJson ?? "[]") as string[];
      for (const f of files) {
        const base = path.basename(f);
        freed += this.unlinkWithSize(path.join(this.staticDir, base));
        freed += this.unlinkWithSize(path.join(this.staticDir, "thumbs", `${base}.webp`));
        freed += this.unlinkWithSize(path.join(this.staticDir, "thumbs", `${base}.jpg`));
      }
      const refFiles = JSON.parse(refFilesJson ?? "[]") as string[];
      for (const rf of refFiles) {
        const name = path.basename(rf);
        const stillUsed = this.db
          .query(`SELECT 1 FROM generations WHERE media_pruned = 0 AND ref_files_json LIKE ? LIMIT 1`)
          .get(`%"${name}"%`);
        if (!stillUsed) {
          freed += this.unlinkWithSize(path.join(this.refsDir, name));
          freed += this.unlinkWithSize(path.join(this.staticDir, "thumbs", `refs_${name}.webp`));
          freed += this.unlinkWithSize(path.join(this.staticDir, "thumbs", `refs_${name}.jpg`));
        }
      }
    } catch {
      // ignore cleanup error
    }
    return freed;
  }

  private pruneRecordMedia(id: string, filesJson?: string, refFilesJson?: string): number {
    // Mark pruned before deleting refs so stillUsed excludes this row and analytics rows stay intact.
    this.db.query(`UPDATE generations SET media_pruned = 1 WHERE id = ?`).run(id);
    const freed = this.cleanupRecordFiles(filesJson, refFilesJson);
    this.emit("deleted", id, false);
    return freed;
  }

  toggleFavorite(id: string, ownerId?: string): boolean | null {
    const row = ownerId
      ? (this.db.query(`SELECT favorite, owner_id FROM generations WHERE id = ? AND owner_id = ?`).get(id, ownerId) as { favorite?: number; owner_id?: string } | null)
      : (this.db.query(`SELECT favorite, owner_id FROM generations WHERE id = ?`).get(id) as { favorite?: number; owner_id?: string } | null);
    if (!row) return null;
    const next = row.favorite ? 0 : 1;
    this.db.query(`UPDATE generations SET favorite = ? WHERE id = ?`).run(next, id);
    this.emit("favorite", id, true, row.owner_id ?? "admin");
    return next === 1;
  }

  assignJobWorker(id: string, workerId: string): void {
    if (!id || !workerId) return;
    // Batch items pass `${historyId}:${index}` as jobId; strip sub-job suffix so SQLite row matches.
    const baseId = id.includes(":") ? id.slice(0, id.indexOf(":")) : id;
    this.db
      .query(`UPDATE generations SET worker_id = ? WHERE id = ?`)
      .run(workerId, baseId);
    this.emit("worker_assigned", baseId);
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
    const ownerRow = this.db.query(`SELECT owner_id FROM generations WHERE id = ?`).get(id) as { owner_id?: string } | null;
    const ownerId = ownerRow?.owner_id ?? "admin";
    for (const f of files) {
      this.registerMediaFile("static", f, ownerId);
    }
    this.emit("progress", id, true, ownerId);
  }

  completeJob(
    id: string,
    files: string[],
    timings: StageTimings,
    workerId?: string,
    items?: HistoryItemMeta[],
    finalMeta?: { width?: number; height?: number; backend?: string }
  ): void {
    const itemsJson = items ? JSON.stringify(items) : null;
    const firstSeed = items && items.length > 0 && Number.isFinite(items[0].seed) ? items[0].seed : null;
    const finalW = finalMeta?.width && Number.isFinite(finalMeta.width) && finalMeta.width > 0 ? Math.round(finalMeta.width) : null;
    const finalH = finalMeta?.height && Number.isFinite(finalMeta.height) && finalMeta.height > 0 ? Math.round(finalMeta.height) : null;
    const finalBackend = finalMeta?.backend?.trim() || null;
    if (workerId) {
      this.db
        .query(
          `UPDATE generations
           SET status = 'done', files_json = ?, timings_json = ?, worker_id = ?, finished_at = ?,
               items_json = COALESCE(?, items_json), seed = COALESCE(seed, ?),
               width = COALESCE(?, width), height = COALESCE(?, height), backend = COALESCE(?, backend)
           WHERE id = ?`
        )
        .run(
          JSON.stringify(files),
          JSON.stringify(timings),
          workerId,
          Date.now(),
          itemsJson,
          firstSeed,
          finalW,
          finalH,
          finalBackend,
          id
        );
    } else {
      this.db
        .query(
          `UPDATE generations
           SET status = 'done', files_json = ?, timings_json = ?, finished_at = ?,
               items_json = COALESCE(?, items_json), seed = COALESCE(seed, ?),
               width = COALESCE(?, width), height = COALESCE(?, height), backend = COALESCE(?, backend)
           WHERE id = ?`
        )
        .run(
          JSON.stringify(files),
          JSON.stringify(timings),
          Date.now(),
          itemsJson,
          firstSeed,
          finalW,
          finalH,
          finalBackend,
          id
        );
    }
    const ownerRow = this.db.query(`SELECT owner_id FROM generations WHERE id = ?`).get(id) as { owner_id?: string } | null;
    const ownerId = ownerRow?.owner_id ?? "admin";
    for (const f of files) {
      this.registerMediaFile("static", f, ownerId);
    }
    sharedThumbnailEngine.warmFilesAsync(this.staticDir, files, "static");
    this.emit("completed", id, true, ownerId);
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

  private buildFilterClauses(query?: string, filters?: HistoryListFilters): { where: string; params: Array<string | number> } {
    const clauses: string[] = ["g.media_pruned = 0"];
    const params: Array<string | number> = [];
    if (filters?.ownerId?.trim()) {
      clauses.push("g.owner_id = ?");
      params.push(filters.ownerId.trim());
    }
    if (query?.trim()) {
      const like = `%${query.trim()}%`;
      clauses.push("(g.prompt LIKE ? OR g.model LIKE ? OR g.source LIKE ? OR COALESCE(g.lora_path, '') LIKE ?)");
      params.push(like, like, like, like);
    }
    if (filters?.favorite) {
      clauses.push("g.favorite = 1");
    }
    if (filters?.model?.trim()) {
      clauses.push("g.model = ?");
      params.push(filters.model.trim());
    }
    if (filters?.source?.trim()) {
      clauses.push("g.source = ?");
      params.push(filters.source.trim());
    }
    if (filters?.lora?.trim()) {
      if (filters.lora === "__any__") {
        clauses.push("g.lora_path IS NOT NULL AND g.lora_path != ''");
      } else {
        clauses.push("g.lora_path = ?");
        params.push(filters.lora.trim());
      }
    }
    if (filters?.boardId?.trim()) {
      clauses.push("EXISTS (SELECT 1 FROM board_items bi WHERE bi.board_id = ? AND bi.generation_id = g.id)");
      params.push(filters.boardId.trim());
    }
    return { where: clauses.join(" AND "), params };
  }

  list(limit = 100, offset = 0, query?: string, filters?: HistoryListFilters): HistoryRecord[] {
    const safeLimit = Math.max(1, Math.min(500, Number.isFinite(limit) ? Math.trunc(limit) : 100));
    const safeOffset = Math.max(0, Number.isFinite(offset) ? Math.trunc(offset) : 0);
    const { where, params } = this.buildFilterClauses(query, filters);
    const rows = this.db
      .query(`SELECT g.* FROM generations g WHERE ${where} ORDER BY g.created_at DESC LIMIT ? OFFSET ?`)
      .all(...params, safeLimit, safeOffset) as Record<string, unknown>[];
    return this.attachBoardIds(rows.map(mapRow));
  }

  count(query?: string, filters?: HistoryListFilters): { total: number; totalImages: number } {
    const { where, params } = this.buildFilterClauses(query, filters);
    const row = this.db
      .query(
        `SELECT
           COUNT(*) AS total,
           COALESCE(SUM(CASE WHEN g.status = 'done' THEN json_array_length(g.files_json) ELSE 0 END), 0) AS total_images
         FROM generations g
         WHERE ${where}`
      )
      .get(...params) as { total?: number; total_images?: number } | null;
    return {
      total: Number(row?.total ?? 0),
      totalImages: Number(row?.total_images ?? 0),
    };
  }

  delete(id: string, ownerId?: string): boolean {
    const row = ownerId
      ? (this.db
          .query(`SELECT files_json, ref_files_json, owner_id FROM generations WHERE id = ? AND owner_id = ?`)
          .get(id, ownerId) as { files_json?: string; ref_files_json?: string; owner_id?: string } | null)
      : (this.db
          .query(`SELECT files_json, ref_files_json, owner_id FROM generations WHERE id = ?`)
          .get(id) as { files_json?: string; ref_files_json?: string; owner_id?: string } | null);
    if (!row) return false;
    // Delete DB row first so a DB failure never leaves broken file links
    this.db.query(`DELETE FROM board_items WHERE generation_id = ?`).run(id);
    this.db.query(`DELETE FROM generations WHERE id = ?`).run(id);
    try {
      const files = JSON.parse(row.files_json ?? "[]") as string[];
      for (const f of files) {
        this.db.query(`DELETE FROM media_files WHERE bucket = 'static' AND filename = ?`).run(path.basename(f));
      }
    } catch {
      // ignore malformed json
    }
    this.cleanupRecordFiles(row.files_json, row.ref_files_json);
    this.emit("deleted", id, false, row.owner_id ?? "admin");
    return true;
  }

  purgeOwnerData(ownerId: string): { deletedGenerations: number; deletedFiles: number } {
    if (!ownerId || ownerId === "admin") {
      return { deletedGenerations: 0, deletedFiles: 0 };
    }
    const genRows = this.db
      .query(`SELECT id, files_json, ref_files_json FROM generations WHERE owner_id = ?`)
      .all(ownerId) as Array<{ id: string; files_json: string; ref_files_json: string }>;
    const mediaRows = this.db
      .query(`SELECT bucket, filename FROM media_files WHERE owner_id = ?`)
      .all(ownerId) as Array<{ bucket: string; filename: string }>;

    const tx = this.db.transaction(() => {
      this.db
        .query(`DELETE FROM board_items WHERE generation_id IN (SELECT id FROM generations WHERE owner_id = ?)`)
        .run(ownerId);
      this.db
        .query(`DELETE FROM board_items WHERE board_id IN (SELECT id FROM boards WHERE owner_id = ?)`)
        .run(ownerId);
      this.db.query(`DELETE FROM generations WHERE owner_id = ?`).run(ownerId);
      this.db.query(`DELETE FROM recipes WHERE owner_id = ?`).run(ownerId);
      this.db.query(`DELETE FROM boards WHERE owner_id = ?`).run(ownerId);
      this.db.query(`DELETE FROM studio_assets WHERE owner_id = ?`).run(ownerId);
      this.db.query(`DELETE FROM studio_projects WHERE owner_id = ?`).run(ownerId);
      this.db.query(`DELETE FROM media_files WHERE owner_id = ?`).run(ownerId);
    });
    tx();

    let deletedFiles = 0;
    const seenStatic = new Set<string>();
    const seenRefs = new Set<string>();
    for (const m of mediaRows) {
      const base = path.basename(m.filename);
      if (m.bucket === "refs") seenRefs.add(base);
      else seenStatic.add(base);
    }
    for (const r of genRows) {
      try {
        for (const f of JSON.parse(r.files_json ?? "[]") as string[]) seenStatic.add(path.basename(f));
        for (const rf of JSON.parse(r.ref_files_json ?? "[]") as string[]) seenRefs.add(path.basename(rf));
      } catch {
        // ignore
      }
    }
    for (const f of seenStatic) {
      if (this.unlinkWithSize(path.join(this.staticDir, f)) > 0) deletedFiles++;
      this.unlinkWithSize(path.join(this.staticDir, "thumbs", `${f}.webp`));
      this.unlinkWithSize(path.join(this.staticDir, "thumbs", `${f}.jpg`));
    }
    for (const rf of seenRefs) {
      const stillUsed = this.db
        .query(`SELECT 1 FROM media_files WHERE bucket = 'refs' AND filename = ? LIMIT 1`)
        .get(rf);
      if (!stillUsed) {
        if (this.unlinkWithSize(path.join(this.refsDir, rf)) > 0) deletedFiles++;
        this.unlinkWithSize(path.join(this.staticDir, "thumbs", `refs_${rf}.webp`));
        this.unlinkWithSize(path.join(this.staticDir, "thumbs", `refs_${rf}.jpg`));
      }
    }
    this.dashboardCache.clear();
    return { deletedGenerations: genRows.length, deletedFiles };
  }

  listRecipes(ownerId?: string): RecipeRecord[] {
    const rows = ownerId
      ? (this.db
          .query(`SELECT * FROM recipes WHERE owner_id = ? ORDER BY updated_at DESC LIMIT 200`)
          .all(ownerId) as Record<string, unknown>[])
      : (this.db
          .query(`SELECT * FROM recipes ORDER BY updated_at DESC LIMIT 200`)
          .all() as Record<string, unknown>[]);
    return rows.map((r) => ({
      id: String(r.id),
      name: String(r.name),
      description: String(r.description ?? ""),
      model: String(r.model),
      prompt: String(r.prompt ?? ""),
      negativePrompt: String(r.negative_prompt ?? ""),
      size: String(r.size ?? "1024x1024"),
      steps: r.steps !== null && r.steps !== undefined ? Number(r.steps) : null,
      cfg: r.cfg !== null && r.cfg !== undefined ? Number(r.cfg) : null,
      loraPath: r.lora_path ? String(r.lora_path) : null,
      loraScale: r.lora_scale !== null && r.lora_scale !== undefined ? Number(r.lora_scale) : null,
      srScale: Number(r.sr_scale ?? 0),
      srCreativity: Number(r.sr_creativity ?? 4),
      transparent: Boolean(r.transparent),
      createdAt: Number(r.created_at),
      updatedAt: Number(r.updated_at),
    }));
  }

  saveRecipe(input: {
    id?: string;
    ownerId?: string;
    name: string;
    description?: string;
    model: string;
    prompt?: string;
    negativePrompt?: string;
    size?: string;
    steps?: number | null;
    cfg?: number | null;
    loraPath?: string | null;
    loraScale?: number | null;
    srScale?: number;
    srCreativity?: number;
    transparent?: boolean;
  }): RecipeRecord {
    const now = Date.now();
    const ownerId = input.ownerId?.trim() || "admin";
    const id = input.id?.trim() || crypto.randomUUID();
    const existing = this.db
      .query(`SELECT created_at, owner_id FROM recipes WHERE id = ?`)
      .get(id) as { created_at?: number; owner_id?: string } | null;
    if (existing && existing.owner_id && existing.owner_id !== ownerId) {
      throw new Error("Recipe not found");
    }
    const createdAt = existing?.created_at ?? now;
    const name = input.name.trim().slice(0, 80);
    if (!name) throw new Error("Recipe name is required");
    const model = input.model.trim();
    if (!model) throw new Error("Recipe model is required");
    const cleanLora = input.loraPath?.trim() ? path.basename(input.loraPath.trim()) : null;
    const srScale = input.srScale === 1 || input.srScale === 2 || input.srScale === 4 ? input.srScale : 0;
    const srCreativity =
      typeof input.srCreativity === "number" && Number.isFinite(input.srCreativity)
        ? Math.max(0, Math.min(8, Math.round(input.srCreativity)))
        : 4;
    this.db
      .query(
        `INSERT OR REPLACE INTO recipes
         (id, owner_id, name, description, model, prompt, negative_prompt, size, steps, cfg, lora_path, lora_scale, sr_scale, sr_creativity, transparent, created_at, updated_at)
         VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`
      )
      .run(
        id,
        ownerId,
        name,
        (input.description ?? "").trim().slice(0, 240),
        model,
        (input.prompt ?? "").trim(),
        (input.negativePrompt ?? "").trim(),
        (input.size ?? "1024x1024").trim(),
        typeof input.steps === "number" && Number.isFinite(input.steps) ? Math.trunc(input.steps) : null,
        typeof input.cfg === "number" && Number.isFinite(input.cfg) ? input.cfg : null,
        cleanLora,
        cleanLora && typeof input.loraScale === "number" && Number.isFinite(input.loraScale) ? input.loraScale : null,
        srScale,
        srCreativity,
        input.transparent ? 1 : 0,
        createdAt,
        now
      );
    return this.listRecipes(ownerId).find((r) => r.id === id)!;
  }

  deleteRecipe(id: string, ownerId?: string): boolean {
    const res = ownerId
      ? this.db.query(`DELETE FROM recipes WHERE id = ? AND owner_id = ?`).run(id, ownerId)
      : this.db.query(`DELETE FROM recipes WHERE id = ?`).run(id);
    return res.changes > 0;
  }

  listBoards(ownerId?: string): BoardRecord[] {
    const rows = ownerId
      ? (this.db
          .query(
            `SELECT b.id, b.name, b.color, b.created_at,
                    COUNT(g.id) AS item_count
             FROM boards b
             LEFT JOIN board_items bi ON bi.board_id = b.id
             LEFT JOIN generations g ON g.id = bi.generation_id AND g.media_pruned = 0 AND g.owner_id = b.owner_id
             WHERE b.owner_id = ?
             GROUP BY b.id
             ORDER BY b.created_at ASC`
          )
          .all(ownerId) as Array<{ id: string; name: string; color: string; created_at: number; item_count: number }>)
      : (this.db
          .query(
            `SELECT b.id, b.name, b.color, b.created_at,
                    COUNT(g.id) AS item_count
             FROM boards b
             LEFT JOIN board_items bi ON bi.board_id = b.id
             LEFT JOIN generations g ON g.id = bi.generation_id AND g.media_pruned = 0
             GROUP BY b.id
             ORDER BY b.created_at ASC`
          )
          .all() as Array<{ id: string; name: string; color: string; created_at: number; item_count: number }>);
    return rows.map((r) => ({
      id: r.id,
      name: r.name,
      color: r.color || "#4F6EF7",
      itemCount: Number(r.item_count ?? 0),
      createdAt: Number(r.created_at),
    }));
  }

  createBoard(name: string, color?: string, ownerId = "admin"): BoardRecord {
    const trimmed = name.trim().slice(0, 60);
    if (!trimmed) throw new Error("Board name is required");
    const safeColor = color && /^#[0-9a-fA-F]{6}$/.test(color.trim()) ? color.trim() : "#4F6EF7";
    const id = crypto.randomUUID();
    const now = Date.now();
    this.db
      .query(`INSERT INTO boards (id, owner_id, name, color, created_at) VALUES (?, ?, ?, ?, ?)`)
      .run(id, ownerId || "admin", trimmed, safeColor, now);
    return { id, name: trimmed, color: safeColor, itemCount: 0, createdAt: now };
  }

  deleteBoard(id: string, ownerId?: string): boolean {
    if (ownerId) {
      const own = this.db.query(`SELECT 1 FROM boards WHERE id = ? AND owner_id = ?`).get(id, ownerId);
      if (!own) return false;
    }
    this.db.query(`DELETE FROM board_items WHERE board_id = ?`).run(id);
    const res = ownerId
      ? this.db.query(`DELETE FROM boards WHERE id = ? AND owner_id = ?`).run(id, ownerId)
      : this.db.query(`DELETE FROM boards WHERE id = ?`).run(id);
    return res.changes > 0;
  }

  addToBoard(boardId: string, generationId: string, ownerId?: string): boolean {
    const board = ownerId
      ? this.db.query(`SELECT 1 FROM boards WHERE id = ? AND owner_id = ?`).get(boardId, ownerId)
      : this.db.query(`SELECT 1 FROM boards WHERE id = ?`).get(boardId);
    const gen = ownerId
      ? this.db.query(`SELECT 1 FROM generations WHERE id = ? AND owner_id = ?`).get(generationId, ownerId)
      : this.db.query(`SELECT 1 FROM generations WHERE id = ?`).get(generationId);
    if (!board || !gen) return false;
    this.db
      .query(`INSERT OR IGNORE INTO board_items (board_id, generation_id, added_at) VALUES (?, ?, ?)`)
      .run(boardId, generationId, Date.now());
    return true;
  }

  removeFromBoard(boardId: string, generationId: string, ownerId?: string): boolean {
    if (ownerId) {
      const board = this.db.query(`SELECT 1 FROM boards WHERE id = ? AND owner_id = ?`).get(boardId, ownerId);
      if (!board) return false;
    }
    const res = this.db
      .query(`DELETE FROM board_items WHERE board_id = ? AND generation_id = ?`)
      .run(boardId, generationId);
    return res.changes > 0;
  }

  getLineage(id: string, ownerId?: string): {
    targetId: string;
    ancestors: HistoryRecord[];
    current: HistoryRecord | null;
    descendants: HistoryRecord[];
  } {
    const current = this.getById(id, ownerId);
    if (!current) {
      return { targetId: id, ancestors: [], current: null, descendants: [] };
    }
    const effectiveOwner = ownerId ?? current.ownerId;
    const ancestors: HistoryRecord[] = [];
    const visited = new Set<string>([current.id]);
    let cursor: HistoryRecord | null = current;
    let depth = 0;
    while (cursor?.parentId && depth < 12) {
      if (visited.has(cursor.parentId)) break;
      const parent = this.getById(cursor.parentId, ownerId);
      if (!parent) break;
      visited.add(parent.id);
      ancestors.unshift(parent);
      cursor = parent;
      depth++;
    }

    const descendants: HistoryRecord[] = [];
    const queue: string[] = [current.id];
    while (queue.length > 0 && descendants.length < 32) {
      const parentId = queue.shift()!;
      const rows = ownerId
        ? (this.db
            .query(`SELECT * FROM generations WHERE media_pruned = 0 AND owner_id = ? AND parent_id = ? ORDER BY created_at ASC LIMIT 24`)
            .all(effectiveOwner, parentId) as Record<string, unknown>[])
        : (this.db
            .query(`SELECT * FROM generations WHERE media_pruned = 0 AND parent_id = ? ORDER BY created_at ASC LIMIT 24`)
            .all(parentId) as Record<string, unknown>[]);
      for (const row of rows) {
        const child = mapRow(row);
        if (visited.has(child.id)) continue;
        visited.add(child.id);
        descendants.push(child);
        queue.push(child.id);
      }
    }
    this.attachBoardIds(descendants);

    return {
      targetId: current.id,
      ancestors,
      current,
      descendants,
    };
  }

  getStudioAsset(id: string, ownerId?: string): StudioAssetRecord | null {
    const cleanId = id.trim();
    if (!cleanId) return null;
    const row = ownerId
      ? (this.db.query(`SELECT * FROM studio_assets WHERE id = ? AND owner_id = ?`).get(cleanId, ownerId) as Record<string, unknown> | null)
      : (this.db.query(`SELECT * FROM studio_assets WHERE id = ?`).get(cleanId) as Record<string, unknown> | null);
    return row ? mapStudioAssetRow(row) : null;
  }

  listStudioAssets(kind?: string, q?: string, ownerId?: string): StudioAssetRecord[] {
    const cleanKind = kind?.trim();
    const cleanQ = q?.trim();
    const where: string[] = [];
    const params: string[] = [];
    if (ownerId?.trim()) {
      where.push(`owner_id = ?`);
      params.push(ownerId.trim());
    }
    if (cleanKind) {
      where.push(`kind = ?`);
      params.push(cleanKind);
    }
    if (cleanQ) {
      const like = `%${cleanQ}%`;
      where.push(`(name LIKE ? OR description LIKE ? OR prompt_snippet LIKE ? OR tags_json LIKE ?)`);
      params.push(like, like, like, like);
    }
    const clause = where.length > 0 ? `WHERE ${where.join(" AND ")}` : "";
    const rows = this.db
      .query(`SELECT * FROM studio_assets ${clause} ORDER BY updated_at DESC LIMIT 300`)
      .all(...params) as Record<string, unknown>[];
    return rows.map(mapStudioAssetRow);
  }

  saveStudioAsset(input: {
    id?: string;
    ownerId?: string;
    name?: string;
    kind?: StudioAssetKind;
    description?: string;
    imageUrl?: string;
    extraImages?: string[];
    voiceId?: string | null;
    promptSnippet?: string;
    tags?: string[];
  }): StudioAssetRecord {
    const now = Date.now();
    const ownerId = input.ownerId?.trim() || "admin";
    const id = input.id?.trim() || crypto.randomUUID();
    const existingRow = this.db
      .query(`SELECT owner_id FROM studio_assets WHERE id = ?`)
      .get(id) as { owner_id?: string } | null;
    if (existingRow && existingRow.owner_id && existingRow.owner_id !== ownerId) {
      throw new Error("Asset not found");
    }
    const existing = this.getStudioAsset(id, ownerId);
    const name = (input.name !== undefined ? input.name : (existing?.name ?? "")).trim().slice(0, 60);
    if (!name) throw new Error("Asset name is required");
    const imageUrl = (input.imageUrl !== undefined ? input.imageUrl : (existing?.imageUrl ?? "")).trim();
    if (!imageUrl) throw new Error("Asset imageUrl is required");
    const validKinds = new Set<StudioAssetKind>(["character", "scene", "prop", "style"]);
    const kind: StudioAssetKind =
      input.kind !== undefined
        ? (validKinds.has(input.kind) ? input.kind : "character")
        : (existing?.kind ?? "character");
    const description =
      input.description !== undefined ? input.description.trim().slice(0, 400) : (existing?.description ?? "");
    const extraImages =
      input.extraImages !== undefined
        ? input.extraImages.filter((s) => typeof s === "string" && s.trim()).slice(0, 8)
        : (existing?.extraImages ?? []);
    const voiceId =
      input.voiceId !== undefined ? (input.voiceId?.trim() || null) : (existing?.voiceId ?? null);
    const promptSnippet =
      input.promptSnippet !== undefined
        ? input.promptSnippet.trim().slice(0, 1000)
        : (existing?.promptSnippet ?? "");
    const tags =
      input.tags !== undefined
        ? input.tags.map((t) => String(t).trim()).filter(Boolean).slice(0, 12)
        : (existing?.tags ?? []);
    this.db
      .query(
        `INSERT OR REPLACE INTO studio_assets
         (id, owner_id, name, kind, description, image_url, extra_images_json, voice_id, prompt_snippet, tags_json, created_at, updated_at)
         VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`
      )
      .run(
        id,
        ownerId,
        name,
        kind,
        description,
        imageUrl,
        JSON.stringify(extraImages),
        voiceId,
        promptSnippet,
        JSON.stringify(tags),
        existing?.createdAt ?? now,
        now
      );
    const row = this.db.query(`SELECT * FROM studio_assets WHERE id = ?`).get(id) as Record<string, unknown>;
    return mapStudioAssetRow(row);
  }

  deleteStudioAsset(id: string, ownerId?: string): boolean {
    const res = ownerId
      ? this.db.query(`DELETE FROM studio_assets WHERE id = ? AND owner_id = ?`).run(id, ownerId)
      : this.db.query(`DELETE FROM studio_assets WHERE id = ?`).run(id);
    return res.changes > 0;
  }

  getProject(id: string, ownerId?: string): ProjectRecord | null {
    const cleanId = id.trim();
    if (!cleanId) return null;
    const row = ownerId
      ? (this.db.query(`SELECT * FROM studio_projects WHERE id = ? AND owner_id = ?`).get(cleanId, ownerId) as Record<string, unknown> | null)
      : (this.db.query(`SELECT * FROM studio_projects WHERE id = ?`).get(cleanId) as Record<string, unknown> | null);
    return row ? mapProjectRow(row) : null;
  }

  listProjects(series?: string, ownerId?: string): ProjectRecord[] {
    const cleanSeries = series?.trim();
    const where: string[] = [];
    const params: string[] = [];
    if (ownerId?.trim()) {
      where.push(`owner_id = ?`);
      params.push(ownerId.trim());
    }
    if (cleanSeries) {
      where.push(`series = ?`);
      params.push(cleanSeries);
    }
    const clause = where.length > 0 ? `WHERE ${where.join(" AND ")}` : "";
    const rows = this.db
      .query(`SELECT * FROM studio_projects ${clause} ORDER BY updated_at DESC LIMIT 100`)
      .all(...params) as Record<string, unknown>[];
    return rows.map(mapProjectRow);
  }

  saveProject(input: {
    id?: string;
    ownerId?: string;
    name: string;
    series?: string;
    description?: string;
    aspectRatio?: string;
    defaultModel?: string;
    shots?: StoryboardShot[];
  }): ProjectRecord {
    const now = Date.now();
    const ownerId = input.ownerId?.trim() || "admin";
    const id = input.id?.trim() || crypto.randomUUID();
    const existing = this.db
      .query(`SELECT created_at, series, owner_id FROM studio_projects WHERE id = ?`)
      .get(id) as { created_at?: number; series?: string; owner_id?: string } | null;
    if (existing && existing.owner_id && existing.owner_id !== ownerId) {
      throw new Error("Project not found");
    }
    const name = input.name.trim().slice(0, 80);
    if (!name) throw new Error("Project name is required");
    const series =
      input.series !== undefined
        ? input.series.trim().slice(0, 60)
        : String(existing?.series ?? "");
    const shots = Array.isArray(input.shots) ? input.shots.slice(0, 60) : [];
    this.db
      .query(
        `INSERT OR REPLACE INTO studio_projects
         (id, owner_id, name, series, description, aspect_ratio, default_model, shots_json, created_at, updated_at)
         VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`
      )
      .run(
        id,
        ownerId,
        name,
        series,
        (input.description ?? "").trim().slice(0, 400),
        (input.aspectRatio ?? "16:9").trim() || "16:9",
        (input.defaultModel ?? "qwen-image-2.1-turbo").trim() || "qwen-image-2.1-turbo",
        JSON.stringify(shots),
        existing?.created_at ?? now,
        now
      );
    const row = this.db.query(`SELECT * FROM studio_projects WHERE id = ?`).get(id) as Record<string, unknown>;
    return mapProjectRow(row);
  }

  deleteProject(id: string, ownerId?: string): boolean {
    const res = ownerId
      ? this.db.query(`DELETE FROM studio_projects WHERE id = ? AND owner_id = ?`).run(id, ownerId)
      : this.db.query(`DELETE FROM studio_projects WHERE id = ?`).run(id);
    return res.changes > 0;
  }

  listLoraOverrides(): LoraOverrideRecord[] {
    const rows = this.db.query(`SELECT * FROM lora_overrides ORDER BY updated_at DESC`).all() as Record<string, unknown>[];
    return rows.map((r) => {
      let tw: string[] = [];
      try {
        const parsed = JSON.parse(String(r.trigger_words_json ?? "[]"));
        if (Array.isArray(parsed)) tw = parsed.map(String);
      } catch {
        // ignore malformed json
      }
      return {
        loraId: String(r.lora_id),
        coverUrl: r.cover_url ? String(r.cover_url) : null,
        customScale: r.custom_scale !== null && r.custom_scale !== undefined ? Number(r.custom_scale) : null,
        notes: String(r.notes ?? ""),
        triggerWords: tw,
        updatedAt: Number(r.updated_at),
      };
    });
  }

  saveLoraOverride(input: {
    loraId: string;
    coverUrl?: string | null;
    customScale?: number | null;
    notes?: string;
    triggerWords?: string[];
  }): LoraOverrideRecord {
    const loraId = path.basename(input.loraId.trim());
    if (!loraId) throw new Error("loraId is required");
    const existing = this.listLoraOverrides().find((x) => x.loraId === loraId);
    const now = Date.now();
    const coverUrl = input.coverUrl !== undefined ? (input.coverUrl?.trim() || null) : (existing?.coverUrl ?? null);
    const customScale =
      input.customScale !== undefined
        ? (typeof input.customScale === "number" && Number.isFinite(input.customScale) ? input.customScale : null)
        : (existing?.customScale ?? null);
    const notes = input.notes !== undefined ? input.notes.trim().slice(0, 400) : (existing?.notes ?? "");
    const triggerWords =
      input.triggerWords !== undefined
        ? input.triggerWords.map((s) => s.trim()).filter(Boolean).slice(0, 12)
        : (existing?.triggerWords ?? []);
    this.db
      .query(
        `INSERT OR REPLACE INTO lora_overrides (lora_id, cover_url, custom_scale, notes, trigger_words_json, updated_at)
         VALUES (?, ?, ?, ?, ?, ?)`
      )
      .run(loraId, coverUrl, customScale, notes, JSON.stringify(triggerWords), now);
    return { loraId, coverUrl, customScale, notes, triggerWords, updatedAt: now };
  }

  recordOptimizerUsage(entry: {
    model: string;
    promptTokens: number;
    completionTokens: number;
    reasoningTokens: number;
    cacheHitTokens: number;
    cacheMissTokens: number;
    totalTokens: number;
    refCount: number;
    durationMs: number;
    costCny: number;
    status: "done" | "error";
    errorMessage?: string;
  }): void {
    this.db
      .query(
        `INSERT INTO optimizer_usage (
          id, model, prompt_tokens, completion_tokens, reasoning_tokens,
          cache_hit_tokens, cache_miss_tokens, total_tokens, ref_count,
          duration_ms, cost_cny, status, error_message, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`
      )
      .run(
        crypto.randomUUID(),
        entry.model,
        Math.max(0, Math.round(entry.promptTokens)),
        Math.max(0, Math.round(entry.completionTokens)),
        Math.max(0, Math.round(entry.reasoningTokens)),
        Math.max(0, Math.round(entry.cacheHitTokens)),
        Math.max(0, Math.round(entry.cacheMissTokens)),
        Math.max(0, Math.round(entry.totalTokens)),
        Math.max(0, Math.round(entry.refCount)),
        Math.max(0, Math.round(entry.durationMs)),
        Number.isFinite(entry.costCny) ? entry.costCny : 0,
        entry.status,
        entry.errorMessage ?? null,
        Date.now()
      );
    this.dashboardCache.clear();
  }

  recordCutoutUsage(entry: {
    workerId?: string;
    model: string;
    width: number;
    height: number;
    inferMs: number;
    wallMs: number;
    status: "done" | "error";
  }): void {
    this.db
      .query(
        `INSERT INTO cutout_usage (
          id, worker_id, model, width, height, infer_ms, wall_ms, status, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)`
      )
      .run(
        crypto.randomUUID(),
        entry.workerId?.trim() || null,
        entry.model,
        Math.max(0, Math.round(entry.width)),
        Math.max(0, Math.round(entry.height)),
        Math.max(0, Math.round(entry.inferMs)),
        Math.max(0, Math.round(entry.wallMs)),
        entry.status,
        Date.now()
      );
    this.dashboardCache.clear();
  }

  getDashboardAnalytics(opts?: {
    granularity?: "day" | "week" | "month";
    range?: "7d" | "30d" | "90d" | "all";
    worker?: string;
  }) {
    const granularity = opts?.granularity === "week" || opts?.granularity === "month" ? opts.granularity : "day";
    const range = opts?.range === "7d" || opts?.range === "90d" || opts?.range === "all" ? opts.range : "30d";
    const workerFilter = (opts?.worker ?? "").trim();

    const cacheKey = `${granularity}:${range}:${workerFilter}`;
    const now = Date.now();
    const cached = this.dashboardCache.get(cacheKey);
    if (cached && now - cached.ts < 15_000) {
      return cached.data as any;
    }
    const rangeDays = range === "7d" ? 7 : range === "30d" ? 30 : range === "90d" ? 90 : 0;
    const sinceMs = rangeDays > 0 ? now - rangeDays * 86_400_000 : 0;

    const genRows = this.db
      .query(
        `SELECT id, source, model, backend, worker_id, width, height, steps, batch, ref_count,
                files_json, timings_json, status, created_at, finished_at
         FROM generations
         WHERE created_at >= ?
         ORDER BY created_at ASC`
      )
      .all(sinceMs) as Array<{
        id: string;
        source: string;
        model: string;
        backend: string;
        worker_id: string | null;
        width: number;
        height: number;
        steps: number | null;
        batch: number;
        ref_count: number;
        files_json: string;
        timings_json: string | null;
        status: string;
        created_at: number;
        finished_at: number | null;
      }>;

    const optRows = this.db
      .query(
        `SELECT model, prompt_tokens, completion_tokens, reasoning_tokens,
                cache_hit_tokens, cache_miss_tokens, total_tokens, ref_count,
                duration_ms, cost_cny, status, created_at
         FROM optimizer_usage
         WHERE created_at >= ?
         ORDER BY created_at ASC`
      )
      .all(sinceMs) as Array<{
        model: string;
        prompt_tokens: number;
        completion_tokens: number;
        reasoning_tokens: number;
        cache_hit_tokens: number;
        cache_miss_tokens: number;
        total_tokens: number;
        ref_count: number;
        duration_ms: number;
        cost_cny: number;
        status: string;
        created_at: number;
      }>;

    const cutoutRows = this.db
      .query(
        `SELECT worker_id, model, width, height, infer_ms, wall_ms, status, created_at
         FROM cutout_usage
         WHERE created_at >= ?
         ORDER BY created_at ASC`
      )
      .all(sinceMs) as Array<{
        worker_id: string | null;
        model: string;
        width: number;
        height: number;
        infer_ms: number;
        wall_ms: number;
        status: string;
        created_at: number;
      }>;

    const pad2 = (n: number) => String(n).padStart(2, "0");
    const toBucket = (ts: number): { key: string; label: string } => {
      const d = new Date(ts);
      const y = d.getFullYear();
      const m = pad2(d.getMonth() + 1);
      const day = pad2(d.getDate());
      if (granularity === "month") {
        return { key: `${y}-${m}`, label: `${y}-${m}` };
      }
      if (granularity === "week") {
        const wd = (d.getDay() + 6) % 7; // Monday = 0
        const mon = new Date(d.getFullYear(), d.getMonth(), d.getDate() - wd);
        const wk = `${mon.getFullYear()}-${pad2(mon.getMonth() + 1)}-${pad2(mon.getDate())}`;
        return { key: wk, label: `${pad2(mon.getMonth() + 1)}/${pad2(mon.getDate())}周` };
      }
      return { key: `${y}-${m}-${day}`, label: `${m}-${day}` };
    };

    const percentile = (arr: number[], p: number): number => {
      if (arr.length === 0) return 0;
      const sorted = [...arr].sort((a, b) => a - b);
      const idx = Math.min(sorted.length - 1, Math.max(0, Math.ceil((p / 100) * sorted.length) - 1));
      return Math.round(sorted[idx]);
    };
    const avg = (arr: number[]): number =>
      arr.length === 0 ? 0 : Math.round(arr.reduce((a, b) => a + b, 0) / arr.length);

    const filterNodeList = (list: string[]): string[] =>
      list.filter((s) => s.length > 0 && s.toLowerCase() !== "local");

    const resolveNodeNames = (workerId: string | null, backend: string): string[] => {
      const raw = (workerId ?? "").trim();
      if (raw) {
        return filterNodeList(raw.split("+").map((s) => s.trim()));
      }
      const b = String(backend || "");
      const splitIdx = b.indexOf("split(");
      if (splitIdx >= 0) {
        const colon = b.indexOf(":", splitIdx);
        if (colon >= 0) {
          return filterNodeList(b.slice(colon + 1).split("->").map((s) => s.trim()));
        }
      }
      const atIdx = b.indexOf("@");
      if (atIdx >= 0 && atIdx < b.length - 1) {
        return filterNodeList([b.slice(atIdx + 1).trim()]);
      }
      return [];
    };

    // Default reference commercial API prices (CNY)
    const pricing = {
      t2iCny: 0.2,
      editCny: 0.35,
      cutoutCny: 0.05,
      usdRate: 7.25,
    };

    // Build per-node map across ALL rows in time range (so node comparison & filter dropdown are always complete)
    interface NodeAcc {
      nodeId: string;
      jobs: number;
      doneJobs: number;
      failedJobs: number;
      images: number;
      t2iImages: number;
      editImages: number;
      t2iCredit: number;
      editCredit: number;
      cutoutCount: number;
      wallSamples: number[];
      inferSamples: number[];
      queueSamples: number[];
      encodeComputeMs: number;
      denoiseComputeMs: number;
      cutoutComputeMs: number;
      estValueCny: number;
    }
    const nodeMap = new Map<string, NodeAcc>();
    const getNodeAcc = (nodeId: string): NodeAcc => {
      let n = nodeMap.get(nodeId);
      if (!n) {
        n = {
          nodeId,
          jobs: 0,
          doneJobs: 0,
          failedJobs: 0,
          images: 0,
          t2iImages: 0,
          editImages: 0,
          t2iCredit: 0,
          editCredit: 0,
          cutoutCount: 0,
          wallSamples: [],
          inferSamples: [],
          queueSamples: [],
          encodeComputeMs: 0,
          denoiseComputeMs: 0,
          cutoutComputeMs: 0,
          estValueCny: 0,
        };
        nodeMap.set(nodeId, n);
      }
      return n;
    };

    // Pre-bucket map for time series
    interface BucketAcc {
      bucket: string;
      label: string;
      jobs: number;
      doneJobs: number;
      failedJobs: number;
      images: number;
      t2iImages: number;
      editImages: number;
      t2iCredit: number;
      editCredit: number;
      cutoutCount: number;
      wallSamples: number[];
      inferSamples: number[];
      queueSamples: number[];
      computeMs: number;
      optCalls: number;
      optTokens: number;
      optCostCny: number;
    }
    const bucketMap = new Map<string, BucketAcc>();
    const getBucketAcc = (ts: number): BucketAcc => {
      const { key, label } = toBucket(ts);
      let b = bucketMap.get(key);
      if (!b) {
        b = {
          bucket: key,
          label,
          jobs: 0,
          doneJobs: 0,
          failedJobs: 0,
          images: 0,
          t2iImages: 0,
          editImages: 0,
          t2iCredit: 0,
          editCredit: 0,
          cutoutCount: 0,
          wallSamples: [],
          inferSamples: [],
          queueSamples: [],
          computeMs: 0,
          optCalls: 0,
          optTokens: 0,
          optCostCny: 0,
        };
        bucketMap.set(key, b);
      }
      return b;
    };

    // Seed continuous buckets for 7d/30d daily view so curves have no missing days
    if (granularity === "day" && rangeDays > 0 && rangeDays <= 30) {
      for (let i = rangeDays - 1; i >= 0; i--) {
        getBucketAcc(now - i * 86_400_000);
      }
    }

    let totalJobs = 0;
    let doneJobs = 0;
    let failedJobs = 0;
    let runningJobs = 0;
    let totalImages = 0;
    let t2iImages = 0;
    let editImages = 0;
    let totalComputeMs = 0;
    let totalWallMs = 0;
    const allWallSamples: number[] = [];
    const allInferSamples: number[] = [];
    const allQueueSamples: number[] = [];
    const stageSums = { textEncoderMs: 0, visionMs: 0, vaeEncoderMs: 0, transformerMs: 0, vaeDecoderMs: 0, count: 0 };

    const modelMap = new Map<string, { model: string; jobs: number; images: number; inferSamples: number[]; wallSamples: number[] }>();
    const resMap = new Map<string, { size: string; jobs: number; images: number; inferSamples: number[] }>();
    const sourceMap = new Map<string, { source: string; jobs: number; images: number }>();

    for (const r of genRows) {
      const nodes = resolveNodeNames(r.worker_id, r.backend);
      let files: string[] = [];
      try {
        const parsed = JSON.parse(r.files_json || "[]");
        if (Array.isArray(parsed)) files = parsed;
      } catch {
        // ignore
      }
      let timings: StageTimings | null = null;
      if (r.timings_json) {
        try {
          timings = JSON.parse(r.timings_json) as StageTimings;
        } catch {
          // ignore
        }
      }
      const isEdit = r.ref_count > 0 || r.source === "openai_edit";
      const imgCount = r.status === "done" ? Math.max(files.length, 0) : 0;
      const wallMs =
        r.finished_at && r.finished_at > r.created_at
          ? r.finished_at - r.created_at
          : timings?.totalMs && timings.totalMs > 0
            ? Math.round(timings.totalMs)
            : 0;
      const inferMs = timings?.totalMs && timings.totalMs > 0 ? Math.round(timings.totalMs) : wallMs;
      const queueMs = wallMs > 0 && inferMs > 0 ? Math.max(0, wallMs - inferMs) : 0;
      const encMs = Math.max(0, (timings?.textEncoderMs ?? 0) + (timings?.visionMs ?? 0) + (timings?.vaeEncoderMs ?? 0));
      const denMs = Math.max(0, (timings?.transformerMs ?? 0) + (timings?.vaeDecoderMs ?? 0));
      const jobValueCny = imgCount * (isEdit ? pricing.editCny : pricing.t2iCny);

      // Attribute to per-node stats (unfiltered so node comparison table always shows full cluster)
      if (nodes.length >= 2) {
        const encNode = getNodeAcc(nodes[0]);
        const denNode = getNodeAcc(nodes[1]);
        const totalStage = encMs + denMs;
        const encShare = totalStage > 0 ? encMs / totalStage : 0.3;
        const denShare = 1 - encShare;

        encNode.jobs += 1;
        denNode.jobs += 1;
        if (r.status === "done") {
          encNode.doneJobs += 1;
          denNode.doneJobs += 1;
          encNode.images += imgCount;
          denNode.images += imgCount;
          if (isEdit) {
            encNode.editImages += imgCount;
            denNode.editImages += imgCount;
            encNode.editCredit += imgCount * encShare;
            denNode.editCredit += imgCount * denShare;
          } else {
            encNode.t2iImages += imgCount;
            denNode.t2iImages += imgCount;
            encNode.t2iCredit += imgCount * encShare;
            denNode.t2iCredit += imgCount * denShare;
          }
          encNode.encodeComputeMs += encMs > 0 ? encMs : Math.round(inferMs * encShare);
          denNode.denoiseComputeMs += denMs > 0 ? denMs : Math.round(inferMs * denShare);
          encNode.estValueCny += jobValueCny * encShare;
          denNode.estValueCny += jobValueCny * denShare;
          if (encMs > 0) encNode.inferSamples.push(encMs);
          if (denMs > 0) denNode.inferSamples.push(denMs);
          if (wallMs > 0) {
            encNode.wallSamples.push(wallMs);
            denNode.wallSamples.push(wallMs);
            denNode.queueSamples.push(queueMs);
          }
        } else if (r.status === "error") {
          encNode.failedJobs += 1;
          denNode.failedJobs += 1;
        }
      } else if (nodes.length === 1) {
        const n = getNodeAcc(nodes[0]);
        n.jobs += 1;
        if (r.status === "done") {
          n.doneJobs += 1;
          n.images += imgCount;
          if (isEdit) {
            n.editImages += imgCount;
            n.editCredit += imgCount;
          } else {
            n.t2iImages += imgCount;
            n.t2iCredit += imgCount;
          }
          n.encodeComputeMs += encMs;
          n.denoiseComputeMs += denMs > 0 ? denMs : Math.max(0, inferMs - encMs);
          n.estValueCny += jobValueCny;
          if (inferMs > 0) n.inferSamples.push(inferMs);
          if (wallMs > 0) {
            n.wallSamples.push(wallMs);
            n.queueSamples.push(queueMs);
          }
        } else if (r.status === "error") {
          n.failedJobs += 1;
        }
      }

      // Apply optional worker filter to summary / series / breakdowns
      if (workerFilter && !nodes.includes(workerFilter)) {
        continue;
      }

      totalJobs += 1;
      const b = getBucketAcc(r.created_at);
      b.jobs += 1;

      if (r.status === "done") {
        doneJobs += 1;
        totalImages += imgCount;
        if (isEdit) editImages += imgCount;
        else t2iImages += imgCount;
        b.doneJobs += 1;
        b.images += imgCount;
        if (isEdit) b.editImages += imgCount;
        else b.t2iImages += imgCount;

        // If filtered to an encode-only or denoise-only node in a split job, use its attributed compute
        let effectiveInferMs = inferMs;
        if (workerFilter && nodes.length >= 2) {
          if (nodes[0] === workerFilter && encMs > 0) effectiveInferMs = Math.round(encMs);
          else if (nodes[1] === workerFilter && denMs > 0) effectiveInferMs = Math.round(denMs);
        }

        if (effectiveInferMs > 0) {
          totalComputeMs += effectiveInferMs;
          allInferSamples.push(effectiveInferMs);
          b.inferSamples.push(effectiveInferMs);
          b.computeMs += effectiveInferMs;
        }
        if (wallMs > 0) {
          totalWallMs += wallMs;
          allWallSamples.push(wallMs);
          allQueueSamples.push(queueMs);
          b.wallSamples.push(wallMs);
          b.queueSamples.push(queueMs);
        }
        if (timings && timings.totalMs > 0) {
          stageSums.textEncoderMs += timings.textEncoderMs ?? 0;
          stageSums.visionMs += timings.visionMs ?? 0;
          stageSums.vaeEncoderMs += timings.vaeEncoderMs ?? 0;
          stageSums.transformerMs += timings.transformerMs ?? 0;
          stageSums.vaeDecoderMs += timings.vaeDecoderMs ?? 0;
          stageSums.count += 1;
        }
      } else if (r.status === "error") {
        failedJobs += 1;
        b.failedJobs += 1;
      } else {
        runningJobs += 1;
      }

      // Model breakdown
      const mKey = r.model || "unknown";
      let mAcc = modelMap.get(mKey);
      if (!mAcc) {
        mAcc = { model: mKey, jobs: 0, images: 0, inferSamples: [], wallSamples: [] };
        modelMap.set(mKey, mAcc);
      }
      mAcc.jobs += 1;
      mAcc.images += imgCount;
      if (r.status === "done" && inferMs > 0) mAcc.inferSamples.push(inferMs);
      if (r.status === "done" && wallMs > 0) mAcc.wallSamples.push(wallMs);

      // Resolution breakdown
      const resKey = `${r.width}×${r.height}`;
      let rAcc = resMap.get(resKey);
      if (!rAcc) {
        rAcc = { size: resKey, jobs: 0, images: 0, inferSamples: [] };
        resMap.set(resKey, rAcc);
      }
      rAcc.jobs += 1;
      rAcc.images += imgCount;
      if (r.status === "done" && inferMs > 0) rAcc.inferSamples.push(inferMs);

      // Source breakdown
      const sKey = r.source || "studio";
      let sAcc = sourceMap.get(sKey);
      if (!sAcc) {
        sAcc = { source: sKey, jobs: 0, images: 0 };
        sourceMap.set(sKey, sAcc);
      }
      sAcc.jobs += 1;
      sAcc.images += imgCount;
    }

    // Cutout usage aggregation
    let cutoutCount = 0;
    for (const c of cutoutRows) {
      const rawNodeId = (c.worker_id ?? "").trim();
      const nodeId = rawNodeId.toLowerCase() === "local" ? "" : rawNodeId;
      if (nodeId) {
        const n = getNodeAcc(nodeId);
        if (c.status === "done") {
          n.cutoutCount += 1;
          n.cutoutComputeMs += Math.max(0, c.infer_ms || c.wall_ms || 0);
          n.estValueCny += pricing.cutoutCny;
        }
      }
      if (workerFilter && nodeId !== workerFilter) continue;
      if (c.status === "done") {
        cutoutCount += 1;
        const b = getBucketAcc(c.created_at);
        b.cutoutCount += 1;
        b.computeMs += Math.max(0, c.infer_ms || 0);
        totalComputeMs += Math.max(0, c.infer_ms || 0);
      }
    }

    // DeepSeek Optimizer usage aggregation (gateway-level upstream LLM cost)
    const optimizer = {
      calls: 0,
      okCalls: 0,
      failedCalls: 0,
      promptTokens: 0,
      completionTokens: 0,
      reasoningTokens: 0,
      cacheHitTokens: 0,
      cacheMissTokens: 0,
      totalTokens: 0,
      cacheHitRate: 0,
      avgDurationMs: 0,
      totalCostCny: 0,
    };
    const optDurations: number[] = [];
    for (const o of optRows) {
      optimizer.calls += 1;
      if (o.status === "done") optimizer.okCalls += 1;
      else optimizer.failedCalls += 1;
      optimizer.promptTokens += o.prompt_tokens || 0;
      optimizer.completionTokens += o.completion_tokens || 0;
      optimizer.reasoningTokens += o.reasoning_tokens || 0;
      optimizer.cacheHitTokens += o.cache_hit_tokens || 0;
      optimizer.cacheMissTokens += o.cache_miss_tokens || 0;
      optimizer.totalTokens += o.total_tokens || 0;
      optimizer.totalCostCny += o.cost_cny || 0;
      if (o.duration_ms > 0) optDurations.push(o.duration_ms);

      const b = getBucketAcc(o.created_at);
      b.optCalls += 1;
      b.optTokens += o.total_tokens || 0;
      b.optCostCny += o.cost_cny || 0;
    }
    optimizer.avgDurationMs = avg(optDurations);
    optimizer.cacheHitRate =
      optimizer.promptTokens > 0
        ? Math.round((optimizer.cacheHitTokens / optimizer.promptTokens) * 1000) / 10
        : 0;
    optimizer.totalCostCny = Math.round(optimizer.totalCostCny * 10000) / 10000;

    const grossValueCny =
      Math.round((t2iImages * pricing.t2iCny + editImages * pricing.editCny + cutoutCount * pricing.cutoutCny) * 100) /
      100;
    const netValueCny = Math.round((grossValueCny - optimizer.totalCostCny) * 100) / 100;

    const totalClusterNodeComputeMs = [...nodeMap.values()].reduce(
      (acc, n) => acc + n.encodeComputeMs + n.denoiseComputeMs + n.cutoutComputeMs,
      0
    );

    const nodes = [...nodeMap.values()]
      .map((n) => {
        const nodeComputeMs = n.encodeComputeMs + n.denoiseComputeMs + n.cutoutComputeMs;
        return {
          nodeId: n.nodeId,
          jobs: n.jobs,
          doneJobs: n.doneJobs,
          failedJobs: n.failedJobs,
          successRate: n.jobs > 0 ? Math.round((n.doneJobs / n.jobs) * 1000) / 10 : 0,
          images: n.images,
          t2iImages: n.t2iImages,
          editImages: n.editImages,
          t2iCredit: Math.round(n.t2iCredit * 1000) / 1000,
          editCredit: Math.round(n.editCredit * 1000) / 1000,
          cutoutCount: n.cutoutCount,
          avgWallMs: avg(n.wallSamples),
          p50WallMs: percentile(n.wallSamples, 50),
          p95WallMs: percentile(n.wallSamples, 95),
          avgInferMs: avg(n.inferSamples),
          avgQueueWaitMs: avg(n.queueSamples),
          encodeComputeSec: Math.round(n.encodeComputeMs / 100) / 10,
          denoiseComputeSec: Math.round(n.denoiseComputeMs / 100) / 10,
          cutoutComputeSec: Math.round(n.cutoutComputeMs / 100) / 10,
          computeSec: Math.round(nodeComputeMs / 100) / 10,
          computeSharePct:
            totalClusterNodeComputeMs > 0
              ? Math.round((nodeComputeMs / totalClusterNodeComputeMs) * 1000) / 10
              : 0,
          estValueCny: Math.round(n.estValueCny * 100) / 100,
        };
      })
      .sort((a, b) => b.computeSec - a.computeSec || b.images - a.images);

    const series = [...bucketMap.values()]
      .sort((a, b) => a.bucket.localeCompare(b.bucket))
      .map((b) => ({
        bucket: b.bucket,
        label: b.label,
        jobs: b.jobs,
        doneJobs: b.doneJobs,
        failedJobs: b.failedJobs,
        images: b.images,
        t2iImages: b.t2iImages,
        editImages: b.editImages,
        cutoutCount: b.cutoutCount,
        avgWallMs: avg(b.wallSamples),
        p50WallMs: percentile(b.wallSamples, 50),
        p95WallMs: percentile(b.wallSamples, 95),
        avgInferMs: avg(b.inferSamples),
        avgQueueWaitMs: avg(b.queueSamples),
        computeSec: Math.round(b.computeMs / 100) / 10,
        optCalls: b.optCalls,
        optTokens: b.optTokens,
        optCostCny: Math.round(b.optCostCny * 10000) / 10000,
      }));

    const result = {
      granularity,
      range,
      worker: workerFilter || null,
      generatedAt: now,
      availableNodes: nodes.map((n) => n.nodeId),
      summary: {
        totalJobs,
        doneJobs,
        failedJobs,
        runningJobs,
        successRate: totalJobs > 0 ? Math.round((doneJobs / totalJobs) * 1000) / 10 : 0,
        totalImages,
        t2iImages,
        editImages,
        cutoutCount,
        avgWallMs: avg(allWallSamples),
        p50WallMs: percentile(allWallSamples, 50),
        p95WallMs: percentile(allWallSamples, 95),
        avgInferMs: avg(allInferSamples),
        p50InferMs: percentile(allInferSamples, 50),
        p95InferMs: percentile(allInferSamples, 95),
        avgQueueWaitMs: avg(allQueueSamples),
        totalComputeSec: Math.round(totalComputeMs / 100) / 10,
        totalWallSec: Math.round(totalWallMs / 100) / 10,
        stageAvgs:
          stageSums.count > 0
            ? {
                textEncoderMs: Math.round(stageSums.textEncoderMs / stageSums.count),
                visionMs: Math.round(stageSums.visionMs / stageSums.count),
                vaeEncoderMs: Math.round(stageSums.vaeEncoderMs / stageSums.count),
                transformerMs: Math.round(stageSums.transformerMs / stageSums.count),
                vaeDecoderMs: Math.round(stageSums.vaeDecoderMs / stageSums.count),
              }
            : { textEncoderMs: 0, visionMs: 0, vaeEncoderMs: 0, transformerMs: 0, vaeDecoderMs: 0 },
        optimizer,
        economics: {
          ...pricing,
          grossValueCny,
          optimizerCostCny: optimizer.totalCostCny,
          netValueCny,
        },
      },
      series,
      nodes,
      models: [...modelMap.values()]
        .map((m) => ({
          model: m.model,
          jobs: m.jobs,
          images: m.images,
          avgInferMs: avg(m.inferSamples),
          avgWallMs: avg(m.wallSamples),
        }))
        .sort((a, b) => b.images - a.images),
      resolutions: [...resMap.values()]
        .map((r) => ({
          size: r.size,
          jobs: r.jobs,
          images: r.images,
          avgInferMs: avg(r.inferSamples),
        }))
        .sort((a, b) => b.jobs - a.jobs)
        .slice(0, 10),
      sources: [...sourceMap.values()].sort((a, b) => b.jobs - a.jobs),
    };
    if (this.dashboardCache.size >= 16) {
      const oldest = this.dashboardCache.keys().next().value;
      if (oldest) this.dashboardCache.delete(oldest);
    }
    this.dashboardCache.set(cacheKey, { ts: now, data: result });
    return result;
  }
}

function mapStudioAssetRow(r: Record<string, unknown>): StudioAssetRecord {
  const safeArr = (raw: unknown): string[] => {
    try {
      const parsed = JSON.parse(String(raw ?? "[]"));
      return Array.isArray(parsed) ? parsed.map(String) : [];
    } catch {
      return [];
    }
  };
  return {
    id: String(r.id),
    name: String(r.name),
    kind: (String(r.kind || "character") as StudioAssetKind),
    description: String(r.description ?? ""),
    imageUrl: String(r.image_url ?? ""),
    extraImages: safeArr(r.extra_images_json),
    voiceId: r.voice_id ? String(r.voice_id) : null,
    promptSnippet: String(r.prompt_snippet ?? ""),
    tags: safeArr(r.tags_json),
    createdAt: Number(r.created_at),
    updatedAt: Number(r.updated_at),
  };
}

function mapProjectRow(r: Record<string, unknown>): ProjectRecord {
  let shots: StoryboardShot[] = [];
  try {
    const parsed = JSON.parse(String(r.shots_json ?? "[]"));
    if (Array.isArray(parsed)) shots = parsed as StoryboardShot[];
  } catch {
    shots = [];
  }
  return {
    id: String(r.id),
    name: String(r.name),
    series: String(r.series ?? ""),
    description: String(r.description ?? ""),
    aspectRatio: String(r.aspect_ratio ?? "16:9"),
    defaultModel: String(r.default_model ?? "qwen-image-2.1-turbo"),
    shots,
    createdAt: Number(r.created_at),
    updatedAt: Number(r.updated_at),
  };
}

export function sanitizeBackendTag(backend: string): string {
  const raw = String(backend ?? "").trim();
  if (!raw) return "studio-engine";
  return raw
    .replace(/@[a-zA-Z0-9._-]+/g, "")
    .replace(/remote_ws/gi, "studio-cloud");
}

export function sanitizeHistoryRecordForPublic(rec: HistoryRecord): HistoryRecord {
  return {
    ...rec,
    workerId: null,
    backend: sanitizeBackendTag(rec.backend),
    errorMessage: rec.errorMessage ? sanitizePublicError(rec.errorMessage) : null,
    items: rec.items.map((it) => ({
      ...it,
      workerId: undefined,
      backend: it.backend ? sanitizeBackendTag(it.backend) : undefined,
    })),
  };
}

function mapRow(r: Record<string, unknown>): HistoryRecord {
  return {
    id: String(r.id),
    ownerId: String(r.owner_id ?? "admin"),
    parentId: r.parent_id ? String(r.parent_id) : null,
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
    loraPath: r.lora_path ? String(r.lora_path) : null,
    loraScale: r.lora_scale !== null && r.lora_scale !== undefined ? Number(r.lora_scale) : null,
    refCount: Number(r.ref_count ?? 0),
    refFiles: JSON.parse(String(r.ref_files_json ?? "[]")),
    favorite: Boolean(r.favorite),
    boardIds: [],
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
