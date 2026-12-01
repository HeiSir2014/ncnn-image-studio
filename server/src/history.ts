import fs from "node:fs";
import path from "node:path";
import crypto from "node:crypto";
import { Database } from "bun:sqlite";
import type { StageTimings } from "./types";

export interface HistoryRecord {
  id: string;
  source: "openai_gen" | "openai_edit" | "studio";
  model: string;
  backend: string;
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
    const id = crypto.randomUUID();
    this.db
      .query(
        `INSERT INTO generations
         (id, source, model, backend, prompt, negative_prompt, width, height, steps, seed, batch, ref_count, ref_files_json, status, created_at)
         VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'running', ?)`
      )
      .run(
        id,
        input.source,
        input.model,
        input.backend,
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
    return id;
  }

  toggleFavorite(id: string): boolean | null {
    const row = this.db.query(`SELECT favorite FROM generations WHERE id = ?`).get(id) as { favorite?: number } | null;
    if (!row) return null;
    const next = row.favorite ? 0 : 1;
    this.db.query(`UPDATE generations SET favorite = ? WHERE id = ?`).run(next, id);
    return next === 1;
  }

  completeJob(id: string, files: string[], timings: StageTimings): void {
    this.db
      .query(
        `UPDATE generations
         SET status = 'done', files_json = ?, timings_json = ?, finished_at = ?
         WHERE id = ?`
      )
      .run(JSON.stringify(files), JSON.stringify(timings), Date.now(), id);
  }

  failJob(id: string, errorMessage: string): void {
    this.db
      .query(
        `UPDATE generations
         SET status = 'error', error_message = ?, finished_at = ?
         WHERE id = ?`
      )
      .run(errorMessage, Date.now(), id);
  }

  list(limit = 100, offset = 0, query?: string): HistoryRecord[] {
    const safeLimit = Math.max(1, Math.min(500, limit));
    const safeOffset = Math.max(0, offset);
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

  delete(id: string): boolean {
    const row = this.db
      .query(`SELECT files_json FROM generations WHERE id = ?`)
      .get(id) as { files_json?: string } | null;
    if (!row) return false;
    try {
      const files = JSON.parse(row.files_json ?? "[]") as string[];
      for (const f of files) {
        const p = path.join(this.staticDir, path.basename(f));
        if (fs.existsSync(p)) fs.unlinkSync(p);
      }
    } catch {
      // ignore cleanup error
    }
    this.db.query(`DELETE FROM generations WHERE id = ?`).run(id);
    return true;
  }
}

function mapRow(r: Record<string, unknown>): HistoryRecord {
  return {
    id: String(r.id),
    source: r.source as HistoryRecord["source"],
    model: String(r.model),
    backend: String(r.backend),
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
    timings: r.timings_json ? (JSON.parse(String(r.timings_json)) as StageTimings) : null,
    status: r.status as HistoryRecord["status"],
    errorMessage: r.error_message ? String(r.error_message) : null,
    createdAt: Number(r.created_at),
    finishedAt: r.finished_at !== null && r.finished_at !== undefined ? Number(r.finished_at) : null,
  };
}
