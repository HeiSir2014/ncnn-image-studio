import crypto from "node:crypto";
import net from "node:net";
import type { Database } from "bun:sqlite";
import type { ServerConfig } from "./config";

export type TrialChannel = "web" | "agent";
export type TrialGpuAction = "image_gen" | "image_edit" | "upscale" | "cutout" | "video" | "tts";
export type TrialLlmAction = "llm_opt" | "llm_video_opt" | "llm_3d" | "llm_vision";

export interface TrialKeyRecord {
  id: string;
  keyPrefix: string;
  ownerId: string;
  channel: TrialChannel;
  agentName: string;
  ipHash: string;
  ipSubnet: string;
  pointsTotal: number;
  pointsUsed: number;
  llmTotal: number;
  llmUsed: number;
  createdAt: number;
  expiresAt: number;
  lastSeenAt: number;
  revoked: boolean;
}

export interface TrialQuotaSnapshot {
  trialId: string;
  keyPrefix: string;
  channel: TrialChannel;
  pointsTotal: number;
  pointsUsed: number;
  pointsRemaining: number;
  videoCostPoints: number;
  llmTotal: number;
  llmUsed: number;
  llmRemaining: number;
  maxConcurrency: number;
  maxImagePixels: number;
  maxRefImages: number;
  maxVideoRes: "360P" | "480P" | "720P";
  maxVideoFrames: number;
  allowedModels: string[];
  expiresAt: number;
  createdAt: number;
}

export interface PowChallenge {
  challengeToken: string;
  salt: string;
  difficultyBits: number;
  expiresAt: number;
}

export interface TrialGpuPermit {
  trialId: string;
  usageId: string;
  cost: number;
  commit: () => void;
  refund: () => void;
}

export class TrialPolicyError extends Error {
  readonly status: number;
  readonly code: string;
  readonly retryAfterSec?: number;

  constructor(message: string, status: number, code: string, retryAfterSec?: number) {
    super(message);
    this.name = "TrialPolicyError";
    this.status = status;
    this.code = code;
    this.retryAfterSec = retryAfterSec;
  }
}

const DAY_MS = 24 * 60 * 60 * 1000;
const POW_TTL_MS = 5 * 60 * 1000;
const RPM_WINDOW_MS = 60_000;

export function normalizeIp(raw: string | null | undefined): string {
  const s = (raw ?? "").trim();
  if (!s) return "127.0.0.1";
  if (s.startsWith("::ffff:") && net.isIPv4(s.slice(7))) {
    return s.slice(7);
  }
  return s;
}

export function extractClientIp(req: Request, socketIp: string | null | undefined, trustedProxies: string[]): string {
  const peer = normalizeIp(socketIp);
  const trusted = new Set(trustedProxies.map((p) => normalizeIp(p)));
  const trustHeaders = trusted.has("*") || trusted.has(peer);

  if (trustHeaders) {
    const cfIp = req.headers.get("cf-connecting-ip")?.trim();
    if (cfIp && net.isIP(normalizeIp(cfIp))) return normalizeIp(cfIp);

    const realIp = req.headers.get("x-real-ip")?.trim();
    if (realIp && net.isIP(normalizeIp(realIp))) return normalizeIp(realIp);

    const xff = req.headers.get("x-forwarded-for");
    if (xff) {
      const first = normalizeIp(xff.split(",")[0]);
      if (net.isIP(first)) return first;
    }
  }
  return net.isIP(peer) ? peer : "127.0.0.1";
}

export function normalizeIpSubnet(ip: string): string {
  const norm = normalizeIp(ip);
  if (net.isIPv4(norm)) {
    const parts = norm.split(".");
    return `${parts[0]}.${parts[1]}.${parts[2]}.0/24`;
  }
  if (net.isIPv6(norm)) {
    // Expand compressed IPv6 safely to first 4 hextets (/64)
    const [head, tail] = norm.toLowerCase().split("::");
    const headParts = head ? head.split(":").filter(Boolean) : [];
    const tailParts = tail ? tail.split(":").filter(Boolean) : [];
    const missing = Math.max(0, 8 - headParts.length - tailParts.length);
    const full = [...headParts, ...Array<string>(missing).fill("0"), ...tailParts].slice(0, 8);
    return `${full.slice(0, 4).map((h) => h.padStart(4, "0")).join(":")}::/64`;
  }
  return norm;
}

export function hasLeadingZeroBits(buf: Buffer, bits: number): boolean {
  if (bits <= 0) return true;
  const fullBytes = Math.floor(bits / 8);
  const remBits = bits % 8;
  for (let i = 0; i < fullBytes; i++) {
    if (buf[i] !== 0) return false;
  }
  if (remBits > 0) {
    const mask = (0xff << (8 - remBits)) & 0xff;
    if ((buf[fullBytes] & mask) !== 0) return false;
  }
  return true;
}

export function verifyPowNonce(salt: string, nonce: string, bits: number): boolean {
  if (bits <= 0) return true;
  if (!salt || !nonce || nonce.length > 128) return false;
  const digest = crypto.createHash("sha256").update(`${salt}:${nonce}`, "utf8").digest();
  return hasLeadingZeroBits(digest, bits);
}

export function solvePowChallenge(salt: string, bits: number, maxIter = 5_000_000): string {
  if (bits <= 0) return "0";
  for (let i = 0; i < maxIter; i++) {
    const nonce = i.toString(36);
    if (verifyPowNonce(salt, nonce, bits)) return nonce;
  }
  throw new Error(`Failed to solve PoW (${bits} bits) within ${maxIter} iterations`);
}

/**
 * Strips internal worker IDs, hostnames, filesystem paths, and raw stack traces
 * from error messages before returning them to non-admin clients.
 */
export function sanitizePublicError(message: string): string {
  const raw = String(message ?? "").trim();
  if (!raw) return "Inference request failed. Please try again.";
  if (
    /worker\s+'[^']+'/i.test(raw) ||
    /worker\s+[a-z0-9._-]+\s+(disconnected|restarted|failed|offline)/i.test(raw) ||
    /no\s+(?:online\s+)?gpu\s+worker\b/i.test(raw)
  ) {
    return "Inference service temporarily busy or unavailable. Please retry in a moment.";
  }
  if (/([a-zA-Z]:\\|\/Users\/|\/home\/|\/var\/|\/opt\/|\/etc\/|\/app\/|\/tmp\/)/i.test(raw)) {
    return "Internal service error. Please verify request parameters and retry.";
  }
  if (/remote_ws@|c_api@|kandinsky-sr@|birefnet@|qwen3-tts@/i.test(raw)) {
    return raw.replace(/(remote_ws|c_api|kandinsky-sr|birefnet|qwen3-tts)@[a-zA-Z0-9._-]+/gi, "studio-engine");
  }
  return raw;
}

interface TrialKeyRow {
  id: string;
  key_hash: string;
  key_prefix: string;
  owner_id: string;
  channel: string;
  agent_name: string;
  client_id_hash: string;
  fp_hash: string;
  ip_hash: string;
  ip_subnet: string;
  points_total: number;
  points_used: number;
  llm_total: number;
  llm_used: number;
  created_at: number;
  expires_at: number;
  last_seen_at: number;
  revoked: number;
}

function rowToTrialRecord(row: TrialKeyRow): TrialKeyRecord {
  return {
    id: row.id,
    keyPrefix: row.key_prefix,
    ownerId: row.owner_id,
    channel: row.channel === "agent" ? "agent" : "web",
    agentName: row.agent_name,
    ipHash: row.ip_hash,
    ipSubnet: row.ip_subnet,
    pointsTotal: row.points_total,
    pointsUsed: row.points_used,
    llmTotal: row.llm_total,
    llmUsed: row.llm_used,
    createdAt: row.created_at,
    expiresAt: row.expires_at,
    lastSeenAt: row.last_seen_at,
    revoked: row.revoked === 1,
  };
}

export class TrialManager {
  private readonly db: Database;
  private readonly cfg: ServerConfig;
  private readonly secret: string;
  private readonly inflightByTrial = new Map<string, number>();
  private totalInflight = 0;
  private readonly llmRpmHits = new Map<string, number[]>();

  constructor(db: Database, cfg: ServerConfig, secret: string) {
    this.db = db;
    this.cfg = cfg;
    this.secret = secret || crypto.randomBytes(32).toString("hex");
    this.initSchema();
  }

  private initSchema(): void {
    this.db.exec(`
      CREATE TABLE IF NOT EXISTS trial_keys (
        id TEXT PRIMARY KEY,
        key_hash TEXT UNIQUE NOT NULL,
        key_prefix TEXT NOT NULL,
        owner_id TEXT NOT NULL,
        channel TEXT NOT NULL,
        agent_name TEXT NOT NULL DEFAULT '',
        client_id_hash TEXT NOT NULL DEFAULT '',
        fp_hash TEXT NOT NULL DEFAULT '',
        ip_hash TEXT NOT NULL,
        ip_subnet TEXT NOT NULL,
        points_total INTEGER NOT NULL,
        points_used INTEGER NOT NULL DEFAULT 0,
        llm_total INTEGER NOT NULL,
        llm_used INTEGER NOT NULL DEFAULT 0,
        created_at INTEGER NOT NULL,
        expires_at INTEGER NOT NULL,
        last_seen_at INTEGER NOT NULL,
        revoked INTEGER NOT NULL DEFAULT 0
      );
      CREATE INDEX IF NOT EXISTS idx_trial_keys_ip_chan ON trial_keys(ip_hash, channel, created_at DESC);
      CREATE INDEX IF NOT EXISTS idx_trial_keys_fp_subnet ON trial_keys(fp_hash, ip_subnet, expires_at DESC);
      CREATE INDEX IF NOT EXISTS idx_trial_keys_expires ON trial_keys(expires_at);

      CREATE TABLE IF NOT EXISTS trial_usage_log (
        id TEXT PRIMARY KEY,
        trial_id TEXT NOT NULL,
        ip_hash TEXT NOT NULL,
        ip_subnet TEXT NOT NULL,
        kind TEXT NOT NULL,
        action TEXT NOT NULL,
        cost INTEGER NOT NULL,
        created_at INTEGER NOT NULL
      );
      CREATE INDEX IF NOT EXISTS idx_trial_usage_ip_kind ON trial_usage_log(ip_hash, kind, created_at DESC);
      CREATE INDEX IF NOT EXISTS idx_trial_usage_kind_created ON trial_usage_log(kind, created_at DESC);

      CREATE TABLE IF NOT EXISTS trial_pow_consumed (
        challenge_id TEXT PRIMARY KEY,
        expires_at INTEGER NOT NULL
      );
    `);
  }

  private hmacHex(domain: string, value: string): string {
    return crypto.createHmac("sha256", this.secret).update(`${domain}:${value}`, "utf8").digest("hex");
  }

  private hashKey(rawKey: string): string {
    return crypto.createHash("sha256").update(rawKey.trim(), "utf8").digest("hex");
  }

  private generateTrialApiKey(): { rawKey: string; keyHash: string; keyPrefix: string } {
    const token = crypto.randomBytes(20).toString("hex");
    const rawKey = `sk-trial-${token}`;
    return {
      rawKey,
      keyHash: this.hashKey(rawKey),
      keyPrefix: rawKey.slice(0, 15),
    };
  }

  private countRecentKeysByIp(ipHash: string, channel: TrialChannel, now: number): number {
    const row = this.db
      .query(
        `SELECT COUNT(*) AS cnt FROM trial_keys
         WHERE ip_hash = ? AND channel = ? AND created_at >= ?`
      )
      .get(ipHash, channel, now - DAY_MS) as { cnt: number } | null;
    return row?.cnt ?? 0;
  }

  toSnapshot(rec: TrialKeyRecord): TrialQuotaSnapshot {
    return {
      trialId: rec.id,
      keyPrefix: rec.keyPrefix,
      channel: rec.channel,
      pointsTotal: rec.pointsTotal,
      pointsUsed: rec.pointsUsed,
      pointsRemaining: Math.max(0, rec.pointsTotal - rec.pointsUsed),
      videoCostPoints: this.cfg.trialVideoCostPoints,
      llmTotal: rec.llmTotal,
      llmUsed: rec.llmUsed,
      llmRemaining: Math.max(0, rec.llmTotal - rec.llmUsed),
      maxConcurrency: this.cfg.trialMaxConcurrencyPerKey,
      maxImagePixels: this.cfg.trialMaxImagePixels,
      maxRefImages: this.cfg.trialMaxRefImages,
      maxVideoRes: this.cfg.trialMaxVideoRes,
      maxVideoFrames: this.cfg.trialMaxVideoFrames,
      allowedModels: [...this.cfg.trialAllowedModels],
      expiresAt: rec.expiresAt,
      createdAt: rec.createdAt,
    };
  }

  getActiveById(trialId: string): TrialKeyRecord | null {
    const row = this.db
      .query(`SELECT * FROM trial_keys WHERE id = ? AND revoked = 0 AND expires_at > ?`)
      .get(trialId, Date.now()) as TrialKeyRow | null;
    return row ? rowToTrialRecord(row) : null;
  }

  verifyTrialKey(rawKey: string): TrialKeyRecord | null {
    const trimmed = rawKey.trim();
    if (!trimmed.startsWith("sk-trial-")) return null;
    const keyHash = this.hashKey(trimmed);
    const now = Date.now();
    const row = this.db
      .query(`SELECT * FROM trial_keys WHERE key_hash = ? AND revoked = 0 AND expires_at > ?`)
      .get(keyHash, now) as TrialKeyRow | null;
    if (!row) return null;
    this.db.query(`UPDATE trial_keys SET last_seen_at = ? WHERE id = ?`).run(now, row.id);
    return rowToTrialRecord({ ...row, last_seen_at: now });
  }

  /**
   * Browser zero-login trial session:
   * Reuses an existing active trial for the same (existingTrialId OR fingerprint+subnet),
   * or mints a new trial key subject to per-IP 24h issuance caps.
   */
  issueOrResumeWebTrial(opts: {
    clientIp: string;
    fingerprint: string;
    existingTrialId?: string;
    rotateKey?: boolean;
  }): { record: TrialKeyRecord; apiKey?: string; resumed: boolean } {
    const now = Date.now();
    const ipHash = this.hmacHex("ip", normalizeIp(opts.clientIp));
    const ipSubnet = normalizeIpSubnet(opts.clientIp);
    const cleanFp = opts.fingerprint.trim().slice(0, 256);
    if (cleanFp.length < 8) {
      throw new TrialPolicyError("Invalid browser fingerprint", 400, "invalid_request_error");
    }
    const fpHash = this.hmacHex("fp", cleanFp);

    // 1. Resume by valid existing cookie trialId if active
    if (opts.existingTrialId) {
      const existing = this.getActiveById(opts.existingTrialId);
      if (existing && existing.channel === "web") {
        let rotatedKey: string | undefined;
        if (opts.rotateKey) {
          const minted = this.generateTrialApiKey();
          this.db
            .query(`UPDATE trial_keys SET key_hash = ?, key_prefix = ?, last_seen_at = ? WHERE id = ?`)
            .run(minted.keyHash, minted.keyPrefix, now, existing.id);
          rotatedKey = minted.rawKey;
          existing.keyPrefix = minted.keyPrefix;
        } else {
          this.db.query(`UPDATE trial_keys SET last_seen_at = ? WHERE id = ?`).run(now, existing.id);
        }
        return { record: existing, apiKey: rotatedKey, resumed: true };
      }
    }

    // 2. Resume by (fpHash, ipSubnet) so clearing cookies / incognito does not reset quota
    const matchedRow = this.db
      .query(
        `SELECT * FROM trial_keys
         WHERE channel = 'web' AND fp_hash = ? AND ip_subnet = ? AND revoked = 0 AND expires_at > ?
         ORDER BY created_at DESC LIMIT 1`
      )
      .get(fpHash, ipSubnet, now) as TrialKeyRow | null;
    if (matchedRow) {
      let rotatedKey: string | undefined;
      if (opts.rotateKey) {
        const minted = this.generateTrialApiKey();
        this.db
          .query(`UPDATE trial_keys SET key_hash = ?, key_prefix = ?, last_seen_at = ? WHERE id = ?`)
          .run(minted.keyHash, minted.keyPrefix, now, matchedRow.id);
        rotatedKey = minted.rawKey;
        matchedRow.key_prefix = minted.keyPrefix;
      } else {
        this.db.query(`UPDATE trial_keys SET last_seen_at = ? WHERE id = ?`).run(now, matchedRow.id);
      }
      return { record: rowToTrialRecord(matchedRow), apiKey: rotatedKey, resumed: true };
    }

    // 3. Issue a fresh web trial key under per-IP 24h cap
    const recentCount = this.countRecentKeysByIp(ipHash, "web", now);
    if (recentCount >= this.cfg.trialMaxKeysPerIpPerChannel) {
      throw new TrialPolicyError(
        `Too many browser trial sessions from this IP (max ${this.cfg.trialMaxKeysPerIpPerChannel} per 24h).`,
        429,
        "rate_limit_error",
        3600
      );
    }

    const id = `tr_${crypto.randomBytes(8).toString("hex")}`;
    const ownerId = `trial:${id}`;
    const minted = this.generateTrialApiKey();
    const expiresAt = now + this.cfg.trialTtlHours * 3600 * 1000;

    this.db
      .query(
        `INSERT INTO trial_keys
         (id, key_hash, key_prefix, owner_id, channel, agent_name, client_id_hash, fp_hash, ip_hash, ip_subnet, points_total, points_used, llm_total, llm_used, created_at, expires_at, last_seen_at, revoked)
         VALUES (?, ?, ?, ?, 'web', '', '', ?, ?, ?, ?, 0, ?, 0, ?, ?, ?, 0)`
      )
      .run(
        id,
        minted.keyHash,
        minted.keyPrefix,
        ownerId,
        fpHash,
        ipHash,
        ipSubnet,
        this.cfg.trialPointsPerKey,
        this.cfg.trialLlmQuotaPerKey,
        now,
        expiresAt,
        now
      );

    const rec = this.getActiveById(id)!;
    return { record: rec, apiKey: minted.rawKey, resumed: false };
  }

  /**
   * Issues a stateless HMAC-signed PoW challenge for Agent public trial registration.
   * Difficulty scales upward with the number of agent keys already minted from this IP in 24h.
   */
  issueAgentChallenge(clientIp: string): PowChallenge {
    const now = Date.now();
    const ipHash = this.hmacHex("ip", normalizeIp(clientIp));
    const recentCount = this.countRecentKeysByIp(ipHash, "agent", now);
    if (recentCount >= this.cfg.trialMaxKeysPerIpPerChannel) {
      throw new TrialPolicyError(
        `Agent trial key limit reached for this IP (max ${this.cfg.trialMaxKeysPerIpPerChannel} per 24h).`,
        429,
        "rate_limit_error",
        3600
      );
    }

    const baseBits = this.cfg.trialAgentPowBaseBits;
    const difficultyBits =
      baseBits <= 0 ? 0 : Math.min(24, baseBits + (recentCount === 0 ? 0 : recentCount + 1));
    const challengeId = crypto.randomBytes(12).toString("hex");
    const salt = crypto.randomBytes(16).toString("hex");
    const expiresAt = now + POW_TTL_MS;
    const payload = `${challengeId}.${salt}.${difficultyBits}.${expiresAt}.${ipHash.slice(0, 16)}`;
    const sig = this.hmacHex("pow", payload);
    return {
      challengeToken: `${payload}.${sig}`,
      salt,
      difficultyBits,
      expiresAt,
    };
  }

  private verifyAndConsumeAgentPow(challengeToken: string, nonce: string, clientIp: string): void {
    const now = Date.now();
    const parts = challengeToken.trim().split(".");
    if (parts.length !== 6) {
      throw new TrialPolicyError("Invalid PoW challenge_token format", 400, "invalid_request_error");
    }
    const [challengeId, salt, bitsStr, expStr, ipTag, sig] = parts;
    const bits = Number(bitsStr);
    const expiresAt = Number(expStr);
    if (!challengeId || !salt || !Number.isInteger(bits) || bits < 0 || bits > 24 || !Number.isFinite(expiresAt)) {
      throw new TrialPolicyError("Malformed PoW challenge_token", 400, "invalid_request_error");
    }
    if (expiresAt <= now) {
      throw new TrialPolicyError("PoW challenge expired. Request a fresh POST /v1/trial/challenge.", 400, "invalid_request_error");
    }
    const ipHash = this.hmacHex("ip", normalizeIp(clientIp));
    if (ipTag !== ipHash.slice(0, 16)) {
      throw new TrialPolicyError("PoW challenge does not match client IP", 403, "forbidden_error");
    }
    const payload = `${challengeId}.${salt}.${bitsStr}.${expStr}.${ipTag}`;
    const expectedSig = this.hmacHex("pow", payload);
    const a = Buffer.from(sig, "utf8");
    const b = Buffer.from(expectedSig, "utf8");
    if (a.length !== b.length || !crypto.timingSafeEqual(a, b)) {
      throw new TrialPolicyError("Invalid PoW challenge signature", 400, "invalid_request_error");
    }
    if (!verifyPowNonce(salt, nonce.trim(), bits)) {
      throw new TrialPolicyError(
        `Invalid PoW nonce: SHA-256("${salt}:" + nonce) must have at least ${bits} leading zero bits`,
        400,
        "invalid_request_error"
      );
    }

    // Consume challenge atomically to prevent replay
    this.db.query(`DELETE FROM trial_pow_consumed WHERE expires_at <= ?`).run(now);
    const insertRes = this.db
      .query(`INSERT OR IGNORE INTO trial_pow_consumed (challenge_id, expires_at) VALUES (?, ?)`)
      .run(challengeId, expiresAt);
    if (insertRes.changes === 0) {
      throw new TrialPolicyError("PoW challenge already used. Request a new challenge.", 409, "conflict_error");
    }
  }

  /**
   * Public no-API-key Agent trial registration endpoint.
   */
  registerAgentTrial(opts: {
    clientIp: string;
    agentName?: string;
    clientId?: string;
    challengeToken?: string;
    nonce?: string;
  }): { record: TrialKeyRecord; apiKey: string } {
    const now = Date.now();
    const ipHash = this.hmacHex("ip", normalizeIp(opts.clientIp));
    const ipSubnet = normalizeIpSubnet(opts.clientIp);

    if (this.cfg.trialAgentPowBaseBits > 0) {
      if (!opts.challengeToken || opts.nonce === undefined || opts.nonce === null || String(opts.nonce).trim() === "") {
        throw new TrialPolicyError(
          "PoW verification required: first call POST /v1/trial/challenge, then submit challenge_token and nonce.",
          400,
          "pow_required"
        );
      }
      this.verifyAndConsumeAgentPow(opts.challengeToken, String(opts.nonce), opts.clientIp);
    }

    const recentCount = this.countRecentKeysByIp(ipHash, "agent", now);
    if (recentCount >= this.cfg.trialMaxKeysPerIpPerChannel) {
      throw new TrialPolicyError(
        `Agent trial key limit reached for this IP (max ${this.cfg.trialMaxKeysPerIpPerChannel} per 24h).`,
        429,
        "rate_limit_error",
        3600
      );
    }

    const id = `tr_${crypto.randomBytes(8).toString("hex")}`;
    const ownerId = `trial:${id}`;
    const minted = this.generateTrialApiKey();
    const expiresAt = now + this.cfg.trialTtlHours * 3600 * 1000;
    const cleanAgentName = (opts.agentName ?? "").trim().slice(0, 80);
    const clientIdHash = opts.clientId?.trim() ? this.hmacHex("cid", opts.clientId.trim().slice(0, 128)) : "";

    this.db
      .query(
        `INSERT INTO trial_keys
         (id, key_hash, key_prefix, owner_id, channel, agent_name, client_id_hash, fp_hash, ip_hash, ip_subnet, points_total, points_used, llm_total, llm_used, created_at, expires_at, last_seen_at, revoked)
         VALUES (?, ?, ?, ?, 'agent', ?, ?, '', ?, ?, ?, 0, ?, 0, ?, ?, ?, 0)`
      )
      .run(
        id,
        minted.keyHash,
        minted.keyPrefix,
        ownerId,
        cleanAgentName,
        clientIdHash,
        ipHash,
        ipSubnet,
        this.cfg.trialPointsPerKey,
        this.cfg.trialLlmQuotaPerKey,
        now,
        expiresAt,
        now
      );

    return { record: this.getActiveById(id)!, apiKey: minted.rawKey };
  }

  /**
   * Validates whether a model ID is allowed for trial users.
   */
  isModelAllowedForTrial(modelId: string): boolean {
    if (this.cfg.trialAllowedModels.length === 0) return true;
    const needle = modelId.trim().toLowerCase();
    return this.cfg.trialAllowedModels.some((m) => m.trim().toLowerCase() === needle);
  }

  /**
   * Atomically reserves GPU points + concurrency slot for a trial request.
   * Call permit.commit() on success (releases concurrency slot) or permit.refund() on server failure.
   */
  acquireGpuPermit(trialId: string, action: TrialGpuAction, costOverride?: number): TrialGpuPermit {
    const cost = Math.max(1, costOverride ?? (action === "video" ? this.cfg.trialVideoCostPoints : 1));
    const now = Date.now();
    const rec = this.getActiveById(trialId);
    if (!rec) {
      throw new TrialPolicyError("Trial session expired or revoked. Refresh to obtain a new trial.", 401, "authentication_error");
    }

    const currentKeyInflight = this.inflightByTrial.get(trialId) ?? 0;
    if (currentKeyInflight >= this.cfg.trialMaxConcurrencyPerKey) {
      throw new TrialPolicyError(
        `Trial concurrency limit reached (max ${this.cfg.trialMaxConcurrencyPerKey} active GPU job per trial key). Please wait for the current job to finish.`,
        429,
        "rate_limit_error",
        5
      );
    }

    if (this.totalInflight >= this.cfg.trialMaxQueued) {
      throw new TrialPolicyError(
        "Public trial queue is currently full. Please retry in a few seconds.",
        429,
        "rate_limit_error",
        10
      );
    }

    const usageId = crypto.randomUUID();
    const reserveTx = this.db.transaction(() => {
      const fresh = this.db
        .query(`SELECT points_total, points_used, ip_hash, ip_subnet FROM trial_keys WHERE id = ? AND revoked = 0 AND expires_at > ?`)
        .get(trialId, now) as { points_total: number; points_used: number; ip_hash: string; ip_subnet: string } | null;
      if (!fresh) {
        throw new TrialPolicyError("Trial session expired or revoked.", 401, "authentication_error");
      }
      if (fresh.points_used + cost > fresh.points_total) {
        throw new TrialPolicyError(
          `Insufficient trial points: this action requires ${cost} pt(s), remaining ${Math.max(0, fresh.points_total - fresh.points_used)}/${fresh.points_total} pts.`,
          429,
          "quota_exceeded"
        );
      }

      const ipRow = this.db
        .query(
          `SELECT COALESCE(SUM(cost), 0) AS used FROM trial_usage_log
           WHERE ip_hash = ? AND kind = 'gpu' AND created_at >= ?`
        )
        .get(fresh.ip_hash, now - DAY_MS) as { used: number } | null;
      if ((ipRow?.used ?? 0) + cost > this.cfg.trialIpDailyPointsCap) {
        throw new TrialPolicyError(
          `Daily GPU trial limit reached for this IP (${this.cfg.trialIpDailyPointsCap} pts / 24h).`,
          429,
          "quota_exceeded",
          3600
        );
      }

      const globalRow = this.db
        .query(
          `SELECT COALESCE(SUM(cost), 0) AS used FROM trial_usage_log
           WHERE kind = 'gpu' AND created_at >= ?`
        )
        .get(now - DAY_MS) as { used: number } | null;
      if ((globalRow?.used ?? 0) + cost > this.cfg.trialGlobalDailyPoints) {
        throw new TrialPolicyError(
          "Public trial daily GPU capacity has been reached. Please come back tomorrow or use an authorized API key.",
          429,
          "quota_exceeded",
          3600
        );
      }

      this.db
        .query(`UPDATE trial_keys SET points_used = points_used + ?, last_seen_at = ? WHERE id = ?`)
        .run(cost, now, trialId);
      this.db
        .query(
          `INSERT INTO trial_usage_log (id, trial_id, ip_hash, ip_subnet, kind, action, cost, created_at)
           VALUES (?, ?, ?, ?, 'gpu', ?, ?, ?)`
        )
        .run(usageId, trialId, fresh.ip_hash, fresh.ip_subnet, action, cost, now);
    });

    reserveTx();
    this.inflightByTrial.set(trialId, currentKeyInflight + 1);
    this.totalInflight += 1;

    let settled = false;
    const releaseSlot = () => {
      const cur = this.inflightByTrial.get(trialId) ?? 0;
      if (cur <= 1) this.inflightByTrial.delete(trialId);
      else this.inflightByTrial.set(trialId, cur - 1);
      this.totalInflight = Math.max(0, this.totalInflight - 1);
    };

    return {
      trialId,
      usageId,
      cost,
      commit: () => {
        if (settled) return;
        settled = true;
        releaseSlot();
      },
      refund: () => {
        if (settled) return;
        settled = true;
        releaseSlot();
        const refundTx = this.db.transaction(() => {
          const del = this.db.query(`DELETE FROM trial_usage_log WHERE id = ?`).run(usageId);
          if (del.changes > 0) {
            this.db
              .query(`UPDATE trial_keys SET points_used = MAX(0, points_used - ?) WHERE id = ?`)
              .run(cost, trialId);
          }
        });
        refundTx();
      },
    };
  }

  /**
   * Consumes 1 LLM prompt-assist credit for a trial key, enforcing prompt length, RPM, per-key quota, and global daily cap.
   */
  consumeLlmQuota(trialId: string, action: TrialLlmAction, promptLength: number): void {
    if (promptLength > this.cfg.trialLlmMaxPromptChars) {
      throw new TrialPolicyError(
        `Prompt length (${promptLength}) exceeds public trial limit (${this.cfg.trialLlmMaxPromptChars} chars).`,
        400,
        "invalid_request_error"
      );
    }

    const now = Date.now();
    const hits = (this.llmRpmHits.get(trialId) ?? []).filter((ts) => now - ts < RPM_WINDOW_MS);
    if (hits.length >= this.cfg.trialLlmRpm) {
      throw new TrialPolicyError(
        `Prompt optimizer rate limit reached (max ${this.cfg.trialLlmRpm} requests/minute for trial).`,
        429,
        "rate_limit_error",
        15
      );
    }

    const tx = this.db.transaction(() => {
      const fresh = this.db
        .query(`SELECT llm_total, llm_used, ip_hash, ip_subnet FROM trial_keys WHERE id = ? AND revoked = 0 AND expires_at > ?`)
        .get(trialId, now) as { llm_total: number; llm_used: number; ip_hash: string; ip_subnet: string } | null;
      if (!fresh) {
        throw new TrialPolicyError("Trial session expired or revoked.", 401, "authentication_error");
      }
      if (fresh.llm_used + 1 > fresh.llm_total) {
        throw new TrialPolicyError(
          `Trial DeepSeek assist quota exhausted (${fresh.llm_total}/${fresh.llm_total} used).`,
          429,
          "quota_exceeded"
        );
      }

      const globalRow = this.db
        .query(`SELECT COALESCE(SUM(cost), 0) AS used FROM trial_usage_log WHERE kind = 'llm' AND created_at >= ?`)
        .get(now - DAY_MS) as { used: number } | null;
      if ((globalRow?.used ?? 0) + 1 > this.cfg.trialGlobalLlmDailyLimit) {
        throw new TrialPolicyError(
          "Public trial daily LLM assist budget has been reached. Please retry tomorrow.",
          429,
          "quota_exceeded",
          3600
        );
      }

      this.db
        .query(`UPDATE trial_keys SET llm_used = llm_used + 1, last_seen_at = ? WHERE id = ?`)
        .run(now, trialId);
      this.db
        .query(
          `INSERT INTO trial_usage_log (id, trial_id, ip_hash, ip_subnet, kind, action, cost, created_at)
           VALUES (?, ?, ?, ?, 'llm', ?, 1, ?)`
        )
        .run(crypto.randomUUID(), trialId, fresh.ip_hash, fresh.ip_subnet, action, now);
    });

    tx();
    hits.push(now);
    this.llmRpmHits.set(trialId, hits);
  }

  /**
   * Returns expired trial ownerIds (for cascading cleanup of SQLite rows, media files, faces, and voices)
   * and deletes expired trial_keys + stale usage logs.
   */
  collectAndDeleteExpired(now = Date.now()): string[] {
    const expiredRows = this.db
      .query(`SELECT id, owner_id FROM trial_keys WHERE expires_at <= ?`)
      .all(now) as Array<{ id: string; owner_id: string }>;
    if (expiredRows.length === 0) {
      this.db.query(`DELETE FROM trial_pow_consumed WHERE expires_at <= ?`).run(now);
      return [];
    }
    const ownerIds = expiredRows.map((r) => r.owner_id);
    const delTx = this.db.transaction(() => {
      this.db.query(`DELETE FROM trial_keys WHERE expires_at <= ?`).run(now);
      this.db.query(`DELETE FROM trial_pow_consumed WHERE expires_at <= ?`).run(now);
      // Keep usage log for 48h so IP 24h caps remain accurate even if a trial expires early
      this.db.query(`DELETE FROM trial_usage_log WHERE created_at <= ?`).run(now - 2 * DAY_MS);
    });
    delTx();
    for (const r of expiredRows) {
      this.llmRpmHits.delete(r.id);
    }
    return ownerIds;
  }

  get inflightTrialCount(): number {
    return this.totalInflight;
  }
}

export function renderAdminLoginHtml(brandName = "NCNN AIGC Studio"): string {
  const safeBrand = brandName.replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;");
  return `<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width,initial-scale=1" />
  <title>${safeBrand} · Admin Sign In</title>
  <style>
    :root { color-scheme: dark; }
    body {
      margin: 0;
      min-height: 100dvh;
      display: grid;
      place-items: center;
      background: #0b0d12;
      color: #e6eaf2;
      font-family: system-ui, -apple-system, sans-serif;
    }
    form {
      width: min(360px, calc(100vw - 32px));
      padding: 24px;
      border-radius: 14px;
      background: #141821;
      border: 1px solid #262d3d;
      box-shadow: 0 20px 60px rgba(0,0,0,0.45);
    }
    h1 { margin: 0 0 6px; font-size: 16px; }
    p { margin: 0 0 18px; font-size: 12px; color: #8c96ab; }
    input {
      width: 100%;
      box-sizing: border-box;
      padding: 10px 12px;
      border-radius: 8px;
      border: 1px solid #2e374b;
      background: #0d1017;
      color: #fff;
      font-family: ui-monospace, SFMono-Regular, monospace;
      font-size: 13px;
      outline: none;
    }
    input:focus { border-color: #6366f1; }
    button {
      width: 100%;
      margin-top: 12px;
      padding: 10px 12px;
      border: 0;
      border-radius: 8px;
      background: #6366f1;
      color: #fff;
      font-weight: 600;
      font-size: 13px;
      cursor: pointer;
    }
    button:disabled { opacity: 0.5; cursor: default; }
    .err { margin-top: 10px; font-size: 12px; color: #f87171; min-height: 16px; }
  </style>
</head>
<body>
  <form id="f">
    <h1>Admin Access</h1>
    <p>Enter an authorized administrator API key to unlock the full studio console.</p>
    <input id="k" type="password" autocomplete="current-password" placeholder="sk-..." required autofocus />
    <button id="b" type="submit">Sign In</button>
    <div id="e" class="err"></div>
  </form>
  <script>
    const f = document.getElementById("f");
    const k = document.getElementById("k");
    const b = document.getElementById("b");
    const e = document.getElementById("e");
    f.addEventListener("submit", async (ev) => {
      ev.preventDefault();
      e.textContent = "";
      b.disabled = true;
      try {
        const r = await fetch("/api/auth/login", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          credentials: "include",
          body: JSON.stringify({ api_key: k.value.trim() }),
        });
        const j = await r.json().catch(() => ({}));
        if (!r.ok) {
          e.textContent = (j && j.error && j.error.message) || "Invalid API key";
          b.disabled = false;
          return;
        }
        window.location.href = "/";
      } catch (err) {
        e.textContent = String(err);
        b.disabled = false;
      }
    });
  </script>
</body>
</html>`;
}

export function buildAgentLlmsGuide(
  baseUrl: string,
  cfg: ServerConfig,
  allowedModelIds: string[]
): string {
  const origin = baseUrl.replace(/\/+$/, "");
  const powNote =
    cfg.trialAgentPowBaseBits > 0
      ? `PoW enabled (base ${cfg.trialAgentPowBaseBits} leading zero bits on SHA-256(salt + ":" + nonce))`
      : "PoW disabled (direct registration)";
  return `# ${cfg.brandName} — Public Trial Agent Guide

Base URL: ${origin}
OpenAPI Spec: ${origin}/openapi.json

## Quick Start (No Pre-Issued API Key Required)

1. Request a PoW challenge:
   POST ${origin}/v1/trial/challenge
   Response: { "challenge_token", "salt", "difficulty_bits", "expires_at" }

2. Solve SHA-256 PoW (${powNote}):
   Find string \`nonce\` where \`sha256(salt + ":" + nonce)\` has >= \`difficulty_bits\` leading zero bits.

   Python snippet:
   \`\`\`python
   import hashlib, requests
   BASE = "${origin}"
   c = requests.post(f"{BASE}/v1/trial/challenge").json()
   salt, bits, nonce = c["salt"], c["difficulty_bits"], 0
   while True:
       h = int.from_bytes(hashlib.sha256(f"{salt}:{nonce}".encode()).digest(), "big")
       if (h >> (256 - bits)) == 0:
           break
       nonce += 1
   reg = requests.post(f"{BASE}/v1/trial/register", json={
       "challenge_token": c["challenge_token"],
       "nonce": str(nonce),
       "agent_name": "my-agent",
   }).json()
   API_KEY = reg["api_key"]
   \`\`\`

3. Call standard OpenAI-compatible & Studio endpoints with \`Authorization: Bearer <API_KEY>\`:
   - GET  ${origin}/v1/trial/me            — Check remaining points, LLM quota & expiry
   - GET  ${origin}/v1/models              — List available models
   - POST ${origin}/v1/images/generations  — Text-to-image & multi-ref edit (1 pt; +1 pt with sr_scale)
   - POST ${origin}/v1/images/edits        — Multipart image edit (1 pt)
   - POST ${origin}/v1/images/upscale      — Super-resolution up to 2x (1 pt)
   - POST ${origin}/v1/images/cutout       — Background removal (1 pt)
   - POST ${origin}/v1/videos/generations  — Audio-video generation (${cfg.trialVideoCostPoints} pts, <= ${cfg.trialMaxVideoRes}, <= ${cfg.trialMaxVideoFrames} frames)
   - POST ${origin}/v1/audio/speech        — TTS synthesis (1 pt)
   - POST ${origin}/v1/files               — Upload reference image/audio (tenant-isolated)
   - GET  ${origin}/v1/tasks/{id}          — Retrieve task status and generated media URLs
   - POST ${origin}/api/optimize-prompt    — DeepSeek prompt optimizer (${cfg.trialLlmQuotaPerKey} calls / ${cfg.trialTtlHours}h)

## Public Trial Policy
- Points per key: ${cfg.trialPointsPerKey} pts / ${cfg.trialTtlHours}h (image/edit/upscale/cutout/TTS = 1 pt, video = ${cfg.trialVideoCostPoints} pts)
- DeepSeek assist quota: ${cfg.trialLlmQuotaPerKey} calls / ${cfg.trialTtlHours}h (max ${cfg.trialLlmMaxPromptChars} chars/prompt, ${cfg.trialLlmRpm} RPM)
- Image caps: up to 1K (${cfg.trialMaxImagePixels} px), batch n=1, max ${cfg.trialMaxRefImages} ref images
- Concurrency: ${cfg.trialMaxConcurrencyPerKey} active GPU job per trial key
- Allowed models: ${allowedModelIds.length > 0 ? allowedModelIds.join(", ") : "(all online models)"}
- Isolation & TTL: All generated media, assets, faces, voices, and history are strictly isolated per key and purged automatically after ${cfg.trialTtlHours}h.
`;
}

