import crypto from "node:crypto";
import type { ServerConfig } from "./config";
import type { TrialManager } from "./trial";
import { extractClientIp } from "./trial";
import { errorResponse, jsonResponse } from "./utils";

const SESSION_COOKIE = "agi_session";
const TRIAL_COOKIE = "agi_trial";
const LOGIN_WINDOW_MS = 60_000;
const LOGIN_MAX_FAILS = 10;

interface RateEntry {
  count: number;
  resetAt: number;
}

export type PrincipalRole = "admin" | "user" | "trial";

export interface AuthContext {
  authenticated: boolean;
  role: PrincipalRole;
  ownerId: string;
  trialId?: string;
  keyPrefix?: string;
  via: "none" | "api_key" | "session" | "user_api_key" | "trial_key" | "trial_cookie";
}

function sha256Buf(input: string): Buffer {
  return crypto.createHash("sha256").update(input, "utf8").digest();
}

function sha256Hex(input: string): string {
  return crypto.createHash("sha256").update(input, "utf8").digest("hex");
}

function constantTimeInList(candidate: string, allowed: string[]): boolean {
  if (!candidate || allowed.length === 0) return false;
  const candHash = sha256Buf(candidate);
  let matched = false;
  for (const key of allowed) {
    const keyHash = sha256Buf(key);
    if (crypto.timingSafeEqual(candHash, keyHash)) {
      matched = true;
    }
  }
  return matched;
}

export function parseCookies(header: string | null): Record<string, string> {
  const out: Record<string, string> = {};
  if (!header) return out;
  for (const part of header.split(";")) {
    const idx = part.indexOf("=");
    if (idx <= 0) continue;
    const k = part.slice(0, idx).trim();
    const v = part.slice(idx + 1).trim();
    if (k) {
      try {
        out[k] = decodeURIComponent(v);
      } catch {
        out[k] = v;
      }
    }
  }
  return out;
}

export class AuthManager {
  readonly enabled: boolean;
  readonly publicTrialEnabled: boolean;
  readonly sessionSecret: string;
  private readonly apiKeys: string[];
  private readonly userApiKeys: string[];
  private readonly workerTokens: string[];
  private readonly trustedProxies: string[];
  private readonly sessionTtlMs: number;
  private readonly loginFails = new Map<string, RateEntry>();

  constructor(cfg: ServerConfig) {
    this.apiKeys = cfg.apiKeys;
    this.userApiKeys = cfg.userApiKeys;
    this.workerTokens = cfg.workerTokens;
    this.trustedProxies = cfg.trustedProxies;
    this.enabled = cfg.authRequired;
    this.publicTrialEnabled = cfg.publicTrialEnabled;
    this.sessionSecret = cfg.sessionSecret || crypto.randomBytes(32).toString("hex");
    this.sessionTtlMs = Math.max(300, cfg.sessionTtlSec) * 1000;

    if (this.enabled && !this.publicTrialEnabled && this.apiKeys.length === 0 && this.userApiKeys.length === 0) {
      throw new Error(
        "QI_AUTH_REQUIRED is enabled (or QI_ROLE=gateway) but QI_API_KEYS is empty. Set QI_API_KEYS=sk-..."
      );
    }
  }

  verifyAdminApiKey(key: string): boolean {
    return constantTimeInList(key.trim(), this.apiKeys);
  }

  verifyUserApiKey(key: string): boolean {
    return constantTimeInList(key.trim(), this.userApiKeys);
  }

  verifyApiKey(key: string): boolean {
    return this.verifyAdminApiKey(key) || this.verifyUserApiKey(key);
  }

  verifyWorkerToken(token: string): boolean {
    if (this.workerTokens.length > 0) {
      return constantTimeInList(token.trim(), this.workerTokens);
    }
    if (!this.enabled) return true;
    return false;
  }

  private signToken(payload: string): string {
    const sig = crypto.createHmac("sha256", this.sessionSecret).update(payload).digest("hex");
    return `${payload}.${sig}`;
  }

  private verifySignedParts(token: string, expectedPartCount: number): string[] | null {
    const parts = token.split(".");
    if (parts.length !== expectedPartCount) return null;
    const sigHex = parts[parts.length - 1];
    const payload = parts.slice(0, -1).join(".");
    const expected = crypto.createHmac("sha256", this.sessionSecret).update(payload).digest("hex");
    const a = Buffer.from(sigHex, "utf8");
    const b = Buffer.from(expected, "utf8");
    if (a.length !== b.length) return null;
    if (!crypto.timingSafeEqual(a, b)) return null;
    return parts;
  }

  private signSession(expMs: number, nonce: string, role: "admin" | "user", ownerId: string): string {
    // Format: v2.<role>.<ownerId>.<expMs>.<nonce>.<sig>
    const encodedOwner = Buffer.from(ownerId, "utf8").toString("base64url");
    return this.signToken(`v2.${role}.${encodedOwner}.${expMs}.${nonce}`);
  }

  private verifySessionToken(token: string): { role: "admin" | "user"; ownerId: string } | null {
    // Support v2 role-aware cookie
    if (token.startsWith("v2.")) {
      const parts = this.verifySignedParts(token, 6);
      if (!parts) return null;
      const [, roleRaw, encodedOwner, expStr, nonce] = parts;
      const expMs = Number(expStr);
      if (!Number.isFinite(expMs) || expMs <= Date.now() || !nonce) return null;
      if (roleRaw !== "admin" && roleRaw !== "user") return null;
      const ownerId = Buffer.from(encodedOwner, "base64url").toString("utf8");
      if (!ownerId) return null;
      return { role: roleRaw, ownerId };
    }
    // Backwards-compatible v1 admin session cookie: <expMs>.<nonce>.<sig>
    const parts = this.verifySignedParts(token, 3);
    if (!parts) return null;
    const [expStr, nonce] = parts;
    const expMs = Number(expStr);
    if (!Number.isFinite(expMs) || expMs <= Date.now() || !nonce) return null;
    return { role: "admin", ownerId: "admin" };
  }

  signTrialCookie(trialId: string, expMs: number): string {
    return this.signToken(`tr.${trialId}.${expMs}`);
  }

  verifyTrialCookie(token: string): string | null {
    const parts = this.verifySignedParts(token, 4);
    if (!parts) return null;
    const [prefix, trialId, expStr] = parts;
    const expMs = Number(expStr);
    if (prefix !== "tr" || !trialId || !Number.isFinite(expMs) || expMs <= Date.now()) return null;
    return trialId;
  }

  readTrialCookieId(req: Request): string | undefined {
    const cookies = parseCookies(req.headers.get("cookie"));
    const raw = cookies[TRIAL_COOKIE];
    if (!raw) return undefined;
    return this.verifyTrialCookie(raw) ?? undefined;
  }

  buildTrialSetCookie(req: Request, trialId: string, expiresAtMs: number): string {
    const token = this.signTrialCookie(trialId, expiresAtMs);
    const maxAgeSec = Math.max(60, Math.floor((expiresAtMs - Date.now()) / 1000));
    const secureFlag = this.isHttpsRequest(req) ? "; Secure" : "";
    return `${TRIAL_COOKIE}=${encodeURIComponent(token)}; Path=/; HttpOnly; SameSite=Lax; Max-Age=${maxAgeSec}${secureFlag}`;
  }

  authenticateRequest(req: Request, trialManager?: TrialManager | null): AuthContext {
    if (!this.enabled) {
      return { authenticated: true, role: "admin", ownerId: "admin", via: "none" };
    }

    const extractBearer = (): string => {
      const authHeader = req.headers.get("authorization");
      if (authHeader && authHeader.toLowerCase().startsWith("bearer ")) {
        return authHeader.slice(7).trim();
      }
      return req.headers.get("x-api-key")?.trim() ?? "";
    };

    const apiToken = extractBearer();
    if (apiToken) {
      if (this.verifyAdminApiKey(apiToken)) {
        return { authenticated: true, role: "admin", ownerId: "admin", via: "api_key" };
      }
      if (this.verifyUserApiKey(apiToken)) {
        return {
          authenticated: true,
          role: "user",
          ownerId: `key:${sha256Hex(apiToken).slice(0, 12)}`,
          keyPrefix: apiToken.slice(0, 10),
          via: "user_api_key",
        };
      }
      if (this.publicTrialEnabled && trialManager && apiToken.startsWith("sk-trial-")) {
        const rec = trialManager.verifyTrialKey(apiToken);
        if (rec) {
          return {
            authenticated: true,
            role: "trial",
            ownerId: rec.ownerId,
            trialId: rec.id,
            keyPrefix: rec.keyPrefix,
            via: "trial_key",
          };
        }
      }
    }

    const cookies = parseCookies(req.headers.get("cookie"));
    const sessionToken = cookies[SESSION_COOKIE];
    if (sessionToken) {
      const verified = this.verifySessionToken(sessionToken);
      if (verified) {
        return {
          authenticated: true,
          role: verified.role,
          ownerId: verified.ownerId,
          via: "session",
        };
      }
    }

    if (this.publicTrialEnabled && trialManager) {
      const trialToken = cookies[TRIAL_COOKIE];
      if (trialToken) {
        const trialId = this.verifyTrialCookie(trialToken);
        if (trialId) {
          const rec = trialManager.getActiveById(trialId);
          if (rec) {
            return {
              authenticated: true,
              role: "trial",
              ownerId: rec.ownerId,
              trialId: rec.id,
              keyPrefix: rec.keyPrefix,
              via: "trial_cookie",
            };
          }
        }
      }
    }

    return { authenticated: false, role: "trial", ownerId: "", via: "none" };
  }

  private checkRateLimit(ip: string): { allowed: boolean; retryAfterSec: number } {
    const now = Date.now();
    const entry = this.loginFails.get(ip);
    if (!entry || entry.resetAt <= now) {
      return { allowed: true, retryAfterSec: 0 };
    }
    if (entry.count >= LOGIN_MAX_FAILS) {
      return { allowed: false, retryAfterSec: Math.ceil((entry.resetAt - now) / 1000) };
    }
    return { allowed: true, retryAfterSec: 0 };
  }

  private recordLoginFailure(ip: string): void {
    const now = Date.now();
    const entry = this.loginFails.get(ip);
    if (!entry || entry.resetAt <= now) {
      this.loginFails.set(ip, { count: 1, resetAt: now + LOGIN_WINDOW_MS });
    } else {
      entry.count += 1;
    }
    if (this.loginFails.size > 1000) {
      for (const [k, v] of this.loginFails.entries()) {
        if (v.resetAt <= now) this.loginFails.delete(k);
      }
    }
  }

  isHttpsRequest(req: Request): boolean {
    const proto = req.headers.get("x-forwarded-proto");
    if (proto) return proto.toLowerCase().includes("https");
    try {
      return new URL(req.url).protocol === "https:";
    } catch {
      return false;
    }
  }

  async handleLogin(req: Request, socketIp?: string | null): Promise<Response> {
    if (!this.enabled) {
      return jsonResponse({ ok: true, authRequired: false, authenticated: true, role: "admin" });
    }

    const ip = extractClientIp(req, socketIp, this.trustedProxies);
    const limit = this.checkRateLimit(ip);
    if (!limit.allowed) {
      return errorResponse(
        `Too many failed login attempts. Retry in ${limit.retryAfterSec}s.`,
        429,
        "rate_limit_error"
      );
    }

    let apiKey = "";
    try {
      const body = (await req.json()) as { api_key?: string; apiKey?: string };
      apiKey = String(body.api_key ?? body.apiKey ?? "").trim();
    } catch {
      return errorResponse("Invalid JSON body", 400);
    }

    let role: "admin" | "user" | null = null;
    let ownerId = "admin";
    if (this.verifyAdminApiKey(apiKey)) {
      role = "admin";
      ownerId = "admin";
    } else if (this.verifyUserApiKey(apiKey)) {
      role = "user";
      ownerId = `key:${sha256Hex(apiKey).slice(0, 12)}`;
    }

    if (!role) {
      this.recordLoginFailure(ip);
      return errorResponse("Invalid API key", 401, "authentication_error");
    }

    this.loginFails.delete(ip);
    const expMs = Date.now() + this.sessionTtlMs;
    const nonce = crypto.randomBytes(16).toString("hex");
    const token = this.signSession(expMs, nonce, role, ownerId);
    const maxAgeSec = Math.floor(this.sessionTtlMs / 1000);
    const secureFlag = this.isHttpsRequest(req) ? "; Secure" : "";
    const cookie = `${SESSION_COOKIE}=${encodeURIComponent(token)}; Path=/; HttpOnly; SameSite=Lax; Max-Age=${maxAgeSec}${secureFlag}`;

    return jsonResponse(
      { ok: true, authRequired: true, authenticated: true, role, expiresAt: expMs },
      200,
      { "Set-Cookie": cookie }
    );
  }

  handleLogout(req: Request): Response {
    const secureFlag = this.isHttpsRequest(req) ? "; Secure" : "";
    const cookie = `${SESSION_COOKIE}=; Path=/; HttpOnly; SameSite=Lax; Max-Age=0${secureFlag}`;
    return jsonResponse({ ok: true, authenticated: false }, 200, { "Set-Cookie": cookie });
  }

  handleMe(req: Request, trialManager?: TrialManager | null): Response {
    const ctx = this.authenticateRequest(req, trialManager);
    const trialRec =
      ctx.role === "trial" && ctx.trialId && trialManager ? trialManager.getActiveById(ctx.trialId) : null;
    return jsonResponse({
      ok: true,
      authRequired: this.enabled,
      publicTrialEnabled: this.publicTrialEnabled,
      authenticated: ctx.authenticated,
      role: ctx.authenticated ? ctx.role : null,
      via: ctx.via,
      trial: trialRec && trialManager ? trialManager.toSnapshot(trialRec) : null,
    });
  }
}
