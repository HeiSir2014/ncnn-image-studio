import crypto from "node:crypto";
import type { ServerConfig } from "./config";
import { errorResponse, jsonResponse } from "./utils";

const SESSION_COOKIE = "agi_session";
const LOGIN_WINDOW_MS = 60_000;
const LOGIN_MAX_FAILS = 10;

interface RateEntry {
  count: number;
  resetAt: number;
}

export interface AuthContext {
  authenticated: boolean;
  via: "none" | "api_key" | "session";
}

function sha256Buf(input: string): Buffer {
  return crypto.createHash("sha256").update(input, "utf8").digest();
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

function parseCookies(header: string | null): Record<string, string> {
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

function getClientIp(req: Request): string {
  const xff = req.headers.get("x-forwarded-for");
  if (xff) {
    const first = xff.split(",")[0]?.trim();
    if (first) return first;
  }
  const realIp = req.headers.get("x-real-ip")?.trim();
  if (realIp) return realIp;
  return "local";
}

export class AuthManager {
  readonly enabled: boolean;
  private readonly apiKeys: string[];
  private readonly workerTokens: string[];
  private readonly sessionSecret: string;
  private readonly sessionTtlMs: number;
  private readonly loginFails = new Map<string, RateEntry>();

  constructor(cfg: ServerConfig) {
    this.apiKeys = cfg.apiKeys;
    this.workerTokens = cfg.workerTokens;
    this.enabled = cfg.authRequired;
    this.sessionSecret = cfg.sessionSecret || crypto.randomBytes(32).toString("hex");
    this.sessionTtlMs = Math.max(300, cfg.sessionTtlSec) * 1000;

    if (this.enabled && this.apiKeys.length === 0) {
      throw new Error(
        "QI_AUTH_REQUIRED is enabled (or QI_ROLE=gateway) but QI_API_KEYS is empty. Set QI_API_KEYS=sk-..."
      );
    }
  }

  verifyApiKey(key: string): boolean {
    return constantTimeInList(key.trim(), this.apiKeys);
  }

  verifyWorkerToken(token: string): boolean {
    if (this.workerTokens.length > 0) {
      return constantTimeInList(token.trim(), this.workerTokens);
    }
    if (!this.enabled) return true;
    return false;
  }

  private signSession(expMs: number, nonce: string): string {
    const payload = `${expMs}.${nonce}`;
    const sig = crypto.createHmac("sha256", this.sessionSecret).update(payload).digest("hex");
    return `${payload}.${sig}`;
  }

  private verifySessionToken(token: string): boolean {
    const parts = token.split(".");
    if (parts.length !== 3) return false;
    const [expStr, nonce, sigHex] = parts;
    const expMs = Number(expStr);
    if (!Number.isFinite(expMs) || expMs <= Date.now() || !nonce || !sigHex) return false;
    const expected = crypto
      .createHmac("sha256", this.sessionSecret)
      .update(`${expStr}.${nonce}`)
      .digest("hex");
    const a = Buffer.from(sigHex, "utf8");
    const b = Buffer.from(expected, "utf8");
    if (a.length !== b.length) return false;
    return crypto.timingSafeEqual(a, b);
  }

  authenticateRequest(req: Request): AuthContext {
    if (!this.enabled) {
      return { authenticated: true, via: "none" };
    }

    const authHeader = req.headers.get("authorization");
    if (authHeader && authHeader.toLowerCase().startsWith("bearer ")) {
      const token = authHeader.slice(7).trim();
      if (this.verifyApiKey(token)) {
        return { authenticated: true, via: "api_key" };
      }
    }

    const xApiKey = req.headers.get("x-api-key");
    if (xApiKey && this.verifyApiKey(xApiKey)) {
      return { authenticated: true, via: "api_key" };
    }

    const cookies = parseCookies(req.headers.get("cookie"));
    const sessionToken = cookies[SESSION_COOKIE];
    if (sessionToken && this.verifySessionToken(sessionToken)) {
      return { authenticated: true, via: "session" };
    }

    return { authenticated: false, via: "none" };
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

  private isHttpsRequest(req: Request): boolean {
    const proto = req.headers.get("x-forwarded-proto");
    if (proto) return proto.toLowerCase().includes("https");
    try {
      return new URL(req.url).protocol === "https:";
    } catch {
      return false;
    }
  }

  async handleLogin(req: Request): Promise<Response> {
    if (!this.enabled) {
      return jsonResponse({ ok: true, authRequired: false, authenticated: true });
    }

    const ip = getClientIp(req);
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

    if (!this.verifyApiKey(apiKey)) {
      this.recordLoginFailure(ip);
      return errorResponse("Invalid API key", 401, "authentication_error");
    }

    this.loginFails.delete(ip);
    const expMs = Date.now() + this.sessionTtlMs;
    const nonce = crypto.randomBytes(16).toString("hex");
    const token = this.signSession(expMs, nonce);
    const maxAgeSec = Math.floor(this.sessionTtlMs / 1000);
    const secureFlag = this.isHttpsRequest(req) ? "; Secure" : "";
    const cookie = `${SESSION_COOKIE}=${encodeURIComponent(token)}; Path=/; HttpOnly; SameSite=Lax; Max-Age=${maxAgeSec}${secureFlag}`;

    return jsonResponse(
      { ok: true, authRequired: true, authenticated: true, expiresAt: expMs },
      200,
      { "Set-Cookie": cookie }
    );
  }

  handleLogout(req: Request): Response {
    const secureFlag = this.isHttpsRequest(req) ? "; Secure" : "";
    const cookie = `${SESSION_COOKIE}=; Path=/; HttpOnly; SameSite=Lax; Max-Age=0${secureFlag}`;
    return jsonResponse({ ok: true, authenticated: false }, 200, { "Set-Cookie": cookie });
  }

  handleMe(req: Request): Response {
    const ctx = this.authenticateRequest(req);
    return jsonResponse({
      ok: true,
      authRequired: this.enabled,
      authenticated: ctx.authenticated,
      via: ctx.via,
    });
  }
}
