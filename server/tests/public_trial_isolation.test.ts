import { afterAll, describe, expect, it } from "bun:test";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { AuthManager } from "../src/auth";
import { loadConfig, type ServerConfig } from "../src/config";
import { HistoryStore, sanitizeHistoryRecordForPublic } from "../src/history";
import { handleListFaces, handleRegisterFace, purgeFacesForOwner } from "../src/routes/faces";
import {
  extractClientIp,
  normalizeIpSubnet,
  sanitizePublicError,
  solvePowChallenge,
  TrialManager,
  TrialPolicyError,
} from "../src/trial";
import type { FaceDetectResult } from "../src/types";

const tmpRoots: string[] = [];
function makeTmpDir(prefix: string): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), prefix));
  tmpRoots.push(dir);
  return dir;
}

function makeTestCfg(tmpDir: string, overrides: Partial<ServerConfig> = {}): ServerConfig {
  const base = loadConfig();
  return {
    ...base,
    role: "gateway",
    dataDir: tmpDir,
    staticDir: path.join(tmpDir, "static"),
    outputRootDir: tmpDir,
    authRequired: true,
    publicTrialEnabled: true,
    apiKeys: ["sk-admin-secret-001"],
    userApiKeys: ["sk-user-tenant-001"],
    workerTokens: ["wk-secret-001"],
    sessionSecret: "test-session-secret-for-public-trial-suite",
    trustedProxies: ["127.0.0.1", "::1"],
    trialTtlHours: 24,
    trialPointsPerKey: 30,
    trialVideoCostPoints: 6,
    trialLlmQuotaPerKey: 300,
    trialMaxKeysPerIpPerChannel: 5,
    trialIpDailyPointsCap: 90,
    trialGlobalDailyPoints: 600,
    trialGlobalLlmDailyLimit: 5000,
    trialAgentPowBaseBits: 8, // Fast deterministic PoW for unit tests
    trialAllowedModels: ["qwen-image-2.1-turbo", "flux3-klein"],
    trialMaxImagePixels: 1024 * 1280,
    trialMaxRefImages: 4,
    trialMaxVideoRes: "480P",
    trialMaxVideoFrames: 81,
    trialMaxConcurrencyPerKey: 1,
    trialMaxQueued: 6,
    trialLlmMaxPromptChars: 2000,
    trialLlmRpm: 10,
    ...overrides,
  };
}

afterAll(() => {
  for (const dir of tmpRoots) {
    try {
      fs.rmSync(dir, { recursive: true, force: true });
    } catch {
      // ignore cleanup
    }
  }
});

describe("Public Trial: IP Trust, Browser Fingerprint, Agent PoW & Unified Points", () => {
  it("extractClientIp ignores spoofed X-Forwarded-For from untrusted peers and normalizes subnets", () => {
    const req = new Request("http://localhost/", {
      headers: { "x-forwarded-for": "8.8.8.8, 1.1.1.1", "cf-connecting-ip": "9.9.9.9" },
    });
    expect(extractClientIp(req, "203.0.113.42", ["127.0.0.1"])).toBe("203.0.113.42");
    expect(extractClientIp(req, "127.0.0.1", ["127.0.0.1"])).toBe("9.9.9.9");
    expect(normalizeIpSubnet("203.0.113.42")).toBe("203.0.113.0/24");
    expect(normalizeIpSubnet("::ffff:203.0.113.99")).toBe("203.0.113.0/24");
    expect(normalizeIpSubnet("2001:db8:abcd:12::34")).toBe("2001:0db8:abcd:0012::/64");
  });

  it("resumes browser trial on same fingerprint+subnet and caps new web keys at 5 per IP/24h", () => {
    const dir = makeTmpDir("trial-web-");
    const cfg = makeTestCfg(dir);
    const history = new HistoryStore(path.join(dir, "studio.sqlite"), cfg.staticDir);
    const tm = new TrialManager(history.database, cfg, cfg.sessionSecret);

    const first = tm.issueOrResumeWebTrial({ clientIp: "198.51.100.10", fingerprint: "fp-device-alpha-001" });
    expect(first.resumed).toBe(false);
    expect(first.apiKey?.startsWith("sk-trial-")).toBe(true);

    // Same fingerprint in same /24 subnet resumes the SAME trial key without minting a new one
    const resumed = tm.issueOrResumeWebTrial({ clientIp: "198.51.100.55", fingerprint: "fp-device-alpha-001" });
    expect(resumed.resumed).toBe(true);
    expect(resumed.record.id).toBe(first.record.id);

    // 4 more distinct devices behind same NAT IP succeed (total 5)
    for (let i = 2; i <= 5; i++) {
      const res = tm.issueOrResumeWebTrial({ clientIp: "198.51.100.10", fingerprint: `fp-device-extra-00${i}` });
      expect(res.resumed).toBe(false);
    }

    // 6th distinct device on same IP within 24h is rejected with 429
    expect(() =>
      tm.issueOrResumeWebTrial({ clientIp: "198.51.100.10", fingerprint: "fp-device-extra-006" })
    ).toThrow(TrialPolicyError);
  });

  it("enforces escalating SHA-256 PoW, replay protection, and 5-key/24h cap for Agent registration", () => {
    const dir = makeTmpDir("trial-agent-");
    const cfg = makeTestCfg(dir, { trialAgentPowBaseBits: 8 });
    const history = new HistoryStore(path.join(dir, "studio.sqlite"), cfg.staticDir);
    const tm = new TrialManager(history.database, cfg, cfg.sessionSecret);

    // Missing PoW fails
    expect(() => tm.registerAgentTrial({ clientIp: "198.51.100.20", agentName: "bot" })).toThrow(TrialPolicyError);

    // Challenge 1 (base 8 bits)
    const ch1 = tm.issueAgentChallenge("198.51.100.20");
    expect(ch1.difficultyBits).toBe(8);
    const nonce1 = solvePowChallenge(ch1.salt, ch1.difficultyBits);
    const reg1 = tm.registerAgentTrial({
      clientIp: "198.51.100.20",
      agentName: "claude-agent-1",
      challengeToken: ch1.challengeToken,
      nonce: nonce1,
    });
    expect(reg1.apiKey.startsWith("sk-trial-")).toBe(true);

    // Replaying same challenge is rejected (409)
    expect(() =>
      tm.registerAgentTrial({
        clientIp: "198.51.100.20",
        challengeToken: ch1.challengeToken,
        nonce: nonce1,
      })
    ).toThrow(TrialPolicyError);

    // Challenge 2 escalates difficulty (8 + 2 = 10 bits)
    const ch2 = tm.issueAgentChallenge("198.51.100.20");
    expect(ch2.difficultyBits).toBe(10);

    // Register remaining 4 keys (total 5)
    for (let i = 2; i <= 5; i++) {
      const ch = tm.issueAgentChallenge("198.51.100.20");
      const nonce = solvePowChallenge(ch.salt, ch.difficultyBits);
      tm.registerAgentTrial({
        clientIp: "198.51.100.20",
        agentName: `agent-${i}`,
        challengeToken: ch.challengeToken,
        nonce,
      });
    }

    // 6th challenge is blocked by per-IP 24h cap
    expect(() => tm.issueAgentChallenge("198.51.100.20")).toThrow(TrialPolicyError);
  });

  it("enforces unified points (image=1, video=6), refund on failure, concurrency=1, and DeepSeek 300/24h + length/RPM limits", () => {
    const dir = makeTmpDir("trial-points-");
    const cfg = makeTestCfg(dir, {
      trialPointsPerKey: 10,
      trialVideoCostPoints: 6,
      trialLlmQuotaPerKey: 3,
      trialLlmMaxPromptChars: 50,
      trialLlmRpm: 10,
    });
    const history = new HistoryStore(path.join(dir, "studio.sqlite"), cfg.staticDir);
    const tm = new TrialManager(history.database, cfg, cfg.sessionSecret);
    const { record } = tm.issueOrResumeWebTrial({ clientIp: "203.0.113.5", fingerprint: "fp-points-001" });

    // Acquire 1 pt image permit -> blocks concurrent 2nd permit -> commit releases concurrency slot
    const p1 = tm.acquireGpuPermit(record.id, "image_gen", 1);
    expect(() => tm.acquireGpuPermit(record.id, "image_gen", 1)).toThrow(/concurrency/i);
    p1.commit();
    expect(tm.getActiveById(record.id)!.pointsUsed).toBe(1);

    // Acquire 6 pt video permit -> refund restores full 6 pts
    const pVidFail = tm.acquireGpuPermit(record.id, "video");
    expect(tm.getActiveById(record.id)!.pointsUsed).toBe(7);
    pVidFail.refund();
    expect(tm.getActiveById(record.id)!.pointsUsed).toBe(1);

    // Commit a real video (6 pts -> total 7 pts used, 3 remaining)
    const pVidOk = tm.acquireGpuPermit(record.id, "video");
    pVidOk.commit();
    expect(tm.getActiveById(record.id)!.pointsUsed).toBe(7);

    // Second video needs 6 pts > 3 remaining -> rejected
    expect(() => tm.acquireGpuPermit(record.id, "video")).toThrow(/Insufficient trial points/i);

    // DeepSeek prompt length limit
    expect(() => tm.consumeLlmQuota(record.id, "llm_opt", 51)).toThrow(/exceeds public trial limit/i);

    // DeepSeek quota (3 allowed, 4th blocked)
    tm.consumeLlmQuota(record.id, "llm_opt", 20);
    tm.consumeLlmQuota(record.id, "llm_3d", 20);
    tm.consumeLlmQuota(record.id, "llm_vision", 20);
    expect(() => tm.consumeLlmQuota(record.id, "llm_opt", 10)).toThrow(/exhausted/i);
  });
});

describe("Tenant Isolation, Worker Redaction & Public Bundle Zero-Leak Audit", () => {
  it("strictly isolates generations, media files, assets, boards, recipes, projects, and faces across trial keys and purges expired tenants", async () => {
    const dir = makeTmpDir("trial-iso-");
    const cfg = makeTestCfg(dir);
    const history = new HistoryStore(path.join(dir, "studio.sqlite"), cfg.staticDir);
    const tm = new TrialManager(history.database, cfg, cfg.sessionSecret);

    const a = tm.issueOrResumeWebTrial({ clientIp: "198.51.100.1", fingerprint: "fp-tenant-aaa" });
    const b = tm.issueOrResumeWebTrial({ clientIp: "198.51.100.2", fingerprint: "fp-tenant-bbb" });
    const ownerA = a.record.ownerId;
    const ownerB = b.record.ownerId;

    // Tenant A creates a generation, media file, ref file, recipe, board, asset, project
    fs.mkdirSync(cfg.staticDir, { recursive: true });
    fs.writeFileSync(path.join(cfg.staticDir, "gen_a.png"), Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0, 0, 0, 0]));
    const refA = history.saveRefBuffers([Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 1, 2, 3, 4])], ownerA);
    const jobA = history.startJob({
      ownerId: ownerA,
      source: "studio",
      model: "qwen-image-2.1-turbo",
      backend: "remote_ws@secret-4090-host",
      workerId: "secret-4090-host",
      prompt: "secret prompt from A",
      width: 1024,
      height: 1024,
      batch: 1,
      refCount: 1,
      refFiles: refA,
    });
    history.completeJob(
      jobA,
      ["gen_a.png"],
      { visionMs: 0, textEncoderMs: 10, vaeEncoderMs: 0, transformerMs: 100, vaeDecoderMs: 20, totalMs: 130 },
      "secret-4090-host",
      [{ file: "gen_a.png", seed: 42, timings: { visionMs: 0, textEncoderMs: 10, vaeEncoderMs: 0, transformerMs: 100, vaeDecoderMs: 20, totalMs: 130 }, workerId: "secret-4090-host", backend: "remote_ws@secret-4090-host" }]
    );
    const recipeA = history.saveRecipe({ ownerId: ownerA, name: "Recipe A", model: "flux3-klein", prompt: "pA" });
    const boardA = history.createBoard("Board A", "#4F6EF7", ownerA);
    const assetA = history.saveStudioAsset({ ownerId: ownerA, name: "HeroA", imageUrl: "/files/gen_a.png" });
    const projA = history.saveProject({ ownerId: ownerA, name: "Movie A" });

    // Tenant B cannot see or mutate ANY of Tenant A's data or files
    expect(history.list(50, 0, undefined, { ownerId: ownerB })).toHaveLength(0);
    expect(history.getById(jobA, ownerB)).toBeNull();
    expect(history.delete(jobA, ownerB)).toBe(false);
    expect(history.canAccessMediaFile("static", "gen_a.png", ownerA, false)).toBe(true);
    expect(history.canAccessMediaFile("static", "gen_a.png", ownerB, false)).toBe(false);
    expect(history.canAccessMediaFile("refs", refA[0], ownerB, false)).toBe(false);
    expect(history.canAccessMediaFile("static", "gen_a.png", "admin", true)).toBe(true);
    expect(history.listRecipes(ownerB)).toHaveLength(0);
    expect(history.deleteRecipe(recipeA.id, ownerB)).toBe(false);
    expect(history.listBoards(ownerB)).toHaveLength(0);
    expect(history.deleteBoard(boardA.id, ownerB)).toBe(false);
    expect(history.listStudioAssets(undefined, undefined, ownerB)).toHaveLength(0);
    expect(history.deleteStudioAsset(assetA.id, ownerB)).toBe(false);
    expect(history.listProjects(undefined, ownerB)).toHaveLength(0);
    expect(history.deleteProject(projA.id, ownerB)).toBe(false);

    // Public history record redaction strips workerId and backend hostnames
    const recA = history.getById(jobA, ownerA)!;
    const redacted = sanitizeHistoryRecordForPublic(recA);
    expect(redacted.workerId).toBeNull();
    expect(redacted.backend).not.toContain("secret-4090-host");
    expect(redacted.items[0].workerId).toBeUndefined();
    expect(redacted.items[0].backend).not.toContain("secret-4090-host");
    expect(sanitizePublicError("Worker 'my-home-4090' disconnected during inference")).not.toContain("my-home-4090");
    expect(sanitizePublicError("ENOENT: /Users/alice/secret/model.bin")).not.toContain("/Users/alice");
    const redactedGuard = sanitizePublicError(
      "No GPU worker with sufficient free RAM/VRAM for Kandinsky-SR upscale: node-alpha: insufficient available RAM; node-beta: insufficient free VRAM"
    );
    expect(redactedGuard).not.toContain("node-alpha");
    expect(redactedGuard).not.toContain("node-beta");

    // Tenant-isolated Face Bank
    const fakePngB64 = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 9, 8, 7, 6]).toString("base64");
    const mockFaceRunner = async (): Promise<FaceDetectResult> => ({
      packId: "dual-test",
      hasVit: true,
      hasCnn: true,
      faces: [
        {
          bbox: [10, 10, 100, 100],
          score: 0.99,
          landmarks: [[20, 20], [80, 20], [50, 50], [30, 80], [70, 80]],
          vitEmbedding: [1, 0, 0, 0],
          cnnEmbedding: [0, 1, 0, 0],
        },
      ],
      timings: { detMs: 2, vitMs: 5, cnnMs: 5, totalMs: 12 },
    });
    const cfgA: ServerConfig = { ...cfg, requestScope: { role: "trial", ownerId: ownerA, isAdmin: false } };
    const cfgB: ServerConfig = { ...cfg, requestScope: { role: "trial", ownerId: ownerB, isAdmin: false } };

    const regFaceRes = await handleRegisterFace(
      new Request("http://localhost/v1/faces", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ id: "alice", name: "Alice", images: [`data:image/png;base64,${fakePngB64}`] }),
      }),
      mockFaceRunner,
      cfgA
    );
    expect(regFaceRes.status).toBe(201);

    const listA = (await handleListFaces(new Request("http://localhost/v1/faces"), cfgA, true).json()) as { data: unknown[] };
    const listB = (await handleListFaces(new Request("http://localhost/v1/faces"), cfgB, true).json()) as { data: unknown[] };
    expect(listA.data).toHaveLength(1);
    expect(listB.data).toHaveLength(0);

    // Purging expired Tenant A wipes DB rows, media files, and tenant faces dir without touching Tenant B
    const purge = history.purgeOwnerData(ownerA);
    purgeFacesForOwner(cfg, ownerA);
    expect(purge.deletedGenerations).toBe(1);
    expect(fs.existsSync(path.join(cfg.staticDir, "gen_a.png"))).toBe(false);
    const listAAfter = (await handleListFaces(new Request("http://localhost/v1/faces"), cfgA, true).json()) as { data: unknown[] };
    expect(listAAfter.data).toHaveLength(0);
  });

  it("AuthManager assigns distinct roles for admin key, user key, and trial key", () => {
    const dir = makeTmpDir("trial-auth-");
    const cfg = makeTestCfg(dir);
    const history = new HistoryStore(path.join(dir, "studio.sqlite"), cfg.staticDir);
    const auth = new AuthManager(cfg);
    const tm = new TrialManager(history.database, cfg, auth.sessionSecret);
    const { apiKey: trialKey, record } = tm.issueOrResumeWebTrial({
      clientIp: "198.51.100.7",
      fingerprint: "fp-auth-test-1",
    });

    const adminCtx = auth.authenticateRequest(
      new Request("http://localhost/health", { headers: { Authorization: "Bearer sk-admin-secret-001" } }),
      tm
    );
    expect(adminCtx.authenticated).toBe(true);
    expect(adminCtx.role).toBe("admin");
    expect(adminCtx.ownerId).toBe("admin");

    const userCtx = auth.authenticateRequest(
      new Request("http://localhost/health", { headers: { Authorization: "Bearer sk-user-tenant-001" } }),
      tm
    );
    expect(userCtx.authenticated).toBe(true);
    expect(userCtx.role).toBe("user");
    expect(userCtx.ownerId.startsWith("key:")).toBe(true);

    const trialCtx = auth.authenticateRequest(
      new Request("http://localhost/health", { headers: { Authorization: `Bearer ${trialKey}` } }),
      tm
    );
    expect(trialCtx.authenticated).toBe(true);
    expect(trialCtx.role).toBe("trial");
    expect(trialCtx.ownerId).toBe(record.ownerId);
  });

  it("public UI bundle (dist-public) physically contains ZERO admin pages or admin API endpoints", () => {
    const publicDir = path.resolve(import.meta.dir, "..", "ui", "dist-public");
    expect(fs.existsSync(path.join(publicDir, "index.html"))).toBe(true);
    const assetsDir = path.join(publicDir, "ui-public");
    const files = fs.readdirSync(assetsDir).filter((f) => f.endsWith(".js"));
    expect(files.length).toBeGreaterThan(0);

    const forbidden = [
      "NodesPage",
      "SettingsPage",
      "/api/cluster/workers",
      "/api/settings",
      "/api/logs/recent",
      "/api/dashboard",
      "/api/unload",
      '"/legacy"',
      '"/nodes"',
    ];
    for (const file of files) {
      const content = fs.readFileSync(path.join(assetsDir, file), "utf8");
      for (const needle of forbidden) {
        expect(content.includes(needle)).toBe(false);
      }
    }
  });
});

describe("Public Trial Gateway E2E HTTP Security Verification", () => {
  it("gates admin pages/JS/APIs with 404/401, serves dist-public to guests, supports Agent PoW self-registration, and redacts /health", async () => {
    const dir = makeTmpDir("trial-e2e-");
    const port = 19000 + Math.floor(Math.random() * 10000);
    const baseUrl = `http://127.0.0.1:${port}`;
    const proc = Bun.spawn(["bun", "run", "src/index.ts"], {
      cwd: path.resolve(import.meta.dir, ".."),
      env: {
        ...process.env,
        QI_ROLE: "gateway",
        HOST: "127.0.0.1",
        PORT: String(port),
        QI_DATA_DIR: dir,
        QI_PUBLIC_BASE_URL: baseUrl,
        QI_PUBLIC_TRIAL_ENABLED: "1",
        QI_BRAND_NAME: "TestBrand Studio",
        QI_ANALYTICS_GA_ID: "G-TEST123456",
        QI_ANALYTICS_BAIDU_ID: "0123456789abcdef0123456789abcdef",
        QI_API_KEYS: "sk-e2e-admin-key",
        QI_WORKER_TOKENS: "wk-e2e-token",
        QI_SESSION_SECRET: "e2e-session-secret-0123456789",
        QI_TRIAL_AGENT_POW_BASE_BITS: "8",
      },
      stdout: "pipe",
      stderr: "pipe",
    });

    try {
      // Wait for gateway readiness
      let ready = false;
      for (let i = 0; i < 50; i++) {
        try {
          const r = await fetch(`${baseUrl}/llms.txt`);
          if (r.status === 200) {
            ready = true;
            break;
          }
        } catch {
          // starting up
        }
        await Bun.sleep(100);
      }
      expect(ready).toBe(true);

      // 1. Unauthenticated guest receives lightweight portal landing page at `/`, and dist-public at `/workbench`
      expect((await fetch(`${baseUrl}/`, { method: "HEAD" })).status).toBe(200);
      const rootRes = await fetch(`${baseUrl}/`, { headers: { "Accept-Encoding": "gzip" } });
      expect(rootRes.headers.get("content-encoding")).toBe("gzip");
      const rootHtml = await rootRes.text();
      expect(rootHtml).toContain('<meta name="color-scheme" content="light dark" />');
      expect(rootHtml).toContain('id="theme-toggle-btn"');
      expect(rootHtml).toContain("TestBrand Studio");
      expect(rootHtml).toContain("G-TEST123456");
      expect(rootHtml).toContain("0123456789abcdef0123456789abcdef");
      expect(rootHtml).toContain("/assets/logo-sm.webp");
      expect(rootHtml).toContain("/showcase/land_05_cinema_train.webp");
      expect(rootHtml).toContain("/showcase/land_16_botanical_magazine.webp");
      expect(rootHtml).toContain("/workbench");
      expect(rootHtml).not.toContain("/ui-v2/");
      expect(rootHtml).not.toContain("/api/cluster/workers");
      expect(rootHtml).not.toContain("/admin");

      const logoSmRes = await fetch(`${baseUrl}/assets/logo-sm.webp`);
      expect(logoSmRes.status).toBe(200);
      expect(logoSmRes.headers.get("content-type")).toContain("image/webp");

      // Public telemetry beacon accepts safe events (204) and blocks unauthenticated reads of /api/admin/telemetry (404)
      const telPost = await fetch(`${baseUrl}/api/public/telemetry`, {
        method: "POST",
        headers: { "Content-Type": "text/plain" },
        body: JSON.stringify({
          event: "landing_view",
          session_id: "sess-e2e-1",
          path: "/",
          utm_source: "github",
          viewport_w: 1440,
          theme: "light",
        }),
      });
      expect(telPost.status).toBe(204);
      expect((await fetch(`${baseUrl}/api/admin/telemetry`)).status).toBe(401);

      const workbenchHtml = await (await fetch(`${baseUrl}/workbench`)).text();
      expect(workbenchHtml).toContain("/ui-public/");
      expect(workbenchHtml).not.toContain("/ui-v2/");

      // Public /showcase/* serves allowlisted images only and blocks non-image/traversal paths
      const showcaseOk = await fetch(`${baseUrl}/showcase/hero_cinema.webp`);
      expect(showcaseOk.status).toBe(200);
      expect(showcaseOk.headers.get("content-type")).toContain("image/webp");
      expect((await fetch(`${baseUrl}/showcase/manifest.json`)).status).toBe(404);
      expect((await fetch(`${baseUrl}/showcase/..%2FREADME.md`)).status).toBe(404);

      // 2. Unauthenticated guest gets 404 on admin pages, legacy UI, and /ui-v2/ admin bundle
      for (const blockedPath of ["/nodes", "/dashboard", "/settings", "/models", "/legacy", "/ui-v2/index.js"]) {
        const res = await fetch(`${baseUrl}${blockedPath}`);
        expect(res.status).toBe(404);
      }

      // 3. Clean 3D stage route serves standalone HTML without legacy admin markup
      const stage3dRes = await fetch(`${baseUrl}/3dbox`);
      expect(stage3dRes.status).toBe(200);
      const stage3dHtml = await stage3dRes.text();
      expect(stage3dHtml).toContain("/ui/3dbox.js");
      expect(stage3dHtml).not.toContain("/api/cluster/workers");

      // 4. OpenAPI & llms.txt are publicly discoverable for Agents
      const llmsTxt = await (await fetch(`${baseUrl}/llms.txt`)).text();
      expect(llmsTxt).toContain("/v1/trial/register");
      const openApi = (await (await fetch(`${baseUrl}/openapi.json`)).json()) as { paths: Record<string, unknown> };
      expect(openApi.paths["/v1/trial/register"]).toBeDefined();

      // 5. Agent PoW challenge + registration -> isolated trial key
      const chRes = await fetch(`${baseUrl}/v1/trial/challenge`, { method: "POST" });
      expect(chRes.status).toBe(200);
      const ch = (await chRes.json()) as { challenge_token: string; salt: string; difficulty_bits: number };
      const nonce = solvePowChallenge(ch.salt, ch.difficulty_bits);

      const regRes = await fetch(`${baseUrl}/v1/trial/register`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ challenge_token: ch.challenge_token, nonce, agent_name: "e2e-agent" }),
      });
      expect(regRes.status).toBe(201);
      const reg = (await regRes.json()) as { api_key: string; trial: { pointsTotal: number; llmTotal: number } };
      expect(reg.api_key.startsWith("sk-trial-")).toBe(true);
      expect(reg.trial.pointsTotal).toBe(30);
      expect(reg.trial.llmTotal).toBe(300);

      // 6. Trial key /health is strictly redacted (zero worker/cluster details) and admin APIs return 404
      const trialHeaders = { Authorization: `Bearer ${reg.api_key}` };
      const healthRes = await fetch(`${baseUrl}/health`, { headers: trialHeaders });
      expect(healthRes.status).toBe(200);
      const healthJson = (await healthRes.json()) as Record<string, unknown>;
      expect(healthJson.cluster).toBeUndefined();
      expect(healthJson.engine).toBeUndefined();
      expect(healthJson.role).toBe("trial");
      expect(healthJson.trial).toBeDefined();

      for (const adminApiPath of ["/api/cluster/workers", "/api/settings", "/api/dashboard", "/api/logs/recent", "/api/admin/telemetry"]) {
        const res = await fetch(`${baseUrl}${adminApiPath}`, { headers: trialHeaders });
        expect(res.status).toBe(404);
      }
      expect((await fetch(`${baseUrl}/api/unload`, { method: "POST", headers: trialHeaders })).status).toBe(404);

      // 7. Cross-tenant file isolation over real HTTP (/v1/files + /files/refs/*)
      const ch2 = (await (await fetch(`${baseUrl}/v1/trial/challenge`, { method: "POST" })).json()) as {
        challenge_token: string;
        salt: string;
        difficulty_bits: number;
      };
      const reg2 = (await (
        await fetch(`${baseUrl}/v1/trial/register`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            challenge_token: ch2.challenge_token,
            nonce: solvePowChallenge(ch2.salt, ch2.difficulty_bits),
            agent_name: "e2e-agent-2",
          }),
        })
      ).json()) as { api_key: string };

      const form = new FormData();
      const pngBytes = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 1, 2, 3, 4, 5, 6]);
      form.append("file", new Blob([pngBytes], { type: "image/png" }), "secret.png");
      const uploadRes = await fetch(`${baseUrl}/v1/files`, {
        method: "POST",
        headers: trialHeaders,
        body: form,
      });
      expect(uploadRes.status).toBe(200);
      const uploaded = (await uploadRes.json()) as { url: string };

      // Owner 1 can fetch own uploaded file; Owner 2 gets 404
      expect((await fetch(`${baseUrl}${uploaded.url}`, { headers: trialHeaders })).status).toBe(200);
      expect((await fetch(`${baseUrl}${uploaded.url}`, { headers: { Authorization: `Bearer ${reg2.api_key}` } })).status).toBe(404);

      // 7b. Instant Remix Cache (first hit = 0 GPU / 0 pts; second click = live GPU) + Opt-in Public Share Page (/s/:token)
      const remixPrompt =
        "Minimalist Swiss-Japanese contemporary design exhibition poster photography on warm alabaster travertine plinth, sculptural frosted cobalt glass and matte white bisque ceramic vessels casting crisp diagonal afternoon shadows, bold Swiss grotesk headline 'FORM & LIGHT' and subtitle 'AUTUMN EXHIBITION 2026'";
      const remixRes1 = await fetch(`${baseUrl}/v1/images/generations`, {
        method: "POST",
        headers: { ...trialHeaders, "Content-Type": "application/json" },
        body: JSON.stringify({ model: "ideogram-4.6", prompt: remixPrompt, n: 1 }),
      });
      expect(remixRes1.status).toBe(200);
      expect(remixRes1.headers.get("x-remix-cache")).toBe("HIT");
      expect(remixRes1.headers.get("x-trial-cost-points")).toBe("0");
      const remixJson1 = (await remixRes1.json()) as {
        history_id: string;
        cached: boolean;
        cost_points: number;
        data: Array<{ url: string; cached: boolean }>;
      };
      expect(remixJson1.cached).toBe(true);
      expect(remixJson1.cost_points).toBe(0);
      // Confirm 0 trial points were charged
      const meAfterCache = (await (await fetch(`${baseUrl}/v1/trial/me`, { headers: trialHeaders })).json()) as {
        trial: { pointsUsed: number; pointsRemaining: number };
      };
      expect(meAfterCache.trial.pointsUsed).toBe(0);
      expect(meAfterCache.trial.pointsRemaining).toBe(30);
      // Tenant 1 owns the cached output; Tenant 2 gets 404
      expect((await fetch(`${baseUrl}${remixJson1.data[0].url}`, { headers: trialHeaders })).status).toBe(200);
      expect((await fetch(`${baseUrl}${remixJson1.data[0].url}`, { headers: { Authorization: `Bearer ${reg2.api_key}` } })).status).toBe(404);

      // Second identical click bypasses cache and hits live GPU pipeline (no worker online -> 503 / non-HIT)
      const remixRes2 = await fetch(`${baseUrl}/v1/images/generations`, {
        method: "POST",
        headers: { ...trialHeaders, "Content-Type": "application/json" },
        body: JSON.stringify({ model: "ideogram-4.6", prompt: remixPrompt, n: 1 }),
      });
      expect(remixRes2.headers.get("x-remix-cache")).toBeNull();

      // Tenant 2 cannot share Tenant 1's generation
      const badShare = await fetch(`${baseUrl}/api/shares`, {
        method: "POST",
        headers: { Authorization: `Bearer ${reg2.api_key}`, "Content-Type": "application/json" },
        body: JSON.stringify({ history_id: remixJson1.history_id }),
      });
      expect(badShare.status).toBe(404);

      // Tenant 1 creates a public share page -> unauthenticated guests can view /s/:token and /s/:token/media without API key
      const shareCreateRes = await fetch(`${baseUrl}/api/shares`, {
        method: "POST",
        headers: { ...trialHeaders, "Content-Type": "application/json" },
        body: JSON.stringify({ history_id: remixJson1.history_id }),
      });
      expect(shareCreateRes.status).toBe(201);
      const shareData = (await shareCreateRes.json()) as { token: string; share_url: string; media_url: string };
      expect(shareData.token.length).toBeGreaterThanOrEqual(8);

      const guestSharePage = await fetch(`${baseUrl}/s/${shareData.token}`);
      expect(guestSharePage.status).toBe(200);
      const guestShareHtml = await guestSharePage.text();
      expect(guestShareHtml).toContain("og:image");
      expect(guestShareHtml).toContain('itemprop="image"');
      expect(guestShareHtml).toContain("TestBrand Studio");
      expect(guestShareHtml).toContain("返回主页");
      expect(guestShareHtml).toContain('id="share-lightbox"');
      expect(guestShareHtml).toContain("MicroMessenger");
      expect(guestShareHtml).toContain("一键做同款");

      const guestShareMedia = await fetch(`${baseUrl}/s/${shareData.token}/media`);
      expect(guestShareMedia.status).toBe(200);
      expect(guestShareMedia.headers.get("content-type")).toContain("image/webp");
      expect((await fetch(`${baseUrl}/s/${shareData.token}/media`, { method: "HEAD" })).status).toBe(200);

      // Tenant 2 cannot revoke Tenant 1's share; Tenant 1 revokes -> public page & media immediately 404
      expect(
        (await fetch(`${baseUrl}/api/shares/${shareData.token}`, {
          method: "DELETE",
          headers: { Authorization: `Bearer ${reg2.api_key}` },
        })).status
      ).toBe(404);
      expect(
        (await fetch(`${baseUrl}/api/shares/${shareData.token}`, {
          method: "DELETE",
          headers: trialHeaders,
        })).status
      ).toBe(200);
      expect((await fetch(`${baseUrl}/s/${shareData.token}`)).status).toBe(404);
      expect((await fetch(`${baseUrl}/s/${shareData.token}/media`)).status).toBe(404);

      // 8. Admin login unlocks full /ui-v2/ HTML and admin APIs
      const loginRes = await fetch(`${baseUrl}/api/auth/login`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ api_key: "sk-e2e-admin-key" }),
      });
      expect(loginRes.status).toBe(200);
      const cookie = loginRes.headers.get("set-cookie")?.split(";")[0] ?? "";
      expect(cookie).toContain("agi_session=");

      const adminHtml = await (await fetch(`${baseUrl}/`, { headers: { Cookie: cookie } })).text();
      expect(adminHtml).toContain("/ui-v2/");
      // Admin can always preview/visit the public portal landing page via `/home` without logging out
      const adminLandingRes = await fetch(`${baseUrl}/home`, { headers: { Cookie: cookie } });
      expect(adminLandingRes.status).toBe(200);
      const adminLandingHtml = await adminLandingRes.text();
      expect(adminLandingHtml).toContain("TestBrand Studio");
      expect(adminLandingHtml).toContain('id="key-login-dialog"');
      expect((await fetch(`${baseUrl}/api/cluster/workers`, { headers: { Cookie: cookie } })).status).toBe(200);
      const adminTelRes = await fetch(`${baseUrl}/api/admin/telemetry?hours=24`, { headers: { Cookie: cookie } });
      expect(adminTelRes.status).toBe(200);
      const adminTel = (await adminTelRes.json()) as {
        totalEvents: number;
        funnel: { landingViews: number };
        utmSources: Array<{ source: string; count: number }>;
      };
      expect(adminTel.totalEvents).toBeGreaterThanOrEqual(1);
      expect(adminTel.funnel.landingViews).toBeGreaterThanOrEqual(1);
      expect(adminTel.utmSources[0]?.source).toBe("github");
    } finally {
      proc.kill();
      await proc.exited;
    }
  });
});
