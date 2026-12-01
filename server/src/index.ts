import path from "node:path";
import { loadConfig } from "./config";
import { createQwenDriverFactory } from "./engines/qwen_driver";
import { EngineRegistry } from "./engines/registry";
import { HistoryStore } from "./history";
import { loadDeepSeekSettings, optimizePromptWithDeepSeek } from "./optimizer";
import { handleOpenAIEdits, handleOpenAIGenerations } from "./routes/openai";
import { errorResponse, jsonResponse } from "./utils";

const cfg = loadConfig();
const dbPath = path.resolve(cfg.staticDir, "..", "studio_history.sqlite");
const history = new HistoryStore(dbPath, cfg.staticDir);
const uiIndexPath = path.resolve(import.meta.dir, "..", "ui", "index.html");

const registry = new EngineRegistry(cfg.presets, {
  "qwen-image-2.1": createQwenDriverFactory({
    backend: cfg.backend,
    binPath: cfg.binPath,
    dllPath: cfg.dllPath,
    gpuId: cfg.gpuId,
    keepResident: true,
    idleUnloadSec: cfg.idleUnloadSec,
  }),
  // Future pluggable drivers (e.g. h3image-ncnn-vulkan, zimage-ncnn-vulkan):
  // "h3image": createH3ImageDriverFactory(...),
  // "zimage": createZImageDriverFactory(...),
});

const server = Bun.serve({
  hostname: cfg.host,
  port: cfg.port,
  idleTimeout: 255,
  async fetch(req) {
    const url = new URL(req.url);

    if (req.method === "OPTIONS") {
      return new Response(null, {
        status: 204,
        headers: {
          "Access-Control-Allow-Origin": "*",
          "Access-Control-Allow-Methods": "GET, POST, DELETE, OPTIONS",
          "Access-Control-Allow-Headers": "Content-Type, Authorization",
        },
      });
    }

    try {
      // Studio WebUI Dashboard
      if (req.method === "GET" && (url.pathname === "/" || url.pathname === "/studio")) {
        const htmlFile = Bun.file(uiIndexPath);
        if (await htmlFile.exists()) {
          return new Response(htmlFile, {
            headers: { "Content-Type": "text/html; charset=utf-8" },
          });
        }
      }

      if (req.method === "GET" && url.pathname === "/health") {
        const activePreset = registry.getActiveDescriptor();
        const activeDriver = registry.getActiveDriver();
        return jsonResponse({
          ok: true,
          engine: activeDriver.status(),
          capabilities: activeDriver.capabilities,
          modelName: activePreset.id,
          isTurboModel: activePreset.isTurboModel,
          deepseekConfigured: Boolean(loadDeepSeekSettings()),
          activePreset: {
            id: activePreset.id,
            label: activePreset.label,
            family: activePreset.family,
            defaultSteps: activePreset.defaultSteps,
          },
          presets: registry.listPresets().map((p) => ({
            id: p.id,
            label: p.label,
            family: p.family,
            defaultSteps: p.defaultSteps,
          })),
        });
      }

      if (req.method === "GET" && url.pathname === "/v1/models") {
        return jsonResponse({
          object: "list",
          data: registry.listPresets().map((p) => ({
            id: p.id,
            object: "model",
            owned_by: `local-${p.family}`,
            label: p.label,
            family: p.family,
            default_steps: p.defaultSteps,
          })),
        });
      }

      // Studio History & Gallery API
      if (req.method === "GET" && url.pathname === "/api/history") {
        const limit = Number(url.searchParams.get("limit") ?? 100);
        const offset = Number(url.searchParams.get("offset") ?? 0);
        const q = url.searchParams.get("q") ?? undefined;
        return jsonResponse({ items: history.list(limit, offset, q) });
      }

      if (req.method === "POST" && url.pathname.startsWith("/api/history/") && url.pathname.endsWith("/favorite")) {
        const id = url.pathname.slice("/api/history/".length, -"/favorite".length);
        const fav = history.toggleFavorite(id);
        return fav !== null
          ? jsonResponse({ ok: true, id, favorite: fav })
          : errorResponse("History record not found", 404, "not_found_error");
      }

      if (req.method === "POST" && url.pathname === "/api/optimize-prompt") {
        const body = (await req.json()) as {
          prompt?: string;
          negative_prompt?: string;
          aspect?: string;
          model?: string;
          images?: string[];
        };
        const result = await optimizePromptWithDeepSeek({
          prompt: String(body.prompt ?? ""),
          negativePrompt: body.negative_prompt,
          aspect: body.aspect,
          modelLabel: body.model ?? registry.getActiveDescriptor().label,
          refImageDataUrls: Array.isArray(body.images) ? body.images : undefined,
        });
        return jsonResponse(result);
      }

      if (req.method === "DELETE" && url.pathname.startsWith("/api/history/")) {
        const id = url.pathname.slice("/api/history/".length);
        const deleted = history.delete(id);
        return deleted
          ? jsonResponse({ ok: true, id })
          : errorResponse("History record not found", 404, "not_found_error");
      }

      if (req.method === "POST" && url.pathname === "/api/unload") {
        registry.unloadActive();
        return jsonResponse({ ok: true, engine: registry.getActiveDriver().status() });
      }

      if (req.method === "GET" && url.pathname.startsWith("/files/refs/")) {
        const filename = path.basename(url.pathname.slice("/files/refs/".length));
        const file = Bun.file(path.join(cfg.staticDir, "refs", filename));
        if (!(await file.exists())) {
          return errorResponse("Reference file not found", 404, "not_found_error");
        }
        return new Response(file);
      }

      if (req.method === "GET" && url.pathname.startsWith("/files/")) {
        const filename = path.basename(url.pathname.slice("/files/".length));
        const file = Bun.file(path.join(cfg.staticDir, filename));
        if (!(await file.exists())) {
          return errorResponse("File not found", 404, "not_found_error");
        }
        return new Response(file);
      }

      if (req.method === "POST" && url.pathname === "/v1/images/generations") {
        return await handleOpenAIGenerations(req, (p) => registry.acquire(p), cfg, history);
      }

      if (req.method === "POST" && url.pathname === "/v1/images/edits") {
        return await handleOpenAIEdits(req, (p) => registry.acquire(p), cfg, history);
      }

      return errorResponse(`Route not found: ${req.method} ${url.pathname}`, 404, "not_found_error");
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      console.error(`[error] ${req.method} ${url.pathname}:`, message);
      return errorResponse(message, 500, "internal_error");
    }
  },
});

const initial = registry.getActiveDescriptor();
console.log(
  `[ncnn-image-studio] WebUI & OpenAI API listening on http://${server.hostname}:${server.port} (backend=${cfg.backend}, default=${initial.id} [${initial.family}, ${initial.defaultSteps} steps], presets=${registry.listPresets().map((p) => p.id).join(",")})`
);
