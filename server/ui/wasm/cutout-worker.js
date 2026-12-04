// Web Worker for browser-local BiRefNet_lite (512x512) cutout via ncnn WASM SIMD128 (+ pthreads when crossOriginIsolated).

const CACHE_NAME = "ncnn-birefnet-lite-512-v1";
const MODEL_BASE = "/wasm-models/birefnet-lite";
const MODEL_FILES = [
  { key: "bbFullParam", name: "lite_bb_full.ncnn.param", type: "text" },
  { key: "bbHalfParam", name: "lite_bb_half.ncnn.param", type: "text" },
  { key: "decParam", name: "lite_dec_native_fp16.param?v=2", type: "text" },
  { key: "bbBin", name: "lite_bb_shared_fp16.bin", type: "bin" },
  { key: "decBin", name: "lite_dec_native_fp16.bin", type: "bin" },
];

let wasmMod = null;
let initialized = false;
let usedThreads = 1;

async function fetchWithCacheAndProgress(url, onChunk) {
  let cache = null;
  try {
    cache = await caches.open(CACHE_NAME);
    const cached = await cache.match(url);
    if (cached && cached.ok) {
      const buf = await cached.arrayBuffer();
      onChunk(buf.byteLength, buf.byteLength, true);
      return buf;
    }
  } catch {
    // Cache Storage unavailable (e.g. private browsing)
  }

  const res = await fetch(url, { credentials: "same-origin" });
  if (!res.ok) {
    throw new Error(`下载模型失败 (${res.status}): ${url}`);
  }
  const total = Number(res.headers.get("content-length") || "0");
  if (!res.body) {
    const buf = await res.arrayBuffer();
    onChunk(buf.byteLength, total || buf.byteLength, false);
    if (cache) {
      try { await cache.put(url, new Response(buf.slice(0), { headers: { "Content-Type": "application/octet-stream" } })); } catch {}
    }
    return buf;
  }

  const reader = res.body.getReader();
  const chunks = [];
  let loaded = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    loaded += value.byteLength;
    onChunk(loaded, total || loaded, false);
  }

  const merged = new Uint8Array(loaded);
  let offset = 0;
  for (const c of chunks) {
    merged.set(c, offset);
    offset += c.byteLength;
  }
  if (cache) {
    try {
      await cache.put(url, new Response(merged, { headers: { "Content-Type": "application/octet-stream" } }));
    } catch {}
  }
  return merged.buffer;
}

async function ensureInitialized(preferSingleThread) {
  if (initialized && wasmMod) return;

  const canThreads =
    !preferSingleThread &&
    Boolean(self.crossOriginIsolated && typeof SharedArrayBuffer !== "undefined");

  let loadedMulti = false;
  if (canThreads) {
    try {
      usedThreads = Math.min(4, Math.max(2, self.navigator?.hardwareConcurrency || 4));
      self.postMessage({
        type: "status",
        stage: "wasm",
        text: `加载 ncnn WASM 多线程引擎 (${usedThreads} 核)...`,
      });
      const mainScriptUrl = new URL("/wasm/birefnet-simd-threads.js?v=5", self.location.href).href;
      importScripts(mainScriptUrl);
      wasmMod = await self.createBiRefNetWasm({
        locateFile: (path) => `/wasm/${path}?v=5`,
        mainScriptUrlOrBlob: mainScriptUrl,
      });
      loadedMulti = true;
    } catch {
      wasmMod = null;
      loadedMulti = false;
    }
  }

  if (!loadedMulti) {
    usedThreads = 1;
    self.postMessage({
      type: "status",
      stage: "wasm",
      text: "加载 ncnn WASM SIMD128 引擎（单线程兼容模式）...",
    });
    importScripts("/wasm/birefnet-simd.js?v=5");
    wasmMod = await self.createBiRefNetWasm({
      locateFile: (path) => `/wasm/${path}?v=5`,
    });
  }

  // Download or load from Cache Storage (total ~95 MB)
  const expectedTotal = 99_600_000;
  const perFileLoaded = new Map();
  let fromCacheAll = true;
  const loadedFiles = {};

  for (const f of MODEL_FILES) {
    const url = `${MODEL_BASE}/${f.name}`;
    const buf = await fetchWithCacheAndProgress(url, (loaded, total, fromCache) => {
      if (!fromCache) fromCacheAll = false;
      perFileLoaded.set(f.key, loaded);
      let sum = 0;
      for (const v of perFileLoaded.values()) sum += v;
      const pct = Math.min(99, Math.round((sum / expectedTotal) * 100));
      self.postMessage({
        type: "progress",
        pct,
        loadedMb: (sum / (1024 * 1024)).toFixed(1),
        totalMb: (expectedTotal / (1024 * 1024)).toFixed(0),
        text: fromCache
          ? `从浏览器缓存加载 BiRefNet_lite (${(sum / (1024 * 1024)).toFixed(1)} MB)...`
          : `首次下载 BiRefNet_lite 权重 ${(sum / (1024 * 1024)).toFixed(1)} / ${(expectedTotal / (1024 * 1024)).toFixed(0)} MB (${pct}%)`,
      });
    });
    loadedFiles[f.key] = f.type === "text" ? new TextDecoder().decode(buf) : new Uint8Array(buf);
  }

  self.postMessage({
    type: "status",
    stage: "init",
    text: fromCacheAll ? "初始化本地 BiRefNet_lite 推理图..." : "下载完成并已缓存，正在初始化推理图...",
  });

  const allocStr = (str) => {
    const len = wasmMod.lengthBytesUTF8(str) + 1;
    const ptr = wasmMod._malloc(len);
    wasmMod.stringToUTF8(str, ptr, len);
    return ptr;
  };

  const pFull = allocStr(loadedFiles.bbFullParam);
  const pHalf = allocStr(loadedFiles.bbHalfParam);
  const pDec = allocStr(loadedFiles.decParam);

  let rc;
  if (typeof wasmMod._birefnet_alloc_bb_buf === "function" && typeof wasmMod._birefnet_init_inplace === "function") {
    // Zero-copy weight load: write directly into C++ std::vector buffer, saving ~95 MB peak RAM on mobile!
    const pBb = wasmMod._birefnet_alloc_bb_buf(loadedFiles.bbBin.byteLength);
    wasmMod.HEAPU8.set(loadedFiles.bbBin, pBb);
    loadedFiles.bbBin = null;
    const pDecBuf = wasmMod._birefnet_alloc_dec_buf(loadedFiles.decBin.byteLength);
    wasmMod.HEAPU8.set(loadedFiles.decBin, pDecBuf);
    loadedFiles.decBin = null;
    rc = wasmMod._birefnet_init_inplace(pFull, pHalf, pDec, usedThreads);
  } else {
    const allocBytes = (u8) => {
      const ptr = wasmMod._malloc(u8.byteLength);
      wasmMod.HEAPU8.set(u8, ptr);
      return ptr;
    };
    const bbLen = loadedFiles.bbBin.byteLength;
    const decLen = loadedFiles.decBin.byteLength;
    const pBbBin = allocBytes(loadedFiles.bbBin);
    loadedFiles.bbBin = null;
    const pDecBin = allocBytes(loadedFiles.decBin);
    loadedFiles.decBin = null;
    rc = wasmMod._birefnet_init(pFull, pHalf, pBbBin, bbLen, pDec, pDecBin, decLen, usedThreads);
    wasmMod._free(pBbBin);
    wasmMod._free(pDecBin);
  }

  wasmMod._free(pFull);
  wasmMod._free(pHalf);
  wasmMod._free(pDec);

  if (rc !== 0) {
    throw new Error(`ncnn WASM birefnet_init 失败 (code=${rc})`);
  }
  initialized = true;
}

self.onmessage = async (e) => {
  const msg = e.data;
  if (!msg || msg.type !== "run") return;
  try {
    await ensureInitialized(Boolean(msg.preferSingleThread));
    self.postMessage({
      type: "status",
      stage: "infer",
      text: `本地 ncnn WASM (${usedThreads} 线程) 推理中...`,
    });

    const rgba = new Uint8Array(msg.rgbaBuffer);
    const inPtr = wasmMod._malloc(rgba.byteLength);
    const outPtr = wasmMod._malloc(512 * 512);
    const fgPtr = wasmMod._malloc(4);

    wasmMod.HEAPU8.set(rgba, inPtr);
    const t0 = performance.now();
    const rc = wasmMod._birefnet_run(inPtr, outPtr, fgPtr);
    const inferMs = Math.round(performance.now() - t0);

    let alphaCopy = null;
    let fgRatio = 0;
    if (rc === 0) {
      alphaCopy = new Uint8Array(512 * 512);
      alphaCopy.set(wasmMod.HEAPU8.subarray(outPtr, outPtr + 512 * 512));
      fgRatio = wasmMod.HEAPF32[fgPtr >> 2];
    }

    wasmMod._free(inPtr);
    wasmMod._free(outPtr);
    wasmMod._free(fgPtr);

    if (rc !== 0) {
      throw new Error(`ncnn WASM birefnet_run 失败 (code=${rc})`);
    }

    self.postMessage(
      {
        type: "result",
        alphaBuffer: alphaCopy.buffer,
        fgRatio,
        inferMs,
        threads: usedThreads,
      },
      [alphaCopy.buffer]
    );
  } catch (err) {
    self.postMessage({
      type: "error",
      message: err instanceof Error ? err.message : String(err),
    });
  }
};
