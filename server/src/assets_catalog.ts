import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";

export interface AssetCategory {
  id: string;
  label: string;
}

export interface AssetItem {
  id: string;
  category: string;
  title: string;
  subtitle: string;
  tags: string[];
  thumbnail?: string;
  assetUrl?: string;
  format?: string;
  credit?: string;
  prompt?: string;
  size?: string;
}

export interface AssetManifest {
  version: string;
  updatedAt: string;
  categories: AssetCategory[];
  items: AssetItem[];
}

const DEFAULT_REMOTE_MANIFEST_URL =
  process.env.QI_ASSETS_MANIFEST_URL?.trim() ||
  "https://raw.githubusercontent.com/HeiSir2014/ncnn-image-studio-assets/main/manifest.json";

const ALLOWED_PROXY_HOSTS = new Set([
  "polyfork.dev",
  "raw.githubusercontent.com",
  "rh-hk-manju-files.xiaoyaoyou.com",
]);

const BUILTIN_MANIFEST: AssetManifest = {
  version: "1.0.0",
  updatedAt: "2026-12-10T05:15:00Z",
  categories: [
    { id: "all", label: "全部素材" },
    { id: "3d", label: "Polyfork 3D 模型" },
    { id: "image-template", label: "生图配方模板" },
    { id: "video-template", label: "视频分镜模板" },
  ],
  items: [
    {
      id: "pf-family-traveller",
      category: "3d",
      title: "旅行者人物（带骨骼）",
      subtitle: "Polyfork CC BY 4.0 · 4,137 面 · 1.75m",
      tags: ["人物", "角色", "3D", "Polyfork"],
      thumbnail: "https://polyfork.dev/files/family-traveller-9af47e/renders/hero.png",
      assetUrl: "https://polyfork.dev/cdn/family-traveller-9af47e.glb",
      format: "glb",
      credit: "Family Traveller by Polyfork (CC BY 4.0)",
    },
    {
      id: "pf-modern-cube-house",
      category: "3d",
      title: "现代极简别墅",
      subtitle: "Polyfork CC BY 4.0 · 935 面 · 8×6.3m",
      tags: ["建筑", "现代", "3D", "Polyfork"],
      thumbnail: "https://polyfork.dev/files/modern-cube-house-453bc4/renders/hero.png",
      assetUrl: "https://polyfork.dev/cdn/modern-cube-house-453bc4.glb",
      format: "glb",
      credit: "Modern Cube House by Polyfork (CC BY 4.0)",
    },
    {
      id: "pf-landside-car",
      category: "3d",
      title: "现代城市轿车",
      subtitle: "Polyfork CC BY 4.0 · 3,642 面 · 4.03m",
      tags: ["车辆", "街头", "3D", "Polyfork"],
      thumbnail: "https://polyfork.dev/files/landside-car-7958aa/renders/hero.png",
      assetUrl: "https://polyfork.dev/cdn/landside-car-7958aa.glb",
      format: "glb",
      credit: "Landside Car by Polyfork (CC BY 4.0)",
    },
    {
      id: "pf-plane-tree",
      category: "3d",
      title: "法桐景观大树",
      subtitle: "Polyfork CC BY 4.0 · 1,037 面 · 6.62m",
      tags: ["树木", "自然", "3D", "Polyfork"],
      thumbnail: "https://polyfork.dev/files/plane-tree-01be2e/renders/hero.png",
      assetUrl: "https://polyfork.dev/cdn/plane-tree-01be2e.glb",
      format: "glb",
      credit: "Plane Tree by Polyfork (CC BY 4.0)",
    },
    {
      id: "pf-fountain-house",
      category: "3d",
      title: "古典喷泉石亭",
      subtitle: "Polyfork CC BY 4.0 · 2,796 面 · 8×8m",
      tags: ["古建", "庭院", "3D", "Polyfork"],
      thumbnail: "https://polyfork.dev/files/fountain-house-cbda2f/renders/hero.png",
      assetUrl: "https://polyfork.dev/cdn/fountain-house-cbda2f.glb",
      format: "glb",
      credit: "Fountain House by Polyfork (CC BY 4.0)",
    },
    {
      id: "pf-directors-chair",
      category: "3d",
      title: "片场导演椅",
      subtitle: "Polyfork CC BY 4.0 · 300 面 · 1.08m",
      tags: ["道具", "棚拍", "3D", "Polyfork"],
      thumbnail: "https://polyfork.dev/files/director-s-chair-8d3b3d/renders/hero.png",
      assetUrl: "https://polyfork.dev/cdn/director-s-chair-8d3b3d.glb",
      format: "glb",
      credit: "Director's Chair by Polyfork (CC BY 4.0)",
    },
    {
      id: "tpl-cinematic-portrait",
      category: "image-template",
      title: "深夜便利店电影感人像",
      subtitle: "3:4 竖版 · 35mm 自然光胶片质感",
      tags: ["人像", "胶片", "夜景"],
      prompt:
        "深夜东京街头便利店落地窗外，暖黄色室内灯光洒在一位穿米白色风衣的年轻女性侧脸上，手里握着一杯热牛奶，35mm f/1.4 电影级景深，细微胶片颗粒，自然肤质，真实光影反射",
      size: "864x1152",
    },
    {
      id: "tpl-product-studio",
      category: "image-template",
      title: "极简商业护肤品棚拍",
      subtitle: "1:1 方形 · 柔和漫反射高级光影",
      tags: ["商业", "产品", "棚拍"],
      prompt:
        "磨砂琥珀色玻璃精华液滴管瓶放置在浅米色洞石台面上，旁边点缀一片晨露绿叶与流动水波纹，柔和侧逆光穿过百叶窗投下精致光影，高端商业广告棚拍，8K 超清材质细节",
      size: "1024x1024",
    },
    {
      id: "tpl-guofeng-poster",
      category: "image-template",
      title: "水墨雪夜孤亭海报",
      subtitle: "9:16 海报 · 东方意境电影构图",
      tags: ["国风", "海报", "雪夜"],
      prompt:
        "大雪纷飞的寒夜悬崖之上，一座飞檐翘角的古木凉亭亮起一盏暖橙色灯笼，白衣剑客独立亭前远眺云海，冷蓝月光与暖灯形成强烈冷暖对比，东方国风电影海报构图，宏大景深",
      size: "1080x1920",
    },
    {
      id: "tpl-arch-minimal",
      category: "image-template",
      title: "清水混凝土现代建筑摄影",
      subtitle: "16:9 宽屏 · 黄金时刻建筑大片",
      tags: ["建筑", "极简", "16:9"],
      prompt:
        "安藤忠雄风格极简清水混凝土海滨别墅，几何悬浮体块与大面积通透落地玻璃，黄昏低角度金色阳光在镜面无边泳池上倒映出建筑轮廓，24mm 移轴建筑摄影，干净克制",
      size: "1920x1080",
    },
    {
      id: "tpl-video-rain-cafe",
      category: "video-template",
      title: "雨夜咖啡馆窗边镜头",
      subtitle: "H3-Video T2VA · 含雨声与爵士环境音",
      tags: ["视频", "氛围", "音画同步"],
      prompt:
        "固定机位缓缓推进，雨滴沿着温暖咖啡馆的玻璃窗滑落，窗外模糊的车灯散景流动，桌上热拿铁升起袅袅白雾。声音：轻柔的窗外细雨声与隐约舒缓的钢琴爵士背景音",
      size: "832x480",
    },
    {
      id: "tpl-video-cyber-street",
      category: "video-template",
      title: "霓虹雨巷低机位跟拍",
      subtitle: "H3-Video T2VA · 电影运镜与环境音效",
      tags: ["视频", "赛博", "运镜"],
      prompt:
        "低机位平稳跟拍，一位撑透明雨伞的行人走过倒映着青色与品红色霓虹灯的湿润石板巷，镜头微微仰拍穿过蒸汽缭绕的街角。声音：清晰的雨滴落伞声、脚步踩水声与远处城市低频嗡鸣",
      size: "832x480",
    },
  ],
};

export async function loadAssetManifest(dataDir: string): Promise<AssetManifest> {
  const cacheDir = path.join(dataDir, "assets-cache");
  const cachedManifestPath = path.join(cacheDir, "manifest.json");

  // 0. Check explicit local manifest, dataDir manifest, server/data manifest, or sibling standalone assets repository
  const localCandidates = [
    process.env.QI_ASSETS_MANIFEST_PATH?.trim() || "",
    path.join(dataDir, "assets-manifest.json"),
    path.resolve(import.meta.dir, "..", "data", "assets-manifest.json"),
    path.resolve(import.meta.dir, "..", "..", "..", "ncnn-image-studio-assets", "manifest.json"),
  ].filter(Boolean);
  for (const localPath of localCandidates) {
    if (fs.existsSync(localPath)) {
      try {
        const parsed = JSON.parse(fs.readFileSync(localPath, "utf8")) as AssetManifest;
        if (parsed && Array.isArray(parsed.items) && parsed.items.length > 0) {
          return parsed;
        }
      } catch {
        // ignore invalid local manifest
      }
    }
  }

  // 1. Try remote standalone asset repository manifest (fast 2.5s timeout)
  try {
    const res = await fetch(DEFAULT_REMOTE_MANIFEST_URL, {
      signal: AbortSignal.timeout(2500),
      headers: { "User-Agent": "ncnn-image-studio-assets/1.0" },
    });
    if (res.ok) {
      const parsed = (await res.json()) as AssetManifest;
      if (parsed && Array.isArray(parsed.items) && parsed.items.length > 0) {
        fs.mkdirSync(cacheDir, { recursive: true });
        fs.writeFileSync(cachedManifestPath, JSON.stringify(parsed, null, 2), "utf8");
        return parsed;
      }
    }
  } catch {
    // Offline or repo not pushed yet; fall back to local cache or builtin catalog.
  }

  // 2. Try cached manifest on disk
  if (fs.existsSync(cachedManifestPath)) {
    try {
      const parsed = JSON.parse(fs.readFileSync(cachedManifestPath, "utf8")) as AssetManifest;
      if (parsed && Array.isArray(parsed.items) && parsed.items.length > 0) {
        return parsed;
      }
    } catch {
      // ignore corrupted cache
    }
  }

  // 3. Always return curated builtin catalog (includes Polyfork CC BY 4.0 3D + starter templates)
  return BUILTIN_MANIFEST;
}

export async function fetchCachedExternalAsset(
  rawUrl: string,
  dataDir: string
): Promise<{ data: Uint8Array; contentType: string }> {
  let parsed: URL;
  try {
    parsed = new URL(rawUrl);
  } catch {
    throw new Error("Invalid asset URL");
  }
  if (parsed.protocol !== "https:" || !ALLOWED_PROXY_HOSTS.has(parsed.hostname)) {
    throw new Error(`Blocked asset host: ${parsed.hostname}`);
  }
  if (
    parsed.hostname === "raw.githubusercontent.com" &&
    !parsed.pathname.startsWith("/HeiSir2014/ncnn-image-studio-assets/")
  ) {
    throw new Error("Only HeiSir2014/ncnn-image-studio-assets is allowed on raw.githubusercontent.com");
  }

  const ext = path.extname(parsed.pathname).toLowerCase() || ".bin";
  const hash = crypto.createHash("sha256").update(rawUrl).digest("hex").slice(0, 24);
  const cacheDir = path.join(dataDir, "assets-cache", "files");
  const cachePath = path.join(cacheDir, `${hash}${ext}`);
  const contentType =
    ext === ".glb"
      ? "model/gltf-binary"
      : ext === ".png"
        ? "image/png"
        : ext === ".webp"
          ? "image/webp"
          : ext === ".jpg" || ext === ".jpeg"
            ? "image/jpeg"
            : "application/octet-stream";

  if (fs.existsSync(cachePath)) {
    return { data: new Uint8Array(fs.readFileSync(cachePath)), contentType };
  }

  const res = await fetch(rawUrl, {
    signal: AbortSignal.timeout(20_000),
    headers: { "User-Agent": "ncnn-image-studio-assets/1.0" },
  });
  if (!res.ok) {
    throw new Error(`Failed to fetch asset (${res.status})`);
  }
  const buf = new Uint8Array(await res.arrayBuffer());
  if (buf.byteLength > 32 * 1024 * 1024) {
    throw new Error("Asset exceeds 32 MB safety limit");
  }
  fs.mkdirSync(cacheDir, { recursive: true });
  fs.writeFileSync(cachePath, buf);
  return { data: buf, contentType };
}
