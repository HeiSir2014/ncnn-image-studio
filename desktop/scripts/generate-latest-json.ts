import fs from "node:fs";
import path from "node:path";

/**
 * Generates Tauri v2 `latest.json` updater manifest from collected release artifacts.
 * Only writes `latest.json` when at least one `.sig` updater signature file is present.
 *
 * Usage:
 *   bun run desktop/scripts/generate-latest-json.ts --tag v0.5.0 --dir artifacts --repo HeiSir2014/ncnn-image-studio
 */
function parseArgs(argv: string[]) {
  let tag = process.env.RELEASE_TAG || "";
  let dir = "artifacts";
  let repo = process.env.GITHUB_REPOSITORY || "HeiSir2014/ncnn-image-studio";
  let notesFile = "";
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === "--tag" && argv[i + 1]) tag = argv[++i];
    else if (a === "--dir" && argv[i + 1]) dir = argv[++i];
    else if (a === "--repo" && argv[i + 1]) repo = argv[++i];
    else if (a === "--notes" && argv[i + 1]) notesFile = argv[++i];
  }
  return { tag, dir: path.resolve(dir), repo, notesFile };
}

const { tag, dir, repo, notesFile } = parseArgs(process.argv.slice(2));
if (!tag) {
  console.error("Missing --tag (e.g. v0.5.0)");
  process.exit(1);
}
if (!fs.existsSync(dir)) {
  console.log(`[latest.json] Artifacts directory not found: ${dir}, skipping.`);
  process.exit(0);
}

const version = tag.replace(/^v/, "");
const baseUrl = `https://github.com/${repo}/releases/download/${encodeURIComponent(tag)}`;
const files = fs.readdirSync(dir);

const platforms: Record<string, { signature: string; url: string }> = {};

for (const name of files) {
  if (!name.endsWith(".sig")) continue;
  const assetName = name.slice(0, -4);
  if (!files.includes(assetName)) continue;
  const signature = fs.readFileSync(path.join(dir, name), "utf8").trim();
  if (!signature) continue;

  const lower = assetName.toLowerCase();
  let key: string | null = null;
  if (lower.endsWith(".app.tar.gz")) {
    key = lower.includes("x64") || lower.includes("x86_64") ? "darwin-x86_64" : "darwin-aarch64";
  } else if (lower.endsWith(".msi.zip") || lower.endsWith(".msi") || lower.endsWith("-setup.exe") || lower.endsWith(".nsis.zip")) {
    key = "windows-x86_64";
  } else if (lower.endsWith(".appimage.tar.gz") || lower.endsWith(".appimage")) {
    key = "linux-x86_64";
  }

  if (key && !platforms[key]) {
    platforms[key] = {
      signature,
      url: `${baseUrl}/${encodeURIComponent(assetName)}`,
    };
  }
}

if (Object.keys(platforms).length === 0) {
  console.log("[latest.json] No .sig updater artifacts found (TAURI_SIGNING_PRIVATE_KEY not configured). Skipping latest.json.");
  process.exit(0);
}

const notes = notesFile && fs.existsSync(notesFile) ? fs.readFileSync(notesFile, "utf8").trim() : `Release ${tag}`;
const manifest = {
  version,
  notes,
  pub_date: new Date().toISOString(),
  platforms,
};

const outPath = path.join(dir, "latest.json");
fs.writeFileSync(outPath, `${JSON.stringify(manifest, null, 2)}\n`, "utf8");
console.log(`[latest.json] Generated ${outPath} with platforms: ${Object.keys(platforms).join(", ")}`);
