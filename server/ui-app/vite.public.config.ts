import fs from "node:fs";
import path from "node:path";
import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig, type Plugin } from "vite";

function renamePublicHtmlToIndex(outDirAbs: string): Plugin {
  return {
    name: "rename-public-html-to-index",
    closeBundle() {
      const src = path.join(outDirAbs, "public.html");
      const dst = path.join(outDirAbs, "index.html");
      if (fs.existsSync(src)) {
        fs.renameSync(src, dst);
      }
    },
  };
}

const outDirAbs = path.resolve(import.meta.dirname, "../ui/dist-public");

/**
 * Isolated Vite build for the Public Trial UI (`dist-public/` -> `/ui-public/*`).
 * Physically excludes admin pages (Nodes, Settings, Legacy) and admin API endpoints.
 */
export default defineConfig({
  base: "/",
  define: {
    __PUBLIC_BUILD__: true,
  },
  plugins: [react(), tailwindcss(), renamePublicHtmlToIndex(outDirAbs)],
  resolve: {
    alias: {
      "@": path.resolve(import.meta.dirname, "src"),
    },
  },
  build: {
    outDir: "../ui/dist-public",
    emptyOutDir: true,
    assetsDir: "ui-public",
    sourcemap: false,
    target: "es2022",
    rollupOptions: {
      input: path.resolve(import.meta.dirname, "public.html"),
    },
  },
});
