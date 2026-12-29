import path from "node:path";
import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

export default defineConfig({
  base: "/",
  define: {
    __PUBLIC_BUILD__: false,
  },
  plugins: [react(), tailwindcss()],
  resolve: {
    alias: {
      "@": path.resolve(import.meta.dirname, "src"),
    },
  },
  build: {
    outDir: "../ui/dist",
    emptyOutDir: true,
    assetsDir: "ui-v2",
    sourcemap: false,
    target: "es2022",
  },
  server: {
    port: 5173,
    proxy: {
      "/api": "http://127.0.0.1:8787",
      "/v1": "http://127.0.0.1:8787",
      "/files": "http://127.0.0.1:8787",
      "/health": "http://127.0.0.1:8787",
      "/assets": "http://127.0.0.1:8787",
      "/ui-v2/mediapipe": "http://127.0.0.1:8787",
      "/legacy": "http://127.0.0.1:8787",
      "/docs": "http://127.0.0.1:8787",
      "/video": "http://127.0.0.1:8787",
      "/tts": "http://127.0.0.1:8787",
      "/3dbox": "http://127.0.0.1:8787",
      "/cutout": "http://127.0.0.1:8787",
      "/models": "http://127.0.0.1:8787",
      "/settings": "http://127.0.0.1:8787",
      "/dashboard": "http://127.0.0.1:8787",
      "/nodes": "http://127.0.0.1:8787",
    },
  },
});
