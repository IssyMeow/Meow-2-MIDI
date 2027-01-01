import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

const root = dirname(fileURLToPath(import.meta.url));

export default defineConfig({
  root: resolve(root, "desktop"),
  base: "./",
  plugins: [react(), tailwindcss()],
  resolve: {
    alias: { "@": resolve(root, "src") },
  },
  optimizeDeps: {
    exclude: ["onnxruntime-web", "demucs-web"],
  },
  publicDir: resolve(root, "public"),
  build: {
    outDir: resolve(root, "desktop/www"),
    emptyOutDir: true,
  },
});
