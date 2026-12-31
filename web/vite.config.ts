import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// Dev server on :5173 proxies every /api call to the local FastAPI backend
// (`uv run studio ui` on :8000) so `npm run dev` works with zero manual
// configuration. The production build lands in dist/ and the backend serves
// it from a single process (see src/studio/api.py, Fase 2B SPA mount).
export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    port: 5173,
    strictPort: true,
    proxy: {
      "/api": {
        target: "http://127.0.0.1:8000",
        changeOrigin: true,
      },
    },
  },
  build: {
    outDir: "dist",
    emptyOutDir: true,
  },
});