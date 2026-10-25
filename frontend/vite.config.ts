import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import { fileURLToPath, URL } from "node:url";

// Zethus Studio — Vite root configuration.
// The dev server proxies /api and /ws to the Zethus Core FastAPI daemon
// (default http://127.0.0.1:31100 — see backend/app/config.py) so the studio
// app can connect to `/ws/live` from a same-origin URL.
const BACKEND_ORIGIN =
  process.env.VITE_ZETHUS_BACKEND ?? "http://127.0.0.1:31100";

// 31101 = engine port + 1: "Navi 31" mnemonic, deliberately outside every
// common dev port (3000/5173/8000/8080/...) so no other tool or parallel
// session squats on it. strictPort makes a collision fail loudly instead of
// silently drifting to 5174 and splitting the workspace across two origins.
const FRONTEND_PORT = parseInt(process.env.ZETHUS_FRONTEND_PORT ?? "31101", 10);

export default defineConfig({
  plugins: [react()],
  resolve: {
    alias: {
      "@": fileURLToPath(new URL("./src", import.meta.url)),
    },
  },
  server: {
    port: FRONTEND_PORT,
    strictPort: true,
    proxy: {
      "/api": { target: BACKEND_ORIGIN, changeOrigin: true },
      "/ws": { target: BACKEND_ORIGIN, changeOrigin: true, ws: true },
      // Rendered MP4 delivery: job_completed video_url paths resolve here
      // once the gateway serves outputs/videos statically (backend config.py).
      "/outputs": { target: BACKEND_ORIGIN, changeOrigin: true },
    },
  },
});
