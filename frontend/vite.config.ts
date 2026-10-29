import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import { fileURLToPath, URL } from "node:url";
import { lanAccess, lanAccessKey, ownHostNames } from "./lan";

// Zethus Studio — Vite root configuration.
// The dev server proxies /api and /ws to the Zethus Core FastAPI daemon
// (default http://127.0.0.1:31100 — see backend/app/config.py) so the studio
// app can connect to `/ws/live` from a same-origin URL.
//
// `npm run dev` listens on this machine only. `npm run dev:lan` (vite --mode lan) is the opt-in phone
// companion mode: it listens on the local network and puts an access key in front of every request and
// socket that does not come from this machine (frontend/lan.ts, docs/PHONE.md).
const BACKEND_ORIGIN =
  process.env.VITE_ZETHUS_BACKEND ?? "http://127.0.0.1:31100";

// 31101 = engine port + 1: "Navi 31" mnemonic, deliberately outside every
// common dev port (3000/5173/8000/8080/...) so no other tool or parallel
// session squats on it. strictPort makes a collision fail loudly instead of
// silently drifting to 5174 and splitting the workspace across two origins.
const FRONTEND_PORT = parseInt(process.env.ZETHUS_FRONTEND_PORT ?? "31101", 10);

export default defineConfig(({ mode }) => {
  const lan = mode === "lan";
  return {
    plugins: [
      react(),
      {
        name: "phone-links-fallback",
        configureServer(server) {
          server.middlewares.use((req, res, next) => {
            if (req.url === "/__phone/links" && !lan) {
              res.setHeader("Content-Type", "application/json; charset=utf-8");
              res.statusCode = 200;
              res.end(JSON.stringify({ links: null }));
              return;
            }
            next();
          });
        },
      },
      ...(lan
        ? [
            lanAccess({
              key: lanAccessKey(fileURLToPath(new URL("../Temp/lan-key.txt", import.meta.url))),
              port: FRONTEND_PORT,
            }),
          ]
        : []),
    ],
    resolve: {
      alias: {
        "@": fileURLToPath(new URL("./src", import.meta.url)),
      },
    },
    build: {
      rollupOptions: {
        output: {
          // Two chunks, not one. The framework (React, React DOM, zustand) is what the studio never edits and
          // the browser caches longest, and keeping it apart leaves the app chunk real headroom: as a single
          // bundle the studio had reached 493 kB against Vite's 500 kB warning line, so the next feature of any
          // size turned `ci_check` red for a reason that had nothing to do with it. The gateway serves every
          // hashed file under assets/ with an immutable cache (backend/app/main.py `StudioFiles`), so splitting
          // costs nothing on the wire.
          manualChunks(id) {
            // The framework packages by their resolved paths: React, its DOM renderer, its scheduler and the
            // store. Everything else (the studio, lucide's tree-shaken icons) stays in the app chunk.
            if (/[\\/]node_modules[\\/](react|react-dom|scheduler|zustand)[\\/]/.test(id)) return "vendor";
            return undefined;
          },
        },
      },
    },
    server: {
      port: FRONTEND_PORT,
      strictPort: true,
      // LAN mode: every interface, and this machine's own name besides the IP addresses the dev
      // server always accepts (other names stay refused, which keeps DNS rebinding out).
      ...(lan ? { host: true, allowedHosts: ownHostNames() } : {}),
      proxy: {
        "/api": { target: BACKEND_ORIGIN, changeOrigin: true },
        "/ws": { target: BACKEND_ORIGIN, changeOrigin: true, ws: true },
        // Rendered MP4 delivery: job_completed video_url paths resolve here
        // once the gateway serves outputs/videos statically (backend config.py).
        "/outputs": { target: BACKEND_ORIGIN, changeOrigin: true },
      },
    },
  };
});
