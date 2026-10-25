# Zethus Studio — Frontend

React 19 + Vite + Tailwind CSS studio client for Project Zethus (RX 7900 XTX).
Root scaffolding, state layer, theme engine, and hardware telemetry by
Session 4; Studio Canvas by Session 2; Prompt Lab / Presets by Session 3.

**Director Mode** (Runway / Krea-style) is the current shell: a full-bleed
Studio Canvas (~90% of screen estate), a floating glass
`FloatingCommandDock` at the bottom center (start/end frame slots, prompt
with Ctrl+Enter, Generate, quick pills for aspect / duration / preset /
audio), a `HardwareStatusPill` in the header replacing the old 350px
telemetry sidebar (idle: `RX 7900 XTX · 0.0 MB SHARED`; generating:
`STEP n/m · s/it · TFLOP/s`; click opens the diagnostics popover), and a
`StudioSettingsDrawer` slide-over (gear button) holding the LoRA stack,
CFG, steps, TeaCache, negative prompt, and the preset deck. Cinema Zen
Mode (Tab / Z) hides header, dock, and transport for pure canvas
immersion. The legacy `HardwareHUD` console remains available as a
component for power-user surfaces.

## Run

```bash
npm install
npm run dev            # http://localhost:5173 (proxies /api + /ws to 127.0.0.1:8000)
npm run build          # typecheck (tsc -b) + production bundle
```

### Environment

| Variable | Default | Purpose |
| --- | --- | --- |
| `VITE_ZETHUS_MOCK` | off | `=1` drives telemetry from the built-in simulator (no backend needed). |
| `VITE_ZETHUS_WS_URL` | same-origin `/ws/live` | Override the live socket target. |
| `VITE_ZETHUS_BACKEND` | `http://127.0.0.1:8000` | Dev-proxy origin for `/api` and `/ws`. |

## State contracts (Session 4 — shared surface)

All cross-session wiring goes through three Zustand stores. **They decline
HMR** (edits trigger a full reload) so the React tree can never end up
subscribed to a stale store instance.

### `useZethusStore` — live socket + telemetry (`/ws/live`)
- `connection`: `"connecting" | "open" | "closed" | "error"` (auto-reconnect, capped backoff).
- `telemetry: TelemetryPacket | null` — JSON packets normalized from the PRD §6.2 wire format (`eta_seconds` → `eta_s`).
- `latentFrame: { jobIdHash, step, frameIdx, blob } | null` + `frameVersion` — decoded 8-byte-header binary preview frames (subscribe via `frameVersion`; selecting `telemetry` will not re-render on frames).
- `stepTimes: number[]`, `teacacheSkips` — sparkline history.
- Dev console hook: `__zethus.getState().ingestPacket({...})` (dev builds only).

### `useThemeStore` — dual theme
- `theme`: `"light" | "dark" | "system"` (persisted as `zethus-theme-storage`; default **dark** / Cinema Obsidian).
- Resolves + applies the `dark` class on `<html>` instantly; follows OS preference live under `system`. `index.html` repeats the resolution pre-paint (no FOUC).
- UI: `components/common/ThemeToggle.tsx`.

### `useLayoutStore` — Cinema Zen Mode + panel persistence
- `zenMode`, `toggleZenMode()`, `setZenMode()` — hotkeys **Tab** / **Z** registered globally (skips inputs, repeats, and modifier combos), persisted as `zethus-layout-storage`.
- `panelStates[id] = { isOpen, isVisible }` + `setPanelState()` — CollapsibleSection fold/mute persistence for Session 3.

## Hardware HUD (`components/hud/`)

- `VramThermometer` — dedicated VRAM bar; zones: emerald ≤ 21,280 MB (20.8 GB), amber ≤ 22,320 MB (21.8 GB), crimson above (WDDM cliff at 22.8 GB; card total 24 GB).
- `HardwareHUD` — Shared Memory Shield badge (`0.0 MB SHARED (WDDM SAFE)`; crimson pulse on any spill), CU occupancy, thermals, step/ETA progress, iteration sparkline, TeaCache skip counter.
- `TflopsGauge` — 270° radial meter calibrated to the Navi 31 **124.2 TFLOP/s** peak with an emerald **103** sustained-target tick.

## Mock telemetry

`store/mockTelemetry.ts` loops loading → denoising (20 steps, ~104.6 TFLOP/s,
16.4 GB dedicated, shared strictly 0.0 MB) → VAE decode → complete → idle.
Enable with `VITE_ZETHUS_MOCK=1 npm run dev`.
