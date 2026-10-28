# Zethus

**Next-Generation Studio UI & Generative Engine for Video & Audio Workflows**

Zethus decouples the generative workflow into a high-performance modern UI and an optimized backend engine.

---

## Architecture Overview

1. **Zethus Studio (`frontend/`):**
   - Built on **React 19**, **Vite**, **TypeScript**, **Tailwind CSS**, and **Zustand**.
   - Modular three-panel workflow: **Sidebar Sessions**, **Hero Stage / Canvas**, and **Inspector Deck**.
   - Features real-time generation feedback, timeline scrubbing, model selection chips, attention mode controls, CFG/Denoise sliders, and universal Prompt+ enhancement.
   - Dedicated Phone Companion LAN mode (`npm run dev:lan`) for remote mobile access.

2. **Zethus Backend (`backend/`):**
   - Headless FastAPI service with asynchronous WebSocket telemetry.
   - Decoupled from DOM/UI rendering with strict REST/WS schemas.
   - Built for high-throughput video/image generation with memory profiling and hardware telemetry.

---

## Getting Started (Frontend)

```bash
cd frontend
npm install
npm run dev
```

The studio will be available at `http://localhost:31101` (or served via backend at `http://localhost:31100`).

To run LAN mode for mobile / network devices:
```bash
npm run dev:lan
```

---

## Specifications & Documentation

- [Architecture Specification](ZETHUS_ARCHITECTURE_SPEC.md)
- [Native Backend Architecture and One-Week Landing Plan](docs/NATIVE_BACKEND_ARCHITECTURE_PLAN.md)
- [Product Requirements Document](ZETHUS_PRD.md)
- [Design System](ZETHUS_DESIGN_SYSTEM.md)
- [Mailbox & Task Board](BOARD.md)
