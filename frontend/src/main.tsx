import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import App from "@/App";
import { useStudioStore } from "@/store/useStudioStore";
import { useZethusStore } from "@/store/useZethusStore";
import "@fontsource-variable/inter";
import "@fontsource-variable/jetbrains-mono";
import "@/index.css";

// Dev-only console hooks for the swarm: ingest synthetic telemetry, inspect
// live socket state, or drive the session items, e.g.
// __zethus.getState().ingestPacket({...}) / __zethusStudio.getState().addItem({...}).
if (import.meta.env.DEV) {
  (window as Window & { __zethus?: typeof useZethusStore }).__zethus =
    useZethusStore;
  (window as Window & { __zethusStudio?: typeof useStudioStore }).__zethusStudio =
    useStudioStore;
}

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <App />
  </StrictMode>
);
