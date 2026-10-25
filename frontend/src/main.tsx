import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import App from "@/App";
import { useZethusStore } from "@/store/useZethusStore";
import "@/index.css";

// Dev-only console hook for the swarm: ingest synthetic telemetry or inspect
// live socket state, e.g. __zethus.getState().ingestPacket({...}).
if (import.meta.env.DEV) {
  (window as Window & { __zethus?: typeof useZethusStore }).__zethus =
    useZethusStore;
}

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <App />
  </StrictMode>
);
