/// <reference types="vite/client" />

interface ImportMetaEnv {
  /** Full WebSocket URL of the Zethus Core daemon (defaults to same-origin /ws/live). */
  readonly VITE_ZETHUS_WS_URL?: string;
  /** Set to "1" to drive the telemetry store from the built-in simulator instead of a live socket. */
  readonly VITE_ZETHUS_MOCK?: string;
  /** Backend origin used by the dev-server proxy (default http://127.0.0.1:31100). */
  readonly VITE_ZETHUS_BACKEND?: string;
}

interface ImportMeta {
  readonly env: ImportMetaEnv;
}
