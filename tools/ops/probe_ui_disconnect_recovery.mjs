// CPU-only probe for Z-125's two recovery surfaces:
//   frontend/src/lib/coreDisconnect.ts    what counts as a dropped native core, and when Retry Shot may be pressed
//   frontend/src/store/useEngineStore.ts  the model badge (LOADED / UNLOADED (IDLE) / WORKER EXITED)
//   frontend/src/store/useZethusStore.ts  the load events the socket delivers (Z-099's idle_unload, Z-095's exit)
//   frontend/src/store/useStudioStore.ts  the failure a shot keeps, and that a retry clears it
//   frontend/src/lib/reattach.ts          what a reload makes of a failed job record (the gateway's code, Z-812)
//   frontend/src/App.tsx                  the failed-shot effect, read as text because it is a React hook (Z-812)
//
// The failure text is the one Z-100 observed on the wire, and the health shape is what the gateway publishes today
// (`native_routes.core_connected` measured, `native_core.connected` not wired - ZCode-2's Z-100 note).
//
//   node tools/ops/probe_ui_disconnect_recovery.mjs
//
// ZETHUS_PROBE_FRONTEND=<dir> points the probe at a copy of frontend/ (the mutation runner uses it).

import { createRequire } from "node:module";
import { pathToFileURL } from "node:url";
import path from "node:path";
import fs from "node:fs";

const root = path.resolve(import.meta.dirname, "..", "..");
const frontend = process.env.ZETHUS_PROBE_FRONTEND
  ? path.resolve(process.env.ZETHUS_PROBE_FRONTEND)
  : path.join(root, "frontend");
const require = createRequire(path.join(frontend, "package.json"));
const esbuild = require("esbuild");

const tempDir = path.join(root, "Temp");
fs.mkdirSync(tempDir, { recursive: true });
const out = path.join(tempDir, `uiDisconnectProbe.${process.pid}.bundle.mjs`);
process.on("exit", () => {
  try {
    fs.rmSync(out, { force: true });
  } catch {
    /* already gone */
  }
});

const storage = new Map();
globalThis.localStorage = {
  getItem: (key) => (storage.has(key) ? storage.get(key) : null),
  setItem: (key, value) => void storage.set(key, String(value)),
  removeItem: (key) => void storage.delete(key),
};

await esbuild.build({
  stdin: {
    contents: [
      'export * from "@/lib/coreDisconnect";',
      'export * from "@/store/useEngineStore";',
      'export { useZethusStore } from "@/store/useZethusStore";',
      'export { useStudioStore, newStudioItemId } from "@/store/useStudioStore";',
      'export { planReattach } from "@/lib/reattach";',
      'export { INTERRUPTED_NOTE } from "@/lib/sessions";',
    ].join("\n"),
    resolveDir: path.join(frontend, "src"),
    loader: "ts",
  },
  bundle: true,
  platform: "node",
  format: "esm",
  alias: { "@": path.join(frontend, "src") },
  nodePaths: [path.join(frontend, "node_modules")],
  define: {
    "import.meta.env.DEV": "false",
    "import.meta.env.VITE_ZETHUS_MOCK": '""',
  },
  outfile: out,
  logLevel: "silent",
});
const m = await import(pathToFileURL(out).href + `?t=${Date.now()}`);

let passes = 0;
let failures = 0;
function check(name, ok, detail = "") {
  if (ok) passes += 1;
  else failures += 1;
  console.log(`${ok ? "PASS" : "FAIL"}  ${name}${ok ? "" : `   ${detail}`}`);
}
const show = (value) => JSON.stringify(value);

/** The failure Z-100 observed when the core was killed mid-denoise. */
const Z100_ERROR = "ProtocolError: native core protocol: peer closed the channel mid-frame";

// =============================================================================================================
// 1. What counts as a dropped core
// =============================================================================================================
let found = m.readCoreDisconnect({ event: "job_failed", error: Z100_ERROR });
check(
  "the failure Z-100 recorded is classified as a core disconnect, with the worker's words kept",
  found !== null && found.code === m.CORE_DISCONNECT_CODE && found.message === Z100_ERROR,
  show(found)
);
check(
  "the bridge's own exception name is recognised too (a native route with no reachable core)",
  (() => {
    const hit = m.readCoreDisconnect({ error: "NativeCoreUnavailable: no core answered the handshake" });
    return hit !== null && hit.code === m.CORE_DISCONNECT_CODE;
  })(),
  show(m.readCoreDisconnect({ error: "NativeCoreUnavailable: no core answered the handshake" }))
);
check(
  "an explicit code is preferred over the words (the gateway publishes none yet, so this is the seam)",
  (() => {
    const hit = m.readCoreDisconnect({ code: "NATIVE_CORE_DISCONNECTED", error: "something else entirely" });
    return hit !== null && hit.code === "NATIVE_CORE_DISCONNECTED";
  })()
);
check(
  "a code with no message still classifies, with a plain line",
  (() => {
    const hit = m.readCoreDisconnect({ code: "NATIVE_CORE_DISCONNECTED" });
    return hit !== null && hit.message.length > 0;
  })(),
  show(m.readCoreDisconnect({ code: "NATIVE_CORE_DISCONNECTED" }))
);
check(
  "ordinary failures are not core disconnects",
  m.readCoreDisconnect({ error: "CUDA out of memory. Tried to allocate 2.00 GiB" }) === null &&
    m.readCoreDisconnect({ error: "the gateway refused this job" }) === null &&
    m.readCoreDisconnect({ error: "ValueError: unknown upscale mode 'warp'" }) === null,
  show([
    m.readCoreDisconnect({ error: "CUDA out of memory. Tried to allocate 2.00 GiB" }),
    m.readCoreDisconnect({ error: "the gateway refused this job" }),
  ])
);
check(
  "an empty, null or malformed event is not a disconnect",
  m.readCoreDisconnect(null) === null &&
    m.readCoreDisconnect(undefined) === null &&
    m.readCoreDisconnect({}) === null &&
    m.readCoreDisconnect("native core") === null
);

// -- the patch the shot keeps ------------------------------------------------------------------------------
let patch = m.failurePatchOf({ error: Z100_ERROR });
check(
  "a disconnect marks the shot and keeps the message",
  patch.status === "error" && patch.failureKind === "core_disconnect" && patch.failure === Z100_ERROR,
  show(patch)
);
patch = m.failurePatchOf({ error: "CUDA out of memory. Tried to allocate 2.00 GiB" });
check(
  "every other failure keeps the engine's own words as the detail line, tagged engine_failure (Z-353)",
  patch.status === "error" &&
    patch.failure === "CUDA out of memory. Tried to allocate 2.00 GiB" &&
    patch.failureKind === "engine_failure",
  show(patch)
);
check(
  "a failure with no words at all is still just 'error'",
  show(m.failurePatchOf({})) === show({ status: "error" })
);

// =============================================================================================================
// 2. When Retry Shot may be pressed
// =============================================================================================================
const down = m.retryReadiness({ code: m.CORE_DISCONNECT_CODE, message: Z100_ERROR }, false);
check(
  "while the gateway reports the core down, the button waits and says so",
  down.enabled === false && down.label === "Waiting for the core" && down.reason.includes("arms itself"),
  show(down)
);
const up = m.retryReadiness({ code: m.CORE_DISCONNECT_CODE, message: Z100_ERROR }, true);
check(
  "once the core is back, it is one click",
  up.enabled === true && up.label === "Retry Shot" && up.reason.includes("same prompt, seed"),
  show(up)
);
const silent = m.retryReadiness({ code: m.CORE_DISCONNECT_CODE, message: Z100_ERROR }, undefined);
check(
  "a gateway that publishes nothing about a core still allows a retry, without claiming the core is back",
  silent.enabled === true && silent.reason.includes("does not report"),
  show(silent)
);
check(
  "a shot that did not fail on the core never offers a retry",
  m.retryReadiness(null, true).enabled === false
);

// =============================================================================================================
// 3. The model badge: LOADED / UNLOADED (IDLE) / WORKER EXITED
// =============================================================================================================
let state = m.readModelState({ event: "idle_unload", family: "krea_noct", idleS: 600.3 }, m.UNKNOWN_MODEL_STATE);
check(
  "an idle_unload puts the badge in UNLOADED (IDLE), naming the family and the idle time",
  state.state === "unloaded" && state.family === "krea_noct" && state.idleS === 600.3,
  show(state)
);
let badge = m.modelBadgeOf(state);
check(
  "...and the badge reads exactly that",
  badge !== null && badge.label === "UNLOADED (IDLE)" && badge.tone === "idle",
  show(badge)
);
check(
  "...and its tooltip says the next job loads it again",
  badge.detail.includes("krea_noct") && badge.detail.includes("600 s idle") && badge.detail.includes("loads it again"),
  badge.detail
);
state = m.readModelState({ event: "model_loaded", family: "krea_noct", idleS: null }, state);
check(
  "a model_loaded flips it back to LOADED",
  state.state === "loaded" && m.modelBadgeOf(state).label === "LOADED",
  show(state)
);
state = m.readModelState({ event: "worker_idle_exit", family: null, idleS: 3600 }, state);
check(
  "a worker_idle_exit says the worker is gone, and why",
  state.state === "exited" &&
    m.modelBadgeOf(state).label === "WORKER EXITED" &&
    m.modelBadgeOf(state).detail.includes("reclaims the segments"),
  show([state, m.modelBadgeOf(state)])
);
check(
  "an event this build does not know leaves the badge where it was",
  m.readModelState({ event: "snapshot", family: null, idleS: null }, state) === state
);
check(
  "no event at all leaves it too",
  m.readModelState(null, state) === state
);
check(
  "before anything reports there is no badge (nothing is claimed)",
  m.modelBadgeOf(m.UNKNOWN_MODEL_STATE) === null
);

// =============================================================================================================
// 4. The socket path: the event arrives, the store the HUD reads follows
// =============================================================================================================
const zethus = m.useZethusStore;
const engine = m.useEngineStore;
engine.getState().attachTelemetry();

zethus.getState().ingestEvent({ event: "idle_unload", family: "krea_noct", idle_s: 600.3, unload_s: 0.4 });
check(
  "the socket event reaches the zethus store as a load event",
  zethus.getState().loadEvent?.event === "idle_unload" &&
    zethus.getState().loadEvent.family === "krea_noct" &&
    zethus.getState().loadEvent.idleS === 600.3,
  show(zethus.getState().loadEvent)
);
check(
  "...and the engine store's badge follows it (the HUD reads this)",
  engine.getState().model.state === "unloaded" &&
    m.modelBadgeOf(engine.getState().model).label === "UNLOADED (IDLE)",
  show(engine.getState().model)
);
check(
  "...without touching the job's telemetry (an unload is not a step)",
  zethus.getState().telemetry?.status !== "denoising" || zethus.getState().telemetry?.step === 0,
  show(zethus.getState().telemetry)
);

zethus.getState().ingestEvent({ event: "model_loaded", family: "krea_noct", label: "Krea 2", load_s: 4.2 });
check(
  "a model_loaded brings it back to LOADED",
  engine.getState().model.state === "loaded",
  show(engine.getState().model)
);

zethus.getState().ingestEvent({ event: "worker_idle_exit", idle_s: 3600, note: "worker exits" });
check(
  "a worker_idle_exit reads as WORKER EXITED",
  engine.getState().model.state === "exited",
  show(engine.getState().model)
);
check(
  "each load event bumps a version so an effect can tell two identical events apart",
  zethus.getState().loadEvent.version === 3,
  show(zethus.getState().loadEvent)
);

// =============================================================================================================
// 5. The shot keeps the failure, and a retry clears it
// =============================================================================================================
const studio = m.useStudioStore;
const itemId = m.newStudioItemId();
studio.getState().addItem({
  id: itemId,
  type: "video",
  url: "",
  thumbnailUrl: "",
  prompt: "a lighthouse in fog",
  seed: 7,
  aspectRatio: "16:9",
  frames: 96,
  status: "generating",
});
studio.getState().updateItem(itemId, m.failurePatchOf({ error: Z100_ERROR }));
let item = studio.getState().itemById(itemId);
check(
  "a dropped core is written onto the shot: error, the message, and the kind the banner reads",
  item?.status === "error" && item.failureKind === "core_disconnect" && item.failure === Z100_ERROR,
  show({ status: item?.status, kind: item?.failureKind, failure: item?.failure })
);
check(
  "the banner's own condition holds for that shot",
  (() => {
    const disconnect =
      item?.failureKind === "core_disconnect"
        ? { code: m.CORE_DISCONNECT_CODE, message: item.failure ?? "The native core disconnected." }
        : null;
    return disconnect !== null && m.retryReadiness(disconnect, true).enabled === true;
  })()
);
studio.getState().updateItem(itemId, { status: "generating", failure: undefined, failureKind: undefined });
item = studio.getState().itemById(itemId);
check(
  "a retry clears the failure and its kind, so the banner does not outlive the retry",
  item?.status === "generating" && item.failure === undefined && item.failureKind === undefined,
  show({ status: item?.status, kind: item?.failureKind })
);

// =============================================================================================================
// 5b. The code the gateway stamps reaches the classifier: on the live event, and on a reload's job record (Z-812)
// =============================================================================================================
// Words this module's own list does not know, so that only the code can make them a disconnect.
const UNLISTED_WORDS = "the decode helper stopped answering before the frame was done";
// A missing function is a FAIL line below, not a crash: the pin has to be readable on a tree that lacks the wiring.
const failurePatchOfOutcome = m.failurePatchOfOutcome ?? (() => null);
check(
  "control: those words alone are an ordinary failure to this classifier",
  m.readCoreDisconnect({ error: UNLISTED_WORDS }) === null,
  show(m.readCoreDisconnect({ error: UNLISTED_WORDS }))
);

// -- the live event: socket -> store -> the patch the shot keeps
zethus.getState().ingestEvent({ event: "job_failed", job_id: "z812-coded", error: UNLISTED_WORDS, code: m.CORE_DISCONNECT_CODE });
const coded = zethus.getState().jobOutcome;
check(
  "the store keeps the gateway's code on a failed job's outcome, beside the worker's words",
  coded?.event === "job_failed" && coded.error === UNLISTED_WORDS && coded.code === m.CORE_DISCONNECT_CODE,
  show(coded)
);
zethus.getState().ingestEvent({ event: "job_failed", job_id: "z812-plain", error: UNLISTED_WORDS });
const plain = zethus.getState().jobOutcome;
check("an event with no code keeps none", plain?.jobId === "z812-plain" && plain.code === null, show(plain));
zethus.getState().ingestEvent({ event: "job_failed", job_id: "z812-odd", error: UNLISTED_WORDS, code: 7 });
check(
  "a code that is not text is not kept",
  zethus.getState().jobOutcome?.jobId === "z812-odd" && zethus.getState().jobOutcome.code === null,
  show(zethus.getState().jobOutcome)
);
check(
  "the patch built from the coded outcome marks the shot a core disconnect and keeps the worker's words",
  show(failurePatchOfOutcome(coded)) === show({ status: "error", failure: UNLISTED_WORDS, failureKind: "core_disconnect" }),
  show(failurePatchOfOutcome(coded))
);
check(
  "the same words without the code are an engine failure: the code is what decided",
  show(failurePatchOfOutcome(plain)) === show({ status: "error", failure: UNLISTED_WORDS, failureKind: "engine_failure" }),
  show(failurePatchOfOutcome(plain))
);
check(
  "a coded outcome with no words still marks the shot, with the plain line",
  (() => {
    const patch = failurePatchOfOutcome({ error: null, code: m.CORE_DISCONNECT_CODE });
    return patch?.failureKind === "core_disconnect" && typeof patch.failure === "string" && patch.failure.length > 0;
  })(),
  show(failurePatchOfOutcome({ error: null, code: m.CORE_DISCONNECT_CODE }))
);

// -- the failed-shot effect in App.tsx is a React hook, so it is read as text: it must hand over the whole outcome
const appSource = fs.readFileSync(path.join(frontend, "src", "App.tsx"), "utf8");
check(
  "App.tsx builds a failed shot's patch from the whole outcome (words and code), not from the words alone",
  /failurePatchOfOutcome\(\s*jobOutcome\s*\)/.test(appSource) &&
    !/failurePatchOf\(\s*\{\s*error:\s*jobOutcome\.error\s*\}\s*\)/.test(appSource),
  "App.tsx does not call failurePatchOfOutcome(jobOutcome)"
);

// -- a reload: the shot comes back from the job record, which carries the same code
const reloadShot = {
  id: "z812-shot",
  type: "image",
  url: "",
  thumbnailUrl: "",
  prompt: "a lighthouse in fog",
  seed: 1,
  aspectRatio: "16:9",
  status: "error",
  failure: m.INTERRUPTED_NOTE,
  jobId: "z812-job",
};
const reloadPlan = (record) => m.planReattach(reloadShot, { active: { kind: "none" }, record: { kind: "record", record } });
let reload = reloadPlan({ status: "failed", error: UNLISTED_WORDS, code: m.CORE_DISCONNECT_CODE });
check(
  "a reload reads the code off the job record: the shot comes back as a core disconnect, with the worker's words",
  reload.action === "fail" && reload.patch.failureKind === "core_disconnect" && reload.patch.failure === UNLISTED_WORDS,
  show(reload)
);
reload = reloadPlan({ status: "failed", error: UNLISTED_WORDS });
check(
  "control: a failed record with no code and unlisted words reads as the plain failure it always did",
  reload.action === "fail" && reload.patch.failureKind === undefined && reload.patch.failure === UNLISTED_WORDS,
  show(reload)
);
reload = reloadPlan({ status: "failed", code: m.CORE_DISCONNECT_CODE });
check(
  "a coded record with no words still comes back as a core disconnect, with the plain line",
  reload.patch.failureKind === "core_disconnect" &&
    typeof reload.patch.failure === "string" &&
    reload.patch.failure.length > 0 &&
    reload.patch.failure !== "The render failed.",
  show(reload)
);
reload = reloadPlan({ status: "failed", error: Z100_ERROR });
check(
  "the same words read the same way on a reload as on the live event (the code is not the only road)",
  reload.patch.failureKind === "core_disconnect" && reload.patch.failure === Z100_ERROR,
  show(reload)
);
reload = reloadPlan({ status: "rejected", reason: "a job is already running", code: m.CORE_DISCONNECT_CODE });
check(
  "a refusal is not a dropped core, whatever code rides on it",
  reload.patch.failureKind === undefined && reload.patch.failure === "a job is already running",
  show(reload)
);

// =============================================================================================================
// 6. Brand purity (Operating Law 7)
// =============================================================================================================
const BANNED = ["zethus", "zethus", "kokon", "comfyui", "automatic1111", "sd-webui"];
const uiText = [
  m.retryReadiness({ code: m.CORE_DISCONNECT_CODE, message: Z100_ERROR }, false).reason,
  m.retryReadiness({ code: m.CORE_DISCONNECT_CODE, message: Z100_ERROR }, true).reason,
  m.retryReadiness({ code: m.CORE_DISCONNECT_CODE, message: Z100_ERROR }, undefined).reason,
  m.modelBadgeOf({ state: "unloaded", family: "krea_noct", idleS: 600, event: "idle_unload", updated_at: 0 }).detail,
  m.modelBadgeOf({ state: "exited", family: null, idleS: 3600, event: "worker_idle_exit", updated_at: 0 }).detail,
  m.modelBadgeOf({ state: "unloaded", family: null, idleS: null, event: "idle_unload", updated_at: 0 }).label,
].join(" ");
check(
  "every banner line and badge is brand-pure",
  BANNED.every((term) => !uiText.toLowerCase().includes(term)),
  uiText
);

console.log(`\n${passes} PASS / ${failures} FAIL`);
if (failures > 0) process.exitCode = 1;
