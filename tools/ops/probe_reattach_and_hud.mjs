// CPU-only probe for Z-122 (and the Z-059 UI nits it closes):
//   frontend/src/lib/reattach.ts          what a page load does with a render it interrupted
//   frontend/src/lib/modalGuard.ts        who owns the keyboard while an overlay is open
//   frontend/src/store/useLayoutStore.ts  the Shift+Z Cinema-mode chord, and whether it stands down for a dialog
//   frontend/src/store/useEngineStore.ts  the dual WDDM memory view (runtime vs OS) and how it is worded
//
// No browser: the real modules are bundled with esbuild and driven from node, with a stand-in `window` that
// captures the keydown listener the layout store registers at import, a stand-in `document` whose `querySelector`
// and `activeElement` each scenario sets, and health/`vram` bodies copied from what the gateway really publishes
// (`vram_dedicated_runtime_mb`, `vram_dedicated_os_mb`, `vram_dedicated_os_source` - Z-089 / Z-104).
//
//   node tools/ops/probe_reattach_and_hud.mjs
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
const out = path.join(tempDir, `reattachHudProbe.${process.pid}.bundle.mjs`);
process.on("exit", () => {
  try {
    fs.rmSync(out, { force: true });
  } catch {
    /* already gone */
  }
});

let passes = 0;
let failures = 0;
function check(name, ok, detail = "") {
  if (ok) passes += 1;
  else failures += 1;
  console.log(`${ok ? "PASS" : "FAIL"}  ${name}${ok ? "" : `   ${detail}`}`);
}
const show = (value) => JSON.stringify(value);

// ---- the browser stand-ins the layout store needs at import time ---------------------------------------------
const storage = new Map();
globalThis.localStorage = {
  getItem: (key) => (storage.has(key) ? storage.get(key) : null),
  setItem: (key, value) => void storage.set(key, String(value)),
  removeItem: (key) => void storage.delete(key),
};

/** What the scenarios set: is a dialog mounted, and does focus sit inside one. */
const dom = { dialogMounted: false, focusInDialog: false };
const listeners = [];
globalThis.window = {
  addEventListener: (type, fn) => {
    if (type === "keydown") listeners.push(fn);
  },
  removeEventListener: () => undefined,
  // zustand's persist resolves its default storage as `window.localStorage`, not the bare global
  localStorage: globalThis.localStorage,
};
globalThis.document = {
  querySelector: (selector) => {
    if (!dom.dialogMounted) return null;
    // the guard asks for '[role="dialog"], [aria-modal="true"]'
    return String(selector).includes("dialog") ? { tagName: "DIV" } : null;
  },
  get activeElement() {
    if (dom.focusInDialog) return { closest: () => ({ tagName: "DIV" }) };
    return { closest: () => null, tagName: "BODY" };
  },
};

await esbuild.build({
  stdin: {
    contents: [
      'export * from "@/lib/reattach";',
      'export { INTERRUPTED_NOTE } from "@/lib/sessions";',
      'export { modalOwnsKeyboard } from "@/lib/modalGuard";',
      'export { useLayoutStore } from "@/store/useLayoutStore";',
      'export * from "@/store/useEngineStore";',
      'export { failureFaceOf } from "@/lib/failureFace";',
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

// =============================================================================================================
// 1. reattach.ts: the decision table still holds, and a shot finished while away keeps its receipt
// =============================================================================================================
const shot = (over = {}) => ({
  id: over.id ?? "shot-a",
  type: "image",
  url: "",
  thumbnailUrl: "",
  prompt: "a lighthouse in fog",
  seed: 1,
  aspectRatio: "16:9",
  status: "error",
  failure: m.INTERRUPTED_NOTE,
  jobId: "zethus_job_1",
  ...over,
});
// Z-300's fourth state: the plan now takes what each read ANSWERED, not a nullable pair, because "the gateway
// answered that there is nothing" and "the gateway did not answer" are different facts. Every case in this probe
// is an answered one, so a null argument is the gateway answering "none" - the unanswered case lives in
// probe_catalogue_degraded.mjs, where a real stalling socket can produce it.
const gateway = (activeJobId = null, job = null) => ({
  active: activeJobId === null ? { kind: "none" } : { kind: "job", jobId: activeJobId },
  record: job === null ? { kind: "none" } : { kind: "record", record: job },
});

check(
  "a job record reads its status, then its last event, then nothing",
  m.jobStateOf({ status: "running" }) === "running" &&
    m.jobStateOf({ status: "completed" }) === "completed" &&
    m.jobStateOf({ event: "job_failed" }) === "failed" &&
    m.jobStateOf({}) === "unknown" &&
    m.jobStateOf(null) === "unknown"
);
check(
  "only a page-interrupted shot with a job id is re-attachable",
  m.isInterrupted(shot()) === true &&
    m.isInterrupted(shot({ failure: "the engine ran out of VRAM" })) === false &&
    m.isInterrupted(shot({ jobId: undefined })) === false
);

let plan = m.planReattach(shot(), gateway(null, { status: "running" }));
check(
  "a record that says running puts the shot back to rendering",
  plan.action === "resume" && plan.patch.status === "generating" && plan.patch.failure === undefined,
  show(plan)
);

plan = m.planReattach(shot(), gateway(null, { status: "failed", error: "the engine ran out of VRAM" }));
check(
  "a failure keeps the gateway's own words",
  plan.action === "fail" && plan.patch.failure === "the engine ran out of VRAM",
  show(plan)
);

plan = m.planReattach(shot(), gateway(null, null));
check(
  "an unreachable gateway leaves the shot exactly as found",
  plan.action === "leave" && Object.keys(plan.patch).length === 0,
  show(plan)
);

const finished = {
  status: "completed",
  video_url: "/outputs/videos/clip.mp4",
  result: {
    width: 832,
    height: 480,
    execution_mode: "hybrid",
    component_routes: { text_encoder: "python_compatibility", denoise: "native" },
    kernel_ids: ["gemm.convrot.v1"],
  },
};
plan = m.planReattach(shot(), gateway(null, finished));
check(
  "a job that finished while the page was away comes back completed with its file and shape",
  plan.action === "complete" &&
    plan.patch.status === "completed" &&
    plan.patch.url === "/outputs/videos/clip.mp4" &&
    plan.patch.width === 832 &&
    plan.patch.height === 480,
  show(plan)
);
check(
  "...and carries the receipt the job recorded, so the stage can still say how it ran (Z-119)",
  plan.patch.executionMode === "hybrid" &&
    plan.patch.componentRoutes?.text_encoder === "python_compatibility" &&
    plan.patch.kernelIds?.length === 1,
  show(plan.patch)
);
plan = m.planReattach(shot(), gateway(null, { status: "completed", image_url: "/outputs/videos/a.png" }));
check(
  "a record with no execution report adds no provenance (nothing is invented)",
  plan.action === "complete" &&
    plan.patch.executionMode === undefined &&
    plan.patch.componentRoutes === undefined,
  show(plan.patch)
);

// =============================================================================================================
// 2. modal-safe Shift+Z
// =============================================================================================================
const keydown = () => listeners.find((fn) => typeof fn === "function");
check("the layout store registered its Shift+Z listener", keydown() !== undefined, show(listeners.length));

/** Fire a keydown the way the browser would, and say whether it was swallowed. */
function press(over = {}) {
  let prevented = false;
  const event = {
    key: "z",
    shiftKey: true,
    ctrlKey: false,
    metaKey: false,
    altKey: false,
    repeat: false,
    target: { tagName: "DIV" },
    preventDefault: () => {
      prevented = true;
    },
    ...over,
  };
  keydown()(event);
  return prevented;
}

m.useLayoutStore.getState().setZenMode(false);
dom.dialogMounted = false;
dom.focusInDialog = false;
let prevented = press();
check(
  "Shift+Z steps into Cinema mode when nothing owns the keyboard",
  m.useLayoutStore.getState().zenMode === true && prevented === true,
  show({ zen: m.useLayoutStore.getState().zenMode, prevented })
);

prevented = press();
check(
  "Shift+Z again steps back out",
  m.useLayoutStore.getState().zenMode === false && prevented === true,
  show({ zen: m.useLayoutStore.getState().zenMode, prevented })
);

m.useLayoutStore.getState().setZenMode(false);
dom.dialogMounted = true;
prevented = press();
check(
  "Shift+Z does nothing while a dialog is mounted (the Z-059 nit)",
  m.useLayoutStore.getState().zenMode === false && prevented === false,
  show({ zen: m.useLayoutStore.getState().zenMode, prevented })
);

dom.dialogMounted = false;
dom.focusInDialog = true;
prevented = press();
check(
  "Shift+Z does nothing while focus sits inside an overlay that carries no role",
  m.useLayoutStore.getState().zenMode === false && prevented === false,
  show({ zen: m.useLayoutStore.getState().zenMode, prevented })
);

dom.focusInDialog = false;
prevented = press({ target: { tagName: "INPUT" } });
check(
  "typing a capital Z in a field is still typing, not a chord",
  m.useLayoutStore.getState().zenMode === false && prevented === false,
  show({ zen: m.useLayoutStore.getState().zenMode, prevented })
);
prevented = press({ repeat: true });
check(
  "an auto-repeated keydown does not flap the layout",
  m.useLayoutStore.getState().zenMode === false && prevented === false
);
prevented = press({ ctrlKey: true });
check(
  "Shift+Ctrl+Z is not the chord either",
  m.useLayoutStore.getState().zenMode === false && prevented === false
);

dom.dialogMounted = false;
check(
  "the guard reads false with no overlay mounted",
  m.modalOwnsKeyboard() === false
);
dom.dialogMounted = true;
check("the guard reads true with a dialog mounted", m.modalOwnsKeyboard() === true);
dom.dialogMounted = false;
dom.focusInDialog = true;
check("the guard reads true with focus inside one", m.modalOwnsKeyboard() === true);
dom.focusInDialog = false;

// =============================================================================================================
// 3. The dual WDDM memory view
// =============================================================================================================
const empty = m.EMPTY_ENGINE_METRICS;
check(
  "the empty record names both views and claims no measurement",
  empty.vram_runtime_mb === 0 &&
    empty.vram_os_mb === 0 &&
    empty.vram_os_source === "unavailable" &&
    empty.vram_os_age_s === null,
  show(empty)
);

// the worker's 1 Hz vram event while a pipeline is resident (Z-089's real shape)
let metrics = m.readEngineMetrics(
  {
    event: "vram",
    vram_dedicated_mb: 4003.2,
    vram_dedicated_os_mb: 4003.2,
    vram_dedicated_os_sampled: true,
    vram_shared_mb: 0.0,
  },
  empty
);
check(
  "a live vram event fills both views and marks the OS one live",
  metrics.vram_runtime_mb === 4003.2 &&
    metrics.vram_os_mb === 4003.2 &&
    metrics.vram_os_source === "live" &&
    metrics.vram_allocated_mb === 4003.2,
  show(metrics)
);

// the post-unload reading: the runtime view is back to the context baseline, the OS commit is not
metrics = m.readEngineMetrics(
  { vram_dedicated_mb: 409.0, vram_dedicated_os_mb: 3569.7, vram_dedicated_os_sampled: true, vram_shared_mb: 0.0 },
  metrics
);
check(
  "after an unload the two views disagree and the effective figure follows the larger (OS)",
  metrics.vram_runtime_mb === 409 &&
    metrics.vram_os_mb === 3569.7 &&
    metrics.vram_allocated_mb === 3569.7,
  show(metrics)
);
check(
  "...and the HUD can say that is retention, not a leak",
  m.vramRetentionSuspected(metrics) === true,
  show(metrics)
);
check(
  "...and the line names both views",
  m.vramViewsLabel(metrics) === "Runtime 409 MB · OS 3570 MB",
  m.vramViewsLabel(metrics)
);

check(
  "a packet that says the OS counter was never read is 'not measured', not a live zero",
  (() => {
    const next = m.readEngineMetrics(
      { vram_dedicated_mb: 148.7, vram_dedicated_os_mb: 0.0, vram_dedicated_os_sampled: false },
      m.EMPTY_ENGINE_METRICS
    );
    return next.vram_os_source === "unavailable" && m.vramViewsLabel(next) === "Runtime 149 MB · OS not measured";
  })(),
  m.vramViewsLabel(
    m.readEngineMetrics(
      { vram_dedicated_mb: 148.7, vram_dedicated_os_mb: 0.0, vram_dedicated_os_sampled: false },
      m.EMPTY_ENGINE_METRICS
    )
  )
);

// the gateway's own provenance word wins over the flag
check(
  "an explicit 'last_sample' is carried as such",
  m.readEngineMetrics(
    { vram_dedicated_mb: 409, vram_dedicated_os_mb: 3569.7, vram_dedicated_os_source: "last_sample" },
    m.EMPTY_ENGINE_METRICS
  ).vram_os_source === "last_sample"
);

// /health's own body (Z-089 / Z-104), read before any socket packet arrives
const health = {
  vram_dedicated_used_mb: 3569.7,
  vram_dedicated_runtime_mb: 409.0,
  vram_dedicated_os_mb: 3569.7,
  vram_dedicated_os_source: "last_sample",
  vram_dedicated_os_age_s: 600,
  vram_shared_mb: 0.0,
};
metrics = m.readHealthMetrics(health, m.EMPTY_ENGINE_METRICS);
check(
  "the health's effective figure is taken as published, with both views and the OS age",
  metrics.vram_allocated_mb === 3569.7 &&
    metrics.vram_runtime_mb === 409 &&
    metrics.vram_os_mb === 3569.7 &&
    metrics.vram_os_source === "last_sample" &&
    metrics.vram_os_age_s === 600,
  show(metrics)
);
check(
  "...and the line says the OS figure is a carried-forward sample and how old",
  m.vramViewsLabel(metrics) === "Runtime 409 MB · OS 3570 MB (last sample, 600 s old)",
  m.vramViewsLabel(metrics)
);

const preZ089 = m.readHealthMetrics(
  { vram_dedicated_used_mb: 148.7, vram_dedicated_runtime_mb: 148.7, vram_shared_mb: 0.0 },
  m.EMPTY_ENGINE_METRICS
);
check(
  "a pre-Z-089 gateway (no provenance key) reads 'not measured', never 'live'",
  preZ089.vram_os_source === "unavailable" && m.vramViewsLabel(preZ089).includes("OS not measured"),
  show(preZ089)
);

check(
  "a health poll never overwrites a fresher socket reading",
  (() => {
    const live = m.readEngineMetrics(
      { vram_dedicated_mb: 4003, vram_dedicated_os_mb: 4003, vram_dedicated_os_sampled: true },
      m.EMPTY_ENGINE_METRICS
    );
    const after = m.readHealthMetrics(health, live);
    return after === live && after.vram_allocated_mb === 4003;
  })()
);

check(
  "the effective figure falls back to max(runtime, os) when the gateway publishes none",
  (() => {
    const next = m.readEngineMetrics(
      { vram_dedicated_runtime_mb: 851, vram_dedicated_os_mb: 4003 },
      m.EMPTY_ENGINE_METRICS
    );
    return next.vram_allocated_mb === 4003;
  })(),
  show(
    m.readEngineMetrics({ vram_dedicated_runtime_mb: 851, vram_dedicated_os_mb: 4003 }, m.EMPTY_ENGINE_METRICS)
  )
);

check(
  "a packet with only throughput leaves the memory views standing",
  (() => {
    const before = m.readEngineMetrics(
      { vram_dedicated_mb: 409, vram_dedicated_os_mb: 3569.7, vram_dedicated_os_sampled: true },
      m.EMPTY_ENGINE_METRICS
    );
    const after = m.readEngineMetrics({ tflops_sustained: 42.5 }, before);
    return after.vram_runtime_mb === 409 && after.vram_os_mb === 3569.7 && after.tflops === 42.5;
  })()
);
check(
  "a packet with nothing at all returns the same record",
  (() => {
    const before = m.readEngineMetrics({ vram_dedicated_mb: 409 }, m.EMPTY_ENGINE_METRICS);
    return m.readEngineMetrics({ event: "job_started" }, before) === before;
  })()
);

check(
  "a resident pipeline is not flagged as retention (the two views agree)",
  (() => {
    const resident = m.readEngineMetrics(
      { vram_dedicated_mb: 4003, vram_dedicated_os_mb: 3900, vram_dedicated_os_sampled: true },
      m.EMPTY_ENGINE_METRICS
    );
    return m.vramRetentionSuspected(resident) === false;
  })()
);
check(
  "an unmeasured OS view is never called retention",
  m.vramRetentionSuspected(m.EMPTY_ENGINE_METRICS) === false
);

// =============================================================================================================
// 4. Brand purity (Operating Law 7) on the HUD's own lines
// =============================================================================================================
const BANNED = ["wan2gp", "wangp", "kokon", "comfyui", "automatic1111", "sd-webui"];
const hudText = [
  m.vramViewsLabel(metrics),
  m.vramViewsLabel(m.EMPTY_ENGINE_METRICS),
  m.vramViewsLabel(
    m.readEngineMetrics(
      { vram_dedicated_mb: 148.7, vram_dedicated_os_mb: 0.0, vram_dedicated_os_sampled: false },
      m.EMPTY_ENGINE_METRICS
    )
  ),
].join(" ");
check(
  "every HUD line is brand-pure",
  BANNED.every((term) => !hudText.toLowerCase().includes(term)),
  hudText
);

// The stage's failure face is the first thing read over a shot, so it must not open on a verdict for a shot whose
// fate the gateway did not say (Z-300). The heading is chosen by `failureKind` in the face module (`failureFaceOf`, which
// absorbed the stage's own branch), before the plain "Render failed", and the stage prints that module's heading.
const unknownFace = m.failureFaceOf({ failureKind: "reattach_unknown", failure: "The gateway did not answer about this job (the health read failed after 12 s)." });
check("the failure face does not call a shot of unknown fate a failed render",
  unknownFace.heading === "Outcome not confirmed" && unknownFace.tone === "neutral" && unknownFace.detail === null, show(unknownFace));
const failedFace = m.failureFaceOf({ failureKind: "engine_failure", failure: "CUDA out of memory." });
check("a shot that failed is still a failed render, with the engine's words under it",
  failedFace.heading === "Render failed" && failedFace.detail === "CUDA out of memory.", show(failedFace));
const stageSrc = fs.readFileSync(path.join(frontend, "src", "components", "stage", "Stage.tsx"), "utf8");
check("the stage prints the face module's heading and never a heading of its own",
  /<strong>\{failureFace\.heading\}<\/strong>/.test(stageSrc) && !/<strong>\{[^}]*Render failed[^}]*\}<\/strong>/.test(stageSrc),
  stageSrc.match(/<strong>\{[^}]*\}<\/strong>/g)?.slice(0, 3).join(" ") ?? "no heading in the stage");

console.log(`\n${passes} PASS / ${failures} FAIL`);
if (failures > 0) process.exitCode = 1;
