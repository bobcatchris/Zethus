// CPU-only probe for Z-663: the VRAM pill after a worker ends, read from the socket.
//   frontend/src/store/useZethusStore.ts  the socket's telemetry, cleared when a worker ends (worker_idle_exit,
//                                          worker_stopped, worker_gone)
//   frontend/src/store/useEngineStore.ts  the HUD's figures, read from that telemetry (the pill and the flyout)
//
// The defect (filed by Argon as Z-663, traced by ZCode-1 at 18:23): a live `vram` sample sets the pill's OS figure
// with source `live`; when the worker ends, the socket sends worker_idle_exit / worker_gone and nothing resets
// it, so the last figure stays on the pill labelled live. Z-662 fixed the health path only.
//
// Each mutant is one counted text edit of useZethusStore.ts (its anchor must occur exactly once); a mutant that
// passes every check is a surviving mutant and fails the probe.
//
//   node tools/ops/probe_socket_vram_reset.mjs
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
const bundles = [];
process.on("exit", () => {
  for (const file of bundles) {
    try {
      fs.rmSync(file, { force: true });
    } catch {
      /* already gone */
    }
  }
});

const storage = new Map();
globalThis.localStorage = {
  getItem: (key) => (storage.has(key) ? storage.get(key) : null),
  setItem: (key, value) => void storage.set(key, String(value)),
  removeItem: (key) => void storage.delete(key),
};

/** Each mutant: the anchor in useZethusStore.ts (must occur once) and what replaces it. */
const MUTANTS = {
  M1_no_clear: {
    anchor: "WORKER_END_EVENTS.has(String(raw.event))",
    replace: "false",
  },
  M2_idle_exit_only: {
    anchor: "WORKER_END_EVENTS.has(String(raw.event))",
    replace: 'raw.event === "worker_idle_exit"',
  },
  M3_os_source_kept: {
    anchor: 'vram_dedicated_os_source: "unavailable",',
    replace: "vram_dedicated_os_source: current.vram_dedicated_os_source,",
  },
  M4_os_figure_kept: {
    anchor: "vram_dedicated_os_mb: 0,",
    replace: "vram_dedicated_os_mb: current.vram_dedicated_os_mb,",
  },
};

async function buildBundle(tag, mutant) {
  const out = path.join(tempDir, `socketVramProbe.${process.pid}.${tag}.bundle.mjs`);
  bundles.push(out);
  const plugins = [
    {
      name: "z663-mutant",
      setup(build) {
        build.onLoad({ filter: /useZethusStore\.ts$/ }, (args) => {
          let text = fs.readFileSync(args.path, "utf8");
          if (mutant !== null) {
            const hits = text.split(mutant.anchor).length - 1;
            if (hits !== 1) {
              throw new Error(`mutant anchor must occur once, found ${hits}: ${mutant.anchor}`);
            }
            text = text.replace(mutant.anchor, mutant.replace);
          }
          return { contents: text, loader: "ts", resolveDir: path.dirname(args.path) };
        });
      },
    },
  ];
  await esbuild.build({
    stdin: {
      contents: [
        'import * as zstore from "@/store/useZethusStore";',
        'export { zstore };',
        'export * from "@/store/useEngineStore";',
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
    plugins,
    outfile: out,
    logLevel: "silent",
  });
  return import(pathToFileURL(out).href + `?t=${Date.now()}`);
}

const show = (value) => JSON.stringify(value);
const near = (a, b) => Math.abs(a - b) < 0.05;
const isZero = (mt) =>
  mt.vram_os_source === "unavailable" &&
  mt.vram_os_mb === 0 &&
  mt.vram_runtime_mb === 0 &&
  mt.vram_allocated_mb === 0 &&
  mt.vram_shared_mb === 0;

/** The same scenario for the real store and for each mutant; returns [name, ok, detail] rows. */
function scenarios(m) {
  const zethus = m.zstore.useZethusStore;
  const engine = m.useEngineStore;
  const rows = [];
  const check = (name, ok, detail = "") => rows.push([name, ok === true, detail]);
  engine.getState().attachTelemetry();

  const live = (runtime, os) => ({
    event: "vram",
    job_id: "",
    vram_dedicated_mb: runtime,
    vram_dedicated_runtime_mb: runtime,
    vram_dedicated_os_mb: os,
    vram_dedicated_os_source: "live",
    vram_shared_mb: 0,
    ts: 1,
  });
  const step = (n) => ({ event: "step_progress", job_id: "j1", status: "denoising", step: n, total_steps: 8, vram_dedicated_mb: 409 });
  const metrics = () => engine.getState().metrics;

  zethus.getState().ingestEvent(step(3));
  zethus.getState().ingestEvent(live(409, 3689.1));
  let mt = metrics();
  check("a live sample reads live with its figure", mt.vram_os_source === "live" && near(mt.vram_os_mb, 3689.1), show(mt));

  zethus.getState().ingestEvent(step(4));
  mt = metrics();
  check("a step between samples does not clear the live figure", mt.vram_os_source === "live" && near(mt.vram_os_mb, 3689.1), show(mt));

  zethus.getState().ingestEvent({ event: "worker_idle_exit", idle_s: 3600, note: "worker exits" });
  mt = metrics();
  check("a worker_idle_exit leaves no figure on the pill (zero, OS unavailable)", isZero(mt), show(mt));
  check(
    "the flyout reads 'OS not measured' after an idle exit, not a live figure",
    m.vramViewsLabel(mt) === "Runtime 0 MB · OS not measured",
    m.vramViewsLabel(mt)
  );
  check(
    "the socket's own telemetry carries no live OS source after an idle exit",
    zethus.getState().telemetry?.vram_dedicated_os_source === "unavailable",
    show(zethus.getState().telemetry?.vram_dedicated_os_source)
  );

  zethus.getState().ingestEvent({ event: "job_cancelled", job_id: "j1" });
  mt = metrics();
  check("a job settle after the exit does not bring the figure back", isZero(mt), show(mt));

  zethus.getState().ingestEvent(live(300, 1200));
  mt = metrics();
  check("a respawned worker's first sample reads live again", mt.vram_os_source === "live" && near(mt.vram_os_mb, 1200), show(mt));

  zethus.getState().ingestEvent({ event: "worker_gone", ts: 2 });
  mt = metrics();
  check("a worker_gone (crash or release) leaves no figure on the pill", isZero(mt), show(mt));

  zethus.getState().ingestEvent(live(250, 900));
  zethus.getState().ingestEvent({ event: "worker_stopped", pid: 1 });
  mt = metrics();
  check("a worker_stopped leaves no figure on the pill", isZero(mt), show(mt));

  zethus.getState().ingestEvent(live(120, 480));
  mt = metrics();
  check("a sample after a stop reads live again (the socket owns the pill)", mt.vram_os_source === "live" && near(mt.vram_os_mb, 480), show(mt));

  // The pure function the store calls: it keeps every other field and says zero for the three views.
  const pure = m.zstore.workerEndedVram;
  if (typeof pure !== "function") {
    check("workerEndedVram is exported from the socket store", false, "no export");
  } else {
    const kept = pure({
      job_id: "j2", status: "denoising", step: 5, total_steps: 8, vram_dedicated_mb: 9, vram_shared_mb: 9,
      vram_dedicated_runtime_mb: 9, vram_dedicated_os_mb: 9, vram_dedicated_used_mb: 9,
      vram_dedicated_os_source: "live", eta_s: 3, tflops_sustained: 4, teacache_skipped: false,
      step_time_s: 1, denoise_elapsed_s: 2, cu_occupancy_pct: 0, gpu_temp_c: 0,
    });
    check(
      "workerEndedVram keeps the job's own fields (step, status, job id) and zeroes the memory views",
      kept.job_id === "j2" && kept.step === 5 && kept.status === "denoising" &&
        kept.vram_dedicated_os_source === "unavailable" && kept.vram_dedicated_os_mb === 0 &&
        kept.vram_dedicated_used_mb === 0 && kept.vram_shared_mb === 0 && kept.vram_dedicated_mb === 0,
      show(kept)
    );
  }
  return rows;
}

// -------------------------------------------------------------------------------------------------------------
// 1. The real store
// -------------------------------------------------------------------------------------------------------------
const base = await buildBundle("base", null);
let passes = 0;
let failures = 0;
console.log("Z-663: the VRAM pill after a worker ends (the socket path)");
for (const [name, ok, detail] of scenarios(base)) {
  if (ok) passes += 1;
  else failures += 1;
  console.log(`${ok ? "PASS" : "FAIL"}  ${name}${ok ? "" : `   ${detail}`}`);
}

// -------------------------------------------------------------------------------------------------------------
// 2. Each mutant must be killed by at least one check
// -------------------------------------------------------------------------------------------------------------
console.log("\nMutants (each must be killed):");
let killed = 0;
for (const [name, spec] of Object.entries(MUTANTS)) {
  const mm = await buildBundle(name, spec);
  const failed = scenarios(mm).filter(([, ok]) => !ok).map(([label]) => label);
  if (failed.length > 0) {
    killed += 1;
    console.log(`KILLED   ${name}   (first: ${failed[0]})`);
  } else {
    failures += 1;
    console.log(`SURVIVED ${name}`);
  }
}

console.log(`\n${passes} PASS / ${failures} FAIL   mutants killed ${killed} of ${Object.keys(MUTANTS).length}`);
if (failures > 0) process.exitCode = 1;
