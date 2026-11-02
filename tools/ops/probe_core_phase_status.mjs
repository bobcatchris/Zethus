// Item F: does the Studio believe a job on the native core is running?
//
// The packets are not invented. They are the eleven `step_progress` lines of
// `Temp/gateway_session/z330_win2_legg/tap_G2.jsonl` - the 601-frame hybrid job the guard cancelled at 102.8 s
// (G2 in the 15:40 window) - copied verbatim, one JSON object per line. The tap itself is gitignored, so the
// copy is the fixture and the probe checks the copy against the tap whenever the tap is on this machine.
//
// What it proves: the engine's phase words (`denoise`, `cold_load`, `text_encode`) reach the Studio's status
// through `lib/telemetryPhase.ts`, the Stage's three progress statements (Stage.tsx:721-731, run here verbatim)
// turn those packets into a moving bar, and App.tsx's item-progress gate (App.tsx:145) fires on them.
//
//   node tools/ops/probe_core_phase_status.mjs
//
// CPU only: no gateway, no socket, no GPU, no lease.
import { createRequire } from "node:module";
import { pathToFileURL } from "node:url";
import path from "node:path";
import fs from "node:fs";

const root = path.resolve(import.meta.dirname, "..", "..");

/**
 * The nearest ancestor of `start` (itself included) that holds `rel`, or null at the drive root.
 *
 * A worktree does not sit at a fixed depth: the land replay runs a probe from `Temp\worktrees\_land\Z_...`, one
 * level deeper than the tree it was authored in, so a fixed number of hops up is a probe of its author's tree
 * (QA's Z-344 landing RED, 17:34). `root` stays this tree - the frontend under test - and only the fixtures and
 * the bundler are looked for upwards.
 */
function findUp(start, rel) {
  let dir = path.resolve(start);
  for (;;) {
    const candidate = path.join(dir, rel);
    if (fs.existsSync(candidate)) return candidate;
    const parent = path.dirname(dir);
    if (parent === dir) return null;
    dir = parent;
  }
}

// A worktree carries no node_modules; the modules are bundled from this tree, the tool that bundles them is the
// one installed beside the checkout that has them.
const esbuildDir = findUp(root, path.join("frontend", "node_modules", "esbuild"));
const depsRoot = esbuildDir === null ? root : path.resolve(esbuildDir, "..", "..", "..");
const require = createRequire(path.join(depsRoot, "frontend", "package.json"));
const esbuild = require("esbuild");

const SRC = path.join(root, "frontend", "src");
const tempDir = path.join(root, "Temp", "probe_core_phase_status");
fs.mkdirSync(tempDir, { recursive: true });

async function bundle(entry, name) {
  const out = path.join(tempDir, `${name}.bundle.mjs`);
  await esbuild.build({
    entryPoints: [entry],
    bundle: true,
    format: "esm",
    outfile: out,
    logLevel: "silent",
    alias: { "@": SRC },
    nodePaths: [path.join(depsRoot, "frontend", "node_modules")],
  });
  return import(pathToFileURL(out).href + `?t=${Date.now()}`);
}

/**
 * A bundle built over a mutated copy of one module. `studioStatusOf` is called from inside
 * `normalizeTelemetryPacket`, so a mutant of the mapping has to be in the store's own bundle - swapping the
 * imported module at run time cannot reach it (Z-344's lesson). Returns the store, whichever module was mutated.
 */
async function mutantStore(name, modulePath, from, to, asEntry) {
  const dir = path.join(tempDir, name);
  fs.mkdirSync(dir, { recursive: true });
  const source = fs.readFileSync(modulePath, "utf8");
  if (!source.includes(from)) throw new Error(`mutant text not found in ${modulePath}: ${from}`);
  const mutant = path.join(dir, path.basename(modulePath));
  fs.writeFileSync(mutant, source.replace(from, to));
  const out = path.join(dir, "bundle.mjs");
  await esbuild.build({
    // a mutant of the store itself is the entry; a mutant of a module the store imports needs the resolve hook
    entryPoints: [asEntry ? mutant : path.join(SRC, "store", "useZethusStore.ts")],
    bundle: true,
    format: "esm",
    outfile: out,
    logLevel: "silent",
    alias: { "@": SRC },
    nodePaths: [path.join(depsRoot, "frontend", "node_modules")],
    plugins: asEntry
      ? []
      : [
          {
            name: "mutant",
            setup(build) {
              const stem = path.basename(modulePath, ".ts");
              build.onResolve({ filter: new RegExp(`${stem}$`) }, () => ({ path: mutant }));
            },
          },
        ],
  });
  return import(pathToFileURL(out).href + `?t=${Date.now()}`);
}

const zethus = await bundle(path.join(SRC, "store", "useZethusStore.ts"), "zethus");
const develop = await bundle(path.join(SRC, "lib", "develop.ts"), "develop");
const phase = await bundle(path.join(SRC, "lib", "telemetryPhase.ts"), "phase");
const longJob = await bundle(path.join(SRC, "lib", "longJob.ts"), "longJob");

let failures = 0;
function check(name, ok, detail = "") {
  if (!ok) failures += 1;
  console.log(`${ok ? "PASS" : "FAIL"}  ${name}${ok || detail === "" ? "" : `   ${detail}`}`);
  return ok;
}

/** The eleven step_progress lines of the G2 tap, verbatim. */
const FIXTURE = [
  '{"event":"step_progress","job_id":"zethus_job_185759a5abd","ts":1793655720.3171103,"execution_mode":"native","step":0,"total_steps":11,"status":"cold_load","phase":"cold_load","pass_no":1,"attention":"auto","memory_profile":4,"vram_dedicated_os_mb":195.8,"vram_shared_process_mb":5.9,"_t":1793655720.3178825}',
  '{"event":"step_progress","job_id":"zethus_job_185759a5abd","ts":1793655721.501832,"execution_mode":"native","step":0,"total_steps":11,"status":"text_encode","phase":"text_encode","pass_no":1,"attention":"auto","memory_profile":4,"vram_dedicated_os_mb":195.8,"vram_shared_process_mb":5.9,"_t":1793655721.5027606}',
  '{"event":"step_progress","job_id":"zethus_job_185759a5abd","ts":1793655722.9462113,"execution_mode":"native","step":0,"total_steps":11,"status":"denoise","phase":"denoise","pass_no":1,"attention":"auto","memory_profile":4,"vram_dedicated_os_mb":195.8,"vram_shared_process_mb":5.9,"_t":1793655722.9471338}',
  '{"event":"step_progress","job_id":"zethus_job_185759a5abd","ts":1793655733.5909348,"execution_mode":"native","step":1,"total_steps":11,"step_time_s":10.626329,"status":"denoise","phase":"denoise","pass_no":1,"attention":"auto","memory_profile":4,"vram_dedicated_os_mb":195.8,"vram_shared_process_mb":5.9,"_t":1793655733.5909035}',
  '{"event":"step_progress","job_id":"zethus_job_185759a5abd","ts":1793655743.8793845,"execution_mode":"native","step":2,"total_steps":11,"step_time_s":10.288323,"status":"denoise","phase":"denoise","pass_no":1,"attention":"auto","memory_profile":4,"vram_dedicated_os_mb":195.8,"vram_shared_process_mb":5.9,"_t":1793655743.8794837}',
  '{"event":"step_progress","job_id":"zethus_job_185759a5abd","ts":1793655754.2252607,"execution_mode":"native","step":3,"total_steps":11,"step_time_s":10.345752,"status":"denoise","phase":"denoise","pass_no":1,"attention":"auto","memory_profile":4,"vram_dedicated_os_mb":195.8,"vram_shared_process_mb":5.9,"_t":1793655754.225407}',
  '{"event":"step_progress","job_id":"zethus_job_185759a5abd","ts":1793655764.4460359,"execution_mode":"native","step":4,"total_steps":11,"step_time_s":10.220662,"status":"denoise","phase":"denoise","pass_no":1,"attention":"auto","memory_profile":4,"vram_dedicated_os_mb":195.8,"vram_shared_process_mb":5.9,"_t":1793655764.4469795}',
  '{"event":"step_progress","job_id":"zethus_job_185759a5abd","ts":1793655774.6759102,"execution_mode":"native","step":5,"total_steps":11,"step_time_s":10.229773,"status":"denoise","phase":"denoise","pass_no":1,"attention":"auto","memory_profile":4,"vram_dedicated_os_mb":195.8,"vram_shared_process_mb":5.9,"_t":1793655774.6762843}',
  '{"event":"step_progress","job_id":"zethus_job_185759a5abd","ts":1793655784.9166937,"execution_mode":"native","step":6,"total_steps":11,"step_time_s":10.240641,"status":"denoise","phase":"denoise","pass_no":1,"attention":"auto","memory_profile":4,"vram_dedicated_os_mb":195.8,"vram_shared_process_mb":5.9,"_t":1793655784.9172044}',
  '{"event":"step_progress","job_id":"zethus_job_185759a5abd","ts":1793655795.1899784,"execution_mode":"native","step":7,"total_steps":11,"step_time_s":10.273179,"status":"denoise","phase":"denoise","pass_no":1,"attention":"auto","memory_profile":4,"vram_dedicated_os_mb":195.8,"vram_shared_process_mb":5.9,"_t":1793655795.190433}',
  '{"event":"step_progress","job_id":"zethus_job_185759a5abd","ts":1793655805.4253373,"execution_mode":"native","step":8,"total_steps":11,"step_time_s":10.235262,"status":"denoise","phase":"denoise","pass_no":1,"attention":"auto","memory_profile":4,"vram_dedicated_os_mb":195.8,"vram_shared_process_mb":5.9,"_t":1793655805.426239}',
];
const PACKETS = FIXTURE.map((line) => JSON.parse(line));

/**
 * Stage.tsx:721-731, statement for statement: what the stage reads off one packet. `live` is the gate that
 * decides whether the bar, the counter and the s/it readout exist at all.
 */
function stageRead(store, raw) {
  const packet = store.normalizeTelemetryPacket(raw);
  const live = phase.isRunningStatus(packet.status);
  const step = live ? packet.step : 0;
  const totalSteps = live ? packet.total_steps : 0;
  const sample = live ? { status: packet.status, step, totalSteps } : null;
  return { packet, live, step, totalSteps, sample };
}

/** The develop bar over the whole fixture, as the stage renders it. */
function progressOver(store) {
  let state = develop.DEVELOP_IDLE;
  const seen = [];
  for (const raw of PACKETS) {
    const read = stageRead(store, raw);
    state = develop.advanceDevelop(state, "job_1", read.sample);
    seen.push({ status: read.packet.status, live: read.live, progress: state.progress });
  }
  return { state, seen };
}

/**
 * The job bar (Z-341) over the same packets: Stage.tsx's `jobSample`, `advanceJobProgress` and `barFraction`,
 * statement for statement. The bar the owner actually sees is this one - the develop figure only sets the look
 * of the live preview - so a fix that moved one and not the other would be no fix at all.
 */
function barOver(store) {
  let state = longJob.JOB_PROGRESS_IDLE;
  const fractions = [];
  for (const raw of PACKETS) {
    const read = stageRead(store, raw);
    const sample = read.live
      ? {
          status: read.packet.status,
          phase: read.packet.phase,
          passNo: read.packet.pass_no,
          step: read.step,
          totalSteps: read.totalSteps,
        }
      : null;
    state = longJob.advanceJobProgress(state, "job_1", sample);
    fractions.push(longJob.barFraction(state, true));
  }
  return { state, fractions };
}

// ---- 1. the fixture is the tap, when the tap is here -------------------------------------------------------
const tapPath = findUp(root, path.join("Temp", "gateway_session", "z330_win2_legg", "tap_G2.jsonl"));
check("the fixture carries the eleven step_progress packets", PACKETS.length === 11, `${PACKETS.length}`);
if (tapPath) {
  const live = fs
    .readFileSync(tapPath, "utf8")
    .split(/\r?\n/)
    .filter((line) => line.trim() !== "")
    .map((line) => JSON.parse(line))
    .filter((e) => e.event === "step_progress");
  check(
    "the fixture is the tap's step_progress lines, verbatim",
    JSON.stringify(live) === JSON.stringify(PACKETS),
    "the copy and the tap disagree"
  );
} else {
  console.log("READ  the G2 tap is not on this machine; the fixture was not checked against it");
}

// ---- 2. the mapping knows every phase the core publishes ---------------------------------------------------
const cpp = fs.readFileSync(path.join(root, "native", "core", "src", "ipc_engine.cpp"), "utf8");
const receiptLine = cpp.split(/\r?\n/).find((l) => l.includes('"cold_load", "text_encode", "denoise"'));
const receiptPhases = receiptLine
  ? [...receiptLine.matchAll(/"([a-z_]+)"/g)].map((m) => m[1])
  : [];
check(
  "ipc_engine.cpp's receipt lists the same seven phases the mapping does",
  receiptPhases.length === phase.CORE_PHASES.length &&
    receiptPhases.every((p) => phase.CORE_PHASES.includes(p)),
  `core ${JSON.stringify(receiptPhases)} vs mapping ${JSON.stringify([...phase.CORE_PHASES])}`
);

const pipelinePhases = new Set();
for (const file of ["ltx25_pipeline.cpp", "h3_pipeline.cpp"]) {
  const text = fs.readFileSync(path.join(root, "native", "core", "src", file), "utf8");
  for (const m of text.matchAll(/phase\("([a-z_]+)"\)/g)) pipelinePhases.add(m[1]);
}
const untaught = [...pipelinePhases].filter((p) => !phase.CORE_PHASES.includes(p));
check(
  "every phase the pipelines publish is in the mapping",
  untaught.length === 0,
  `untaught: ${JSON.stringify(untaught)}`
);

const mapping = phase.STATUS_FOR_CORE_PHASE;
const running = phase.CORE_PHASES.filter((p) => !phase.isRunningStatus(mapping[p]));
check(
  "every core phase maps to a status the Studio counts as running",
  running.length === 0,
  `not running: ${JSON.stringify(running)}`
);

// ---- 3. the real packets, through the Studio's own ingest --------------------------------------------------
const { state, seen } = progressOver(zethus);

check(
  "the cold load reads as a running phase, not as idle",
  seen[0].status === "loading" && seen[0].live === true,
  `${seen[0].status} live=${seen[0].live}`
);
check(
  "the text encode reads as its own phase, not as denoising and not as idle",
  seen[1].status === "encoding" && seen[1].live === true,
  `${seen[1].status} live=${seen[1].live}`
);
check(
  "the denoise reads as denoising",
  seen[2].status === "denoising" && seen[2].live === true,
  `${seen[2].status} live=${seen[2].live}`
);
check(
  "no packet of the job leaves the Studio looking idle",
  seen.every((s) => s.live === true),
  `idle at: ${JSON.stringify(seen.map((s, i) => (s.live ? null : i)).filter((i) => i !== null))}`
);
check(
  "the bar moves with the steps: 4/11 at step 4",
  Math.abs(seen[6].progress - 4 / 11) < 1e-9,
  `${seen[6].progress}`
);
check(
  "the bar ends the denoise at 8/11",
  Math.abs(state.progress - 8 / 11) < 1e-9,
  `${state.progress}`
);
check(
  "the bar never runs backwards across the job",
  seen.every((s, i) => i === 0 || s.progress >= seen[i - 1].progress),
  JSON.stringify(seen.map((s) => s.progress))
);
const bar = barOver(zethus);
check(
  "the job bar (Z-341's) moves with the steps too: 4/11 at step 4",
  Math.abs(bar.fractions[6] - 4 / 11) < 1e-9,
  `${bar.fractions[6]}`
);
check(
  "the job bar ends the denoise at 8/11 and is held below 100 % while the job runs",
  Math.abs(bar.fractions[10] - 8 / 11) < 1e-9 && bar.fractions[10] < longJob.RUNNING_BAR_CEILING,
  `${bar.fractions[10]}`
);
// App.tsx:145 - the item's own step counter is patched only while the status is denoising.
const appGate = seen.filter((s) => s.status === "denoising").length;
check(
  "App.tsx's item-progress gate fires on every denoise packet (9 of 11)",
  appGate === 9,
  `${appGate}`
);
check(
  "the Stage's counter row exists (live) and names the work",
  seen[1].live && develop.counterLabel(seen[1].status, 0, 11) === "Encoding the prompt",
  develop.counterLabel(seen[1].status, 0, 11)
);
check(
  "a phase with no step count never prints a 0/11 fraction",
  develop.counterLabel("exporting", 0, 11) === "Writing the file" &&
    develop.counterLabel("audio_decode", 0, 11) === "Decoding audio" &&
    develop.counterLabel("finalising", 0, 11) === "Finishing",
  `${develop.counterLabel("exporting", 0, 11)} / ${develop.counterLabel("audio_decode", 0, 11)}`
);

// ---- 4. the other surfaces read the same list --------------------------------------------------------------
const hud = fs.readFileSync(path.join(SRC, "components", "hud", "HardwareHUD.tsx"), "utf8");
const metaBlock = hud.slice(hud.indexOf("const STATUS_META"), hud.indexOf("function tempClass"));
const statuses = [
  "idle",
  "loading",
  "enhancing",
  "encoding",
  "denoising",
  "decoding_vae",
  "audio_decode",
  "exporting",
  "finalising",
  "complete",
  "error",
];
const unlabelled = statuses.filter((s) => !new RegExp(`\\b${s}:\\s*\\{`).test(metaBlock));
check(
  "the HUD has a badge for every status the Studio can hold",
  unlabelled.length === 0,
  `unlabelled: ${JSON.stringify(unlabelled)}`
);

const stage = fs.readFileSync(path.join(SRC, "components", "stage", "Stage.tsx"), "utf8");
check(
  "the Stage asks the shared list rather than a private set of phase words",
  stage.includes("isRunningStatus(telemetry.status)") && !/const RUNNING_PHASES/.test(stage)
);
const dock = fs.readFileSync(path.join(SRC, "components", "hud", "HardwareDock.tsx"), "utf8");
check(
  "the dock will not offer Unload GPU while a core job runs",
  dock.includes("isRunningStatus(telemetry?.status)")
);

// ---- 5. mutants: each one must put the bar back at zero ----------------------------------------------------
/** A bundle of one module, built over a mutated copy of itself (for a mutant of a pure helper). */
async function mutantLib(name, modulePath, from, to) {
  const dir = path.join(tempDir, name);
  fs.mkdirSync(dir, { recursive: true });
  const source = fs.readFileSync(modulePath, "utf8");
  if (!source.includes(from)) throw new Error(`mutant text not found in ${modulePath}: ${from}`);
  const mutant = path.join(dir, path.basename(modulePath));
  fs.writeFileSync(mutant, source.replace(from, to));
  const out = path.join(dir, "lib.mjs");
  await esbuild.build({
    entryPoints: [mutant],
    bundle: true,
    format: "esm",
    outfile: out,
    logLevel: "silent",
    alias: { "@": SRC },
    nodePaths: [path.join(depsRoot, "frontend", "node_modules")],
  });
  return import(pathToFileURL(out).href + `?t=${Date.now()}`);
}

const mutants = [
  {
    name: "M1 the core's own word passes through (`denoise` is not `denoising`)",
    from: 'denoise: "denoising",',
    to: 'denoise: "denoise",',
    module: "lib/telemetryPhase.ts",
    kind: "store",
  },
  {
    name: "M2 the raw status is trusted instead of mapped",
    from: "const status = studioStatusOf(raw.status, event);",
    to: "const status = (raw.status ?? (event === \"step_progress\" ? \"denoising\" : \"idle\")) as TelemetryPacket[\"status\"];",
    module: "store/useZethusStore.ts",
    kind: "store",
  },
  {
    name: "M3 denoise is called loading",
    from: 'denoise: "denoising",',
    to: 'denoise: "loading",',
    module: "lib/telemetryPhase.ts",
    kind: "store",
  },
  {
    name: "M4 denoising is dropped from the running list",
    from: '  "denoising",\n',
    to: "",
    module: "lib/telemetryPhase.ts",
    kind: "lib",
  },
];
for (const mutant of mutants) {
  let caught = false;
  let detail = "";
  try {
    const modulePath = path.join(SRC, ...mutant.module.split("/"));
    if (mutant.kind === "lib") {
      const lib = await mutantLib(mutant.name.slice(0, 2).toLowerCase(), modulePath, mutant.from, mutant.to);
      caught = lib.isRunningStatus("denoising") === false;
      detail = `isRunningStatus("denoising") is ${lib.isRunningStatus("denoising")}`;
    } else {
      const asEntry = mutant.module.startsWith("store/");
      const store = await mutantStore(
        mutant.name.slice(0, 2).toLowerCase(),
        modulePath,
        mutant.from,
        mutant.to,
        asEntry
      );
      const run = progressOver(store);
      const barRun = barOver(store);
      caught =
        run.state.progress < 0.5 ||
        run.seen[2].live === false ||
        barRun.fractions[10] < 0.5;
      detail = `progress ${run.state.progress}, bar ${barRun.fractions[10]}, live ${run.seen[2].live}`;
    }
  } catch (error) {
    caught = true; // a mutant that cannot even run has not stayed green
    detail = `threw: ${error.message.split("\n")[0]}`;
  }
  check(`mutant red: ${mutant.name}`, caught, `${detail} - the mutant was not caught`);
}

console.log(failures === 0 ? "\nALL PASS" : `\n${failures} FAIL`);
process.exit(failures === 0 ? 0 : 1);
