// Z-344: what the owner reads when the runtime spill guard cancels a job.
//
// The packets are not invented, and they are no longer read from disk. `Temp/` is gitignored, so a probe that
// needed the tap failed the moment QA replayed it in the land tree (the Z-344 landing RED, 17:34); the packets
// are embedded below instead, as `probe_core_phase_status.mjs` embeds its eleven, so the gate can register it.
//
// `PACKETS` is a verbatim copy of the cancelled 601-frame job's tap on the shipped bank (G2 in the 15:40 window:
// 130 events, breach at 99.8 s, terminal at 102.67 s), **minus its 107 `vram` telemetry rows** - the face reads
// none of them, and keeping them would put 66 KB of counters in a gate file. The 23 kept packets are every event
// of the job's own life. Wherever the tap is still on disk the probe asserts the copy is byte-identical to it, so
// "embedded" cannot quietly become "invented": the copy is checked against the recording, not against itself.
//
// This probe feeds every packet through the Studio's own ingest (`ingestEvent`), applies the same guard-stop
// effect `App.tsx` runs on `guardStop`, and prints the face the stage shows when the job ends.
//
//   node tools/ops/probe_guard_cancel.mjs
//
// CPU only: no gateway, no socket, no GPU. The React effect is not rendered - its three statements are run
// verbatim in `applyGuardStop`, and the face is read through the module the stage renders with.
import { createRequire } from "node:module";
import { pathToFileURL } from "node:url";
import path from "node:path";
import fs from "node:fs";

const root = path.resolve(import.meta.dirname, "..", "..");
// A worktree carries no node_modules; the modules are bundled from this tree, the tool that bundles them is the
// one installed beside the main checkout.
/**
 * The nearest ancestor of `start` (itself included) that holds `rel`, or null at the drive root.
 *
 * A worktree does not sit at a fixed depth: this probe was authored in `Temp\worktrees\ui-z344-...`, and the
 * land replay runs it from `Temp\worktrees\_land\Z_344-...` - one level deeper. A fixed number of hops up is
 * therefore a probe of its author's tree, not of the tree it gates (QA, 17:34, the Z-344 landing RED).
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

// The tap is gitignored (it lives under Temp), so a worktree has to reach back to the checkout that recorded it.
// Missing is no longer a failure: `PACKETS` below is the copy the gate runs, and the tap is only used to prove that
// copy is the recording wherever the recording still exists.
const tapPath = findUp(root, path.join("Temp", "gateway_session", "z330_win2_legg", "tap_G2.jsonl"));

/** The tap's own packets, verbatim and in order: every event of the job's life, without the 107 `vram` rows. */
const PACKETS = [
  "{\"event\": \"tap_connected\", \"_t\": 1793655708.4192193}",
  "{\"event\": \"snapshot\", \"worker\": {\"event\": \"worker_ready\", \"pid\": 7796, \"gpu\": \"AMD Radeon RX 7900 XTX\", \"total_vram_mb\": 24560.0, \"vram_cap_mb\": 20876, \"vendor\": \"AMD\", \"backend\": \"rocm\", \"torch\": \"2.12.0a0+rocm7.13.0a20260313\", \"hip\": \"7.2.0\", \"cuda\": null, \"cuda_available\": true, \"attention_modes\": [\"auto\", \"veda\", \"flash\", \"sdpa\"], \"settings\": {\"memory_profile\": 4, \"attention\": \"auto\"}, \"execution\": {\"engine\": \"python_worker\", \"native_core\": {\"connected\": true, \"families\": [\"model.h3_fasth3_omni\", \"model.h3_fl2va\", \"model.ltx25_distilled\", \"model.ltx25_uncensored\"], \"protocol\": \"1.3\", \"control_endpoint\": \"\\\\\\\\.\\\\pipe\\\\zethus-core-control\"}, \"capability_cell\": \"unknown\", \"native_qualified_families\": []}, \"ts\": 1793655705.5771172, \"attention\": \"auto\", \"memory_profile\": 4, \"vram_dedicated_os_mb\": 0.0, \"vram_shared_process_mb\": 0.0}, \"vram\": null, \"jobs\": [], \"_t\": 1793655708.4202166}",
  "{\"event\": \"job_started\", \"job_id\": \"zethus_job_185759a5abd\", \"dispatch_ms\": 63.7, \"kind\": \"generate\", \"attention_resolved\": \"flash\", \"memory_manager\": {\"loaded\": true, \"module_file\": \"backend\\\\engine\\\\mmgp\\\\offload.py\", \"version\": \"4.4.1\", \"async_transfers\": null, \"allocator_active\": null, \"budgets_by_model\": {}, \"auto_preload_effective\": false}, \"gpu\": \"AMD Radeon RX 7900 XTX\", \"total_vram_mb\": 24560.0, \"vram_cap_mb\": 20876, \"vendor\": \"AMD\", \"backend\": \"rocm\", \"torch\": \"2.12.0a0+rocm7.13.0a20260313\", \"hip\": \"7.2.0\", \"cuda\": null, \"cuda_available\": true, \"attention_modes\": [\"auto\", \"veda\", \"flash\", \"sdpa\"], \"settings\": {\"memory_profile\": 4, \"attention\": \"auto\"}, \"ts\": 1793655718.6397629, \"attention\": \"auto\", \"memory_profile\": 4, \"vram_dedicated_os_mb\": 195.8, \"vram_shared_process_mb\": 5.9, \"_t\": 1793655718.6407628}",
  "{\"event\": \"settings_queued\", \"ts\": 1793655718.7236834, \"execution_mode\": \"native\", \"settings\": {\"resident_budget_mb\": 10500}, \"applied_at\": \"next job start\", \"attention\": \"auto\", \"memory_profile\": 4, \"vram_dedicated_os_mb\": 195.8, \"vram_shared_process_mb\": 5.9, \"_t\": 1793655718.7236564}",
  "{\"event\": \"step_progress\", \"job_id\": \"zethus_job_185759a5abd\", \"ts\": 1793655720.3171103, \"execution_mode\": \"native\", \"step\": 0, \"total_steps\": 11, \"status\": \"cold_load\", \"phase\": \"cold_load\", \"pass_no\": 1, \"attention\": \"auto\", \"memory_profile\": 4, \"vram_dedicated_os_mb\": 195.8, \"vram_shared_process_mb\": 5.9, \"_t\": 1793655720.3178825}",
  "{\"event\": \"step_progress\", \"job_id\": \"zethus_job_185759a5abd\", \"ts\": 1793655721.501832, \"execution_mode\": \"native\", \"step\": 0, \"total_steps\": 11, \"status\": \"text_encode\", \"phase\": \"text_encode\", \"pass_no\": 1, \"attention\": \"auto\", \"memory_profile\": 4, \"vram_dedicated_os_mb\": 195.8, \"vram_shared_process_mb\": 5.9, \"_t\": 1793655721.5027606}",
  "{\"event\": \"step_progress\", \"job_id\": \"zethus_job_185759a5abd\", \"ts\": 1793655722.9462113, \"execution_mode\": \"native\", \"step\": 0, \"total_steps\": 11, \"status\": \"denoise\", \"phase\": \"denoise\", \"pass_no\": 1, \"attention\": \"auto\", \"memory_profile\": 4, \"vram_dedicated_os_mb\": 195.8, \"vram_shared_process_mb\": 5.9, \"_t\": 1793655722.9471338}",
  "{\"event\": \"step_progress\", \"job_id\": \"zethus_job_185759a5abd\", \"ts\": 1793655733.5909348, \"execution_mode\": \"native\", \"step\": 1, \"total_steps\": 11, \"step_time_s\": 10.626329, \"status\": \"denoise\", \"phase\": \"denoise\", \"pass_no\": 1, \"attention\": \"auto\", \"memory_profile\": 4, \"vram_dedicated_os_mb\": 195.8, \"vram_shared_process_mb\": 5.9, \"_t\": 1793655733.5909035}",
  "{\"event\": \"step_progress\", \"job_id\": \"zethus_job_185759a5abd\", \"ts\": 1793655743.8793845, \"execution_mode\": \"native\", \"step\": 2, \"total_steps\": 11, \"step_time_s\": 10.288323, \"status\": \"denoise\", \"phase\": \"denoise\", \"pass_no\": 1, \"attention\": \"auto\", \"memory_profile\": 4, \"vram_dedicated_os_mb\": 195.8, \"vram_shared_process_mb\": 5.9, \"_t\": 1793655743.8794837}",
  "{\"event\": \"step_progress\", \"job_id\": \"zethus_job_185759a5abd\", \"ts\": 1793655754.2252607, \"execution_mode\": \"native\", \"step\": 3, \"total_steps\": 11, \"step_time_s\": 10.345752, \"status\": \"denoise\", \"phase\": \"denoise\", \"pass_no\": 1, \"attention\": \"auto\", \"memory_profile\": 4, \"vram_dedicated_os_mb\": 195.8, \"vram_shared_process_mb\": 5.9, \"_t\": 1793655754.225407}",
  "{\"event\": \"step_progress\", \"job_id\": \"zethus_job_185759a5abd\", \"ts\": 1793655764.4460359, \"execution_mode\": \"native\", \"step\": 4, \"total_steps\": 11, \"step_time_s\": 10.220662, \"status\": \"denoise\", \"phase\": \"denoise\", \"pass_no\": 1, \"attention\": \"auto\", \"memory_profile\": 4, \"vram_dedicated_os_mb\": 195.8, \"vram_shared_process_mb\": 5.9, \"_t\": 1793655764.4469795}",
  "{\"event\": \"step_progress\", \"job_id\": \"zethus_job_185759a5abd\", \"ts\": 1793655774.6759102, \"execution_mode\": \"native\", \"step\": 5, \"total_steps\": 11, \"step_time_s\": 10.229773, \"status\": \"denoise\", \"phase\": \"denoise\", \"pass_no\": 1, \"attention\": \"auto\", \"memory_profile\": 4, \"vram_dedicated_os_mb\": 195.8, \"vram_shared_process_mb\": 5.9, \"_t\": 1793655774.6762843}",
  "{\"event\": \"step_progress\", \"job_id\": \"zethus_job_185759a5abd\", \"ts\": 1793655784.9166937, \"execution_mode\": \"native\", \"step\": 6, \"total_steps\": 11, \"step_time_s\": 10.240641, \"status\": \"denoise\", \"phase\": \"denoise\", \"pass_no\": 1, \"attention\": \"auto\", \"memory_profile\": 4, \"vram_dedicated_os_mb\": 195.8, \"vram_shared_process_mb\": 5.9, \"_t\": 1793655784.9172044}",
  "{\"event\": \"step_progress\", \"job_id\": \"zethus_job_185759a5abd\", \"ts\": 1793655795.1899784, \"execution_mode\": \"native\", \"step\": 7, \"total_steps\": 11, \"step_time_s\": 10.273179, \"status\": \"denoise\", \"phase\": \"denoise\", \"pass_no\": 1, \"attention\": \"auto\", \"memory_profile\": 4, \"vram_dedicated_os_mb\": 195.8, \"vram_shared_process_mb\": 5.9, \"_t\": 1793655795.190433}",
  "{\"event\": \"step_progress\", \"job_id\": \"zethus_job_185759a5abd\", \"ts\": 1793655805.4253373, \"execution_mode\": \"native\", \"step\": 8, \"total_steps\": 11, \"step_time_s\": 10.235262, \"status\": \"denoise\", \"phase\": \"denoise\", \"pass_no\": 1, \"attention\": \"auto\", \"memory_profile\": 4, \"vram_dedicated_os_mb\": 195.8, \"vram_shared_process_mb\": 5.9, \"_t\": 1793655805.426239}",
  "{\"event\": \"vram_violation\", \"job_id\": \"zethus_job_185759a5abd\", \"reason\": \"native core (pid 28732) shared GPU memory spill: 1870.7 MB (limit 0.0 MB) - 2206.7 MB shared less the 80 MB staging bound (a contract bound, Z-268, not a measurement) and the 256 MB floor, on 2 successive counter readings\", \"process\": \"core\", \"vram_dedicated_mb\": 148.7, \"vram_shared_mb\": 0.0, \"core_pid\": 28732, \"core_shared_mb\": 2206.7, \"core_judged_excess_mb\": 1870.7, \"ts\": 1793655818.2617307, \"attention\": \"auto\", \"memory_profile\": 4, \"vram_dedicated_os_mb\": 195.8, \"vram_shared_process_mb\": 5.9, \"_t\": 1793655818.2617307}",
  "{\"event\": \"cancel_ack\", \"job_id\": \"zethus_job_185759a5abd\", \"ts\": 1793655818.2623684, \"execution_mode\": \"native\", \"flag_set_ms\": 0, \"active\": true, \"attention\": \"auto\", \"memory_profile\": 4, \"vram_dedicated_os_mb\": 195.8, \"vram_shared_process_mb\": 5.9, \"_t\": 1793655818.2632344}",
  "{\"event\": \"vram_violation\", \"job_id\": \"zethus_job_185759a5abd\", \"reason\": \"native core (pid 28732) shared GPU memory spill: 1870.7 MB (limit 0.0 MB) - 2206.7 MB shared less the 80 MB staging bound (a contract bound, Z-268, not a measurement) and the 256 MB floor, on 2 successive counter readings\", \"process\": \"core\", \"vram_dedicated_mb\": 148.7, \"vram_shared_mb\": 0.0, \"core_pid\": 28732, \"core_shared_mb\": 2206.7, \"core_judged_excess_mb\": 1870.7, \"ts\": 1793655819.2627017, \"attention\": \"auto\", \"memory_profile\": 4, \"vram_dedicated_os_mb\": 195.8, \"vram_shared_process_mb\": 5.9, \"_t\": 1793655819.2637055}",
  "{\"event\": \"vram_violation\", \"job_id\": \"zethus_job_185759a5abd\", \"reason\": \"native core (pid 28732) shared GPU memory spill: 1870.7 MB (limit 0.0 MB) - 2206.7 MB shared less the 80 MB staging bound (a contract bound, Z-268, not a measurement) and the 256 MB floor, on 2 successive counter readings\", \"process\": \"core\", \"vram_dedicated_mb\": 148.7, \"vram_shared_mb\": 0.0, \"core_pid\": 28732, \"core_shared_mb\": 2206.7, \"core_judged_excess_mb\": 1870.7, \"ts\": 1793655820.2639308, \"attention\": \"auto\", \"memory_profile\": 4, \"vram_dedicated_os_mb\": 195.8, \"vram_shared_process_mb\": 5.9, \"_t\": 1793655820.2650778}",
  "{\"event\": \"vram_violation\", \"job_id\": \"zethus_job_185759a5abd\", \"reason\": \"native core (pid 28732) shared GPU memory spill: 1870.7 MB (limit 0.0 MB) - 2206.7 MB shared less the 80 MB staging bound (a contract bound, Z-268, not a measurement) and the 256 MB floor, on 2 successive counter readings\", \"process\": \"core\", \"vram_dedicated_mb\": 148.7, \"vram_shared_mb\": 0.0, \"core_pid\": 28732, \"core_shared_mb\": 2206.7, \"core_judged_excess_mb\": 1870.7, \"ts\": 1793655821.266853, \"attention\": \"auto\", \"memory_profile\": 4, \"vram_dedicated_os_mb\": 195.8, \"vram_shared_process_mb\": 5.9, \"_t\": 1793655821.2678583}",
  "{\"event\": \"job_cancelled\", \"job_id\": \"zethus_job_185759a5abd\", \"cancel_latency_ms\": 3045.81, \"wall_s\": 102.67, \"vram_device_allocated_mb\": 0.0, \"vram_device_reserved_mb\": 0.0, \"ts\": 1793655821.3084025, \"attention\": \"auto\", \"memory_profile\": 4, \"vram_dedicated_os_mb\": 195.8, \"vram_shared_process_mb\": 5.9, \"_t\": 1793655821.3099065}",
  "{\"event\": \"job_released\", \"job_id\": \"zethus_job_185759a5abd\", \"lock_released\": true, \"ts\": 1793655821.3084025, \"attention\": \"auto\", \"memory_profile\": 4, \"vram_dedicated_os_mb\": 195.8, \"vram_shared_process_mb\": 5.9, \"_t\": 1793655821.3099065}",
  "{\"event\": \"tap_closed\", \"events_written\": 128, \"_t\": 1793655834.89463}",
];

const tempDir = path.join(root, "Temp", "probe_guard_cancel");
fs.mkdirSync(tempDir, { recursive: true });

async function bundle(entry, name) {
  const out = path.join(tempDir, `${name}.bundle.mjs`);
  await esbuild.build({
    entryPoints: [entry],
    bundle: true,
    format: "esm",
    outfile: out,
    logLevel: "silent",
    alias: { "@": path.join(root, "frontend", "src") },
    // the stores import zustand: in a worktree those packages live beside the main checkout, not here
    nodePaths: [path.join(depsRoot, "frontend", "node_modules")],
  });
  return import(pathToFileURL(out).href + `?t=${Date.now()}`);
}

const SRC = path.join(root, "frontend", "src");

/**
 * A store bundle built over a mutated copy of one module. The guard stop is read inside `ingestEvent`, so a
 * mutant of that read has to be in the store's own bundle - swapping the imported module at run time cannot
 * reach it.
 */
async function mutantStore(entry, name, moduleName, from, to) {
  const dir = path.join(tempDir, name);
  fs.mkdirSync(dir, { recursive: true });
  const source = fs.readFileSync(path.join(SRC, "lib", `${moduleName}.ts`), "utf8");
  if (!source.includes(from)) throw new Error(`mutant text not found in ${moduleName}.ts: ${from}`);
  const mutant = path.join(dir, `${moduleName}.ts`);
  fs.writeFileSync(mutant, source.replace(from, to));
  const out = path.join(dir, "bundle.mjs");
  await esbuild.build({
    entryPoints: [entry],
    bundle: true,
    format: "esm",
    outfile: out,
    logLevel: "silent",
    alias: { "@": SRC },
    nodePaths: [path.join(depsRoot, "frontend", "node_modules")],
    plugins: [
      {
        name: "mutant",
        setup(build) {
          build.onResolve({ filter: new RegExp(`${moduleName}$`) }, () => ({ path: mutant }));
        },
      },
    ],
  });
  return import(pathToFileURL(out).href + `?t=${Date.now()}`);
}

const zethus = await bundle(path.join(SRC, "store", "useZethusStore.ts"), "zethus");
const studioStore = await bundle(path.join(SRC, "store", "useStudioStore.ts"), "studio");
const guard = await bundle(path.join(SRC, "lib", "guardStop.ts"), "guard");
const face = await bundle(path.join(SRC, "lib", "failureFace.ts"), "face");
const sessions = await bundle(path.join(SRC, "lib", "sessions.ts"), "sessions");
const reattach = await bundle(path.join(SRC, "lib", "reattach.ts"), "reattach");

let failures = 0;
function check(name, ok, detail = "") {
  if (!ok) failures += 1;
  console.log(`${ok ? "PASS" : "FAIL"}  ${name}${ok || detail === "" ? "" : `   ${detail}`}`);
  return ok;
}

const events = PACKETS.map((line) => JSON.parse(line));

// The copy is the recording, or it is a claim. Where the tap is still on disk, compare the two as text - not as
// parsed objects, which would pass while a field quietly moved.
if (tapPath) {
  const recorded = fs
    .readFileSync(tapPath, "utf8")
    .split(/\r?\n/)
    .filter((line) => line.trim() !== "")
    .filter((line) => JSON.parse(line).event !== "vram")
    .map((line) => line.trim());
  const same = recorded.length === PACKETS.length && recorded.every((line, i) => line === PACKETS[i]);
  check(
    "the embedded packets are the tap's own, byte for byte",
    same,
    same ? "" : `${recorded.length} recorded against ${PACKETS.length} embedded`
  );
} else {
  console.log("READ  the tap is not on disk here: the embedded packets are the only copy in this tree");
}

const started = events.find((e) => e.event === "job_started");
const violation = events.find((e) => e.event === "vram_violation");
const terminal = events.find((e) => e.event === "job_cancelled");
const JOB = started.job_id;

/** The Studio's state at submit: one video shot, 601 frames, generating under the job the tap recorded. */
const SHOT = {
  id: "studio_z344",
  type: "video",
  prompt: "a red bicycle rolling down a cobbled street",
  negativePrompt: "",
  aspect: "16:9",
  seed: 1234,
  steps: 8,
  frames: 601,
  status: "generating",
  jobId: JOB,
  createdAt: 1,
};

/**
 * App.tsx's guard-stop effect, statement for statement (Z-307, Z-314): patch the shot that owns the stopped job,
 * then drop the held stop whether or not a shot owned it. Returns the stops it patched.
 */
function applyGuardStop(zs, studio, guardModule) {
  const stop = zs.getState().guardStop;
  if (!stop) return null;
  const state = studio.getState();
  const target = state.items.find((i) => i.jobId === stop.jobId);
  if (target && target.status === "generating") state.updateItem(target.id, guardModule.guardStopPatch(stop));
  zs.getState().clearGuardStop();
  return stop;
}

/** Feed the whole tap through the real ingest, running the effect after every event, as the socket does. */
function replay(guardModule, store = zethus.useZethusStore) {
  studioStore.useStudioStore.setState({ items: [{ ...SHOT }], activeItemId: SHOT.id, sessions: [] });
  store.setState({ telemetry: null, guardStop: null, stepTimes: [], teacacheSkips: 0 });
  const stops = [];
  for (const event of events) {
    store.getState().ingestEvent(event);
    const stop = applyGuardStop(store, studioStore.useStudioStore, guardModule);
    if (stop) stops.push(stop);
  }
  return { stops, item: studioStore.useStudioStore.getState().items[0] };
}

const { stops, item } = replay(guard);
const rendered = face.failureFaceOf(item);

console.log("--- the packets, as the tap recorded them ---");
const counts = {};
for (const e of events) counts[e.event] = (counts[e.event] ?? 0) + 1;
console.log(`      ${events.length} events: ${Object.entries(counts).map(([k, v]) => `${k} ${v}`).join(", ")}`);
console.log("      (107 vram telemetry rows dropped from the embedded copy: the face reads none of them)");
console.log(`      vram_violation: ${violation.reason}`);
console.log(`      job_cancelled:  wall_s ${terminal.wall_s}, cancel_latency_ms ${terminal.cancel_latency_ms}`);

console.log("--- what the owner reads on the shot ---");
console.log(`      ${rendered.heading}`);
console.log(`      ${rendered.sentence}`);
console.log(`      ${rendered.detail ?? "(no detail line)"}`);

console.log("--- checks ---");
check(
  "every guard stop in the tap is read and belongs to this job",
  stops.length === events.filter((e) => e.event === "vram_violation").length && stops.every((s) => s.jobId === JOB),
  `${stops.length} stops for ${JOB}`
);
check("the stop names whose counter breached", stops.every((s) => s.process === "core"), stops[0]?.process);
check("the shot leaves 'generating'", item.status !== "generating", item.status);
check("the shot is tagged vram_violation", item.failureKind === "vram_violation", String(item.failureKind));
check("the face says it was stopped, not that it failed", rendered.heading === face.GUARD_HEADING, rendered.heading);
check("the face is neutral, not crimson", rendered.tone === "neutral", rendered.tone);
check("the detail line is the guard's own reason", rendered.detail === violation.reason, String(rendered.detail));
check("the sentence names the clip the guard stopped", rendered.sentence.includes("601-frame"), rendered.sentence);
check(
  "the sentence does not say the spill was prevented - it happened",
  !/would have used/i.test(rendered.sentence),
  rendered.sentence
);
// The clause that predicted the next job's fate is gone (Z-344 follow-up). It said "Running the same length again
// stops the same way", which was a reading of the shipped bank and became false when Z-330's geometry bank landed:
// the rule arm ran the same 601 frames at 0.0 MB judged spill in 489.78 s. A sentence about the machine's last
// measurement is honest; one about its next job is not the Studio's to promise.
check(
  "the sentence does not predict that the same length stops the same way",
  !/same length/i.test(rendered.sentence),
  rendered.sentence
);
check("the sentence names an action that works (a shorter clip)", /shorter clip/i.test(rendered.sentence), rendered.sentence);
check(
  "no unqualified 'Regenerate runs it again' on a measured spill",
  !/Regenerate runs it again/.test(rendered.sentence),
  rendered.sentence
);

// A shot that does not know its length (an image, an item stored before `frames` existed) still gets a true sentence.
const unknown = face.failureFaceOf({ failureKind: "vram_violation", failure: violation.reason });
check("a shot with no frames says 'this render'", unknown.sentence.includes("this render"), unknown.sentence);
check("and still says what to do", /shorter clip/i.test(unknown.sentence), unknown.sentence);

// What survives a reload: the shot is stored as an error with its kind, and the re-attach sweep leaves it alone -
// so the guard's face is not replaced by "you cancelled it" on the next page load (Z-307's original symptom).
const kept = sessions.itemForStorage(item);
check("the stored shot keeps its failure kind", kept !== null && kept.failureKind === "vram_violation", String(kept?.failureKind));
check("the stored shot keeps the guard's reason", kept !== null && kept.failure === violation.reason);
check("a page load does not re-attach a guard-stopped shot", reattach.isInterrupted(kept) === false);

// --- mutants: each is a plausible way to get this wrong, and each must go red on the checks above ------------
const OLD_SENTENCE =
  "The engine stopped this render because it would have used shared GPU memory, which slows every render on this machine. Regenerate runs it again.";

// The store's own copy of `readGuardStop` accepting the Python route's event name and nothing else: the core's
// `vram_violation` is then dropped and the shot never learns it was stopped.
const blindStore = (
  await mutantStore(
    path.join(SRC, "store", "useZethusStore.ts"),
    "mutant-blind-guard",
    "guardStop",
    'if (text(wire.event) !== "vram_violation") return null;',
    'if (text(wire.event) !== "guard_violation") return null;'
  )
).useZethusStore;

const MUTANTS = [
  {
    name: "readGuardStop accepts a Python-route event name only, so the core's stop is dropped",
    store: blindStore,
  },
  {
    name: "the patch leaves the shot generating (nothing is shown at all)",
    guard: { ...guard, guardStopPatch: () => ({}) },
  },
  {
    name: "the patch forgets the kind, so the shot falls back to 'Render failed'",
    guard: { ...guard, guardStopPatch: (s) => ({ status: "error", failure: s.reason }) },
  },
  {
    name: "the sentence is the old one: 'would have used' and 'Regenerate runs it again'",
    face: { ...face, failureFaceOf: () => ({ heading: face.GUARD_HEADING, tone: "neutral", sentence: OLD_SENTENCE, detail: violation.reason }) },
  },
  {
    name: "the sentence names no clip length",
    face: { ...face, failureFaceOf: (i) => ({ ...face.failureFaceOf({ ...i, frames: undefined }) }) },
  },
  {
    // The text Z-344 first landed, and the reason this follow-up exists: a true reading of the shipped bank
    // turned into a promise about the next job, which Z-330's bank rule had already made false.
    name: "the sentence still predicts the next job of the same length stops the same way (the landed text)",
    face: {
      ...face,
      failureFaceOf: (i) => ({
        ...face.failureFaceOf(i),
        sentence: `${face.failureFaceOf(i).sentence} Running the same length again stops the same way;`,
      }),
    },
  },
];

console.log("--- mutants ---");
for (const mutant of MUTANTS) {
  const result = replay(mutant.guard ?? guard, mutant.store ?? zethus.useZethusStore);
  const r = (mutant.face ?? face).failureFaceOf(result.item);
  const red =
    result.item.status === "generating" ||
    result.item.failureKind !== "vram_violation" ||
    r.heading !== face.GUARD_HEADING ||
    r.tone !== "neutral" ||
    /would have used/i.test(r.sentence) ||
    /same length/i.test(r.sentence) ||
    !/shorter clip/i.test(r.sentence) ||
    !r.sentence.includes("601-frame");
  check(mutant.name, red, red ? "" : "mutant stayed green");
}

console.log(failures === 0 ? "\nALL PASS" : `\n${failures} FAILED`);
process.exit(failures === 0 ? 0 : 1);
