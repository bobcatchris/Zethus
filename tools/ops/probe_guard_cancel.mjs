// Z-344: what the owner reads when the runtime spill guard cancels a job.
//
// The packets are not invented. `Temp/gateway_session/z330_win2_legg/tap_G2.jsonl` is the tap of the cancelled
// 601-frame job on the shipped bank (G2 in the 15:40 window: breach at 99.8 s, terminal at 102.8 s), one JSON
// event per line. This probe feeds every line through the Studio's own ingest (`ingestEvent`), applies the same
// guard-stop effect `App.tsx` runs on `guardStop`, and prints the face the stage shows when the job ends.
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
const tapPath = findUp(root, path.join("Temp", "gateway_session", "z330_win2_legg", "tap_G2.jsonl"));

if (!tapPath) {
  console.log("FAIL  the G2 tap is missing: Temp/gateway_session/z330_win2_legg/tap_G2.jsonl");
  process.exit(1);
}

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

const events = fs
  .readFileSync(tapPath, "utf8")
  .split(/\r?\n/)
  .filter((line) => line.trim() !== "")
  .map((line) => JSON.parse(line));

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
check("the sentence says the same length stops the same way", /same length/i.test(rendered.sentence), rendered.sentence);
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
    !/same length/i.test(r.sentence) ||
    !/shorter clip/i.test(r.sentence) ||
    !r.sentence.includes("601-frame");
  check(mutant.name, red, red ? "" : "mutant stayed green");
}

console.log(failures === 0 ? "\nALL PASS" : `\n${failures} FAILED`);
process.exit(failures === 0 ? 0 : 1);
