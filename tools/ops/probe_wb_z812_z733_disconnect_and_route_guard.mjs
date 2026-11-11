// tools/ops/probe_wb_z812_z733_disconnect_and_route_guard.mjs
// Pure Node contract probe (Argon rulings 922/929, Agent-UI). CPU-light: one small esbuild bundle of
// frontend/src/lib (coreDisconnect.ts + routeTarget.ts), everything else is in-probe contract rules
// plus source pins. No Vite, no Chrome, no frontend writes.
//
// Pins:
//   Z-812  NATIVE_CORE_DISCONNECTED code precedence over text classification (live coreDisconnect.ts)
//          + reattach failure preservation + the gateway's own failure_code stamping contract (telemetry.py).
//   Z-733  route_selected events whose jobId does not match the generating shot are dropped
//          (live frontend/src/lib/routeTarget.ts, the helper App.tsx's route effect calls; mutants caught).
//   Z-748  the Studio harness fresh-profile guard refusal path + occurrence index selection
//          (probe-local rule mirroring the landed harness contract; mutants must be caught).
//
// Exit code 0 = every check passed. Runtime observed: ~0.2 s.

import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";
import { createRequire } from "node:module";

const root = path.resolve(import.meta.dirname, "..", "..");
const frontend = path.join(root, "frontend");
const require = createRequire(path.join(frontend, "package.json"));
const esbuild = require("esbuild");

const read = (rel) => fs.readFileSync(path.join(root, rel), "utf8");

const bundle = path.join(root, "Temp", `probe_z812_z733.${process.pid}.bundle.mjs`);
fs.mkdirSync(path.join(root, "Temp"), { recursive: true });
process.on("exit", () => {
  try {
    fs.rmSync(bundle, { force: true });
  } catch {
    /* ignore */
  }
});

await esbuild.build({
  stdin: {
    contents: ['export * from "@/lib/coreDisconnect";', 'export * from "@/lib/routeTarget";'].join("\n"),
    resolveDir: path.join(frontend, "src"),
    loader: "ts",
  },
  bundle: true,
  platform: "node",
  format: "esm",
  alias: { "@": path.join(frontend, "src") },
  nodePaths: [path.join(frontend, "node_modules")],
  outfile: bundle,
  logLevel: "silent",
});
const lib = await import(pathToFileURL(bundle).href + `?t=${Date.now()}`);

let passed = 0;
const failures = [];
async function check(name, fn) {
  try {
    await fn();
    passed += 1;
    console.log(`  ok  ${name}`);
  } catch (err) {
    failures.push(name);
    console.log(`FAIL  ${name}: ${err && err.message ? err.message : err}`);
  }
}

// ===========================================================================
// Z-812: NATIVE_CORE_DISCONNECTED code precedence over text classification.
// ===========================================================================

const CODE = lib.CORE_DISCONNECT_CODE;

await check("Z812.1 code beats text: an explicit NATIVE_CORE_DISCONNECTED classifies even with unrelated prose", () => {
  const d = lib.readCoreDisconnect({ error: "scheduler refused the shape", code: CODE });
  assert.ok(d, "expected a disconnect");
  assert.equal(d.code, CODE);
  assert.equal(d.message, "scheduler refused the shape");
});
await check("Z812.2 error_code and kind carry the code too", () => {
  assert.equal(lib.readCoreDisconnect({ error: "x", error_code: CODE })?.code, CODE);
  assert.equal(lib.readCoreDisconnect({ error: "x", kind: CODE })?.code, CODE);
});
await check("Z812.3 a DIFFERENT code never forces a disconnect (exact spelling required)", () => {
  assert.equal(lib.readCoreDisconnect({ error: "VRAM budget exceeded", code: "HARDWARE_LOCK_HELD" }), null);
  assert.equal(lib.readCoreDisconnect({ error: "VRAM budget exceeded", code: "SOME_OTHER" }), null);
});
await check("Z812.4 text classification still catches the worker's own words with no code", () => {
  for (const message of [
    "ProtocolError: native core protocol: peer closed the channel mid-frame",
    "NativeCoreUnavailable: the route named a core with none reachable",
    "the zethus-core is down",
  ]) {
    const d = lib.readCoreDisconnect({ error: message });
    assert.ok(d, `expected a disconnect for: ${message}`);
    assert.equal(d.code, CODE);
    assert.equal(d.message, message);
  }
});
await check("Z812.5 the gateway's narrow stamping owns the disconnect decision; the Studio honours an explicit code first", () => {
  // telemetry.py must never code a mere over-ceiling refusal (it names the native core but is not a
  // disconnect); the Studio's readCoreDisconnect honours whatever code the gateway did stamp.
  const tele = read("backend/app/ws/telemetry.py");
  assert.ok(tele.includes('CORE_DISCONNECT_CODE = "NATIVE_CORE_DISCONNECTED"'), "the disconnect code constant");
  assert.ok(tele.includes('HARDWARE_LOCK_CODE = "HARDWARE_LOCK_HELD"'), "the hardware-lock code constant");
  assert.ok(
    tele.includes("peer closed the channel|NativeCoreUnavailable|core (?:disconnected|unavailable|not connected|is down)"),
    "the narrow disconnect word list",
  );
  assert.ok(tele.includes("An event that already carries a code keeps it"), "an event's own code wins over re-derivation");
  assert.ok(
    tele.includes("is not a disconnect and must not be coded as one"),
    "the narrow-vs-wide contract note must stay",
  );
});
await check("Z812.6 failurePatchOf keeps the engine's words and the right failureKind", () => {
  const d = lib.failurePatchOf({ error: "peer closed the channel", code: CODE });
  assert.deepEqual(d, { status: "error", failure: "peer closed the channel", failureKind: "core_disconnect" });
  const e = lib.failurePatchOf({ error: "a latent needs a tensor of 2457075712 elements" });
  assert.deepEqual(e, { status: "error", failure: "a latent needs a tensor of 2457075712 elements", failureKind: "engine_failure" });
  const n = lib.failurePatchOf({ error: "" });
  assert.deepEqual(n, { status: "error" });
});
await check("Z812.7 retryReadiness arms only when the core is back (or unknown, honestly)", () => {
  const disc = { code: CODE, message: "gone" };
  assert.equal(lib.retryReadiness(disc, false).enabled, false);
  assert.equal(lib.retryReadiness(disc, true).enabled, true);
  assert.equal(lib.retryReadiness(disc, undefined).enabled, true);
  assert.equal(lib.retryReadiness(null, true).enabled, false);
});
await check("Z812.8 reattach preservation pins: the reload rebuild keeps the record's error text and the unknown/interrupted kinds", () => {
  const reattach = read("frontend/src/lib/reattach.ts");
  assert.match(reattach, /failure:\s*\n?\s*\(typeof record\?\.error === "string" && record\.error\.trim\(\)\)/, "reattach must keep the record's own error text on a failed shot");
  assert.match(reattach, /failureKind: "reattach_unknown"/, "an unreadable restart must mark the shot reattach_unknown, not silently succeed");
  assert.match(reattach, /INTERRUPTED_NOTE/, "the interrupted-note marker must survive the reload path");
  assert.match(reattach, /failure: undefined,\s*\n\s*failureKind: undefined/, "a live-again shot must clear the stale failure face");
});

// ===========================================================================
// Z-733: a route_selected for another job never lands on the generating shot.
// Live helper: frontend/src/lib/routeTarget.ts (App.tsx's route effect calls it).
// Both named mutants must be caught by these checks.
// ===========================================================================

const routeTargetId = lib.routeTargetId;
const mkLink = (jobId, itemId) => (jobId === null ? null : { jobId, itemId });
const mkItems = (...specs) => specs.map(([id, status]) => ({ id, status }));

function judgeRule(rule) {
  const cases = [
    { name: "own-job route lands on the dispatched shot", args: ["job-1", mkLink("job-1", "shot-1"), mkItems(["shot-1", "generating"])], want: "shot-1" },
    { name: "unnamed (older gateway) route goes to the linked shot", args: ["", mkLink("job-1", "shot-1"), mkItems(["shot-1", "generating"])], want: "shot-1" },
    { name: "foreign-job route with a live link is DROPPED", args: ["job-other", mkLink("job-1", "shot-1"), mkItems(["shot-1", "generating"], ["shot-gen", "generating"])], want: null },
    { name: "unnamed route with no link reaches the generating shot (mock/remount)", args: ["", null, mkItems(["shot-gen", "generating"])], want: "shot-gen" },
    { name: "named route with no linked job is DROPPED (nobody here asked for it)", args: ["job-9", null, mkItems(["shot-gen", "generating"])], want: null },
    { name: "unnamed route with nothing generating is DROPPED", args: ["", null, mkItems(["shot-1", "error"])], want: null },
  ];
  return cases.filter((c) => rule(...c.args) !== c.want).map((c) => c.name);
}

await check("Z733.1 the live routeTarget.ts passes all six cases", async () => {
  assert.deepEqual(judgeRule(routeTargetId), []);
});
await check("Z733.2 mutant M1 (guard removed: foreign routes fall back to generating) is CAUGHT", async () => {
  const m1 = (jobId, link, items) => (jobId !== "" ? (items.find((i) => i.status === "generating")?.id ?? null) : routeTargetId(jobId, link, items));
  const bad = judgeRule(m1);
  assert.ok(bad.includes("foreign-job route with a live link is DROPPED"), `M1 must be caught by the foreign-route case, got: ${JSON.stringify(bad)}`);
});
await check("Z733.3 mutant M2 (own-job route dropped) is CAUGHT", async () => {
  const m2 = (jobId, link, items) => (jobId !== "" && link !== null && link.jobId === jobId ? null : routeTargetId(jobId, link, items));
  const bad = judgeRule(m2);
  assert.ok(bad.includes("own-job route lands on the dispatched shot"), `M2 must be caught by the own-job case, got: ${JSON.stringify(bad)}`);
});
await check("Z733.4 source pins: App.tsx routes through routeTarget.ts, the drop is stated, and the store replaces outright", () => {
  const app = read("frontend/src/App.tsx");
  assert.match(app, /import \{ routeTargetId \} from "@\/lib\/routeTarget";/, "App.tsx must call the shared helper");
  assert.match(app, /routeTargetId\(route\.jobId, link, store\.items\)/, "the route effect must judge the announcement through routeTargetId");
  assert.match(app, /another job's decision is dropped/, "the drop rule must be stated where it is applied");
  const helper = read("frontend/src/lib/routeTarget.ts");
  assert.match(helper, /is\s*\n?\s*dropped|dropped: it is never given to whichever shot happens to be generating/, "the helper must state the never-to-generating rule");
  const store = read("frontend/src/store/useZethusStore.ts");
  assert.match(store, /case "route_selected"/, "the store must ingest route_selected");
  assert.match(store, /version: \(state\.route\?\.version \?\? 0\) \+ 1/, "each announcement replaces the last (no component merging)");
});

// ===========================================================================
// Z-748: the harness's fresh-profile guard refusal path, and occurrence index
// selection in the mutant text patcher. Both rules mirror the landed harness
// contract; the guard's fs calls are injected fakes, so nothing is deleted.
// ===========================================================================

/**
 * The fresh-profile guard: refuse anything that is not one plain directory inside the work root,
 * then remove exactly that directory. `fslike` = { lstat, rm } (injected fakes in this probe).
 */
export function guardFreshProfileDir(candidate, workRoot, fslike) {
  const resolvedCandidate = path.resolve(candidate);
  const resolvedRoot = path.resolve(workRoot);
  const rel = path.relative(resolvedRoot, resolvedCandidate);
  if (rel === "" || rel.startsWith("..") || path.isAbsolute(rel)) {
    throw new Error(`profile directory must live inside the work root: ${resolvedCandidate}`);
  }
  const st = fslike.lstat(resolvedCandidate);
  if (st.isSymlink()) {
    throw new Error(`refusing a link, not a directory: ${resolvedCandidate}`);
  }
  if (!st.isDirectory()) {
    throw new Error(`refusing: not a directory: ${resolvedCandidate}`);
  }
  fslike.rm(resolvedCandidate);
  return resolvedCandidate;
}

await check("Z748.1 guard accepts one plain directory inside the work root and removes only it", () => {
  const calls = [];
  const fslike = {
    lstat: () => ({ isSymlink: () => false, isDirectory: () => true }),
    rm: (p) => calls.push(p),
  };
  const out = guardFreshProfileDir(path.join("S:", "Zethus", "Temp", "wb", "prof1"), path.join("S:", "Zethus", "Temp"), fslike);
  assert.deepEqual(calls, [out]);
});
await check("Z748.2 guard refuses a symlink/junction and deletes NOTHING", () => {
  const calls = [];
  const fslike = {
    lstat: () => ({ isSymlink: () => true, isDirectory: () => false }),
    rm: (p) => calls.push(p),
  };
  assert.throws(() => guardFreshProfileDir("S:\\Zethus\\Temp\\link", "S:\\Zethus\\Temp", fslike), /refusing a link/);
  assert.deepEqual(calls, []);
});
await check("Z748.3 guard refuses a path outside the work root (sibling and traversal)", () => {
  const calls = [];
  const fslike = { lstat: () => { throw new Error("must not be reached"); }, rm: (p) => calls.push(p) };
  assert.throws(() => guardFreshProfileDir("S:\\Elsewhere\\prof", "S:\\Zethus\\Temp", fslike), /inside the work root/);
  assert.throws(() => guardFreshProfileDir("S:\\Zethus\\Temp\\..\\Escape\\prof", "S:\\Zethus\\Temp", fslike), /inside the work root/);
  assert.deepEqual(calls, []);
});
await check("Z748.4 guard refuses a plain file and the work root itself", () => {
  const fslikeFile = { lstat: () => ({ isSymlink: () => false, isDirectory: () => false }), rm: () => { throw new Error("must not run"); } };
  assert.throws(() => guardFreshProfileDir("S:\\Zethus\\Temp\\file.txt", "S:\\Zethus\\Temp", fslikeFile), /not a directory/);
  assert.throws(() => guardFreshProfileDir("S:\\Zethus\\Temp", "S:\\Zethus\\Temp", { lstat: () => ({ isSymlink: () => false, isDirectory: () => true }), rm: () => { throw new Error("must not run"); } }), /inside the work root/);
});

/**
 * Occurrence-index selection for the mutant text patcher. 1-based; occurrence 1 goes through
 * String.replace (dollar patterns in the replacement are read, the historical behaviour), n >= 2
 * splices literally at the nth occurrence; a needle that is missing, and an occurrence past the
 * end, fail LOUD - never a silent first-copy rewrite.
 */
export function replaceAtOccurrence(text, needle, replacement, occurrence = 1) {
  if (!Number.isInteger(occurrence) || occurrence < 1) {
    throw new RangeError(`occurrence must be an integer >= 1, got ${occurrence}`);
  }
  if (needle === "") {
    throw new RangeError("needle must not be empty");
  }
  if (!text.includes(needle)) {
    throw new RangeError(`needle ${JSON.stringify(needle)} not found`);
  }
  if (occurrence === 1) {
    return text.replace(needle, replacement);
  }
  let at = -1;
  let left = occurrence;
  while (left > 0) {
    at = text.indexOf(needle, at + needle.length);
    if (at < 0) {
      throw new RangeError(`occurrence ${occurrence} of ${JSON.stringify(needle)} not found`);
    }
    left -= 1;
  }
  return text.slice(0, at) + replacement + text.slice(at + needle.length);
}

await check("Z748.5 occurrence 1 rewrites the FIRST copy through String.replace (dollar patterns read)", () => {
  assert.equal(replaceAtOccurrence("aXbXc", "X", "[$&]", 1), "a[X]bXc");
});
await check("Z748.6 occurrence 2 splices LITERALLY at the second copy (dollar patterns are words)", () => {
  assert.equal(replaceAtOccurrence("aXbXc", "X", "[$&]", 2), "aXb[$&]c");
});
await check("Z748.7 a missing needle and an occurrence past the end fail LOUD (never a silent no-op or first-copy rewrite)", () => {
  assert.throws(() => replaceAtOccurrence("aXbXc", "X", "Y", 3), RangeError);
  assert.throws(() => replaceAtOccurrence("abc", "X", "Y", 1), RangeError);
  assert.throws(() => replaceAtOccurrence("abc", "a", "Y", 0), RangeError);
});
await check("Z748.8 mutant M3 (occurrence ignored: first copy, literal, silent on missing) is CAUGHT", () => {
  const m3 = (text, needle, replacement) => {
    const at = text.indexOf(needle);
    if (at < 0) return text;
    return text.slice(0, at) + replacement + text.slice(at + needle.length);
  };
  let caught = 0;
  try { assert.equal(m3("aXbXc", "X", "[$&]", 1), "a[X]bXc"); } catch { caught += 1; }   // dollar pattern not read
  try { assert.equal(m3("aXbXc", "X", "[$&]", 2), "aXb[$&]c"); } catch { caught += 1; }  // wrong occurrence
  try { assert.throws(() => m3("abc", "X", "Y", 1), RangeError); } catch { caught += 1; } // silent no-op
  assert.ok(caught >= 3, `M3 must be caught by all three occurrence checks, caught ${caught}`);
});

// ---------------------------------------------------------------------------

console.log(`\n${passed} passed, ${failures.length} failed`);
if (failures.length > 0) {
  console.log(`FAILED: ${failures.join(" | ")}`);
  process.exit(1);
}
console.log("probe_wb_z812_z733_disconnect_and_route_guard: ALL PASS");
