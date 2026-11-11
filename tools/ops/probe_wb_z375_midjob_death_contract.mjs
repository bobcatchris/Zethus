// tools/ops/probe_wb_z375_midjob_death_contract.mjs
// Pure Node contract probe (Argon ruling 922, Agent-UI). CPU-light: one small esbuild bundle of
// frontend/src/lib (coreDisconnect.ts + reattach.ts + sessions.ts), everything else is source pins.
// No Vite, no Chrome, no frontend writes, nothing deleted.
//
// The five mid-job death scenarios of Z-375, as Studio contracts:
//   1. Core crash mid-denoise  -> the failure classifies, the banner words exist, the retry gate holds.
//   2. Gateway restart, job running -> the interrupted marker survives, the durable record answers.
//   3. WS blip                 -> the socket reconnects with capped backoff and resyncs from a snapshot;
//                                 a blip never clears the job history.
//   4. Browser reload reattach -> the stored session round-trips and the reattach rebuild keeps failures.
//   5. HARDWARE_LOCK_HELD      -> the gateway codes the refusal; the Studio never shows it as a disconnect.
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

const bundle = path.join(root, "Temp", `probe_z375.${process.pid}.bundle.mjs`);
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
    contents: [
      'export * from "@/lib/coreDisconnect";',
      'export * from "@/lib/reattach";',
      'export * from "@/lib/sessions";',
    ].join("\n"),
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

// ---------------------------------------------------------------------------
// 1. Core crash mid-denoise: the worker's words classify as a core disconnect,
//    the banner exists, and the patch keeps the words on the shot.
// ---------------------------------------------------------------------------

await check("Z375.1 core crash mid-denoise classifies as a core disconnect, not a generic engine failure", () => {
  const raw = {
    event: "job_failed",
    error: "ProtocolError: native core protocol: peer closed the channel mid-frame",
  };
  const d = lib.readCoreDisconnect(raw);
  assert.ok(d, "the crash text must classify as a disconnect");
  assert.equal(d.code, "NATIVE_CORE_DISCONNECTED");
  const patch = lib.failurePatchOf(raw);
  assert.equal(patch.failureKind, "core_disconnect");
  assert.equal(patch.failure, raw.error, "the worker's own words stay on the shot");
});
await check("Z375.2 the banner and its one action are wired: Stage reads the disconnect, Retry Shot exists", () => {
  const stage = read("frontend/src/components/stage/Stage.tsx");
  assert.match(stage, /The native core dropped this shot/, "the banner heading");
  assert.match(stage, /CORE_DISCONNECT_CODE/, "Stage classifies through the shared constant");
  assert.match(stage, /Retry Shot/, "the one action that applies");
  const app = read("frontend/src/App.tsx");
  assert.match(app, /failurePatchOf(Outcome)?\(/, "the terminal outcome goes through failurePatchOf(-Outcome)");
});
await check("Z375.3 the retry gate holds while the core is down and arms when it is back", () => {
  const disc = { code: "NATIVE_CORE_DISCONNECTED", message: "gone" };
  const down = lib.retryReadiness(disc, false);
  assert.equal(down.enabled, false);
  assert.match(down.reason, /still reports the native core disconnected/);
  const up = lib.retryReadiness(disc, true);
  assert.equal(up.enabled, true);
  assert.match(up.reason, /connected again/);
  const unknown = lib.retryReadiness(disc, undefined);
  assert.equal(unknown.enabled, true);
  assert.match(unknown.reason, /does not report/, "an unknown core state is stated, never claimed healthy");
});

// ---------------------------------------------------------------------------
// 2. Gateway restart while a job runs: the interrupted marker survives the
//    restart, and the durable record answers "what became of it".
// ---------------------------------------------------------------------------

await check("Z375.4 the interrupted marker exists and interruptedShots finds the shots it was written on", () => {
  assert.ok(typeof lib.INTERRUPTED_NOTE === "string" && lib.INTERRUPTED_NOTE.length > 0, "INTERRUPTED_NOTE is a real sentence");
  assert.equal(typeof lib.interruptedShots, "function", "reattach exports interruptedShots");
  const interrupted = {
    id: "s1",
    status: "error",
    failure: lib.INTERRUPTED_NOTE,
    failureKind: "reattach_unknown",
    jobId: "job-1",
  };
  const other = { id: "s2", status: "error", failure: "some other sentence", failureKind: "engine_failure", jobId: "job-2" };
  const found = lib.interruptedShots([interrupted, other]);
  assert.deepEqual(found.map((i) => i.id), ["s1"], "only the interrupted-marked shot is asked about again");
});
await check("Z375.5 restart pins: the store writes the marker on close, and the backend answers from the durable record", () => {
  const sessions = read("frontend/src/lib/sessions.ts");
  assert.match(sessions, /export const INTERRUPTED_NOTE/, "the marker is a shared constant");
  const app = read("frontend/src/App.tsx");
  assert.match(app, /A page load that interrupted a render asks the gateway what became of it/, "the reattach effect is wired");
  const backend = read("backend/app/main.py");
  assert.match(backend, /recall_interrupted/, "the gateway recalls the interrupted job's durable record");
  assert.match(backend, /"source": "durable record"/, "the answer names its source");
  const reattach = read("frontend/src/lib/reattach.ts");
  assert.match(reattach, /failureKind: "reattach_unknown"/, "an unreadable answer marks the shot, it never silently succeeds");
});

// ---------------------------------------------------------------------------
// 3. WS blip: the socket reconnects with capped exponential backoff and
//    resyncs from the snapshot; the history never depends on one socket.
// ---------------------------------------------------------------------------

await check("Z375.6 the socket auto-reconnects with capped backoff instead of dying on a blip", () => {
  const store = read("frontend/src/store/useZethusStore.ts");
  assert.match(store, /auto-reconnects with capped exponential backoff/, "the contract stated where it is implemented");
  assert.match(store, /reconnectTimer/, "the reconnect timer exists");
  assert.match(store, /RECONNECT_BASE_MS \* 2 \*\* reconnectAttempts/, "exponential backoff drives the retry delay");
  assert.match(store, /manualClose/, "a manual close is distinguished from a blip");
});
await check("Z375.7 a returning socket is brought up to date by the snapshot, live-only stages excluded", () => {
  const tele = read("backend/app/ws/telemetry.py");
  assert.match(tele, /"event": "snapshot"/, "the hub answers a fresh client with a snapshot");
  assert.match(tele, /elapsed_s"\] = round\(max\(0\.0, now - float/, "a job that was running at the disconnect says how long it has run");
  const store = read("frontend/src/store/useZethusStore.ts");
  assert.match(store, /snapshot/, "the store consumes the snapshot");
});
await check("Z375.8 the job history survives on storage, not on the socket (persistence budget holds)", () => {
  assert.equal(typeof lib.saveSession, "function");
  const saved = [];
  for (let i = 0; i < lib.MAX_SAVED_SESSIONS + 5; i += 1) {
    saved.splice(0, 0, { id: `s${i}`, name: `session ${i}`, items: [], updatedAt: i });
  }
  const kept = lib.saveSession(saved, { id: "newest", name: "newest", items: [], updatedAt: 999999 });
  assert.ok(kept.length <= lib.MAX_SAVED_SESSIONS, `the saved list is capped at ${lib.MAX_SAVED_SESSIONS}, got ${kept.length}`);
  assert.equal(kept.some((s) => s.id === "newest"), true, "the newest session is never the one dropped");
});

// ---------------------------------------------------------------------------
// 4. Browser reload reattach: the stored round-trip keeps shots, and the
//    reattach decisions keep failures where the record carries them.
// ---------------------------------------------------------------------------

await check("Z375.9 a stored session round-trips through toStored/readStored/readSession", () => {
  const live = {
    sessionId: "sess-1",
    sessionName: "night run",
    sessionCreatedAt: 1700000000000,
    activeItemId: null,
    items: [
      {
        id: "shot-done",
        type: "image",
        url: "https://gateway/shot-done.png",
        thumbnailUrl: "https://gateway/shot-done.t.png",
        prompt: "night run prompt",
        seed: 424242,
        aspectRatio: "1:1",
        status: "completed",
      },
      {
        id: "shot-cut",
        type: "video",
        url: "",
        thumbnailUrl: "",
        prompt: "cut short by the restart",
        seed: 424242,
        aspectRatio: "16:9",
        status: "generating",
        jobId: "job-cut",
      },
    ],
  };
  const stored = lib.toStored(live, [], 1700000000001);
  const back = lib.readStored(stored);
  assert.ok(back && back.live, "the stored blob reads back with the live session");
  assert.equal(back.live.id, "sess-1");
  const done = (back.live.items ?? []).find((i) => i.id === "shot-done");
  assert.ok(done, "a finished shot survives on its durable URL");
  assert.equal(done.status, "completed");
  assert.equal(done.prompt, "night run prompt");
  const cut = (back.live.items ?? []).find((i) => i.id === "shot-cut");
  assert.ok(cut, "a render cut short by a restart survives");
  assert.equal(cut.status, "error", "it comes back as a failure, not a silent success");
  assert.equal(cut.failure, lib.INTERRUPTED_NOTE, "with the interrupted marker as the failure");
  assert.equal(cut.jobId, "job-cut", "and it keeps the job id, the handle the next page load asks about");
});
await check("Z375.10 reattach keeps a failed record's own words on the rebuilt shot (reload does not launder failures)", () => {
  const reattach = read("frontend/src/lib/reattach.ts");
  assert.match(reattach, /record\?\.error === "string" && record\.error\.trim\(\)/, "the record's error text is the rebuilt failure");
  assert.match(reattach, /status: "error",\s*\n\s*failure:/, "a finished-as-failed record rebuilds as an error");
  assert.match(reattach, /status: "cancelled"/, "a cancelled record rebuilds as cancelled");
  assert.match(reattach, /status: "generating", failure: undefined/, "a still-live job returns to generating with the stale face cleared");
});

// ---------------------------------------------------------------------------
// 5. HARDWARE_LOCK_HELD: the gateway codes the refusal; the Studio never
//    shows it as a core disconnect, and a refused start never fails a shot.
// ---------------------------------------------------------------------------

await check("Z375.11 a hardware-lock refusal is NOT a disconnect (no false banner), live", () => {
  const raw = { event: "job_rejected", error: "the hardware lock is held by another process", code: "HARDWARE_LOCK_HELD" };
  assert.equal(lib.readCoreDisconnect(raw), null, "a lock refusal must not raise the core-drop banner");
  const patch = lib.failurePatchOf(raw);
  assert.equal(patch.failureKind, "engine_failure", "it is an engine failure with its words kept");
  assert.equal(patch.failure, raw.error);
  assert.equal(lib.readCoreDisconnect({ error: "render refused: the hardware lock is held" }), null, "even uncoded, lock prose is not in the disconnect word list");
});
await check("Z375.12 gateway and store pins: the code is stamped on job_rejected, and a rejected start settles idle without failing a shot", () => {
  const tele = read("backend/app/ws/telemetry.py");
  assert.match(tele, /if kind == "job_rejected" and _LOCK_HELD_WORDS\.search/, "the lock code is stamped on job_rejected");
  const store = read("frontend/src/store/useZethusStore.ts");
  assert.match(store, /case "job_cancelled":\s*\n\s*case "job_rejected":\s*\n\s*settle\("idle"\);/, "a rejected start settles the UI idle; it never writes a failure face");
  assert.doesNotMatch(store, /case "job_rejected":[\s\S]{0,120}recordJobOutcome/, "a rejection is not recorded as an outcome");
  const gateway = read("frontend/src/lib/gateway.ts");
  assert.match(gateway, /export function refusalSentence/, "the POST refusal text is parsed for the stage");
});

// ---------------------------------------------------------------------------

console.log(`\n${passed} passed, ${failures.length} failed`);
if (failures.length > 0) {
  console.log(`FAILED: ${failures.join(" | ")}`);
  process.exit(1);
}
console.log("probe_wb_z375_midjob_death_contract: ALL PASS");
